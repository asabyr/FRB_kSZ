import numpy as np
import hmvec as hm
from cl_gg_help_funcs import *
import scipy 
import constants_kSZ_FRB as const

###########################
#Cl gg
def get_Clgg(ells, cosmo_params, z_range, N_z, mass_range, N_M, k_range, N_k, gal_sample,
             compute_Cl=True, compute_Pgg=True, reweigh=False, gauss=True, int_func=scipy.integrate.simpson, BGS_overlap=18200.):

    if gauss==True:
        assert len(gal_sample)!=0

    #make hmvec object
    z_range=np.array(z_range)
    mass_range=np.array(mass_range)
    k_range=np.array(k_range)
    
    zs=np.linspace(z_range[0], z_range[-1], N_z)
    ms=np.geomspace(mass_range[0],mass_range[-1],N_M)
    ks = np.geomspace(k_range[0],k_range[-1],N_k)

    hcos = hm.HaloModel(zs, ks, ms=ms, params=cosmo_params, int_func=int_func, save_fourier_prof=False)
    
    #get dndz and comoving density
    if gauss==True:
        print("computing based on gaussian comoving n(z)")
        n_per_deg_zs, n_gal_com_zs=get_dndz(hcos, zs, gal_sample['ngal_mean'], gal_sample['ngal_sigma'], gal_sample['ngal_A'])
    else:
        #only last two outputs are used
        z_cen, n_gal_com, n_per_deg, n_gal_com_zs, n_per_deg_zs=get_n_gal(hcos, zs, sample=gal_sample['ngal_name'], BGS_footprint=BGS_overlap)

    #z weights
    if reweigh==True:
        print("adding extra w(z)")
        Wz_extra=(1+zs)
        
    if compute_Pgg==True:
        #get Pgg
        hcos.add_hod(name="g_"+gal_sample['ngal_name'], ngal=n_gal_com_zs)
        pgg_1h = hcos.get_power_1halo(name="g_"+gal_sample['ngal_name'])
        pgg_2h = hcos.get_power_2halo(name="g_"+gal_sample['ngal_name'])
        
        Pgg=pgg_1h+pgg_2h
        
        #compute also Pmm
        pmm_1h = hcos.get_power_1halo(name="nfw")
        pmm_2h = hcos.get_power_2halo(name="nfw")
        Pmm = pmm_1h + pmm_2h
        
        #bias
        bg=hcos.hods['g_'+gal_sample['ngal_name']]['bg']
        
    else:
        Pmm=[]
        Pgg=[]
        bg=[]
    
    if compute_Cl==True:
        #compute Cl
        if reweigh==True:
            print("compute Clgg with w(z)")
            Cl_gg=hcos.C_gg_extra_W(ells,zs,ks,Pgg,zs,gdndz=n_per_deg_zs, Wz_extra=Wz_extra)
        else:
            print("compute standard Clgg")
            Cl_gg=hcos.C_gg(ells,zs,ks,Pgg,zs,gdndz=n_per_deg_zs)
    
    else:
        Cl_gg=[]

    out_dict={}
    out_dict['ells']=ells
    out_dict['zs']=zs
    out_dict['n_per_deg_zs']=n_per_deg_zs
    out_dict['n_gal_com_zs']=n_gal_com_zs
    out_dict['Pgg']=Pgg
    out_dict['bg']= bg
    out_dict['Pmm']=Pmm
    out_dict['Cl_gg']=Cl_gg
    
    return out_dict

##########################
#setting up constants 
hmvec_params=np.load("../data/cosmo_params.npy", allow_pickle=True).item()
Mpc_in_m=1/(const.m_in_pc*10**6) #3.240779289e-23 #Mpc/m
sigmaT_Mpc2=const.sigmaT*(Mpc_in_m)**2.0 #sigmaT m^2, convert to Mpc^2
rho_crit_0=3.0*hmvec_params['H0']**2.0/8.0/np.pi/const.G_SI/const.M_sol*(1/Mpc_in_m)**3.0*Mpc_in_m**2.0*(1000)**2.0 
f_b=hmvec_params['ombh2']/(hmvec_params['ombh2']+hmvec_params['omch2'])
m_p_solar=const.m_proton/const.M_sol
h_hubble=hmvec_params['H0']/100.
mu_e=(1-hmvec_params['YHe']/2)**-1
ne_0=hmvec_params['ombh2']/h_hubble**2.0*rho_crit_0/m_p_solar/mu_e

##########################
#Clksz and ClDM
def get_Clee(ells, cosmo_params, z_range, N_z, mass_range, N_M, k_range, N_k, 
             x_max, N_x, profile, profile_params={}, uk_int=True, 
             compute_Cl=False, Cls_type='', compute_Pee=True, hcos=None, halo_terms=False, Wchi1=[], Wchi2=[], 
             int_func=scipy.integrate.simpson, ne_0=ne_0, sigmaT=sigmaT_Mpc2, nfw_numeric=False, save_fourier_prof=False, 
                cut_on_xmax=True):

    #get hmvec object
    if hcos==None:
        z_range=np.array(z_range)
        mass_range=np.array(mass_range)
        k_range=np.array(k_range)
        
        zs=np.linspace(z_range[0], z_range[-1], N_z)
        ms=np.geomspace(mass_range[0],mass_range[-1],N_M)
        ks = np.geomspace(k_range[0],k_range[-1],N_k)
        
        hcos = hm.HaloModel(zs,ks,ms=ms, params=cosmo_params, int_func=int_func, nfw_numeric=nfw_numeric, save_fourier_prof=save_fourier_prof)

    #Pee
    Pee=[]
    pee_1h=[]
    pee_2h=[]
    
    if compute_Pee==True:
        print(f"computing using analytic FFT {uk_int}")
        if "redefine" in profile:
            print("computing Pee for B16 with Rout definition")
            #in terms of Rout
            hcos.add_battaglia_profile_redefine_x(profile, family="AGN", xmax=x_max, nxs=N_x, fft_int=uk_int, cut_on_xmax=cut_on_xmax)
        elif "B16" in profile:
            print("computing Pee for B16 with default xout definition")
            hcos.add_battaglia_profile(profile, family="AGN", xmax=x_max, nxs=N_x, fft_int=uk_int)
        else:
            print("computing Pee for custom profile with Rout definition")
            hcos.add_custom_GNFW_rhoe_profile(profile, GNFW_params=profile_params, xmax=x_max, nxs=N_x, fft_int=uk_int)
            
        pee_1h = hcos.get_power_1halo(name=profile)
        pee_2h = hcos.get_power_2halo(name=profile)
        
        Pee=pee_1h+pee_2h
        
    #Cls

    Cl_kSZ_tot=[]
    Cl_kSZ_1h=[]
    Cl_kSZ_2h=[]
    Cl_DM_tot=[]
    Cl_DM_1h=[]
    Cl_DM_2h=[]
    Cl_DM_tot_custom=[]
    Cl_DM_1h_custom=[]
    Cl_DM_2h_custom=[]
    
    if compute_Cl==True:
        
        if "DM_dndz" in Cls_type:
            
            print("computing Cl^DM using dNdz for FRBs")
            if halo_terms==True:
                Cl_DM_1h_custom=hcos.C_custom_Wchi(ells, zs, ks, pee_1h, Wchi1=Wchi1, Wchi2=Wchi2)
                Cl_DM_2h_custom=hcos.C_custom_Wchi(ells, zs, ks, pee_2h, Wchi1=Wchi1, Wchi2=Wchi2)
                Cl_DM_tot_custom=hcos.C_custom_Wchi(ells, zs, ks, Pee, Wchi1=Wchi1, Wchi2=Wchi2)
            else:
                Cl_DM_tot_custom=hcos.C_custom_Wchi(ells, zs, ks, Pee, Wchi1=Wchi1, Wchi2=Wchi2)

        if "DM_delta" in Cls_type:
            
            print("computing Cl^DM for FRBs")
            if halo_terms==True:
                Cl_DM_1h=hcos.C_DM(ells, zs, ks, pee_1h, sigmaT=sigmaT, ne_0=ne_0)
                Cl_DM_2h=hcos.C_DM(ells, zs, ks, pee_2h, sigmaT=sigmaT, ne_0=ne_0)
                Cl_DM_tot=hcos.C_DM(ells, zs, ks, Pee, sigmaT=sigmaT, ne_0=ne_0)
            else:
                Cl_DM_tot=hcos.C_DM(ells, zs, ks, Pee, sigmaT=sigmaT, ne_0=ne_0)
        
        if "kSZ" in Cls_type:
            
            print("computing Cl^kSZ")
            if halo_terms==True:
                Cl_kSZ_1h=hcos.C_kSZ(ells, zs, ks, pee_1h, sigmaT=sigmaT, ne_0=ne_0)
                Cl_kSZ_2h=hcos.C_kSZ(ells, zs, ks, pee_2h, sigmaT=sigmaT, ne_0=ne_0)
                Cl_kSZ_tot=hcos.C_kSZ(ells, zs, ks, Pee, sigmaT=sigmaT, ne_0=ne_0)
            else:
                Cl_kSZ_tot=hcos.C_kSZ(ells, zs, ks, Pee, sigmaT=sigmaT, ne_0=ne_0)
        
        
    out_dict={}
    out_dict['ells']=ells
    out_dict['ks']=ks
    out_dict['Pee']=Pee
    out_dict['Pee_1h']=pee_1h
    out_dict['Pee_2h']=pee_2h
    
    out_dict['Cl_kSZ']=Cl_kSZ_tot
    out_dict['Cl_kSZ_1h']=Cl_kSZ_1h
    out_dict['Cl_kSZ_2h']=Cl_kSZ_2h

    out_dict['Cl_DM']=Cl_DM_tot
    out_dict['Cl_DM_1h']=Cl_DM_1h
    out_dict['Cl_DM_2h']=Cl_DM_2h

    out_dict['Cl_DM_custom']=Cl_DM_tot_custom
    out_dict['Cl_DM_1h_custom']=Cl_DM_1h_custom
    out_dict['Cl_DM_2h_custom']=Cl_DM_2h_custom
    
    return out_dict

################
#Cltaug
def get_Cleg(ells, cosmo_params, z_range, N_z, mass_range, N_M, k_range, N_k, gal_sample,  x_max, N_x, profile, profile_params={}, uk_int=True, ne_0=ne_0, sigmaT=sigmaT_Mpc2,
             compute_Cl=True, compute_Peg=True, reweigh=False, gauss=True, halo_terms=False, cut_on_xmax=True):

    z_range=np.array(z_range)
    mass_range=np.array(mass_range)
    k_range=np.array(k_range)
    
    zs=np.linspace(z_range[0], z_range[-1], N_z)
    ms=np.geomspace(mass_range[0],mass_range[-1],N_M)
    ks = np.geomspace(k_range[0],k_range[-1],N_k)

    hcos = hm.HaloModel(zs, ks, ms=ms, params=cosmo_params,save_fourier_prof=False)
    
    #get dndz and comoving density
    if gauss==True:
        print("computing based on gaussian comoving n(z)")
        n_per_deg_zs, n_gal_com_zs=get_dndz(hcos, zs, gal_sample['ngal_mean'], gal_sample['ngal_sigma'], gal_sample['ngal_A'])
    else:
        #only last two outputs are used
        z_cen, n_gal_com, n_per_deg, n_gal_com_zs, n_per_deg_zs=get_n_gal(hcos, zs, sample=gal_sample['ngal_name'])

    #z weights
    if reweigh==True:
        print("adding extra w(z)")
        Wz_extra=(1+zs)

    Peg=[]
    peg_1h=[]
    peg_2h=[]
    
    if compute_Peg==True:
        #get Pgg
        hcos.add_hod(name="g_"+gal_sample['ngal_name'], ngal=n_gal_com_zs)

        if "redefine" in profile:
            print("computing Pee for B16 with Rout definition")
            #in terms of Rout
            hcos.add_battaglia_profile_redefine_x(profile, family="AGN", xmax=x_max, nxs=N_x, fft_int=uk_int, cut_on_xmax=cut_on_xmax)
        elif "B16" in profile:
            print("computing Pee for B16 with default xout definition")
            hcos.add_battaglia_profile(profile, family="AGN", xmax=x_max, nxs=N_x, fft_int=uk_int)
        else:
            print("computing Pee for custom profile with Rout definition")
            hcos.add_custom_GNFW_rhoe_profile(profile, GNFW_params=profile_params, xmax=x_max, nxs=N_x, fft_int=uk_int)
        
        peg_1h = hcos.get_power_1halo(name="g_"+gal_sample['ngal_name'], name2=profile)
        peg_2h = hcos.get_power_2halo(name="g_"+gal_sample['ngal_name'], name2=profile)
        
        Peg=peg_1h+peg_2h        

    Cl_eg=[]
    Cl_eg_1h=[]
    Cl_eg_2h=[]
    
    if compute_Cl==True:
        Cl_eg=hcos.C_kSZ_g(ells, zs, ks, Peg, ne_0=ne_0, sigmaT=sigmaT, dndz=n_per_deg_zs)
        
        if halo_terms==True:
            Cl_eg_1h=hcos.C_kSZ_g(ells, zs, ks, peg_1h, ne_0=ne_0, sigmaT=sigmaT, dndz=n_per_deg_zs)
            Cl_eg_2h=hcos.C_kSZ_g(ells, zs, ks, peg_2h, ne_0=ne_0, sigmaT=sigmaT, dndz=n_per_deg_zs)  
    else:
        Cl_eg=[]

    out_dict={}
    out_dict['ells']=ells
    out_dict['zs']=zs
    out_dict['n_per_deg_zs']=n_per_deg_zs
    out_dict['n_gal_com_zs']=n_gal_com_zs
    out_dict['Peg']=Peg
    out_dict['Peg_1h']=peg_1h
    out_dict['Peg_2h']=peg_2h
    
    out_dict['Cl_eg']=Cl_eg
    out_dict['Cl_eg_1h']=Cl_eg_1h
    out_dict['Cl_eg_2h']=Cl_eg_2h
    
    return out_dict