import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d

#galaxy shot noise functions
def compute_Ngal_noise_no_weights(dNdz, zs, zmin, zmax):

    dNdz_interp=interp1d(zs, dNdz, fill_value="extrapolate")

    def dNdz_func(z, dNdz_interp):
        return dNdz_interp(z)

    top, top_err=quad(dNdz_func, zmin, zmax, args=(dNdz_interp), limit=100000, epsrel=1e-3, epsabs=0.0)
    assert (top_err/top)*100.0<2.0 
    bottom, bottom_err=quad(dNdz_func, zmin, zmax, args=(dNdz_interp), limit=100000, epsrel=1e-3, epsabs=0.0)
    assert (bottom_err/bottom)*100.0<2.0

    return top/bottom**2.0

def compute_Ngal_noise_wz(dNdz, zs, zmin, zmax):

    dNdz_interp=interp1d(zs, dNdz, fill_value="extrapolate")

    def dNdz_func(z, dNdz_interp):
        return dNdz_interp(z)
    def dNdz_func_wz(z, dNdz_interp):
        return dNdz_interp(z)*(1+z)**2

    top, top_err=quad(dNdz_func_wz, zmin, zmax, args=(dNdz_interp), limit=100000, epsrel=1e-3, epsabs=0.0)
    assert (top_err/top)*100.0<2.0
    bottom, bottom_err=quad(dNdz_func, zmin, zmax, args=(dNdz_interp), limit=100000, epsrel=1e-3, epsabs=0.0)
    assert (bottom_err/bottom)*100.0<2.0

    return top/bottom**2.0

#fourier forecast functions
def compute_cl_err_kSZ(ell, Cl_gg, Cl_gg_noise,
                       Cl_ksz, Cl_ksz_noise,
                       Cl_g_ksz, delta_ell,
                       fsky):

    #make Clgg noise array
    if isinstance(Cl_gg_noise, np.ndarray)==False:
        Cl_gg_noise_arr=np.ones(len(ell))*Cl_gg_noise

    #interpolate
    if Cl_ksz==None:
        Cl_ksz_noise_term=Cl_ksz_noise(ell)
    else:
        Cl_ksz_noise_term=Cl_ksz(ell)+Cl_ksz_noise(ell)

    if Cl_g_ksz!=None:
        noise_term_1=Cl_g_ksz(ell)*Cl_g_ksz(ell)
    else:
        noise_term_1=np.zeros(len(ell))

    if Cl_gg!=None:
        noise_term_2=(Cl_gg(ell)+Cl_gg_noise_arr)*Cl_ksz_noise_term
    else:
        noise_term_2=(Cl_gg_noise_arr)*Cl_ksz_noise_term

    return (noise_term_1+noise_term_2)/(2.0*ell+1.0)/fsky/delta_ell

def compute_cl_err_DM(ell, Cl_gg, Cl_gg_noise,
                      Cl_DM, Cl_DM_noise,
                      Cl_g_DM, delta_ell,
                      fsky):

    #Cl gg noise make an array
    if isinstance(Cl_gg_noise, np.ndarray)==False:
        Cl_gg_noise_arr=np.ones(len(ell))*Cl_gg_noise

    #Cl DD noise make an array
    if isinstance(Cl_DM_noise, np.ndarray)==False:
        Cl_DM_noise=np.ones(len(ell))*Cl_DM_noise

    if Cl_g_DM!=None:
        noise_term_1=Cl_g_DM(ell)*Cl_g_DM(ell)
    else:
        noise_term_1=np.zeros(len(ell))

    if Cl_DM==None:
        Cl_DM_noise_term=np.zeros(len(ell))+Cl_DM_noise
    else:
        Cl_DM_noise_term=Cl_DM(ell)+Cl_DM_noise

    if Cl_gg!=None:
        noise_term_2=(Cl_gg(ell)+Cl_gg_noise_arr)*Cl_DM_noise_term
    else:
        noise_term_2=(Cl_gg_noise_arr)*Cl_DM_noise_term

    return (noise_term_1+noise_term_2)/(2.0*ell+1.0)/fsky/delta_ell

def get_n_gal_per_bin(sample):
    
    if sample=='LRG_Frank':
        
        dndz_LRG=np.load("../data/fig03_redshift_distribution_Frank_LRG.npz")
        z1=dndz_LRG['bin_edges'][:-1]
        z2=dndz_LRG['bin_edges'][1:]    
        n_tot=(dndz_LRG['z1_counts']+dndz_LRG['z2_counts']+dndz_LRG['z3_counts']+dndz_LRG['z4_counts'])

        z_cen=np.zeros(len(n_tot))
        for i in range(len(n_tot)):
            dz=z2[i]-z1[i]
            z_cen[i]=dz/2.0+z1[i]

    if sample=='BGS_Boryana':
        
        dndz_BGS=np.load("../data/Fig3_BGS_BRIGHT-20.2.npz")
        nonzero_counts=np.where(dndz_BGS['hist']>0.0)[0]
        
        z_cen=dndz_BGS['binc'][nonzero_counts]
        n_tot=dndz_BGS['hist'][nonzero_counts]
    
    if sample=='BGS_Sam':
        dNdz_Sam_file=np.load("../data/figure2_zdists.npz")
        z_cen=0.5*(dNdz_Sam_file['edges_bgs'][:-1] + dNdz_Sam_file['edges_bgs'][1:])
        n_tot=dNdz_Sam_file['hist_bgs']
        
    return z_cen, n_tot

def compute_Ngal_noise_no_weights_discret(z_cen, n_tot, fsky):
    sky_area=fsky*4*np.pi
    n_tot=n_tot/(sky_area)
    return np.sum(n_tot)/np.sum(n_tot)**2.0
    
def compute_Ngal_noise_wz_discret(z_cen, n_tot, fsky):
    sky_area=fsky*4*np.pi
    n_tot=n_tot/(sky_area)
    top_sum=np.sum(n_tot*(1+z_cen)**2)
    bottom_sum=np.sum(n_tot)
    
    return top_sum/bottom_sum**2.0

##############
#integrate instead of knox formula
def compute_cl_err_DM_int(ell_edges, Cl_gg, Cl_gg_noise,
                      Cl_DM, Cl_DM_noise,
                      Cl_g_DM, fsky):
        
    if isinstance(Cl_DM_noise, np.ndarray)==False:
        
        def N_DM_g(ell):
            noise_term = (Cl_gg(ell)+Cl_gg_noise)*(Cl_DM(ell)+Cl_DM_noise)+Cl_g_DM(ell)**2.0
            return noise_term/(2*ell+1)
    else:
        ells_forecast = (ell_edges[:-1] + ell_edges[1:]) / 2.0
        Cl_DM_noise_interp=interp1d(ells_forecast, Cl_DM_noise, fill_value="extrapolate")
    
        def N_DM_g(ell):
            noise_term = (Cl_gg(ell)+Cl_gg_noise)*(Cl_DM(ell)+Cl_DM_noise_interp(ell))+Cl_g_DM(ell)**2.0
            return noise_term/(2*ell+1)
    
    var=[]
    for i in range(len(ell_edges)-1):
        ell_one_bin=np.arange(ell_edges[i], ell_edges[i+1],1)
        var_one_bin = np.sum(N_DM_g(ell_one_bin))/fsky/len(ell_one_bin)**2
        var.append(np.sqrt(var_one_bin))

    return var

def compute_cl_err_kSZ_int(ell_edges, Cl_gg, Cl_gg_noise,
                       Cl_ksz, Cl_ksz_noise,
                       Cl_g_ksz, fsky):

    def N_ksz_g(ell):
        noise_term = (Cl_gg(ell)+Cl_gg_noise)*(Cl_ksz(ell)+Cl_ksz_noise(ell))+Cl_g_ksz(ell)**2.0
        return noise_term/(2.0*ell+1)
    var=[]
    for i in range(len(ell_edges)-1):
        ell_one_bin=np.arange(ell_edges[i], ell_edges[i+1],1)
        var_one_bin = np.sum(N_ksz_g(ell_one_bin))/fsky/len(ell_one_bin)**2
        var.append(np.sqrt(var_one_bin))

    return np.array(var)