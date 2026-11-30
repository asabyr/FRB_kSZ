import numpy as np
from scipy.interpolate import interp1d

OVERLAP_FRANK_BORYANA=0.12*4*np.pi/np.pi*180/np.pi*180
fsky_048_deg=0.48*4*np.pi/np.pi*180/np.pi*180

def get_n_gal(cos_object, zs, sample, ACT_overlap=OVERLAP_FRANK_BORYANA, Sam_BGS_area=fsky_048_deg, BGS_footprint=18200.):

    if sample=="LRG_combined_bin":
        dndz_LRG=np.loadtxt("../data/fig_1_histograms_LRG_Rongpu.csv", delimiter=',', skiprows=1)
        z1=dndz_LRG[:,0]
        z2=dndz_LRG[:,1]
        n_per_deg=dndz_LRG[:,-1]        

    if sample=='LRG_bin_1':
        dndz_LRG=np.loadtxt("../data/main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt")
        z1=dndz_LRG[:,0]
        z2=dndz_LRG[:,1]
        n_per_deg=dndz_LRG[:,3]
    #from Noah's LRG analysis 
    if sample=='LRG_bin_1_Noah':
        
        dndz_LRG=np.loadtxt("../data/LRGz1_dNdz_Noah.txt")
        dz=np.diff(dndz_LRG[:,0])[0]
        dz_half=np.diff(dndz_LRG[:,0])[0]/2.0
        z1=dndz_LRG[:,0]-dz_half
        z2=dndz_LRG[:,0]+dz_half
        n_per_deg=dndz_LRG[:,1]
    
    if sample=='LRG_bin_2_Noah':

        dndz_LRG=np.loadtxt("../data/LRGz2_dNdz_Noah.txt")
        dz=np.diff(dndz_LRG[:,0])[0]
        dz_half=np.diff(dndz_LRG[:,0])[0]/2.0
        z1=dndz_LRG[:,0]-dz_half
        z2=dndz_LRG[:,0]+dz_half
        n_per_deg=dndz_LRG[:,1]

    if sample=='LRG_bin_3_Noah':

        dndz_LRG=np.loadtxt("../data/LRGz3_dNdz_Noah.txt")
        dz=np.diff(dndz_LRG[:,0])[0]
        dz_half=np.diff(dndz_LRG[:,0])[0]/2.0
        z1=dndz_LRG[:,0]-dz_half
        z2=dndz_LRG[:,0]+dz_half
        n_per_deg=dndz_LRG[:,1]

    if sample=='LRG_bin_4_Noah':

        dndz_LRG=np.loadtxt("../data/LRGz4_dNdz_Noah.txt")
        dz=np.diff(dndz_LRG[:,0])[0]
        dz_half=np.diff(dndz_LRG[:,0])[0]/2.0
        z1=dndz_LRG[:,0]-dz_half
        z2=dndz_LRG[:,0]+dz_half
        n_per_deg=dndz_LRG[:,1]

    if sample=='LRG_Frank':
        dndz_LRG=np.load("../data/fig03_redshift_distribution_Frank_LRG.npz")
        z1=dndz_LRG['bin_edges'][:-1]
        z2=dndz_LRG['bin_edges'][1:]
        dz=np.diff(dndz_LRG['bin_edges'])[0]
        n_per_deg=(dndz_LRG['z1_counts']+dndz_LRG['z2_counts']+dndz_LRG['z3_counts']+dndz_LRG['z4_counts'])/ACT_overlap

    if sample=='BGS_Boryana':
        dndz_BGS=np.load("../data/Fig3_BGS_BRIGHT-20.2.npz")
        dz=np.diff(dndz_BGS['binc'])[0]
        dz_half=np.diff(dndz_BGS['binc'])[0]/2.0
        nonzero_counts=np.where(dndz_BGS['hist']>0.0)[0]

        z1=dndz_BGS['binc'][nonzero_counts]-dz_half
        z2=dndz_BGS['binc'][nonzero_counts]+dz_half
        n_per_deg=dndz_BGS['hist'][nonzero_counts]/ACT_overlap
    
    if sample=='BGS_Sam':
        dNdz_Sam_file=np.load("../data/figure2_zdists.npz")
        z1=dNdz_Sam_file['edges_bgs'][:-1]
        z2=dNdz_Sam_file['edges_bgs'][1:]
        n_per_deg=dNdz_Sam_file['hist_bgs']/Sam_BGS_area
    
    if sample=='BGS_Noah_z1':
        z_BGS_Noah, N_z_BGS_Noah=np.loadtxt("../data/BGSz1_dNdz_Noah.txt", unpack=True)
        dz=np.diff(z_BGS_Noah)[0]
        z1=z_BGS_Noah-dz/2.0
        z2=z_BGS_Noah+dz/2.0
        n_per_deg=N_z_BGS_Noah/BGS_footprint/dz

    if sample=='BGS_Noah_z2':
        z_BGS_Noah, N_z_BGS_Noah=np.loadtxt("../data/BGSz2_dNdz_Noah.txt", unpack=True)
        dz=np.diff(z_BGS_Noah)[0]
        z1=z_BGS_Noah-dz/2.0
        z2=z_BGS_Noah+dz/2.0
        n_per_deg=N_z_BGS_Noah/BGS_footprint/dz 
    
    #now get numbers at center redshifts
    # we are given n/dV/dOmega where dOmega is the sky area but need n per Mpc^-3
    # so need to take n divide by volume then scale to full sky
        
    z_cen=np.zeros(len(n_per_deg))
    n_gal_com=np.zeros(len(n_per_deg))

    for i in range(len(n_per_deg)):
        
        dz=z2[i]-z1[i]
        z_cen[i]=dz/2.0+z1[i]
        
        V1=4*np.pi/3*cos_object.comoving_radial_distance(z1[i])**3
        V2=4*np.pi/3*cos_object.comoving_radial_distance(z2[i])**3
        dV=V2-V1
        
        area_small=(np.pi/180.)**2 #1deg^2 in radians
        
        n_gal_com[i]=n_per_deg[i]/dV/area_small*4.0*np.pi #converted to radians then scaled to full sky
   
    n_gal_com_interp=interp1d(z_cen, n_gal_com, fill_value="extrapolate")
    n_gal_com_zs=n_gal_com_interp(zs)

    n_per_deg_interp=interp1d(z_cen, n_per_deg, fill_value="extrapolate")
    n_per_deg_zs=n_per_deg_interp(zs)
   
    if "Frank" in sample or "Boryana" in sample:
        mask_z=np.where((zs>z_cen[-1]+dz/2.0) | (zs<z_cen[0]-dz/2.0))[0]
        n_gal_com_zs[mask_z]=0.0
        n_per_deg_zs[mask_z]=0.0
    #output both comoving n_gal and dn/dz
    return z_cen, n_gal_com, n_per_deg, n_gal_com_zs, n_per_deg_zs

def gauss_pdf(x, mu, sigma, A):
    
    #approximating n3D(z) comoving with some gaussian and set amplitute based on LRG/BGS samples
    
    exp_term=-(x-mu)**2.0/(2.0*sigma**2)
    
    return A*np.exp(exp_term)

def get_dndz(cos_object, zs, mu, sigma, A):
    
    #assume comoving density is some gaussian, convert to dn/dz for Clgg

    n_com_z=gauss_pdf(zs, mu, sigma, A)
    
    dndz=np.zeros(len(zs))
    
    for i,z in enumerate(zs):
        dndz[i]=n_com_z[i]*cos_object.comoving_radial_distance(z)**2.0/cos_object.h_of_z(z) #gives dn/dz/sr
        
    return dndz, n_com_z

def get_dndz_from_com(cos_object, zs, n_com_z):

    dndz=np.zeros(len(zs))
    
    for i,z in enumerate(zs):
        dndz[i]=n_com_z[i]*cos_object.comoving_radial_distance(z)**2.0/cos_object.h_of_z(z)
        
    return dndz
