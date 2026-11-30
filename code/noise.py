import numpy as np
import os
import constants_kSZ_FRB as const
############ functions for noise ############
def gauss_beam(ell, FWHM_arcmin):
    FWHM_rad=FWHM_arcmin*const.arcmin_to_rad
    sigma=FWHM_rad*const.FWHM_to_sigma
    ell_factor=ell*(ell+1.0)
    return np.exp(-ell_factor*sigma**2)

def read_noise(exp='SO', level='goal', deproj='standardILC', beam_FWHM_arcmin=0.,
               assume_planck=0, ell_planck=0, include_cmb=True, cut_at_so_ell=True, so_factor=1/1.5):

    """
    assume_planck: white noise for planck, in muK-arcmin
    ell_planck: ell below which to use assume_planck white noise

    """
    assert assume_planck==0 or assume_planck>0
    assert ell_planck==0 or ell_planck>0

    noise_dir='../noise_files/'

    #pick noise file
    if exp.lower()=='so':
        if level=='goal':
            noise_file='SO_LAT_Nell_T_atmv1_goal_fsky0p4_ILC_CMB.txt'
        elif level=='baseline':
            noise_file='SO_LAT_Nell_T_atmv1_baseline_fsky0p4_ILC_CMB.txt'
        else:
            sys.exit("pick baseline or goal SO noise")

    else:
        sys.exit("only reads SO noise")

    #pick deprojection option
    if deproj=='standardILC':
        column=1
    elif deproj=='CMBdeproj':
        column=2
    elif deproj=='CIBdeproj':
        column=3
    elif deproj=='CMBandCIBdeproj':
        column=4

    #read noise file
    noise_ell_Cl_all=np.loadtxt(os.path.join(noise_dir,noise_file))
    so_ell=noise_ell_Cl_all[:,0]
    so_noise=noise_ell_Cl_all[:,column]*so_factor

    #include CMB primaries
    
    CMB_power=np.load("../data/ps_planck2018_no_nu.npy", allow_pickle=True).item()
    camb_ell = np.arange(CMB_power['total'].shape[0])
    camb_TT_all=CMB_power['total'][:,0]

    if include_cmb==True:

        #ells of CMB that match noise ells
        ell_cmb=np.where(camb_ell<so_ell[-1]+1)[0] #just below so ell
        ell_cmb_so=np.where((camb_ell<so_ell[-1]+1) & (camb_ell>so_ell[0]-1))[0] #match so ell

    if assume_planck>0 and ell_planck>0:
        #option not used
        # assume some planck white noise &
        # then pick lower between SO and this white noise

        assert ell_planck > noise_ell_Cl_all[-1,0]
        
        #create white noise array
        white_noise=np.ones(len(so_ell))*assume_planck**2.0*const.arcmin_to_rad**2.0

        ratio=white_noise/so_noise

        white_lower=np.where(ratio<1)[0]
        # print(np.where(ratio<1))
        # print(np.where(ratio<1)[0])
        so_noise[white_lower]=assume_planck**2.0*const.arcmin_to_rad**2.0

    if include_cmb==False:
        #just so noise
        beam_sq=gauss_beam(ell=so_ell, FWHM_arcmin=beam_FWHM_arcmin)
        return so_ell, so_noise*beam_sq
    
    else:
        
        #combine with primary
        if cut_at_so_ell==True:
            #just output starting at ell_min in so noise file
            assert np.array_equal(camb_ell[ell_cmb_so], so_ell)
            beam_sq=gauss_beam(ell=so_ell, FWHM_arcmin=beam_FWHM_arcmin)
            noise_tot=so_noise+camb_TT_all[ell_cmb_so]
            
            return so_ell, noise_tot*beam_sq
        
        else:
            #output all ells, just assuming primary at low ell
            beam_sq=gauss_beam(ell=camb_ell[ell_cmb], FWHM_arcmin=beam_FWHM_arcmin)
            add_zeros=np.zeros(len(ell_cmb)-len(so_ell))
            so_noise_extended=np.concatenate((add_zeros, so_noise))
            noise_tot=so_noise_extended+camb_TT_all[ell_cmb]
        
            return camb_ell[ell_cmb], noise_tot*beam_sq
