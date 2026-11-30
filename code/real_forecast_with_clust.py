import numpy as np
import scipy
import constants_kSZ_FRB as const
from scipy.special import jv, jve
from scipy.interpolate import interp1d
from noise import *

######################################
def CAP_filter_fourier_analytic(ell, theta_d):
    """
    INPUT:

    ell -- multipole l [1/rad]
    theta_d -- aperture angle [arcmin]

    OUTPUT:

    Fourier of CAP filter [arcmin^2]

    """

    bessel_order=1
    theta_d_rad=theta_d*const.arcmin_to_rad
    first_term=4.0*np.pi/ell*theta_d*jve(bessel_order, theta_d_rad*ell)
    second_term=2.0*np.pi/ell*np.sqrt(2.0)*theta_d*jve(bessel_order, np.sqrt(2.0)*theta_d_rad*ell)
    
    #convert ell to 1/arcmin so final units are tau*arcmin^2, filter is in arcmin^2
    return (first_term-second_term)*1.0/const.arcmin_to_rad

######################################
#compute variance with clustering and shot noise terms
def ap_integrand_analytic_CMB_full_noise(ell, theta_d, noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    first_term=(10**noise_dict['Cl_ksz_interp'](log10ell)+10**noise_dict['Nl_ksz_interp'](log10ell))*beam_sq #ksz noise
    second_term=(10**noise_dict['Cl_gg_interp'](log10ell)+noise_dict['N_g']) #galaxy noise
    third_term=(10**noise_dict['Cl_ksz_g_interp'](log10ell))**2.0*beam_sq #cross noise
    
    tot_noise=first_term*second_term+third_term
    
    return CAP_filter_fourier_analytic(ell, theta_d)**2.0*tot_noise*ell/(2*np.pi) #units of tau^2*rad^4*arcmin^4

def compute_error_kSZ_full_noise(theta_d, ell_range_int, noise_dict, noise_ell, noise_ps, v_rms_over_c, fsky):

    #convert to tau and scale by r
    scale_factor=1/(const.TCMB*10**6)**2/v_rms_over_c**2*1/noise_dict['r']**2 #noise_ps is in muK^2*rad^2 so now converted to tau units (just rad^2)
    noise_interp=interp1d(np.log10(noise_ell), np.log10(noise_ps*scale_factor), fill_value="extrapolate") 

    noise_dict['Nl_ksz_interp']=noise_interp
    
    prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_CMB_full_noise, ell_range_int[0], ell_range_int[-1], args=(theta_d, noise_dict), limit=100000, epsabs=0, epsrel=1e-3) #removes rad^2

    assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0
    
    survey_area=fsky*4*np.pi #removes rad^2
    
    return np.sqrt(prof_error_unscaled/survey_area) #final answer in tau*arcmin^2

######################################
#compute variance with clustering and shot noise terms
def ap_integrand_analytic_FRB_full_noise(ell, theta_d, noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    first_term=(10**noise_dict['Cl_DD_interp'](log10ell)+noise_dict['N_D'])*beam_sq
    second_term=(10**noise_dict['Cl_gg_wz_interp'](log10ell)+noise_dict['N_g_wz'])
    third_term=(10**noise_dict['Cl_ksz_g_interp'](log10ell))**2.0*beam_sq
    
    tot_noise=first_term*second_term+third_term
    return CAP_filter_fourier_analytic(ell, theta_d)**2.0*tot_noise*ell/(2*np.pi)*1e20

def compute_error_FRB_full_noise(theta_d, ell_range_int, noise_dict, FRB_noise, fsky, beam_FWHM=1.6):

    noise_dict['N_D']=FRB_noise
    
    prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_FRB_full_noise, ell_range_int[0], ell_range_int[-1], args=(theta_d, noise_dict), limit=100000, epsabs=1e-3)

    assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0

    survey_area=fsky*4*np.pi #removes rad^2
    
    return np.sqrt(prof_error_unscaled/survey_area/1e20)

###################################################
#covariance for one gal CMB
def ap_integrand_analytic_CMB_cov_one_gal(ell, theta_d_1, theta_d_2, noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    tot_noise=(10**noise_dict['Cl_ksz_interp'](log10ell)+10**noise_dict['Nl_ksz_interp'](log10ell))*beam_sq #ksz noise
    
    return CAP_filter_fourier_analytic(ell, theta_d_1)*CAP_filter_fourier_analytic(ell, theta_d_2)*tot_noise*ell/(2*np.pi)

def compute_cov_element_kSZ_one_gal(theta_d_1,theta_d_2, ell_range_int, noise_dict, noise_ell, noise_ps, v_rms_over_c, fsky):

    #convert to tau and scale by r
    scale_factor=1/(const.TCMB*10**6)**2/v_rms_over_c**2*1/noise_dict['r']**2 #noise_ps is in muK^2*rad^2 so now converted to tau units (just rad^2)
    noise_interp=interp1d(np.log10(noise_ell), np.log10(noise_ps*scale_factor), fill_value="extrapolate") 

    noise_dict['Nl_ksz_interp']=noise_interp
    
    prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_CMB_cov_one_gal, ell_range_int[0], ell_range_int[-1], args=(theta_d_1, theta_d_2, noise_dict), limit=100000, epsabs=0, epsrel=1e-3) #removes rad^2

    assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0
    
    return prof_error_unscaled #final answer in tau*arcmin^2
##############################################
#covariance for one gal FRB
def ap_integrand_analytic_FRB_cov_one_gal(ell, theta_d_1,theta_d_2,noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    tot_noise=(10**noise_dict['Cl_DD_interp'](log10ell)+noise_dict['N_D'])*beam_sq
  
    int_term=CAP_filter_fourier_analytic(ell, theta_d_1)*CAP_filter_fourier_analytic(ell, theta_d_2)*tot_noise*ell/(2*np.pi)
    return int_term*1e6

def compute_cov_element_FRB_one_gal(theta_d_1, theta_d_2, ell_range_int, noise_dict, FRB_noise, fsky, beam_FWHM=1.6):
        
    noise_dict['N_D']=FRB_noise
    
    prof_error_unscaled_1, prof_error_err_unscaled_1 = scipy.integrate.quad(ap_integrand_analytic_FRB_cov_one_gal, ell_range_int[0], 7500., args=(theta_d_1, theta_d_2, noise_dict), limit=1000000, epsabs=1e-3)

    assert prof_error_err_unscaled_1/prof_error_unscaled_1*100.<2.0

    prof_error_unscaled_2, prof_error_err_unscaled_2 = scipy.integrate.quad(ap_integrand_analytic_FRB_cov_one_gal, 7500., ell_range_int[-1], args=(theta_d_1, theta_d_2, noise_dict), limit=1000000, epsabs=1e-3)

    assert prof_error_err_unscaled_2/prof_error_unscaled_2*100.<2.0

    return (prof_error_unscaled_1+prof_error_unscaled_2)/1e6

###################################################
#no clustering, cross check against old functions
def ap_integrand_analytic_CMB_full_noise_no_clust(ell, theta_d, noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    first_term=(10**noise_dict['Nl_ksz_interp'](log10ell))*beam_sq #ksz noise
    second_term=(noise_dict['N_g']) #galaxy noise    
    tot_noise=first_term*second_term
    
    return CAP_filter_fourier_analytic(ell, theta_d)**2.0*tot_noise*ell/(2*np.pi) #units of tau^2*rad^4*arcmin^4

def compute_error_kSZ_full_noise_no_clust(theta_d, ell_range_int, noise_dict, noise_ell, noise_ps, v_rms_over_c, fsky):

    #convert to tau and scale by r
    scale_factor=1/(const.TCMB*10**6)**2/v_rms_over_c**2*1/noise_dict['r']**2 #noise_ps is in muK^2*rad^2 so now converted to tau units (just rad^2)
    noise_interp=interp1d(np.log10(noise_ell), np.log10(noise_ps*scale_factor), fill_value="extrapolate") 

    noise_dict['Nl_ksz_interp']=noise_interp
    
    prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_CMB_full_noise_no_clust, ell_range_int[0], ell_range_int[-1], args=(theta_d, noise_dict), limit=100000, epsabs=0, epsrel=1e-3) #removes rad^2

    assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0
    
    survey_area=fsky*4*np.pi #removes rad^2
    
    return np.sqrt(prof_error_unscaled/survey_area) #final answer in tau*arcmin^2

######################################
def ap_integrand_analytic_FRB_full_noise_no_clust(ell, theta_d, noise_dict):

    beam_sq=gauss_beam(ell,noise_dict['beam_FWHM'])
    log10ell=np.log10(ell)
    first_term=noise_dict['N_D']*beam_sq
    second_term=noise_dict['N_g_wz']
    tot_noise=first_term*second_term
    
    return CAP_filter_fourier_analytic(ell, theta_d)**2.0*tot_noise*ell/(2*np.pi)*1e20

def compute_error_FRB_full_noise_no_clust(theta_d, ell_range_int, noise_dict, FRB_noise, fsky, beam_FWHM=1.6):

    noise_dict['N_D']=FRB_noise
    
    prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_FRB_full_noise_no_clust, ell_range_int[0], ell_range_int[-1], args=(theta_d, noise_dict), limit=100000, epsabs=1e-3)

    assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0
    
    survey_area=fsky*4*np.pi #removes rad^2
    
    return np.sqrt(prof_error_unscaled/survey_area/1e20)
###########################################
def integrate_Cl_tau_g(ell, cl_tau_g_interp, theta_d,beam_FWHM):

    beam_sq=gauss_beam(ell,beam_FWHM)
    log10ell=np.log10(ell)
    cl_tau_g_ell=10**cl_tau_g_interp(log10ell)*np.sqrt(beam_sq)
    
    value=ell*cl_tau_g_ell/(2*np.pi)*CAP_filter_fourier_analytic(ell, theta_d)
    
    return value*1e10
    
def compute_real_space_signal(ell_range_int, cl_tau_g_interp, theta_d, beam_FWHM=1.6):

    profile, profile_err= scipy.integrate.quad(integrate_Cl_tau_g, ell_range_int[0], ell_range_int[-1], args=(cl_tau_g_interp, theta_d,beam_FWHM), limit=1000000, epsabs=1e-3)
    # print(profile_err/profile*100.)
    assert profile_err/profile*100.<2.0

    return profile/1e10


#COVARIANCE full noise FRB
# def ap_integrand_analytic_FRB_cov_full_noise(ell, theta_d_1,theta_d_2,noise_dict):

#     log10ell=np.log10(ell)
#     first_term=(10**noise_dict['Cl_DD_interp'](log10ell)+10**noise_dict['N_D_interp'](log10ell))
#     second_term=(10**noise_dict['Cl_gg_wz_interp'](log10ell)+noise_dict['N_g_wz'])
#     third_term=(10**noise_dict['Cl_ksz_g_interp'](log10ell))**2.0
#     tot_noise=first_term*second_term+third_term
#     return CAP_filter_fourier_analytic(ell, theta_d_1)*CAP_filter_fourier_analytic(ell, theta_d_2)*tot_noise*ell/(2*np.pi)*1e20

# def compute_cov_element_FRB_full_noise(theta_d_1, theta_d_2, ell_range_int, noise_dict, FRB_noise, fsky, beam_FWHM=1.6):
    
#     ells_15000=np.geomspace(2.0,ell_range_int[-1],50)
#     beam_sq=gauss_beam(ells_15000,beam_FWHM)
    
#     N_D_interp=interp1d(np.log10(ells_15000), np.log10(FRB_noise*beam_sq))
#     noise_dict['N_D_interp']=N_D_interp
    
#     prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_FRB_cov_full_noise, ell_range_int[0], ell_range_int[-1], args=(theta_d_1, theta_d_2, noise_dict), limit=1000000, epsabs=1e-2)

#     assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0

#     survey_area=fsky*4*np.pi #removes rad^2
    
#     return prof_error_unscaled/survey_area/1e20
##########################################
#COVARIANCE full noise kSZ
# def ap_integrand_analytic_CMB_cov_full_noise(ell, theta_d_1, theta_d_2, noise_dict):
    
#     log10ell=np.log10(ell)
#     first_term=(10**noise_dict['Cl_ksz_interp'](log10ell)+10**noise_dict['Nl_ksz_interp'](log10ell)) #ksz noise
#     second_term=(10**noise_dict['Cl_gg_interp'](log10ell)+noise_dict['N_g']) #galaxy noise
#     third_term=(10**noise_dict['Cl_ksz_g_interp'](log10ell))**2.0 #cross noise
    
#     tot_noise=first_term*second_term+third_term
    
#     return CAP_filter_fourier_analytic(ell, theta_d_1)*CAP_filter_fourier_analytic(ell, theta_d_2)*tot_noise*ell/(2*np.pi) #units of tau^2*rad^4*arcmin^4

# def compute_cov_element_kSZ_full_noise(theta_d_1,theta_d_2, ell_range_int, noise_dict, noise_ell, noise_ps, v_rms_over_c, fsky):

#     #convert to tau and scale by r
#     scale_factor=1/(const.TCMB*10**6)**2/v_rms_over_c**2*1/noise_dict['r']**2 #noise_ps is in muK^2*rad^2 so now converted to tau units (just rad^2)
#     noise_interp=interp1d(np.log10(noise_ell), np.log10(noise_ps*scale_factor), fill_value="extrapolate") 

#     noise_dict['Nl_ksz_interp']=noise_interp
    
#     prof_error_unscaled, prof_error_err_unscaled= scipy.integrate.quad(ap_integrand_analytic_CMB_cov_full_noise, ell_range_int[0], ell_range_int[-1], args=(theta_d_1, theta_d_2, noise_dict), limit=100000, epsabs=0, epsrel=1e-3) #removes rad^2

#     assert prof_error_err_unscaled/prof_error_unscaled*100.<2.0
    
#     survey_area=fsky*4*np.pi #removes rad^2
    
#     return prof_error_unscaled/survey_area #final answer in tau*arcmin^2

