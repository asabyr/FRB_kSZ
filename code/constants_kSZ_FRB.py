import numpy as np

#different constants/conversions

FWHM_to_sigma=1.0/(2.0*np.sqrt(2.0*np.log(2.0)))
arcmin_to_rad=1.0/60.0*np.pi/180.0
TCMB=2.7255 #K
h_planck = 6.626070150e-34 #J/Hz
k_boltz=1.380649e-23 # J/K
m_in_pc=3.086e+16 #m
sigmaT=6.6524587051*10**-29.0 #m^2
clight_kms=299792.0
TCMB_muK=TCMB*10**6
M_sol=1.988416*10**30.0#kg/solar mass
m_proton=1.67262192595e-27 #kg
G_SI=6.6743*10**-11.0#m3/kg/s2
sky_in_degrees=4.0*np.pi*(180/np.pi)**2.0
Mpc_in_m=1.0/(m_in_pc*10**6.0)#Mpc/m

#other things to keep constant
fsky_SO_DESI=0.24
fsky_ACT_DESI=0.12
fsky_DESI=0.34
r_spec=0.65
v_over_c=0.001
SO_beam_FWHM=1.6

#to convert power spectra
unit_conv_DM_to_tau=(100.0**3.0*m_in_pc*sigmaT)**2.0 #convert (pc/cm^3)^2 to tau using: sigmaT^2*(3.086e+16 m/pc)^2*((100 cm/m)^3)^2
unit_conv_kSZ_to_tau=1.0/TCMB_muK**2*1.0/v_over_c**2 #convert muK to tau using: (1/TmuK^2)*(c/v_rms)^2
