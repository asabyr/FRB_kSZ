import numpy as np

def dn_dz_FRB(z):
    alpha=3.5
    return z**2*np.exp(-alpha*z)

def percent_diff(x, x_true):
    percent_diff_values=(x-x_true)/x_true*100.
    print(np.amax(percent_diff_values))
    print(np.amin(percent_diff_values))
    return percent_diff_values

