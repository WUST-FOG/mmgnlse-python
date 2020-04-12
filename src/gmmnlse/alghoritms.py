import numpy as np


def GMMNLSE_ss_step(A0, dt, sim, nonlin_const, mode_info, omegas, D, hrw):
    
    # 1) Propagate through the first dispersion section
    A_t = np.fft.fft(A0*np.exp(D))
    
    # 2) Propagate through the nonlinearity with RK4
    prefactor = 1j*nonlin_const*(1+sim['sw']*omegas/(2*np.pi*sim['f0']))
    
    k1 = sim['deltaZ']*get_dA_dz(A_t, dt, sim, mode_info, hrw, prefactor)
    k2 = sim['deltaZ']*get_dA_dz(A_t+k1/2, dt, sim, mode_info, hrw, prefactor)
    k3 = sim['deltaZ']*get_dA_dz(A_t+k2/2, dt, sim, mode_info, hrw, prefactor)
    k4 = sim['deltaZ']*get_dA_dz(A_t+k3, dt, sim, mode_info, hrw, prefactor)
    
    A_w_afternonlin = np.fft.ifft(A_t + 1/6*(k1+2*k2+2*k3+k4))
    
    # 3) propagate through the second dispersion section
    return A_w_afternonlin*np.exp(D)
    
    
def get_dA_dz(A_t, dt, sim, mode_info, hrw, prefactor):

    N, num_modes = np.shape(A_t) # number of time/freq points and modes
        
    T_mn = np.zeros((N, num_modes, num_modes), dtype=complex)
    Up = np.zeros((N, num_modes), dtype=complex)
    Vpl = np.zeros((N, num_modes, num_modes), dtype=complex)
    
    # Calculate the large num_modes^4 sum term
    if sim['gpu_yes']:
        Up = Up*(1-sim['fr'])
        Vpl = Vpl*sim['fr']
    else:
        # If using the CPU, first precompute T_mn
        for nz_idx in range(np.shape(mode_info['nonzero_midx34s'])[1]):
            midx3 = mode_info['nonzero_midx34s'][0, nz_idx]
            midx4 = mode_info['nonzero_midx34s'][1, nz_idx]
            T_mn[:, midx3, midx4] = sim['fr']*A_t[:, midx3]*np.conj(A_t[:, midx4])
        

        # Then calculate the num_modes^4 sum
        for nz_idx in range(np.shape(mode_info['nonzero_midx1234s'])[1]):
            midx1 = mode_info['nonzero_midx1234s'][0, nz_idx]
            midx2 = mode_info['nonzero_midx1234s'][1, nz_idx]
            midx3 = mode_info['nonzero_midx1234s'][2, nz_idx]
            midx4 = mode_info['nonzero_midx1234s'][3, nz_idx]

            Up[:, midx1] = Up[:, midx1] + sim['SK_factor']*mode_info['SR'][nz_idx]*(1-sim['fr'])*A_t[:, midx2]*A_t[:, midx3]*np.conj(A_t[:, midx4])
            Vpl[:, midx1, midx2] = Vpl[:, midx1, midx2] + mode_info['SR'][nz_idx]*T_mn[:, midx3, midx4]


    # Calculate h*Vpl as F-1(h F(Vpl))
    Vpl = dt*np.fft.fft(hrw*np.fft.ifft(Vpl).T).T

    # Finish the sum for the Raman term, and add eveything together
    for midx1 in range(num_modes):
        for midx2 in range(num_modes):
            Up[:, midx1] = Up[:, midx1] + Vpl[:, midx1, midx2]*A_t[:, midx2]
    
    # Now eveyerthing has been summed into Up, so transform into the
    # frequency domain for the prefactor, then back into the time domain
    return np.fft.fft(prefactor*np.fft.ifft(Up).T).T


def GMMNLSE_MPA_step(A0, dt, sim, nonlin_const, mode_info, omegas, D_pos, D_neg, hrw):
    return -1
