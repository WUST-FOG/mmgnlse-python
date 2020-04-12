import numpy as np

#function A1 = GMMNLSE_ss_step(A0, dt, sim, nonlin_const, mode_info, omegas, D, hrw)
def GMMNLSE_ss_step(A0, dt, sim, nonlin_const, mode_info, omegas, D, hrw):
    # GMMNLSE_ss_step  Take one step according to the GMMNLSE, using the split step method
    # A0 - initial field, (N, num_modes) matrix, in the frequency domain in W^1/2
    # dt - time grid point spacing, in ps
    #
    # sim.f0 - center frequency, in THz
    # sim.fr - Raman proportion
    # sim.sw - 1 includes self-steepening, 0 does not
    # sim.deltaZ - step size, in m
    # sim.singe_yes - 1 = single, 0 = double
    # sim.gpu_yes - 1 = GPU, 0 = CPU
    # sim.SK_factor - SK = SK_factor * fiber.SR
    #
    # nonlin_const - n2*w0/c, in W^-1 m
    # mode_info.SR - SR tensor, in m^-2
    # mode_info.nonzero_midx1234s - required indices in total
    # mode_info.nonzero_midx34s - required indices for partial Raman term
    #
    # omegas - angular frequencies in 1/ps, in the np.fft.fft ordering
    # D - dispersion term for all modes in m^-1, with size (N, num_modes)
    # hrw - Raman response in the frequency domain
    #
    # Output:
    # A1 - (N, num_modes) matrix with the field after the step, for each mode, in the frequency domain
    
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
    #function dA_dz = get_dA_dz(A_t, dt, sim, mode_info, hrw, prefactor)
    # get_dA_dz  Calculate dA_dz
    # prefactor - prefactor for the nonlinearity

    N, num_modes = np.shape(A_t) # number of time/freq points and modes
    
#    # Setup the matrices
#    if sim.gpu_yes
#        if sim.single_yes
#            Up = complex(zeros(N, num_modes, 'single', 'gpuArray'))
#            Vpl = complex(zeros(N, num_modes, num_modes, 'single', 'gpuArray'))
#        else:
#            Up = complex(zeros(N, num_modes, 'gpuArray'))
#            Vpl = complex(zeros(N, num_modes, num_modes, 'gpuArray'))
#        
#    else:
#        if sim.single_yes
#            T_mn = zeros(N, num_modes, num_modes, 'single')
#            Up = zeros(N, num_modes, 'single')
#            Vpl = zeros(N, num_modes, num_modes, 'single')
#        else:
#            T_mn = zeros(N, num_modes, num_modes)
#            Up = zeros(N, num_modes)
#            Vpl = zeros(N, num_modes, num_modes)
        
    T_mn = np.zeros((N, num_modes, num_modes), dtype=complex)
    Up = np.zeros((N, num_modes), dtype=complex)
    Vpl = np.zeros((N, num_modes, num_modes), dtype=complex)
    
    # Calculate the large num_modes^4 sum term
    if sim['gpu_yes']:
        # If using the GPU, do the computation with fast CUDA code
#        [Up, Vpl] = feval(sim.kernel, Up, Vpl, complex(A_t), mode_info.SR, mode_info.nonzero_midx1234s,  N, 1, sim['SK_factor'], size(mode_info.nonzero_midx1234s, 2), num_modes)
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
#    #function [num_it_tot, A1_right_] = GMMNLSE_MPA_step(A0, dt, sim, nonlin_const, mode_info, omegas, D_pos, D_neg, hrw)
#    # GMMNLSE_MPA_step  Take one step according to the GMMNLSE
#    # A0 - initial field, (N, num_modes) matrix, in the frequency domain in W^1/2
#    # dt - time grid point spacing, in ps
#    #
#    # sim.f0 - center frequency, in THz
#    # sim.fr - Raman proportion
#    # sim.sw - 1 includes self-steepening, 0 does not
#    # sim.deltaZ - small step size, in m
#    # sim.M - parallel extent, 1 is no parallelization
#    # sim.n_tot_max - maximum number of iterations
#    # sim.n_tot_min - minimum number of iterations
#    # sim.tol - tolerance for convergence at each iteration
#    # sim.singe_yes - 1 = single, 0 = double
#    # sim.gpu_yes - 1 = GPU, 0 = CPU
#    # sim.SK_factor - SK = SK_factor * fiber.SR
#    #
#    # nonlin_const - n2*w0/c, in W^-1 m
#    # mode_info.SR - SR tensor, in m^-2
#    # mode_info.nonzero_midx1234s - required indices in total
#    # mode_info.nonzero_midx34s - required indices for partial Raman term
#    #
#    # omegas - angular frequencies in 1/ps, in the np.fft.fft ordering
#    # D_pos - exp(Dz) for all modes and all small steps, with size (N, num_modes, M+1)
#    # D_neg - exp(-Dz) for all modes and all small steps, with size (N, num_modes, M+1)
#    # hrw - Raman response in the frequency domain
#    #
#    # Output:
#    # num_it_tot - iteration at the  of which convergence was reached
#    # A1_right_ - (N, num_modes) matrix with the field at the  of the step, for each mode, in the frequency domain
#    
#    N = size(A0, 1) # number of time/freq points
#    num_modes = size(A0, 2)
#    
#    # 1) Set initial values for psi
#    psi = repmat(A0, 1, 1, sim.M+1) # M conp.pies of psi(w,z) = A(w,z), in the frequency domain
#    
#    # Iterate to solve for psi
#    for n_it = 1:sim.n_tot_max
#        # 2) Calculate A(w,z) at all z
#        A_w = permute(psi.*D_pos, [1 3 2]) # (N, M+1, num_modes)
#    
#        # 3) Calculate A(t,z) at all z
#        A_t = np.fft.fft(A_w)
#    
#        # 4) Calculate U_p(t,z) = SK term, and V_pl(t,z) = SR term
#        # If not using the GPU, we will precompute T_mn before the num_modes^4 sum
#        
#        # setup the matrices
#        if sim.gpu_yes
#            if sim.single_yes
#                Up = complex(zeros(N, sim.M+1, num_modes, 'single', 'gpuArray'))
#                Vpl = complex(zeros(N, sim.M+1, num_modes, num_modes, 'single', 'gpuArray'))
#            else:
#                Up = complex(zeros(N, sim.M+1, num_modes, 'gpuArray'))
#                Vpl = complex(zeros(N, sim.M+1, num_modes, num_modes, 'gpuArray'))
#            
#        else:
#            if sim.single_yes
#                T_mn = complex(zeros(N, sim.M+1, num_modes, num_modes, 'single'))
#                Up = complex(zeros(N, sim.M+1, num_modes, 'single'))
#                Vpl = complex(zeros(N, sim.M+1, num_modes, num_modes, 'single'))
#            else:
#                T_mn = complex(zeros(N, sim.M+1, num_modes, num_modes))
#                Up = complex(zeros(N, sim.M+1, num_modes))
#                Vpl = complex(zeros(N, sim.M+1, num_modes, num_modes))
#            
#        
#        
#        if sim.gpu_yes
#            # If using the GPU, do the computation with fast CUDA code
#            [Up, Vpl] = feval(sim.kernel, Up, Vpl, complex(A_t), mode_info.SR, mode_info.nonzero_midx1234s,  N, sim.M+1, sim.SK_factor, size(mode_info.nonzero_midx1234s, 2), num_modes)
#            Up = Up*(1-sim.fr)
#            Vpl = Vpl*sim.fr
#        else:
#            # If using the CPU, first precompute T_mn
#            for nz_idx = 1:size(mode_info.nonzero_midx34s, 2)
#                midx3 = mode_info.nonzero_midx34s(1, nz_idx)
#                midx4 = mode_info.nonzero_midx34s(2, nz_idx)
#                T_mn(:, :, midx3, midx4) = sim.fr*A_t(:, :, midx3).*conj(A_t(:, :, midx4))
#            
#            
#            # Then calculate the num_modes^4 sum
#            for nz_idx = 1:size(mode_info.nonzero_midx1234s, 2)
#                midx1 = mode_info.nonzero_midx1234s(1, nz_idx)
#                midx2 = mode_info.nonzero_midx1234s(2, nz_idx)
#                midx3 = mode_info.nonzero_midx1234s(3, nz_idx)
#                midx4 = mode_info.nonzero_midx1234s(4, nz_idx)
#    
#                Up(:, :, midx1) = Up(:, :, midx1) + sim.SK_factor*mode_info.SR(nz_idx)*(1-sim.fr)*A_t(:, :, midx2).*A_t(:, :, midx3).*conj(A_t(:, :, midx4))
#                Vpl(:, :, midx1, midx2) = Vpl(:, :, midx1, midx2) + mode_info.SR(nz_idx)*T_mn(:, :, midx3, midx4)
#            
#        
#        
#        # 5,6) Apply the convolution for each part of the Raman sum
#        Vpl = dt*np.fft.fft(hrw.*inp.fft.fft(Vpl))
#       
#        # 7) Finish the sum for the raman term, and add eveything together
#        for midx1 = 1:num_modes
#            for midx2 = 1:num_modes
#                Up(:, :, midx1) = Up(:, :, midx1) + Vpl(:, :, midx1, midx2).*A_t(:, :, midx2)
#            
#        
#        
#        # 8) Take the fourier transform for each z, p
#        Up = permute(inp.fft.fft(Up), [1 3 2]) # (N, num_modes, M+1)
#    
#        # 9) Sum for each z, and save the intermediate results for the next iteration
#        
#        # Calculate the full integrand in frequency space
#        Up = sim.deltaZ*1j*nonlin_const*(1+sim.sw*omegas/(2*np.pi*sim.f0)).*(Up.*D_neg)
#        
#        # Save the previous psi at the right , then compute the new psis
#        last_psi = psi(:, :, sim.M+1)
#        last_zq = Up(:, :, 1)/2 # this is the R_0 term at first
#        for q = 2:sim.M+1
#            psi(:, :, q) = psi(:, :, 1) + last_zq + Up(:, :, q)/2 # The 1/2 is for the correct trap rule
#            last_zq = last_zq + Up(:, :, q) # Then also add to the total
#        
#        
#        # Calculate the average NRMSE = take the RMSE between the previous psi
#        # and the current psi at the right edge, normalize by the absolute max,
#        # and average over all modes
#        avg_NRMSE = 0
#        for midx = 1:num_modes
#            diff_sq = abs(psi(:, midx, sim.M+1) - last_psi(:, midx)).^2
#            NRMSE_p = sqrt(sum(diff_sq(:))/N)/max(abs(psi(:, midx, sim.M+1)))
#            if ~isnan(NRMSE_p)
#                avg_NRMSE = avg_NRMSE + NRMSE_p
#            
#        
#        avg_NRMSE = avg_NRMSE/num_modes
#        
#        if sim.verbose
#            fprintf('iteration #d, avg NRMSE: #f\n', n_it, avg_NRMSE)
#        
#        
#        # If it has converged to within tol, then quit
#        if (avg_NRMSE < sim.tol && n_it >= sim.n_tot_min)
#            num_it_tot = n_it # Save the number of iterations it took
#            break
#        
#        
#        if n_it == sim.n_tot_max
#            error('Error in GMMNLSE_MPA_step: The step did not converge after #d iterations, aborting.', sim.n_tot_max)
#        
#        
#        # 10) Psi has been updated at all z_j, so now repeat n_tot times
#    
#    
#    # 11) Get back to A from psi at the right edge
#    A1_w = psi.*D_pos
#    A1_right_ = A1_w(:, :, sim.M+1)
#    
