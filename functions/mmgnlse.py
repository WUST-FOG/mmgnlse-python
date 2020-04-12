import numpy as np
import time, sys
import scipy.interpolate

from functions.raman_response import raman_holltrell, raman_blowwood
from functions.alghoritms import GMMNLSE_MPA_step, GMMNLSE_ss_step
c = 2.99792458e-4 # speed of ligth m/ps

#class MMGNLSE:
#    def __init__(self, n, twidth, wavelength, flength, **kwargs):
#        print()

        
def mmgnlse(fiber, initial_condition, sim):
    # GMMNLSE_MPA_propagate  Propagate an initial multi-mode pulse through an arbitrary distance of optical fiber
    #
    # fiber.betas - betas(i, :) = (i-1)th order dispersion coefficient for each mode, in ps**n/m
    # fiber.SR - SR tensor, in m**-2
    # fiber.L0 - length of fiber, in m
    #
    # initial_condition.dt - time step
    # initial_condition.fields - initial field, in W**1/2, (Nxnum_modes). If the size is (Nxnum_modesxS), then it will take the last S
    # 
    # sim.f0 - center frequency, in THz
    # sim['fr'] - Raman proportion
    # sim.sw - 1 includes self-steepening, 0 does not
    # sim['deltaZ'] - small step size, in m
    # sim.M - parallel extent for MPA, 1 is no parallelization
    # sim.n_tot_max - maximum number of iterations for MPA
    # sim.n_tot_min - minimum number of iterations for MPA
    # sim.tol - tolerance for convergence for MPA
    # sim.save_period - spatial period between saves, in m. 0 = only save input and output
    # sim['single_yes'] - 1 = single, 0 = double
    # sim['gpu_yes'] - 1 = GPU, 0 = CPU
    # sim['mpa_yes'] - 1 = MPA, 0 = split step
    # sim['SK_factor'] - SK = SK_factor * fiber.SR
    # sim.use_const_mem - 1 = use the GPUs constant memory if possible, 0 = only use global memory
    # sim['check_nan']  - 1 = Check if the field has NaN components each roundtrip, 0 = do not
    # sim.verbose - 1 = print extra information, 0 = stay silent
    # sim.cuda_dir_path - path to the cuda directory into which ptx files will be comnp.piled and stored
    #
    # Output:
    # foutput.fields - (N, num_modes, num_save_points) matrix with the multimode field at each save point
    # foutput.dt - time grid point spacing, to fully identify the field
    # foutput.seconds - time spent in the main loop
    # foutput.full_iterations_hist - histogram of the number of iterations, accumulated and saved between each save point
    
    ## Check the validity of input parameters
    
    if sim['save_period'] == 0:
        sim['save_period'] = fiber['L0']
    
    
    # MPA performs M large steps in parallel
    if sim['mpa_yes']:
        large_step = sim['deltaZ']*sim['M']
    else:
        large_step = sim['deltaZ'] # for SS the large step and small step are the same
    
    num_large_steps_total = fiber['L0']/large_step
    num_large_steps_persave = sim['save_period']/large_step
    num_saves_total = fiber['L0']/sim['save_period']
    
    if (num_large_steps_total+5e-11)%1 > 1e-10:
        sys.exit('Error in GMMNLSE_MPA_propagate: the large step size is {:f} m and the fiber length is {:f} m, which are not commensurate'.format(large_step, fiber['L0']))
    
    
    if (num_large_steps_persave+5e-11)%1 > 1e-10:
        sys.exit('Error in GMMNLSE_MPA_propagate: the large step size is {:g} m and the save period is {:g} m, which are not commensurate'.format(large_step, sim['save_period']))
    
    
    if (num_saves_total+5e-11)%1 > 1e-10:
        sys.exit('Error in GMMNLSE_MPA_propagate: the save period is {:f} m and the fiber length is {:f} m, which are not commensurate'.format(sim['save_period'], fiber['L0']))
    
    
    ## Work out the operlap tensor details
    # These will be stored in the mode_info struct
    
    # Get the numerical parameters from the initial condition
    N, num_modes = np.shape(initial_condition['fields'])
    
    # Find the permutations of SK and SR indices that need to be calculated
#    
#    if sim['gpu_yes']
#        mode_info.SR = gpuArray(mode_info.SR)
#       
    
    # The indices of nonzero elements in SR will be stored in nonzero_midx1234s
    # If not using the GPU, we also need to calculate the indices that don't
    # have all zero coefficients for any given two indices
    
    mode_info = {}
    mode_info['nonzero_midx1234s'] = np.array(np.nonzero(fiber['SR']))  # Once again this is needed to match the argument type. If you want more than 256 modes, you will have to change this to uint16
    mode_info['SR'] = np.array(list(map(lambda x: list(fiber['SR'][np.split(x,4)]), 
                                         mode_info['nonzero_midx1234s'].T)))
    mode_info['nonzero_midx34s'] = np.array(np.nonzero(fiber['SR'][:,:,0,0]))
#    if sim['gpu_yes']:
#        mode_info.nonzero_midx1234s = gpuArray(mode_info.nonzero_midx1234s)
#        mode_info.nonzero_midx34s = gpuArray(mode_info.nonzero_midx34s)
    
    
    
#    ## Set up the GPU details
#    if sim['gpu_yes']:
#        gd = gpuDevice()
#        
#        if sim['single_yes']:
#            num_size = 8 # 4 bytes * 2 for complex
#            single_str = 'single'
#        else:
#            num_size = 16 # 8 bytes * 2 for complex
#            single_str = 'double'
#        
#        
#        specific_filename = ['calculate_sumterm_part_', single_str]
#        cudaFilename = [specific_filename, '.cu']
#        ptxFilename = [specific_filename, '.ptx']
#        
#        if ispc:
#            sep_char = '\'
#        else:
#            sep_char = '/'
#        
#        
#        if exist([sim.cuda_dir_path sep_char ptxFilename], 'file') == 0
#            system(['nvcc -ptx "', sim.cuda_dir_path sep_char cudaFilename, '" --output-file "', sim.cuda_dir_path sep_char ptxFilename '"'])
#        
#        
#        # Setup the kernel from the cu and ptx files
#        kernel = parallel.gpu.CUDAKernel([sim.cuda_dir_path sep_char ptxFilename], [sim.cuda_dir_path sep_char cudaFilename])
#        
#        # Break up the computation into threads, and group them into blocks
#        num_threads_per_block = floor(gd.MaxShmemPerBlock/(num_modes*(2+num_modes)*num_size))
#        if num_threads_per_block < 32
#            num_threads_per_block = 32
#        
#        if num_threads_per_block > gd.MaxThreadBlockSize(1)
#            num_threads_per_block = gd.MaxThreadBlockSize(1)
#        
#        
#        # The number of blocks is set based on the total number of threads
#        if sim['mpa_yes']:
#            tot_num_threads = N*(sim.M+1)
#        else
#            tot_num_threads = N
#        
#        
#        num_blocks = ceil(tot_num_threads/num_threads_per_block)
#        
#        kernel.ThreadBlockSize = [num_threads_per_block,1,1]
#        kernel.GridSize = [num_blocks,1,1]
#        
#        # Finally save the kernel
#        sim.kernel = kernel
    
    ##
    ###########################################################################
    ## Calculate the nonlinearity constant
    ###########################################################################
    ##
    w0 = 2*np.pi*sim['f0'] # angular frequency (THz)
    nonlin_const = fiber['n2']*w0/c # W**-1 m

    ##
    ###########################################################################
    ## Pre-calculate the dispersion term
    ###########################################################################
    ##
    
    omegas = 2*np.pi*np.fft.ifftshift(
            np.linspace(-N/2, N/2-1, N))/(N*initial_condition['dt']
            ) # in 1/ps, in the order that the fft gives

    ## propagation constant 
    w=2*np.pi*(c/fiber['lambdas'])[0] # angular frequencies in 1/ps
    beta_calculation = np.zeros((N, num_modes))
    
    # condition = fiber.neff(:,num_modes)>0
    for mode_ii in range(num_modes):
        c_end = np.where(fiber['neff'][:, mode_ii]>0)[0][-1]+1
        f2 = scipy.interpolate.interp1d(w[:c_end], 
                      fiber['neff'][:c_end,mode_ii]*w[:c_end]/c,
#                      kind='cubic', 
                      fill_value = 'extrapolate')
        beta_calculation[:,mode_ii] = f2(omegas+w0)
    
    l0_ind = np.where(omegas == 0)[0][0]
    betas_vec = beta_calculation[l0_ind:l0_ind+2,1]
    dw = omegas[l0_ind+1]-omegas[l0_ind]
    beta1 = (betas_vec[1]-betas_vec[0])/dw
    beta0 = betas_vec[0]
    
    ## loss
    f = scipy.interpolate.interp1d(2*np.pi*c/fiber['lambdas'][0],
                                   fiber['alpha'][0],
                                   fill_value = 'extrapolate')#,'spline',nan)
    alphaw = f(omegas+w0)
#    findnan = isnan(alphaw)
#    alphaw(findnan) = max(fiber['alpha'][0])
    alphaw=0
    # The dispersion term in the GMMNLSE, in frequency space
    D_op = np.zeros((N, num_modes),dtype=complex)
    
    for mode_i in range(num_modes):
        D_op[:, mode_i] = - alphaw/2 + \
                        1j*(beta_calculation[:, mode_i] - beta0 - beta1 * omegas)
    
    ## Pre-process as much as possible, denp.ping on the type of simulation
#    if sim['gpu_yes']:
#        omegas = gpuArray(omegas)
    
    
    if sim['mpa_yes']:
        print('MPA')
        # Pre-compute exp(D_op*z) and exp(-D_op*z) for all z
#        if sim['gpu_yes']:
#            D_pos = zeros(N, num_modes, sim.M+1, 'gpuArray')
#            D_neg = zeros(N, num_modes, sim.M+1, 'gpuArray')
#        else:
#            D_pos = zeros(N, num_modes, sim.M+1)
#            D_neg = zeros(N, num_modes, sim.M+1)
#    
#        for zidx in range(sim['M']):
#            D_pos(:, :, zidx+1) = exp(D_op*sim['deltaZ']*zidx)
#            D_neg(:, :, zidx+1) = exp(-D_op*sim['deltaZ']*zidx)
#            
#        # Take into account the z-step
#        D = D_op*sim['deltaZ']
#        if sim['gpu_yes']:
#            D = gpuArray(D)
#        
    else:
        # If we're not using MPA then we don't bother with pre-calculating exp(D*z)
        D = D_op*sim['deltaZ']/2 # half here because of the symmetrized SS
#        if sim['gpu_yes']:
#            D = gpuArray(D)
#        
    
    ##
    ###########################################################################
    ## Pre-compute the Raman response in frequency space
    ###########################################################################
    ##
    
    t_shifted = initial_condition['dt']*np.arange(N) # time starting at 0
    
    sim['fr'], hr = raman_holltrell(t_shifted) #hr/np.trapz(t_shifted,hr)
    hrw = np.fft.ifft(hr)*N # The factor of N is needed because of how ifft is defined
    
#    if sim['gpu_yes']:
#        hrw = gpuArray(hrw)
#    

    ## Setup the exact save points
    
    # We will always save the initial condition as well
    z_points = round(num_large_steps_total)+1
    save_points = round(num_saves_total)+1
    save_freq = round(num_large_steps_total/num_saves_total) # Number of large steps per save
    
    field_out = np.zeros((N, num_modes, save_points), dtype=complex)    
    
    # Start by saving the initial condition
    field_out[:, :, 0] = initial_condition['fields']

    # Also setup the last_result in the frequency domain
    # This gets passed to the step function, so if using the GPU it also needs
    # to live on the GPU
    last_result = np.fft.ifft(initial_condition['fields'])
    
#    if sim['gpu_yes']:
#        last_result = gpuArray(last_result)
    
    # Finally, setup a small matrix to track the number of iterations per step
    if sim['mpa_yes']:
        iterations_hist = np.zeros((sim['n_tot_max'], 1))
        full_iterations_hist = np.zeros((sim['n_tot_max'], save_points-1))
    
    
    ## Run the step function over each step
    time_0 = time.time()
    for ii in range(2,z_points+1):
        # Print the step number if verbose
        if sim['verbose']:
            t_in_loop = time.time()
            print(ii)
               
        # Run the correct step function denp.ping on the options chosen
        if sim['mpa_yes']:
            [num_it, last_result] = GMMNLSE_MPA_step(last_result, initial_condition.dt, sim, nonlin_const, mode_info, omegas, D_pos, D_neg, hrw)
            iterations_hist[num_it] = iterations_hist[num_it]+1
        else:
            last_result = GMMNLSE_ss_step(last_result, initial_condition['dt'], sim, nonlin_const, mode_info, omegas, D, hrw)

        # Check for any NaN elements, if desired
        if sim['check_nan']:
            if np.sum(np.isnan(last_result)):
                sys.exit('NaN field encountered, aborting')

        # If it's time to save, get the result from the GPU if needed,
        # transform to the time domain, and save it
        if not ii-1%save_freq:
            field_out_ii = np.fft.fft(last_result)
            if sim['gpu_yes']:
                field_out[:, :, round((ii-1)/save_freq)+1] = field_out_ii#gather(field_out_ii)
            else:
                field_out[:, :, round((ii-1)/save_freq)+1] = field_out_ii
            
            
            # If using MPA, also save and reset the iteration number histogram
            if sim['mpa_yes']:
                full_iterations_hist[:, round((ii-1)/save_freq)] = iterations_hist
                iterations_hist = 0*iterations_hist
        
        # Also print the time per step if verbose
        if sim['verbose']:
            print('Elapsed time is {} seconds.'.format(time.time() - t_in_loop))
    
    # Just to get an accurate timing, wait before recording the time
    if sim['gpu_yes']:
        print(" ")
#        wait(gd)
    
    fulltime = time.time() - time_0
    
    ## Save the results
    
    foutput = {'fields': field_out,
               'dt': initial_condition['dt'],
               'seconds': fulltime
              }
    
    if sim['mpa_yes']:
        foutput['full_iterations_hist'] = full_iterations_hist
