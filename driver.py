# Example propagation in GRIN fiber, at a higher power which leads to
# supercontinuum generation. This example will not be as fully commented as
# the low power version, but it demonstrates the rich dynamics possible in
# multimode fibers

import os
import numpy as np
import scipy.io
import matplotlib.pyplot as plt

from functions.fiber_params import sellmeier, alpha_multimode, build_MMgaussian
from functions.utils import make_test_save_name
from functions.mmgnlse import mmgnlse

c = 2.99792458e-4 # speed of ligth m/ps

##
###############################################################################
# Set up fiber parameters
###############################################################################
##

diameter = 50
num_modes = 13
lambda0 = 850e-9 # m
pow_param = 1

prefix = 'data'
tensor_path = os.path.join(prefix,
                           'S_tensors_{:04d}_{:d}modes_{:03d}.mat'.format(
                                   int(lambda0*1e9), num_modes, diameter))
indices = scipy.io.loadmat(os.path.join(prefix, f'step_index_{diameter:03d}.mat'))  # refractive indices

fiber = {'SR': scipy.io.loadmat(tensor_path)['SR'], # in m^-2
         'neff': indices['neff'][:,:num_modes],
         'lambdas': indices['lambdas'], # m
         'alpha': alpha_multimode(indices['lambdas']*1e6,0)/4.343, # m^(-1)
         'n0': sellmeier(lambda0,0.0),
         'n2': 3.2e-20, # nonlinear coefficient [m^2 W^-1]
         'L0': 0.001 # Fiber length in m
        }
del indices

##
###############################################################################
## Set up simulation parameters
###############################################################################
##

sim ={
      'f0':c/lambda0, # central pulse frequency (THz)
#      'fr':0.18,
      'sw': True, # 1 includes self-steepening, 0 does not
      'M': 10,
      'deltaZ': 5e-6,
      'n_tot_max': 20,
      'n_tot_min': 2,
      'tol': 5*1e-4,
      'save_period': 0, # 0 - just set it to be the fiber length
      'SK_factor': 1,
      'check_nan': True,
      'verbose': True,
      'single_yes': True,
      'gpu_yes': False,
      'mpa_yes': False
     }

save_name = make_test_save_name('test_fiber', sim)

##
###############################################################################
# Set up initial conditions
###############################################################################
##

N = 2**13
tfwhm = 0.1 # ps
time_window = 10 #ps
T0 = tfwhm/1.665
    
power_crit = 1.86*lambda0**2/4/np.pi/fiber['n0']/fiber['n2'] # W
power_crit = power_crit / 1e3 # kW
power_peak = pow_param * power_crit
total_energy = power_peak*T0*np.sqrt(np.pi) # nJ

coeffs = np.zeros((num_modes,1))
coeffs[1] = 1
coeffs=coeffs/np.sqrt(sum(abs(coeffs)**2))
initial_condition = build_MMgaussian(tfwhm, time_window, total_energy, num_modes, N, coeffs)

##
###############################################################################
# Run the propagation
###############################################################################
##
#reset(gpuDevice)
prop_output = mmgnlse(fiber, initial_condition, sim)

'''
scipy.io.savemat(save_name, mdict={'prop_output': prop_output,
                                   'fiber': fiber,
                                   'sim': sim
                                  })
print(prop_output['seconds'])

##
###########################################################################
# Plot the results
###########################################################################
##

N, _, disp_z = np.shape(prop_output['fields']) # Just in case we're loaded from a save

# Plot the histogram of iterations required for convergence
plt.subplot(2, 2, [1,2])
plt.plot(prop_output.full_iterations_hist)
plt.xlabel('Number of iterations')
plt.ylabel('Counts')

## Plot the time domain
plt.subplot(2, 2, 3)
I_time = abs(prop_output['fields'][:,:,-1]**2)
t = t = np.linspace(-prop_output['dt']*N / 2, prop_output['dt']*N / 2, N)
tlim = 1
plt.plot(t, I_time)#,axis tight, grid on
plt.ylabel('Intensity (W)')
plt.xlabel('Time (ps)')
plt.xlim([-tlim, tlim])

## Plot the frequency domain
I_freq = abs(ifftshift(ifft(prop_output['fields'][:, :, -1])))**2
f = sim['f0']+np.linspace(-N/2, N/2-1, N)/(N*initial_condition['dt']) # ps
flim = 20

subplot(2, 2, 4)
plt.plot(f, I_freq)#,axis tight, grid on
plt.ylabel('Intensity (a.u.)')
plt.xlabel('Frequency (THz)')
plt.xlim([sim.f0-flim, sim.f0+flim])

'''