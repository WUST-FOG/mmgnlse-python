import numpy as np
from numpy.typing import ArrayLike, NDArray


def sellmeier(wavelength_m: ArrayLike, doping_mol_frac: float) -> NDArray[np.float64]:
    """
    Calculate the refractive index of GeO2-doped silica glass as a function of wavelength
    using a mixed Clausius-Mossotti / three-term Sellmeier dispersion model.

    Parameters
    ----------
    wavelength_m : ArrayLike
        Optical wavelength in meters [m].
    doping_mol_frac : float
        GeO2 doping concentration as a molar fraction in [0, 1]
        (e.g., 0.0 for pure SiO2, 1.0 for pure GeO2).

    Returns
    -------
    NDArray[np.float64]
        Refractive index n(lambda).
    """
    # Sellmeier oscillator strengths and resonance wavelengths [um] for SiO2 and GeO2
    a_sio2 = np.array([0.2045154578, 0.06451676258, 0.1311583151], dtype=np.float64)
    z_sio2 = np.array([0.0613080732, 0.1108859848, 8.964441861], dtype=np.float64)

    a_geo2 = np.array([0.2271125649, 0.1099158881, 0.1052670953], dtype=np.float64)
    z_geo2 = np.array([0.0609288042, 0.1419148170, 10.86114943], dtype=np.float64)

    # Convert wavelength from meters [m] to squared micrometers [um^2]
    lam_um_sq = (np.asarray(wavelength_m, dtype=np.float64) * 1e6) ** 2
    lam_expanded = lam_um_sq[..., None]

    # Compute molar refractivity contributions for pure SiO2 and GeO2
    n_sio2 = np.sum(a_sio2 * lam_expanded / (lam_expanded - z_sio2**2), axis=-1)
    n_geo2 = np.sum(a_geo2 * lam_expanded / (lam_expanded - z_geo2**2), axis=-1)

    # Linearly interpolate molar refractivity and invert Lorentz-Lorenz relation
    n_ref = (1.0 - doping_mol_frac) * n_sio2 + doping_mol_frac * n_geo2
    return np.sqrt((1.0 + 2.0 * n_ref) / (1.0 - n_ref))


def alpha_multimode(wavelength_um: ArrayLike, doping_mol_frac: float) -> NDArray[np.float64]:
    """
    Calculate total spectral attenuation [dB/m] for GeO2-doped silica multimode fibers,
    combining Rayleigh scattering, OH-ion absorption bands, and multiphonon IR absorption.

    Parameters
    ----------
    wavelength_um : ArrayLike
        Optical wavelength in micrometers [um].
    doping_mol_frac : float
        GeO2 doping concentration as a molar fraction in.

    Returns
    -------
    NDArray[np.float64]
        Total attenuation coefficient alpha(lambda) in [dB/m].

    References
    ----------
    [1] K. Saito et al., "Limit of the Rayleigh scattering loss in silica fiber,"
        Appl. Phys. Lett. 83, 5175 (2003). https://doi.org/10.1063/1.1635072
    [2] S. Sakaguchi and S. Todoroki, "Optical properties of GeO2 glass and optical fibers,"
        Appl. Opt. 36(27), 6809-6814 (1997). https://doi.org/10.1364/AO.36.006809
    [3] H. Kanamori et al., "Transmission characteristics and reliability of pure-silica-core
        single-mode fibers," J. Lightwave Technol. 4(8), 1144-1150 (1986).
    [4] O. Humbach et al., "Analysis of OH absorption bands in synthetic silica,"
        J. Non-Cryst. Solids 203, 19-26 (1996).
    [5] H. Murata, "Handbook of Optical Fibers and Cables," 2nd ed., CRC Press (1996).
    """
    lam = np.asarray(wavelength_um, dtype=np.float64)

    # 1. Rayleigh scattering loss [dB/m]:
    # Linear interpolation between pure SiO2 (0.74 dB/km*um^4) [1,3] and GeO2 (2.33) [2]
    rayleigh_coeff = 0.74 + (2.33 - 0.74) * doping_mol_frac
    alpha_rayleigh = (rayleigh_coeff * (lam**-4)) * 1e-3

    # 2. OH-ion absorption bands [dB/m]:
    # Peak centers [um] and relative amplitudes normalized to the 1.383 um peak (62.7),
    # scaled so the 1.383 um peak equals 0.01 dB/m (10 dB/km) with Gaussian width sigma = 30 nm
    oh_centers_um = np.array([
        0.444, 0.506, 0.566, 0.593, 0.651, 0.685, 0.724, 0.825,
        0.878, 0.943, 1.139, 1.246, 1.383, 1.894, 2.212, 2.722,
    ], dtype=np.float64)

    oh_rel_amplitudes = np.array([
        0.00012, 0.00050, 0.00030, 0.00640, 0.00028, 0.00440, 0.07800, 0.00380,
        0.08000, 1.60000, 0.07000, 2.70000, 62.7000, 0.84000, 201.000, 10000.0,
    ], dtype=np.float64)

    alpha_oh_1383 = 0.01  # Peak loss at 1.383 um in [dB/m]
    sigma_um = 0.030      # Gaussian bandwidth [um]

    weights = (oh_rel_amplitudes / 62.7) * alpha_oh_1383
    gaussian_bands = np.exp(-0.5 * ((lam[..., None] - oh_centers_um) / sigma_um) ** 2)
    alpha_oh = np.sum(weights * gaussian_bands, axis=-1)

    # 3. Multiphonon infrared (IR) absorption edge [dB/m] (4.2e11 dB/km = 4.2e8 dB/m) [5]
    alpha_ir = 4.2e8 * np.exp(-47.5 / lam)

    return alpha_oh + alpha_rayleigh + alpha_ir


def build_MMgaussian(tfwhm, time_window, total_energy, num_modes, 
                     N, coeffs = None, center=0, gaussexpo = 1):
    # build_MMgaussian - function that builds a multimode supergaussian temporal pulse 
    
    
    # Set defaults for optional inputs
    if coeffs is None:
        coeffs=np.ones((num_modes,1))
        coeffs=coeffs/np.sqrt(sum(abs(coeffs)**2))
    
    t0 = tfwhm/1.665 # ps
    dt = time_window/N # ps
    t = np.linspace(-time_window / 2, time_window / 2, N) # siatka czasowa
    #t = list(range(-int(N/2),int(N/2)-1))*dt # ps
    
    gexpo=2*gaussexpo
    
    # Construct a single gaussian electric field envelope, in W^0.5
    P0  = np.sqrt(total_energy/(t0*np.sqrt(np.pi))*1e3)
    time_profile = P0 \
        *np.exp(-(t-center)**gexpo/(2*t0**gexpo))
    
    # Apply this time profile to each mode using the coefficients
    field = np.zeros((N, num_modes), dtype='complex')
    for idx in range(num_modes):
         field[:, idx] = coeffs[idx]*time_profile 
    
    return {'fields':field, 'dt':dt}
