import numpy as np

def sellmeier(lambda00, d):
    # *************************************************************
    #
    # Zaleznosc wspolczynnika zalamania szkla kwarcowego 
    # domieszkowanego ditlenkiem germanu GeO2 od dlugosci fali 
    # lambda00 - dlugosc fali w metrach [m]
    # d - koncentracja GeO2 w procentach molowych [mol#]
    # *************************************************************
    
    # stale do wzoru Sellmeiera 
    Asm = [0.2045154578, 0.06451676258, 0.1311583151]
    Zsm = [0.0613080732, 0.1108859848, 8.964441861]
    Agm = [0.2271125649, 0.1099158881, 0.1052670953]
    Zgm = [0.0609288042, 0.1419148170, 10.86114943]
    # zamiana lambda00: [m] -> [um]
    lambda00 = (lambda00*1e6)**2 
    # obliczenie wspolczynnika zalamania nref
    nsm = Asm[0]*lambda00/(lambda00 - Zsm[0]**2) + \
          Asm[1]*lambda00/(lambda00 - Zsm[1]**2) + \
          Asm[2]*lambda00/(lambda00 - Zsm[2]**2)
    ngm = Agm[0]*lambda00/(lambda00 - Zgm[0]**2) + \
          Agm[1]*lambda00/(lambda00 - Zgm[1]**2) + \
          Agm[2]*lambda00/(lambda00 - Zgm[2]**2)
    nref = (1 - d)*nsm + d*ngm
    return np.sqrt((1 + 2*nref)/(1 - nref))

def alpha_multimode(lambda0, doping):
    # funkcja zwraca wartości strat wyrażone w [dB/m]
    # dla długości fal (lambda0) wyrażonych w [um] 
    # oraz poziomu domieszkowania (doping) wyrażonego w [1]
    # 
    # współczynnik rozpraszania Rayleigha [dB/km*um^4] jest obliczany jako
    # funkcja liniowa względem poziomu domieszki
    # R = .74 + (2.33-.74)*doping
    # wartość 0.74 dla czystego SiO2 za Saito et al. [1]
    # wartość 2.33 dla czystego GeO2 za Sakaguchi et al. [2]
    # jest to w dobrej zgodności z danymi z Kanamori et al. [3]
    # 
    # pozycje pików wody i ich względne amplitudy
    # za Humbach et al. [4]
    # szerkość pików sigma_lambda0 wybrana arbitralnie na 30 nm
    # amplitudy pików wody dobrane do wartości 10 dB/km 
    # https://www.thorlabs.com/images/TabImages/Glass_Clad_Slilca_0.22_Large_800.gif 
    # 
    # straty w zakresie długofalowym obliczone jako 4.2e11*np.exp(-47.5/lambda0)
    # gdzie lambda0 [um] a straty w [dB/km] za [5]
    #
    # [1] K. Saito, M. Yamaguchi, H. Kakiuchida, and A. J. Ikushima 
    # Limit of the Rayleigh scattering loss in silica fiber
    # Appl. Phys. Lett. 83, 5175 (2003) https://doi.org/10.1063/1.1635072
    # https://aip.scitation.org/doi/10.1063/1.1635072
    #
    # [2] Shigeki Sakaguchi and Shin-ichi Todoroki
    # Optical properties of GeO2 glass and optical fibers
    # Applied Optics Vol. 36, Issue 27, pp. 6809-6814 (1997)
    # https://doi.org/10.1364/AO.36.006809
    # https://www.osapublishing.org/ao/abstract.cfm?uri=ao-36-27-6809
    # 
    # [3] H. Kanamori  H. Yokota  G. Tanaka  M. Watanabe  Y. Ishiguro  I. Yoshida  T. Kakii  S. Itoh  
    # Transmission characteristics and reliability of pure-silica-core single-mode fibers
    # Journals & Magazines > Journal of Lightwave Technology > Volume: 4 Issue: 8 (1986)
    # https://ieenp.explore.ieee.org/document/1074837
    # 
    # [4] O.Humbach, H.Fabian, U.Grzesik, U.Haken, W.Heitmann
    # Analysis of OH absorption bands in synthetic silica
    # Journal of Non-Crystalline Solids Volume 203, 1 August 1996, Pages 19-26
    # https://www.sciencedirect.com/science/article/pii/0022309396003298
    # 
    # [5] Hiroshi Murata
    # Handbook of optical fibers and cables 1996
    # dostep przez google books
    # https://books.google.pl/books?id=1jMD2brcLuQC&printsec=frontcover&dq=Handbook+of+Optical+Fibers+and+Cables,+Second+Edition&hl=pl&sa=X&ved=0ahUKEwjm-8iog5rfAhWssqQKHflQDicQ6AEIKTAA#v=onepage&q=Handbook#20of#20Optical#20Fibers#20and#20Cables#2C#20Second#20Edition&f=false

    R = .74 + (2.33-.74)*doping
    alphaR= (R*(lambda0)**-4)*1e-3

    alphaoh_1_38 = 0.01
    
    sigma_lambda0 = 0.030
    alphaoh = \
      0.00012/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.444)/(sigma_lambda0))**2) + \
      0.00050/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.506)/(sigma_lambda0))**2) + \
      0.00030/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.566)/(sigma_lambda0))**2) + \
      0.00640/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.593)/(sigma_lambda0))**2) + \
      0.00028/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.651)/(sigma_lambda0))**2) + \
      0.00440/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.685)/(sigma_lambda0))**2) + \
      0.07800/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.724)/(sigma_lambda0))**2) + \
      0.00380/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.825)/(sigma_lambda0))**2) + \
      0.08000/62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.878)/(sigma_lambda0))**2) + \
      1.6/    62.7*alphaoh_1_38*np.exp(-.5*((lambda0-0.943)/(sigma_lambda0))**2) + \
      0.07/   62.7*alphaoh_1_38*np.exp(-.5*((lambda0-1.139)/(sigma_lambda0))**2) + \
      2.7/    62.7*alphaoh_1_38*np.exp(-.5*((lambda0-1.246)/(sigma_lambda0))**2) + \
                   alphaoh_1_38*np.exp(-.5*((lambda0-1.383)/(sigma_lambda0))**2) + \
      0.84/   62.7*alphaoh_1_38*np.exp(-.5*((lambda0-1.894)/(sigma_lambda0))**2) + \
    201/      62.7*alphaoh_1_38*np.exp(-.5*((lambda0-2.212)/(sigma_lambda0))**2) + \
  10000/      62.7*alphaoh_1_38*np.exp(-.5*((lambda0-2.722)/(sigma_lambda0))**2)

    alphaIR = 4.2e8*np.exp(-47.5/lambda0)
    return alphaoh + alphaR + alphaIR

def build_MMgaussian(tfwhm, time_window, total_energy, num_modes, 
                     N, coeffs = None, center=0, gaussexpo = 1):
    ######################################################################
    # build_MMgaussian - function that builds a multimode supergaussian
    # temporal pulse using the following parameters:
    #
    # tfwhm - full width at half maximum of pulse, in ps
    # time_window - width of entire time window, in ps
    # total_energy - total energy of the pulse in all modes, in nJ
    # num_modes - number of modes
    # N - number of time grid points
    # Optional:
    # coeffs - the normalized complex amplitude coefficients of the different
    # modes (default is equal across all modes)
    # center - temporal position of the pulse in the time window (default is 0)
    # gaussexpo - supergaussian exponent (~exp(-t^(2*gaussexpo))) (default is
    # 1)
    ######################################################################
    
    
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
    #      field(:, idx) = coeffs(idx)*time_profile + ...
    #                      P0*1e-6*rand(size(t)).*exp(2i*pi*rand(size(t)))
    #          P0*4e-5*rand(size(t)).*exp(2i*pi*rand(size(t))) #-80dB w czasie
    
    return {'fields':field, 'dt':dt}
