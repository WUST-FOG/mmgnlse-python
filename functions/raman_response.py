import numpy as np
import matplotlib.pyplot as plt

def raman_blowwood(T):
    """	   
    Funkcja rozpraszania ramanowskiego dla swiatlowodow krzemionkowych (pojedynczy Lorentzian) 
    na podstawie modelu: K. J. Blow and D. Wood,
    Theoretical description of transient stimulated Raman scattering in optical fibers,
    IEE Journ. of Quant. Electronics, vol 25, no 12, pp 2665-2673, 1989
    """

    fr = 0.18 # udział rozpraszania ramanowskiego
    tau1 = 0.0122
    tau2 = 0.032

    ha = (tau1 ** 2 + tau2 ** 2) / tau1 / (tau2 ** 2) * np.exp(-T / tau2) * np.sin(T / tau1)
    RT = ha

    RT[T < 0] = 0 # funkcja schodkowa heaviside'a

    return fr, RT

def raman_holltrell(T):

    """
    Funkcja rozpraszania ramanowskiego dla swiatlowodow krzemionkowych na
    podstawie modelu: Dawn Hollenbeck and Cyrus D. Cantrell,
    Multiple-vibrational-mode model for fiber-optic Raman gain spectrum and response function,
    PhoTEC, Erik Jonsson School, University of Texas at Dallas, Richardson, Texas 75083-0688
    """
    fr = 0.2                  # udział rozpraszania ramanowskiego
    c = 299792458 * 1e-3                                                        #[nm/ps]

    CP = [56.25, 100.0, 231.25, 362.5, 463.0, 497.0,
                     611.5, 691.67, 793.67, 835.5, 930.0, 1080.0, 1215.0]       #Component position  [1/cm]
    A = [1.0, 11.40, 36.67, 67.67, 74.0, 4.5,
                        6.8, 4.6, 4.2, 4.5, 2.7, 3.1, 3.0]                      #Peak intensity
    Gauss = [52.10, 110.42, 175.00, 162.50, 135.33,
                       24.5, 41.5, 155.00, 59.5, 64.3, 150.0, 91.0, 160.0]      #Gaussian FWHM (szerokość połówkowa)  [1/cm]
    Lorentz = [17.37, 38.81, 58.33, 54.17, 45.11, 8.17,
                     13.83, 51.67, 19.83, 21.43, 50.00, 30.33, 53.33]           #Lorentzian FWHM                       [1/cm]

    w = 1e-7 * 2 * np.pi * c * np.array(CP)
    L = 1e-7 * np.pi * c * np.array(Gauss)
    gamma = 1e-7 * np.pi * c * np.array(Lorentz)

    #RT = A * np.exp(-gamma * T) * np.exp((-L ** 2 * T ** 2 )/ 4) * np.sin(w * T)   #rozszerzenie pośrednie
    #RT = A * np.exp((-(L ** 2) * T ** 2) / 4) * np.sin(w * T)                      # niejednorodne
    #RT = A * np.sin(w * T) * np.exp(-gamma * T)                                    # jednorodne

    RT = np.zeros(np.shape(T))

    for i in range(13):
        RT += A[i] * np.exp(-gamma[i] * T) * np.exp((-L[i] ** 2 * T ** 2) / 4) * np.sin(w[i] * T)

    RT[T < 0] = 0               # funkcja schodkowa heaviside'a
    dt = T[2] - T[1]
    RT = RT / (np.sum(RT) * dt)

    return fr, RT

def raman_linagrawal(T):
    """
    Funkcja rozpraszania ramanowskiego dla swiatlowodow krzemionkowych (pojedynczy Lorentzian)
    na podstawie modelu:
    K. J. Blow and D. Wood,
    Theoretical description of transient stimulated Raman scattering in optical fibers,
    IEE Journ. of Quant. Electronics, vol 25, no 12, pp 2665-2673, 1989
    """

    fr = 0.245           # udział rozpraszania ramanowskiego
    tau1 = 0.0122
    tau2 = 0.032
    taub = 0.096
    fb = 0.21
    fc = 0.04
    fa = 1 - fb - fc

    ha = (tau1 ** 2 + tau2 ** 2) / tau1 / (tau2 ** 2) * np.exp(-T / tau2) * np.sin(T / tau1)   #odpowiedź anizotropowa
    hb = (2 * taub - T)/ ( taub ** 2) * np.exp(-T / taub)                                      #odpowiedź izotropowa

    RT = (fa + fc) * ha + fb * hb   #odpowiedź ramanowska

    RT[T < 0] = 0                   # funkcja schodkowa heaviside'a

    return fr, RT

if __name__ == '__main__':
    twidth = 20
    n = 2**13
    t =  np.linspace(twidth / 2, twidth / 2, n)
    
    RB = raman_blowwood(t)
    RH = raman_holltrell(t)
    RL = raman_linagrawal(t)
    
    plt.plot(t,RB,label='blowwood')
    plt.plot(t,RH,label='holltrell')
    plt.plot(t,RL,label='linagrawal')
    plt.xlabel("time / ps")
    plt.ylabel("Amplitude / arb. units")
    plt.legend()
    