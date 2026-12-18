import HF_Base as bs
import numpy as np
from scipy.optimize import brentq
# Pi and light speed
from scipy.constants import pi, c
from scipy.constants import physical_constants
# Intrinsic impedance of free space ~120*pi
spaceImp = physical_constants["characteristic impedance of vacuum"][0]

def epsEff(epsR, WtoH):
    """
    Effective dielectric constant | relative permittivity.

    Formula differs depending on if W/h < 1 or W/h >= 1.

    Parameters
    ----------
    epsR : float
        Dielectric constant | relative permittivity of the substrate
    WtoH : float
        Ratio of the width of the microstrip to the height of the substrate 

    Returns
    -------
    float
        Effective dielectric constant
    """
    # Common factors in both formula
    A = (epsR + 1) / 2
    B = (epsR - 1) / 2
    C = 1 / np.sqrt(1 + 12 / WtoH)

    # Differentiate based on W/h ratio
    D = np.where(WtoH < 1, 0.04 * (1 - WtoH) ** 2, 0.0)
    return A + B * (C + D)

def epsEff_Acc(epsR, WtoH):
    """
    Effective dielectric constant | relative permittivity.

    More accurate according to Prof. Tzong-Lin Wu.

    Parameters
    ----------
    epsR : float
        Dielectric constant | relative permittivity of the substrate
    WtoH : float
        Ratio of the width of the microstrip to the height of the substrate 

    Returns
    -------
    float
        Effective dielectric constant
    """
    A = WtoH**4 + (WtoH / 52)**2
    B = 1 + (WtoH / 18.1)**3
    a = 1 + np.log(A) / 49 + np.log(B) / 18.7
    b = 0.564 * ((epsR - 0.9)/(epsR + 3))**0.053
    C = (epsR + 1) / 2
    D = (epsR - 1) / 2
    E = C + D * (1 + 10 / WtoH)**(-a*b)
    return E

def impedance(WtoH, epsR=None, epsEff=None):
    """
    Characteristic impedance of a microstrip.

    Formula differs depending on if W/h < 1 or W/h >= 1.

    A) Provide relative permittivity of substrate.

    B) Directly provide effective relative permittivity.

    Parameters
    ----------
    WtoH : float
        Ratio of the width of the microstrip to the height of the substrate 
    epsR : float, A
        Physical relative permittivity of substrate
    epsEff : float, B
        Effective relative permittivity of construct

    Returns
    -------
    float [Ohm]
        Charateristic Impedance

    Raises
    ------
    ValueError
        If neither substrate nor effective relative permittivity was given.
    """
    # Parameter checks
    if epsR is not None:
        eps = epsEff_Acc(epsR=epsR, WtoH=WtoH)
    elif epsEff is not None:
        eps = epsEff
    else:
        raise ValueError("Provide either substrate or effective relative permittivity")
    # Common factor in both formula
    A = spaceImp / np.sqrt(eps)
    # Differentiate based on W/h ratio
    B = np.where(WtoH < 1,
        (1 / (2*pi)) * np.log(8 / WtoH + 0.25 * WtoH),
        1 / (WtoH + 1.393 + 0.677 * np.log(WtoH + 1.444)))
    return A * B

def impedance_Acc(WtoH, epsR=None, epsEff=None):
    """
    Characteristic impedance of a microstrip.

    More accurate according to Prof. Tzong-Lin Wu.

    A) Provide relative permittivity of substrate.
    
    B) Directly provide effective relative permittivity.

    Parameters
    ----------
    WtoH : float
        Ratio of the width of the microstrip to the height of the substrate 
    epsR : float, A
        Physical relative permittivity of substrate
    epsEff : float, B
        Effective relative permittivity of construct

    Returns
    -------
    float [Ohm]
        Charateristic Impedance

    Raises
    ------
    ValueError
        If neither substrate nor effective relative permittivity was given.
    """
    # Parameter checks
    if epsR is not None:
        eps = epsEff_Acc(epsR, WtoH)
    elif epsEff is not None:
        eps = epsEff
    else:
        raise ValueError("Provide either substrate or effective relative permittivity")
    F = 6 + (2*pi - 6) * np.exp(-np.power((30.666 / WtoH), 0.7528))
    A = spaceImp / (2*pi * np.sqrt(eps))
    B = np.sqrt(1 + np.power((2 / WtoH), 2))
    return A * np.log(F / WtoH + B)

def wavelength(epsEff, f):
    """
    Guided wavelength in material

    Parameters
    ----------
    epsEff : float
        Effective relative permittivity of construct
    f [Hz] : float
        Frequency of wave

    Returns
    -------
    float [m]
        Wavelength in material
    """
    return bs.lambda0(f) / epsEff

def propConst(lambdaG=None, epsEff=None, f=None):
    """
    Propagation constant beta

    A) Directly give the wavelength in the microstrip

    B) Calculate wavelength through effective permittivity and frequency

    Parameters
    ----------
    lambdaG [m] : float, A
        Guided wavelength
    epsEff : float, B
        Effective relative permittivity
    f [Hz] : float, B
        Frequency

    Returns
    -------
    float [1/m]
        Propagation constant beta

    Raises
    ------
    ValueError
        If neither parameter set was given
    """
    if lambdaG is not None:
        lam = lambdaG
    elif epsEff is not None and f is not None:
        lam = wavelength(epsEff, f)
    else:
        raise ValueError("Neither wavelength was given nor parameters to calculate it")
    return (2 * pi) / lam

def phaseVel(epsEff):
    """
    Phase velocity in material

    Parameters
    ----------
    epsEff : float
        Effective relative permittivity
    """
    return c / np.sqrt(epsEff)

def freqCoup(epsR, h):
    """
    Border frequency where coupling between modes becomes significant

    Parameters
    ----------
    epsR : float
        Dielectric constant of the substrate
    h [m] : float
        Physical heigth of microstrip

    Returns
    -------
    float [Hz]
        Coupling frequency f_s
    """
    Z = c * np.arctan(epsR)
    N = np.sqrt(2) * pi * h * np.sqrt(epsR - 1)
    return Z / N

def freqCut(epsR, W, h):
    """
    Cutoff frequency of first higher-order modes

    Parameters
    ----------
    epsR : float
        Dielectric constant of the substrate
    W [m] : float
        Physical width of microstrip
    h [m] : float
        Physical height of microstrip

    Returns
    -------
    float [Hz]
        Cutoff frequency f_c
    """
    N = np.sqrt(epsR) * (2 * W + 0.8 * h)
    return c / N

def freqOp(fs=None, fc=None, epsR=None, W=None, h=None):
    """
    Maximum operating frequency

    A) Directly provide coupling and cutoff frequency

    B) Provide dimensions to calculate frequencies

    Parameters
    ----------
    fs [Hz] : float, A
        Coupling frequency
    fs [Hz] : float, A
            Coupling frequency
    epsR : float, B
        Relative permittivity of substrate
    W [m] : float, B
        Physical width of microstrip
    h [m] : float, B
        Physical height of microstrip

    Returns
    -------
    float [Hz]
        Maximum operating frequency
    """
    if fs is not None and fc is not None:
        # returns the minimum of each frequency pair
        return np.minimum(fs, fc)
    elif epsR is not None and W is not None and h is not None:
        return np.minimum(freqCoup(epsR, h), freqCut(epsR, W, h))

def lam4_reqZ(Zload, Zfit=50):
    """
    Required impedance for a lambda/4 transformation from Zload to Zfit

    Parameters
    ----------
    Zload [Ohm] : float
        Impedance of load
    Zfit [Ohm] : float, optional
        Source impedance | Default = 50 Ohm

    Returns
    -------
    float [Ohm]
        Impedance required
    """
    return np.sqrt(Zload * Zfit)

def lam4_WtoH(Zload, epsR, Zfit=50, tol=0.5, logs=True):
    """
    Required W/h for a lambda/4 transformation from Zload to Zfit

    Iterates until tolerance is met.

    Parameters
    ----------
    Zload [Ohm] : float
        Impedance of load
    epsR : float, B
        Relative permittivity of substrate
    Zfit [Ohm] : float, optional
        Source impedance | Default = 50 Ohm
    tol [%] : float, optional
        Acceptable deviation from theoretically required impedance

    Returns
    -------
    float
        Ratio of width to height
    """
    Zreq = np.asarray(lam4_reqZ(np.asarray(Zload), Zfit))
    res = np.zeros(Zreq.shape)

    for idx, Z in np.ndenumerate(Zreq):
        res[idx] = brentq(lambda w: impedance_Acc(w, epsR) - Z, 0.01, 100)

    return res[()]