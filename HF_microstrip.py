import HF_Base as bs
import numpy as np
# Pi and light speed
from scipy.constants import pi, c
from scipy.constants import physical_constants
# Intrinsic impedance of free space
spaceImp = physical_constants["characteristic impedance of vacuum"][0]

def epsEff(epsR, WtoH):
    """
    Effective dieelectric constant of a microstrip.

    Uses different formulas depending if the ratio is higher or lower than 1.

    Parameters
    ----------
    epsR : float
        Dieelectric constant of the substrate
    WtoH : float
        Physical width to height ratio

    Returns
    -------
    float
        Effective dieelectric constant
    """
    A = (epsR + 1) / 2
    B = (epsR - 1) / 2

    C = 1 / np.sqrt(1 + 12 / WtoH)
    D = np.where(WtoH < 1, 0.04 * (1 - WtoH) ** 2, 0.0)
    return A + B * (C + D)

def epsEff_Acc(epsR, WtoH):
    """
    Effective dieelectric constant of a microstrip.

    More accurate according to Prof. Tzong-Lin Wu

    Parameters
    ----------
    epsR : float
        Dieelectric constant of the substrate
    WtoH : float
        Physical width to height ratio

    Returns
    -------
    float
        Effective dieelectric constant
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

    Uses different formulas depending if the ratio is higher or lower than 1.

    A) Provide physical relative permittivity which is used to calculate effective

    B) Directly provide effective relative permittivity

    Parameters
    ----------
    WtoH : float
        Physical width to height ratio
    epsR : float, A
        Physical relative permittivity of substrate
    epsEff : float, B
        Effective relative permittivity of substrate

    Returns
    -------
    float [Ohm]
        Charateristic Impedance

    Raises
    ------
    ValueError
        If neither pyhsical nor effective relative permittivity was given
    """
    if epsR is not None:
        eps = epsEff_Acc(epsR=epsR, WtoH=WtoH)
    elif epsEff is not None:
        eps = epsEff
    else:
        raise ValueError("Provide either the effective or physical relative permittivity")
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

    More accurate according to Prof. Tzong-Lin Wu

    A) Provide physical relative permittivity which is used to calculate effective

    B) Directly provide effective relative permittivity

    Parameters
    ----------
    WtoH : float
        Physical width to height ratio
    epsR : float, A
        Physical relative permittivity of substrate
    epsEff : float, B
        Effective relative permittivity of substrate

    Returns
    -------
    float [Ohm]
        Charateristic Impedance

    Raises
    ------
    ValueError
        If neither pyhsical nor effective relative permittivity was given
    """
    if epsR is not None:
        eps = epsEff_Acc(epsR, WtoH)
    elif epsEff is not None:
        eps = epsEff
    else:
        raise ValueError("Provide either the effective or physical relative permittivity")
    F = 6 + (2*pi - 6) * np.exp(-np.power((30.666 / WtoH), 0.7528))
    A = spaceImp / (2*pi * np.sqrt(eps))
    B = np.sqrt(1 + np.power((2 / WtoH), 2))
    return A * np.log(F / WtoH + B)

def wavelength(epsEff, f):
    return bs.lambda0(f) / epsEff