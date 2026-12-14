import numpy as np
from scipy.constants import pi, c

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

def Weff(W=None, h=None, WtoH=None):
    """
    A) W and h given: Effective width

    B) WtoH given: Effective width to height ratio

    Parameters
    ----------
    W [m] : float, A
        Physical width of microstrip
    h [m] : float, A
        Physical height of substrate
    WtoH : float, B
        Physical width to height ratio

    Returns
    -------
    float
        A) Effective width in metres

        B) Effective width to height ratio
    """
    # If no WtoH is given, calculate it from the physical dimension
    if WtoH is None:
        WtoH = W / h

    # Calculation used if ratio is lower than 1
    def underOne():
        Z = (2 * pi)
        A = (8 / WtoH) + (WtoH / 4)
        N = np.log(A)
        return Z / N
    
    # Calculation used if ratio is higher than 1
    def overOne():
        A = WtoH + 2.46
        B = -0.49 / WtoH
        C = 1 - (1 / WtoH)
        D = np.power(C, 6)
        return

    # Effective width to height ratio
    # Formula dependent on width to height ratio
    res = np.where(WtoH < 1, underOne(), overOne())

    if WtoH is None:
        # Return effective width of strip
        return h * res
    else:
        # Return effective ratio
        return res

def WtoHEff(Z, epsEff):
    """
    Calculate the required effective WtoH ratio for the given resistance

    Parameters
    ----------
    Z [Ohm] : float
        Desired resistance of microstrip
    e_eff : float
        Effective constant of microstrip

    Returns
    -------
    float
        Effective WtoH ratio
    """
    return 377 / (np.sqrt(epsEff) * Z)

def micStr_Z(W, h, e_r = None, e_eff = None):
    """
    Calculate the resistance of a microstrip

    Requires either e_r or e_eff, defaults to e_eff

    Parameters
    ----------
    W [m] : float
        Width of microstrip
    h [m] : float
        Height of substrate
    e_r : float, optional
        Dieelectric constant
    e_eff : float, optional
        Effective dieelectric constant
    Returns
    -------
    float [Ohm]
        Resistance of microstrip
    """
    WtoH = W / h
    if e_eff is not None:
        e = e_eff
    elif e_r is not None:
        e = eps_eff(e_r, WtoH=WtoH)
    else:
        raise ValueError("Provide either e_r or e_eff")

    Z = 377
    N = np.sqrt(e) * (micStr_Weff(W, h) / h)
    return Z / N

def micStr_Z_alt(Wh_eff, e_eff):
    """
    Calculate the resistance of a microstrip

    Parameters
    ----------
    Wh_eff : float
        Effective width to heigth ratio
    e_eff : float, optional
        Effective dieelectric constant
    Returns
    -------
    float [Ohm]
        Resistance of microstrip
    """
    Z = 377
    N = np.sqrt(e_eff) * (Wh_eff)
    return Z / N
