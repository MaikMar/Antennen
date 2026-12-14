import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import pi, c
from scipy.integrate import quad
# Bessel function of the first kind of order zero
from scipy.special import j0

def e_reff(e_r, W=None, h=None, W_h=None):
    """
    Effective dielectric constant of a microstrip line (valid for W/h >= 1).

    Provide either both W and h, or the ratio W_h.

    Parameters
    ----------
    e_r : float
        Relative permittivity of the substrate.
    W : float, optional
        Strip width.
    h : float, optional
        Substrate height.
    W_h : float, optional
        W/h ratio (alternative to giving W and h).

    Returns
    -------
    float
        Effective dielectric constant.

    Raises
    ------
    ValueError
        If neither (W and h) nor W_h is given, or if W/h < 1.
    """
    if W is not None and h is not None:
        W_h = np.asarray(W) / np.asarray(h)
    elif W_h is not None:
        W_h = np.asarray(W_h)
    else:
        raise ValueError("Provide either both W and h, or W_h.")

    if np.any(W_h < 1):
        raise ValueError(f"W/h must be >= 1 for this formula, got min W/h = {np.min(W_h):.3f}")

    A = (e_r + 1) / 2
    B = (e_r - 1) / 2
    C = np.sqrt(1 + 12 / W_h)
    return A + B / C

def freqWh(W_h):
    W_h = np.asarray(W_h, dtype=float)
    A = 1 / np.sqrt(1 + 12 / W_h)
    B = np.where(W_h < 1, 0.04 * (1 - W_h) ** 2, 0.0)
    return A + B

def eps_eff(e_r, W_h):
    A = (e_r + 1) / 2
    B = (e_r - 1) / 2
    return A + B * freqWh(W_h)

def deltaL_calc(e_eff, h, W=None, W_h=None):
    """
    Calculate the extended incremental length of a microstrip line.

    Provide either h and W, or h and W

    Parameters
    ----------
    e_eff : float
        Effective dialectric constant of the substrate.
    h : float
        Substrate height.
    W : float, optional
        Strip width.
    W_h : float, optional
        W/h ratio (alternative to giving W and h).

    Returns
    -------
    float
        Extended incremental length

    Raises
    ------
    ValueError
        If neither (W and h) nor W_h is given.
    """
    if W is not None:
        W_h = np.asarray(W) / np.asarray(h)
    elif W_h is not None:
        W_h = np.asarray(W_h)
    else:
        raise ValueError("Provide either both W and h, or W_h.")
    Z = (e_eff + 0.3) * (W_h + 0.264)
    N = (e_eff - 0.258) * (W_h + 0.8)
    return h * 0.412 * (Z / N)

def resonantFrequency(Leff, e_r):
    """
    Calculate the resonant frequency of a microstrip antenna.

    Parameters
    ----------
    Leff : float
        Effective microsrip length.
    e_r : float
        Dielectric constant of substrae.

    Returns
    -------
    float
        Resonant frequency.
    """
    return c / (2 * Leff * np.sqrt(e_r))

def W_calc(f_r, e_r, log=False):
    """
    Calculate the with of a microstrip antenna.

    Parameters
    ----------
    f_r : float
        Required resonant frequency.
    e_r : float
        Dielectric constant of substrate.
    log : bool
        Determines if logs are printed

    Returns
    -------
    float
        Width of microstrip.
    """
    F = c / (2 * f_r)
    if (log): print("Factor:", F)
    R = 2 / (e_r + 1)
    if (log): print("Root argument:", R)
    return F * np.sqrt(R)

def L_calc(f_r, e_eff, deltaL):
    """
    Calculate the actual length for a lambda/2 microstrip antenna.

    Parameters
    ----------
    f_r : float
        Required resonant frequency.
    e_eff : float
        Effective dielectric constant of substrate.
    deltaL : float
        Extended incremental length of patch

    Returns
    -------
    float
        Length of lambda/2 microstrip.
    """
    return c / (2 * f_r * np.sqrt(e_eff)) - 2 * deltaL

def L_eff_calc(f_r, e_eff):
    """
    Calculate the effective length of a microstrip line.

    Parameters
    ----------
    L : float
        Strip length
    deltaL : float
        extended incremental length

    Returns
    -------
    float
        Effective length
    """
    return c / (2 * f_r * np.sqrt(e_eff))

def k_0_calc(f):
    """
    Calculate the phase constant for free-space at a given frequency

    Parameters
    ----------
    f : float
        Wave frequency

    Returns
    -------
    float
        Phase constant
    """
    return (2 * pi * f) / c

def lamdba_0_calc(f):
    """
    Calculate wavelength in vacuum

    Parameters
    ----------
    f : float
        Wave frequency

    Returns
    -------
    float
        lambda_0
    """
    return c / f

# def conductance_G_calc(W, h, f):
#     """
#     Calculate the conductance G for a rectangular patch

#     Parameters
#     ----------
#     W : float
#         Width of the patch
#     h : flaot
#         Height of the substrate
#     f : float
#         Wave frequency

#     Returns
#     -------
#     float
#         Conductance G

#     Raises
#         ------
#         ValueError
#             If h / lambda_0 >= 0.1 (formula not valid).
#     """
#     l0 = lamdba_0_calc(f)
#     if np.any(h / l0 >= 0.1):
#         raise ValueError(f"h / lambda_0 < 0.1 for this formula, got h/l0 = {h/l0:.3f}")
#     a1 = W / (120 * l0)
#     a2 = (k_0_calc(f) * h)**2 / 24
#     return  a1 * (1 - a2)

# def susceptance_B_calc(W, h, f):
#     """
#     Calculate the suseptance B for a rectangular patch

#     Parameters
#     ----------
#     W : float
#         Width of the patch
#     h : flaot
#         Height of the substrate
#     f : float
#         Wave frequency

#     Returns
#     -------
#     float
#         Conductance G

#     Raises
#         ------
#         ValueError
#             If h / lambda_0 >= 0.1 (formula not valid).
#     """
#     l0 = lamdba_0_calc(f)
#     if np.any(W / l0 >= 0.1):
#         raise ValueError(f"h / lambda_0 < 0.1 for this formula, got h/l0 = {h/l0:.3f}")
#     a1 = W / (120 * l0)
#     a2 = 0.636 * np.log(k_0_calc(f) * h)
#     return  a1 * (1 - a2)

# def Rin_approx(e_r, L, W):
#     A = np.power(e_r, 2) / (e_r - 1)
#     B = L / W
#     return 90 * A * B

# def Rin_withG(G=None, W=None, h=None, f=None):
#     """
#     Calculate the input resistance using conductance G.
#     Provide G either directly or W, h and f to calculate it
#     Assumes G_12 << G_1 : Conductance between slots smaller than at input slot

#     Parameters
#     ----------
#     G : float, optional
#         Conductance of the input slot
#     W : float, optional
#         Strip width.
#     h : float, optional
#         Substrate height.
#     f : float, optional
#         Resonant frequency.

#     Returns
#     -------
#     float
#         Input resistance

#     Raises
#     ------
#     ValueError
#         If neither G nor geometry is given.
#     """
#     if G is None:
#         if W is not None and h is not None and f is not None:
#             G = conductance_G_calc(W,h,f)
#         else:
#             raise ValueError("Neither G nor geometry provided")
#     return 1 / (2 * G)

def conductance_G(f, W, L=None):
    """
    Calculate either the conductance G_1 if no L was given

    OR the conductance G_12 between ports with the given L

    Parameters
    ----------
    f : float
        Wave frequency
    W : float
        Width of the patch
    L : float, optional
        Length of patch <=> distance between ports

    Returns
    -------
    float
        Conductance G in Siemens
    """
    k0 = k_0_calc(f)
    def integrand(theta):
        sinArg = (k0 * W * np.cos(theta)) / 2
        sqr_Z = np.sin(sinArg)
        A = np.power(sqr_Z / np.cos(theta), 2)
        if (L is not None):
            B = j0(k0 * L * np.sin(theta))
        else:
            B = 1
        return A * B * np.power(np.sin(theta),3)
    I, _ = quad(integrand, 0, pi)
    F = 1 / (120 * pi**2)
    return F * I

def Rin_Integral(f, W, L):
    """
    Calculate input resistance of patch antenna using integrals

    Parameters
    ----------
    f : float
        Wave frequency
    W : float
        Width of the patch
    L : float
        Length of patch

    Returns
    -------
    float
        Input resistance R in Ohm
    """
    G1 = conductance_G(f, W)
    G12 = conductance_G(f, W, L)
    return 1 / (2 * (G1 + G12))

def Rin_G(G1, G12):
    """
    Calculate input resistance of patch antenna using given conductance vals

    Parameters
    ----------
    G1 : float
        Conductance at input port
    G12 : float
        Conductance between ports

    Returns
    -------
    float
        Input resistance R in Ohm
    """
    return 1 / (2 * (G1 + G12))

def InsetFeed(Rin, L, Rfit = 50):
    """
    Calculate the length of the required insert feed for resistance matching

    Default: Matching to 50 Ohm

    Parameters
    ----------
    Rin [Ohm] : float
        Input resistance of patch antenna
    L [m] : float
        Length of patch
    Rfit [Ohm] : float, optional
        Desired resistance

    Returns
    -------
    float
        Inset feed length in metres
    """
    A = Rfit / Rin
    B = np.sqrt(A)
    C = np.arccos(B)
    return (L / pi) * C

def lambda4Trafo_Z(Z2, Zfit):
    """
    Calculate the required resistance of a lambda/4 microstrip

    Parameters
    ----------
    Z2 [Ohm] : float
        Input resistance of load
    Zfit [m] : float
        Desired matching resistance

    Returns
    -------
    float
        Required resistance of microstrip
    """
    return np.sqrt(Z2 * Zfit)

def micStr_Weff(W=None, h=None, W_h=None):
    """
    Calculate the effective width of a microstrip

    OR the effective width to length ratio

    Parameters
    ----------
    W [m] : float, optional
        Width of microstrip
    h [m] : float, optional
        Height of substrate
    W_h : float, optional
        Actual width to height ratio

    Returns
    -------
    float
        Either Effective width [m]

        OR Effective width to height ratio
    """
    if W_h is None:
        W_h = W / h
    
    res = np.where(W_h < 1,
        (2 * pi) / np.log((8 / W_h) + (W_h / 4)),
        W_h + 2.46 - 0.49 / W_h + np.power((1 - (1 / W_h)), 6))
    # if (W_h < 1):
    #     Z = 2 * pi
    #     A = (8 / W_h) + (W_h / 4)
    #     N = np.log(A)
    #     res = Z / N
    # else:
    #     A = W_h + 2.46 - 0.49 / W_h
    #     B = np.power((1 - (1 / W_h)), 6)
    #     res = A + B
    if W_h is None:
        return h * res
    else:
        return res

def micStr_reqWhEffRatio(Z, e_eff):
    """
    Calculate the required effective W_h ratio for the given resistance

    Parameters
    ----------
    Z [Ohm] : float
        Desired resistance of microstrip
    e_eff : float
        Effective constant of microstrip

    Returns
    -------
    float
        Effective W_h ratio
    """
    return 377 / (np.sqrt(e_eff) * Z)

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
    W_h = W / h
    if e_eff is not None:
        e = e_eff
    elif e_r is not None:
        e = eps_eff(e_r, W_h=W_h)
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

def S11_calc(Zin, Z0):
    return (Zin - Z0) / (Zin + Z0)

def Z1(Zl, Z2):
    return np.power(Zl, 2) / Z2

def dbP(lin):
    return 20 * np.log(lin)

def lLambda4(f, e_eff):
    return c / (np.sqrt(e_eff) * f * 4)