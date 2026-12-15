import numpy as np
from scipy.constants import pi, c
from scipy.constants import physical_constants
etaImp = physical_constants["characteristic impedance of vacuum"][0]

def lambda0(f):
    return c / f