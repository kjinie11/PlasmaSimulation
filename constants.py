# constants.py
# Physical constants for 0D Plasma Simulation

import numpy as np

# Fundamental constants
e = 1.602176634e-19       # Elementary charge [C]
m_e = 9.1093837015e-31    # Electron mass [kg]
k_b = 1.380649e-23        # Boltzmann constant [J/K]
epsilon_0 = 8.8541878128e-12 # Vacuum permittivity [F/m]
N_A = 6.02214076e23       # Avogadro's number [mol^-1]
R = 8.314462618           # Ideal gas constant [J/(mol K)]

# Atomic/Molecular Masses [kg]
amu = 1.66053906660e-27   # Atomic mass unit [kg]
M_Ar = 39.948 * amu       # Mass of Argon atom
M_O2 = 31.999 * amu       # Mass of O2 molecule
M_O = 15.999 * amu        # Mass of O atom

# Standard Conditions
T_gas_def = 300.0         # Default background gas temperature [K]
T_ion_def = 300.0         # Default ion temperature [K]
