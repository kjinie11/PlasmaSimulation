# reactor.py
# Plasma Reactor Geometry and Operational Parameters
import numpy as np
import constants as const

class Reactor:
    def __init__(self, radius, length, pressure, flow_rate_sccm, power):
        """
        Initialize the cylindrical reactor.
        
        Args:
            radius (float): Chamber radius in [m]
            length (float): Chamber length in [m]
            pressure (float): Operating pressure in [mTorr]
            flow_rate_sccm (float): Total inlet flow rate in [sccm]
            power (float): Absorbed power in [W]
        """
        self.radius = radius
        self.length = length
        
        # Dimensions and Geometry
        self.V = np.pi * self.radius**2 * self.length  # Volume [m^3]
        self.A = 2 * np.pi * self.radius**2 + 2 * np.pi * self.radius * self.length # Surface Area [m^2]
        self.d_eff = 0.5 * self.length * self.radius / (self.radius + self.length) # Effective diffusion length roughly
        
        # Operational parameters
        self.pressure_mtorr = pressure
        self.pressure_pa = pressure * 0.133322 # [Pa]
        self.power = power # [W]
        
        # Gas properties (assuming T_gas = 300K initially)
        self.T_gas = const.T_gas_def
        self.n_g = self.pressure_pa / (const.k_b * self.T_gas) # Initial neutral density [m^-3]
        
        # Residence time setup (pump down)
        # 1 sccm = 4.48e17 molecules/s
        self.flow_rate = flow_rate_sccm * 4.47796e17 # Convert sccm to [s^-1] (particles per second)
        
        # Pumping time constant estimation
        if self.flow_rate > 0:
            self.tau_pump = (self.n_g * self.V) / self.flow_rate
        else:
            self.tau_pump = 1.0 # default 1 sec if no flow
            
    def update_pressure(self, n_total):
        """Update pressure based on total neutral density"""
        self.pressure_pa = n_total * const.k_b * self.T_gas
        self.pressure_mtorr = self.pressure_pa / 0.133322
        
    def get_h_factors(self, lambda_i, R_c, L_c):
        """Calculate approximate heuristic sheath edge density ratios h_R, h_L"""
        # simplified Godyak factors
        h_L = 0.86 * (3.0 + L_c / (2.0 * lambda_i))**-0.5
        h_R = 0.8 * (4.0 + R_c / lambda_i)**-0.5
        return h_L, h_R
