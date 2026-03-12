# global_model.py
import numpy as np
from scipy.integrate import solve_ivp
import constants as const

class GlobalModel:
    def __init__(self, reactor, chemistry, species_list):
        self.reactor = reactor
        self.chem = chemistry
        self.species = species_list
        self.idx = {sp: i for i, sp in enumerate(self.species)}
        self.Te_idx = len(self.species) # Te is the last element
        
        # Masses for Bohm velocity calculations
        self.masses = {
            "Ar+": const.M_Ar,
            "O2+": const.M_O2,
            "O+": const.M_O,
            "Ar": const.M_Ar,
            "O2": const.M_O2,
            "O": const.M_O
        }
        
    def _bohm_velocity(self, Te, mass):
        """Bohm velocity in m/s. Te must be in eV."""
        Te_J = Te * const.e # Convert eV to Joules
        return np.sqrt(Te_J / mass)
        
    def derivatives(self, t, y):
        # Extract densities and Te
        densities = y[:-1]
        Te = y[-1]
        
        # Prevent negative densities or temperatures numerically
        densities = np.maximum(densities, 1e5)
        Te = max(Te, 0.01)
        
        # Calculate rates for all reactions
        rates = [rxn.get_rate(Te) for rxn in self.chem.reactions]
        
        # Initialize derivative arrays
        dn_dt = np.zeros(len(self.species))
        
        # Calculate Source/Sink terms from Volume Reactions
        P_coll = 0.0 # Collisional power loss [W/m^3]
        
        for i, rxn in enumerate(self.chem.reactions):
            # Calculate reaction rate: R = k * n1 * n2 ...
            R = rates[i]
            for reactant in rxn.reactants:
                R *= densities[self.idx[reactant]]
                
            # Update species derivatives
            for reactant in rxn.reactants:
                dn_dt[self.idx[reactant]] -= R
            for product in rxn.products:
                dn_dt[self.idx[product]] += R
                
            # Energy Loss
            if "e" in rxn.reactants: # Electron collision
                if rxn.eth > 0.0:
                    P_coll += rxn.eth * const.e * R # [W/m^3]
                elif rxn.is_elastic:
                    P_coll += (2 * const.m_e / const.M_Ar) * R * (3/2) * (Te - const.T_gas_def / 11604) * const.e

        # Wall Losses and Pumping
        A_V = self.reactor.A / self.reactor.V
        P_wall = 0.0
        
        # Pumping for neutrals and metastable wall de-excitation
        for sp in self.species:
            if not sp.endswith("+") and not sp.endswith("-") and sp != "e":
                if sp == "O2*" or sp == "Ar*":
                    # Metastables diffuse to wall and de-excite (simplified D / Lambda^2 loss)
                    # roughly assigning a fixed time constant or probability
                    tau_wall_meta = 1e-3 # ~1 ms metastable wall loss time
                    dn_dt[self.idx[sp]] -= densities[self.idx[sp]] / tau_wall_meta
                    # Returns as ground state neutral
                    ground_sp = sp[:-1]
                    if ground_sp in self.idx:
                        dn_dt[self.idx[ground_sp]] += densities[self.idx[sp]] / tau_wall_meta
                        
                else:
                    # Ground State Neutrals are pumped out
                    dn_dt[self.idx[sp]] -= densities[self.idx[sp]] / self.reactor.tau_pump
        
        # Flow in (Assume pure Ar/O2 mixture flow, simplified here, just maintain pressure essentially or add source)
        # We will add source term for Ar and O2 based on total flow rate
        # Let's say 50% Ar, 50% O2 for the inflow
        flow_Ar = 0.5 * self.reactor.flow_rate / self.reactor.V
        flow_O2 = 0.5 * self.reactor.flow_rate / self.reactor.V
        if "Ar" in self.idx: dn_dt[self.idx["Ar"]] += flow_Ar
        if "O2" in self.idx: dn_dt[self.idx["O2"]] += flow_O2
                
        # Positive Ion wall loss (simplified Bohm velocity and heuristic sheath edges)
        gamma_e = 0.0 # Electron wall flux
        for sp in self.species:
            if sp.endswith("+"):
                # Mean free path approx
                lambda_i = 1.0 / (3.3e-19 * np.sum(densities)) # rough cross section estimate
                h_L, h_R = self.reactor.get_h_factors(lambda_i, self.reactor.radius, self.reactor.length)
                
                u_B = self._bohm_velocity(Te, self.masses.get(sp, const.M_Ar))
                
                Gamma_i = 0.5 * densities[self.idx[sp]] * u_B * (h_L + h_R) # simplified flux
                dn_dt[self.idx[sp]] -= Gamma_i * A_V
                
                # Neutral return from wall recombination (e.g., Ar+ hits wall -> Ar returns)
                neutral_sp = sp[:-1]
                if neutral_sp in self.idx:
                    dn_dt[self.idx[neutral_sp]] += Gamma_i * A_V
                    
                gamma_e += Gamma_i # Ambipolar assumption: Gamma_e = sum(Gamma_i)
        
        # Note: We omit negative ion wall loss as they are usually confined by the sheath
        
        # Electron particle balance (Ambipolar)
        dn_dt[self.idx["e"]] -= gamma_e * A_V
        
        # Electron energy balance
        # d/dt (3/2 ne e Te) = P_abs/V - P_coll - P_wall
        # 3/2 e (ne dTe/dt + Te dne/dt) = ...
        
        P_abs_V = self.reactor.power / self.reactor.V
        
        # Wall Energy Loss per electron approx: e_w = 2Te + Vs, where Vs ~ 0.5 * Te * ln(Mi / 2pi me)
        # using Ar mass for average
        V_s = 0.5 * Te * np.log(const.M_Ar / (2 * np.pi * const.m_e))
        e_wall = 2 * Te + V_s
        P_wall = gamma_e * A_V * e_wall * const.e
        
        # dTe/dt
        ne = densities[self.idx["e"]]
        dTe_dt = (2 / (3 * ne * const.e)) * (P_abs_V - P_coll - P_wall) - (Te / ne) * dn_dt[self.idx["e"]]
        
        # Return derivatives
        return np.append(dn_dt, dTe_dt)

    def solve(self, t_span, y0):
        print("Starting ODE Integration...")
        solution = solve_ivp(self.derivatives, t_span, y0, method='Radau', rtol=1e-5, atol=1e-8)
        print("Integration Complete.")
        return solution

    def solve_step_by_step(self, t_span, y0):
        """
        Yields (t, y) at each intermediate solver step, 
        suitable for real-time updating in a GUI.
        """
        from scipy.integrate import Radau
        solver = Radau(self.derivatives, t_span[0], y0, t_span[1], rtol=1e-5, atol=1e-8)
        
        # Yield initial state
        yield solver.t, solver.y
        
        while solver.status == "running":
            solver.step()
            yield solver.t, solver.y
