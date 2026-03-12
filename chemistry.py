# chemistry.py
# Reaction Rate Mechanisms for Ar/O2 Plasma

import numpy as np

class Reaction:
    def __init__(self, name, reactants, products, rate_type, params, is_elastic=False, eth=0.0):
        """
        Definition of a single plasma volumetric reaction.
        
        Args:
            name (str): Label for the reaction
            reactants (list of str): List of reactant species names
            products (list of str): List of product species names
            rate_type (str): Type of rate expression ('arrhenius', 'modified_arrhenius', 'constant', 'custom')
            params (dict): Dictionary of parameters like A, b, Ea
            is_elastic (bool): Flag if the collision is elastic momentum transfer
            eth (float): Threshold energy (or absolute energy loss) for this reaction [eV]
        """
        self.name = name
        self.reactants = reactants
        self.products = products
        self.rate_type = rate_type
        self.params = params  # e.g., {'A': 1e-15, 'b': 0, 'Ea': 10.0}
        self.is_elastic = is_elastic
        self.eth = eth
        
    def get_rate(self, Te):
        """Calculate the rate coefficient at a given electron temperature."""
        if self.rate_type == 'arrhenius':
            return arrhenius(self.params['A'], self.params['Ea'], Te)
        elif self.rate_type == 'modified_arrhenius':
            return modified_arrhenius(self.params['A'], self.params['b'], self.params['Ea'], Te)
        elif self.rate_type == 'constant':
            return self.params['A']
        elif self.rate_type == 'custom':
            # E.g., for very complex empirical fits like Ar Elastic
            Te_safe = np.maximum(Te, 1e-4) # Prevent domain errors
            # 2.336e-14 * Te**1.609 * np.exp(0.0618 * (np.log(Te))**2 - 0.1171 * (np.log(Te))**3)
            logTe = np.log(Te_safe)
            return 2.336e-14 * (Te_safe**1.609) * np.exp(0.0618 * (logTe**2) - 0.1171 * (logTe**3))
        elif self.rate_type == 'md_lookup':
            # expects params to have 'Te_array' and 'k_array'
            return np.interp(Te, self.params['Te_array'], self.params['k_array'])
        else:
            raise ValueError(f"Unknown rate type: {self.rate_type}")

def arrhenius(A, Ea, Te):
    """
    Standard Arrhenius formula: k(Te) = A * np.exp(-Ea / Te)
    Note: Te in [eV] so we don't multiply by kb
    A should be in m^3/s or m^6/s
    """
    return A * np.exp(-Ea / Te)

def modified_arrhenius(A, b, Ea, Te):
    """
    Modified Arrhenius: k(Te) = A * (Te**b) * np.exp(-Ea / Te)
    """
    Te_safe = np.maximum(Te, 1e-4)
    return A * (Te_safe**b) * np.exp(-Ea / Te_safe)

class ChemistryModel:
    def __init__(self, load_defaults=True):
        self.reactions = []
        if load_defaults:
            self._build_database()
        
    def add_reaction(self, name, reactants, products, rate_type, params, is_elastic=False, eth=0.0):
        self.reactions.append(Reaction(name, reactants, products, rate_type, params, is_elastic, eth))
        
    def _build_database(self):
        """
        Builds the Ar/O2 reaction database with parameterized constants.
        """
        # ==========================================
        # Ar Reactions
        # ==========================================
        # Ar Elastic (Custom empirical fitting)
        self.add_reaction("Ar_Elastic", ["e", "Ar"], ["e", "Ar"],
                          rate_type="custom", params={},
                          is_elastic=True, eth=0.0)
        
        # Ar Excitation
        self.add_reaction("Ar_Excitation", ["e", "Ar"], ["e", "Ar*"],
                          rate_type="arrhenius", params={'A': 2.45e-14, 'Ea': 11.55, 'b': 0.0},
                          is_elastic=False, eth=11.55)
                          
        # Ar Direct Ionization
        self.add_reaction("Ar_Ionization", ["e", "Ar"], ["e", "e", "Ar+"],
                           rate_type="modified_arrhenius", params={'A': 2.34e-14, 'b': 0.59, 'Ea': 15.76},
                           is_elastic=False, eth=15.76)
                           
        # Ar Stepwise Ionization
        self.add_reaction("Ar_Stepwise_Ion", ["e", "Ar*"], ["e", "e", "Ar+"],
                           rate_type="modified_arrhenius", params={'A': 6.8e-15, 'b': 0.67, 'Ea': 4.21},
                           is_elastic=False, eth=4.21)

        # Ar Penning Ionization
        self.add_reaction("Ar_Penning_Ion", ["Ar*", "Ar*"], ["e", "Ar+", "Ar"],
                           rate_type="constant", params={'A': 1.2e-15, 'b': 0.0, 'Ea': 0.0},
                           is_elastic=False, eth=0.0)

        # ==========================================
        # Oxygen (O2) Reactions
        # ==========================================
        # O2 Elastic
        self.add_reaction("O2_Elastic", ["e", "O2"], ["e", "O2"],
                          rate_type="modified_arrhenius", params={'A': 2.5e-14, 'b': 0.5, 'Ea': 0.0},
                          is_elastic=True, eth=0.0)
                          
        # O2 Vibrational Excitation
        self.add_reaction("O2_Vibration", ["e", "O2"], ["e", "O2"],
                          rate_type="arrhenius", params={'A': 8.0e-15, 'Ea': 0.3, 'b': 0.0},
                          is_elastic=False, eth=0.3)
                          
        # O2 Electronic Excitation (a1D_g) - Placeholder to be hit by MD overriding
        self.add_reaction("O2_Excitation", ["e", "O2"], ["e", "O2*"],
                          rate_type="arrhenius", params={'A': 1.5e-15, 'Ea': 0.98, 'b': 0.0},
                          is_elastic=False, eth=0.98)
                          
        # O2* Quenching by Electron Returns to Ground
        self.add_reaction("O2_Star_Quench_e", ["e", "O2*"], ["e", "O2"],
                          rate_type="arrhenius", params={'A': 1.0e-15, 'Ea': 0.0, 'b': 0.0},
                          is_elastic=False, eth=-0.98) # It gives energy back, technically

        # O2* Stepwise Ionization
        self.add_reaction("O2_Star_Ionization", ["e", "O2*"], ["e", "e", "O2+"],
                           rate_type="modified_arrhenius", params={'A': 5.0e-15, 'b': 0.5, 'Ea': 11.08},
                           is_elastic=False, eth=11.08)
                          
        # O2 Ionization
        self.add_reaction("O2_Ionization", ["e", "O2"], ["e", "e", "O2+"],
                           rate_type="modified_arrhenius", params={'A': 9.0e-16, 'b': 0.5, 'Ea': 12.06},
                           is_elastic=False, eth=12.06)
                           
        # O2 Dissociation
        self.add_reaction("O2_Dissociation", ["e", "O2"], ["e", "O", "O"],
                           rate_type="arrhenius", params={'A': 4.2e-15, 'Ea': 5.6, 'b': 0.0},
                           is_elastic=False, eth=5.6)
                           
        # O2 Dissociative Attachment
        self.add_reaction("O2_Attachment", ["e", "O2"], ["O-", "O"],
                           rate_type="modified_arrhenius", params={'A': 1.2e-16, 'b': -0.5, 'Ea': 4.7},
                           is_elastic=False, eth=4.7)
                           
        # ==========================================
        # Heavy Particle Reactions
        # ==========================================
        self.add_reaction("O2_Ion_Recomb", ["O-", "O2+"], ["O", "O2"],
                           rate_type="constant", params={'A': 1.0e-13, 'b': 0.0, 'Ea': 0.0},
                           is_elastic=False, eth=0.0)
                           
        self.add_reaction("Ar_O_Ion_Recomb", ["O-", "Ar+"], ["O", "Ar"],
                           rate_type="constant", params={'A': 1.0e-13, 'b': 0.0, 'Ea': 0.0},
                           is_elastic=False, eth=0.0)
                           
        self.add_reaction("O2_Dissoc_Recomb", ["e", "O2+"], ["O", "O"],
                           rate_type="modified_arrhenius", params={'A': 2.0e-13 * (0.026)**0.5, 'b': -0.5, 'Ea': 0.0},
                           is_elastic=False, eth=0.0)

