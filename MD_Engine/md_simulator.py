# MD_Engine/md_simulator.py
import numpy as np

def calculate_o2_excitation_rate(Te_range, num_particles=100000):
    """
    Monte Carlo Collision (MCC) Simulator for Electron-O2 Excitation.
    
    This function simulates a 0D plasma electron ensemble to calculate the macroscopic
    reaction rate coefficient k(T_e) for O2(a1Delta_g) excitation.
    
    Process:
    1. For a given Electron Temperature (Te), sample `num_particles` electron energies
       from a Maxwellian distribution.
    2. Define a simple empirical cross-section for O2 -> O2* excitation.
    3. Calculate the collision frequency and integrate over the ensemble to find the
       average reaction rate coefficient.
       
    Args:
        Te_range (list or ndarray): Array of Electron Temperatures [eV] to evaluate.
        num_particles (int): Number of electron particles to simulate per Te point.
        
    Returns:
        tuple: (Te_array, k_array) containing evaluated temperatures and rate coefficients.
    """
    Te_array = np.array(Te_range)
    k_array = np.zeros_like(Te_array)
    
    # Fundamental constants
    m_e = 9.10938356e-31 # Electron mass [kg]
    e_charge = 1.602176634e-19 # Elementary charge [C]
    
    # O2 a1Delta_g generic threshold
    # Energy levels: ground = 0 eV, a1Delta_g = 0.98 eV
    E_thresh = 0.98 # eV
    
    # Simplified Cross Section formulation
    # Let's assume a step-like cross-section that linearly ramps up then decays,
    # approximating the resonance nature of molecular excitation.
    def cross_section(E):
        """ Returns cross section in m^2 for a given energy E in eV """
        sigma = np.zeros_like(E)
        # Resonance peak roughly around 2-5 eV, maxing at ~1e-21 m^2
        valid = E >= E_thresh
        sigma[valid] = 1e-21 * (E[valid] - E_thresh) / (3.0) * np.exp(-(E[valid] - E_thresh) / 2.0)
        return np.maximum(sigma, 0.0) # Ensure no negative areas

    for i, Te in enumerate(Te_array):
        # 1. Sample Electron Energies from a Maxwellian distribution
        # f(E) ~ sqrt(E) * exp(-E/Te)
        # Using a Gamma distribution (shape=1.5, scale=Te) to generate Maxwellian Energies in eV
        energies_eV = np.random.gamma(1.5, Te, size=num_particles)
        
        # Prevent division by zero or negative energies
        energies_eV = np.maximum(energies_eV, 1e-6)
        
        # 2. Calculate electron speed v [m/s]
        # E = 0.5 * m * v^2 -> v = sqrt(2 * E * e / m_e)
        speeds = np.sqrt(2 * energies_eV * e_charge / m_e)
        
        # 3. Get Cross section for each particle
        sigmas = cross_section(energies_eV)
        
        # 4. Reaction Rate R = sigma(v) * v for each particle
        rate_contributions = sigmas * speeds
        
        # 5. Macroscopic rate coefficient k is the ensemble average <sigma * v>
        k_avg = np.mean(rate_contributions)
        k_array[i] = k_avg
        
    return Te_array, k_array

if __name__ == "__main__":
    # Test run the simulator
    Te_test = np.linspace(0.1, 10.0, 20)
    te_arr, k_arr = calculate_o2_excitation_rate(Te_test, 500000)
    
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(te_arr, k_arr, 'o-', linewidth=2)
    plt.yscale('log')
    plt.xlabel('Electron Temperature (eV)')
    plt.ylabel('Rate Coefficient k (m^3/s)')
    plt.title('O2 Excitation Rate via MD/MCC')
    plt.grid(True)
    plt.show()
    print("MD Test calculation done.")
