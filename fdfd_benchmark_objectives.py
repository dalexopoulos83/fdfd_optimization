import numpy as np
import fdfd_benchmark_config as config
import fdfd_benchmark_simulation as simulation

# --- State variables for optimization history ---
history_dict = {} 
convergence_history = []
fom_history = []

class BudgetExceededError(Exception):
    """Custom exception to signal that the evaluation budget has been exceeded by the tolerance."""
    pass


def objective_standard_logic(x_norm):
    """
    Calculates the objective cost (to be minimized) for the standard case.
    A high-quality, valid solution will typically have a NEGATIVE cost.
    An invalid solution will have a large POSITIVE cost.
    """
    # 1. Enforce Bounds
    if np.any(np.array(x_norm) < 0) or np.any(np.array(x_norm) > 1):
        return 1e6
    
    fom_val = 0.0

    s, radii = simulation.get_solver_instance(x_norm)
    if s is None: return 1e6
    
    try:
        s.solve()
        conf, p_metric, is_valid, best_mode = simulation.calculate_power_confinement(s, *radii)
        
        weights = config.OPT_CFG['weights']
        
        cost = (weights['W_L'] * np.imag(s.neff_q[best_mode]) * 1e4) - (weights['W_P'] * p_metric)
        
        # HARD PENALTY for invalid modes
        if not is_valid:
            cost += 2000.0
            
        cost = 1e6 if np.isnan(cost) else cost
        
        # Calculate FOM for tracking (Gamma * L_prop)
        neff_imag = np.abs(np.imag(s.neff_q[best_mode]))
        prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * neff_imag) if neff_imag > 1e-12 else 0.0
        gamma = simulation.calculate_gamma_vectorial(s, best_mode, radii, config.SIM_CFG['wavelength'])
        fom_val = gamma * prop_dist
        
    except:
        cost = 1e6
        fom_val = 0.0
        
    # Store history regardless of success
    history_dict[cost] = x_norm
    convergence_history.append(cost)
    fom_history.append(fom_val)
    return cost

def objective_nonlinear_logic(x_norm):
    """
    Calculates the objective cost for the nonlinear case (maximizing propagation
    length and nonlinear coefficient).
    
    RELATION TO FOM:
    The cost function is designed to maximize the Figure of Merit (FOM = Gamma * L_prop).
    Cost = - (w_p * log10(L_prop) + w_g * log10(Gamma))
    
    If w_p == w_g, minimizing Cost is equivalent to maximizing log10(FOM).
    """
    # 1. Enforce Bounds
    if np.any(np.array(x_norm) < 0) or np.any(np.array(x_norm) > 1):
        return 1e6
        
    fom_val = 0.0

    s, radii = simulation.get_solver_instance(x_norm)
    if s is None: return 1e6
    
    try:
        s.solve()
        # Reuse confinement logic to find the best mode and check validity
        _conf, _metric, is_valid, best_mode = simulation.calculate_power_confinement(s, *radii)
        
        # Calculate Physics Metrics
        neff_imag = np.abs(np.imag(s.neff_q[best_mode]))
        prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * neff_imag) if neff_imag > 1e-12 else 0.0
        
        gamma = simulation.calculate_gamma_vectorial(s, best_mode, radii, config.SIM_CFG['wavelength'])
        
        # Weights
        weights = config.OPT_CFG.get('weights_nonlinear', {'W_Prop': 0.5, 'W_Gamma': 0.5})
        w_p = weights.get('W_Prop', 0.5)
        w_g = weights.get('W_Gamma', 0.5)
        
        # Epsilon for numerical stability in log calculation
        LOG_EPSILON = 1e-2
        
        # Cost Calculation (Logarithmic to balance scales)
        # Maximize L and Gamma => Minimize - (w_p * log(L) + w_g * log(Gamma))
        score_p = np.log10(prop_dist + LOG_EPSILON)
        score_g = np.log10(gamma + LOG_EPSILON)
        cost = -1.0 * (w_p * score_p + w_g * score_g)
        
        # Penalty for invalid modes
        if not is_valid:
             cost += 2000.0
             
        cost = 1e6 if np.isnan(cost) else cost
        
        fom_val = gamma * prop_dist
        
    except:
        cost = 1e6
        fom_val = 0.0
        
    # Store history regardless of success
    history_dict[cost] = x_norm
    convergence_history.append(cost)
    fom_history.append(fom_val)
    return cost

def objective_core_logic(x_norm):
    """
    Core objective function that dispatches to the correct logic based on config.
    Also enforces the evaluation budget.
    """
    budget = config.OPT_CFG['n_evals']
    # Hard stop if budget is exceeded by more than 10%
    if len(convergence_history) >= budget * 1.1:
        raise BudgetExceededError(f"budget {budget} exceeded by more than 10%")

    # Soft stop (high cost) for evaluations within the 10% tolerance window
    if len(convergence_history) >= budget:
        cost = 1e7
        if cost not in history_dict:
            history_dict[cost] = x_norm
        convergence_history.append(cost)
        fom_history.append(0.0)
        return cost

    mode = config.OPT_CFG.get('objective_mode', 'core')
    if mode == 'nonlinear':
        return objective_nonlinear_logic(x_norm)
    else:
        return objective_standard_logic(x_norm)