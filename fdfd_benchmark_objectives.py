import os
from multiprocessing import Pool

import numpy as np
import fdfd_benchmark_config as config
import fdfd_benchmark_simulation as simulation

# --- State variables for optimization history ---
convergence_history = []
fom_history = []
gamma_history = []
lp_history = []
x_history = []


def _limit_blas_threads():
    """Pool worker initializer: pin each worker to a single BLAS thread so
    concurrent FDFD solves don't oversubscribe CPU cores."""
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'


def _standard_core(x_norm):
    """
    Pure cost computation for the standard objective (no history side effects).
    A high-quality, valid solution will typically have a NEGATIVE cost.
    An invalid solution will have a large POSITIVE cost.
    """
    # 1. Enforce Bounds
    if np.any(np.array(x_norm) < 0) or np.any(np.array(x_norm) > 1):
        return 1e6, 0.0, 0.0, 0.0

    fom_val = 0.0
    gamma = 0.0
    prop_dist = 0.0

    try:
        s, radii = simulation.get_solver_instance(x_norm)
        if s is None: return 1e6, 0.0, 0.0, 0.0
        s.solve()
        conf, p_metric, is_valid, best_mode = simulation.calculate_power_confinement(s, *radii)

        weights = config.OPT_CFG['weights']

        cost = (weights['W_L'] * np.imag(s.neff_q[best_mode]) * 1e4) - (weights['W_P'] * p_metric)

        # Smooth penalty for low-confinement modes (see calc_confinement_penalty)
        cost += simulation.calc_confinement_penalty(conf)

        cost = 1e6 if np.isnan(cost) else cost

        # Calculate FOM for tracking (Gamma * L_prop)
        neff_imag = np.abs(np.imag(s.neff_q[best_mode]))
        prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * neff_imag) if neff_imag > 1e-12 else 0.0
        gamma = simulation.calculate_gamma_vectorial(s, best_mode, radii, config.SIM_CFG['wavelength'])
        fom_val = gamma * prop_dist

    except:
        cost = 1e6
        fom_val = 0.0
        gamma = 0.0
        prop_dist = 0.0

    return cost, fom_val, gamma, prop_dist


def _nonlinear_core(x_norm):
    """
    Pure cost computation for the nonlinear objective (no history side effects),
    maximizing propagation length and nonlinear coefficient.

    RELATION TO FOM:
    The cost function is designed to maximize the Figure of Merit (FOM = Gamma * L_prop).
    Cost = - (w_p * log10(L_prop) + w_g * log10(Gamma))

    If w_p == w_g, minimizing Cost is equivalent to maximizing log10(FOM).
    """
    # 1. Enforce Bounds
    if np.any(np.array(x_norm) < 0) or np.any(np.array(x_norm) > 1):
        return 1e6, 0.0, 0.0, 0.0

    fom_val = 0.0
    gamma = 0.0
    prop_dist = 0.0

    try:
        s, radii = simulation.get_solver_instance(x_norm)
        if s is None: return 1e6, 0.0, 0.0, 0.0
        s.solve()
        # Reuse confinement logic to find the best mode and check validity
        conf, _metric, is_valid, best_mode = simulation.calculate_power_confinement(s, *radii)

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

        # Smooth penalty for low-confinement modes (see calc_confinement_penalty)
        cost += simulation.calc_confinement_penalty(conf)

        cost = 1e6 if np.isnan(cost) else cost

        fom_val = gamma * prop_dist

    except:
        cost = 1e6
        fom_val = 0.0
        gamma = 0.0
        prop_dist = 0.0

    return cost, fom_val, gamma, prop_dist


def _evaluate_pure(x_norm):
    """
    Dispatches to the correct core logic based on config, with no history
    side effects. Defined at module level so it can be pickled and executed
    in a worker process by evaluate_batch().
    """
    mode = config.OPT_CFG.get('objective_mode', 'core')
    if mode == 'nonlinear':
        return _nonlinear_core(x_norm)
    else:
        return _standard_core(x_norm)


def objective_standard_logic(x_norm):
    """
    Calculates the objective cost (to be minimized) for the standard case.
    A high-quality, valid solution will typically have a NEGATIVE cost.
    An invalid solution will have a large POSITIVE cost.
    """
    cost, fom_val, gamma_val, lp_val = _standard_core(x_norm)
    convergence_history.append(cost)
    fom_history.append(fom_val)
    gamma_history.append(gamma_val)
    lp_history.append(lp_val)
    x_history.append([float(v) for v in x_norm])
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
    cost, fom_val, gamma_val, lp_val = _nonlinear_core(x_norm)
    convergence_history.append(cost)
    fom_history.append(fom_val)
    gamma_history.append(gamma_val)
    lp_history.append(lp_val)
    x_history.append([float(v) for v in x_norm])
    return cost

def objective_core_logic(x_norm):
    """
    Core objective function that dispatches to the correct logic based on config.
    """
    mode = config.OPT_CFG.get('objective_mode', 'core')
    if mode == 'nonlinear':
        return objective_nonlinear_logic(x_norm)
    else:
        return objective_standard_logic(x_norm)


def evaluate_batch(X, pool=None):
    """
    Evaluates a batch of normalized parameter vectors in parallel worker
    processes -- each FDFD solve is independent and CPU-bound, so this
    lets population-based optimizers (PSO, differential evolution) fan
    their per-generation evaluations out across cores.

    History bookkeeping (convergence_history/fom_history/x_history/...) is
    recorded here in the calling process after workers return, mirroring
    what objective_core_logic does for a single serial call -- worker-side
    appends to those globals wouldn't be visible to the caller.

    Pass an existing `pool` to reuse it across many batches (e.g. across
    optimizer generations) and avoid repeated process-pool startup cost.
    """
    X = np.asarray(X)
    owns_pool = pool is None
    if owns_pool:
        pool = Pool(processes=min(os.cpu_count() or 1, len(X)), initializer=_limit_blas_threads)
    try:
        results = pool.map(_evaluate_pure, list(X))
    finally:
        if owns_pool:
            pool.close()
            pool.join()

    costs = np.empty(len(results))
    for i, (cost, fom_val, gamma_val, lp_val) in enumerate(results):
        convergence_history.append(cost)
        fom_history.append(fom_val)
        gamma_history.append(gamma_val)
        lp_history.append(lp_val)
        x_history.append([float(v) for v in X[i]])
        costs[i] = cost
    return costs
