import numpy as np
import pygad
from scipy.optimize import basinhopping, dual_annealing, differential_evolution, minimize

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives

def run_ga(n, s):
    """Wrapper for the PyGAD Genetic Algorithm."""
    num_params = len(config.PARAM_NAMES)
    sol_per_pop = 20
    
    # Manually create the initial population to avoid PyGAD errors
    initial_pop = np.random.uniform(low=0.0, high=1.0, size=(sol_per_pop, num_params))
    
    ga = pygad.GA(
        num_generations=max(1, int(np.ceil(n/sol_per_pop))),
        num_parents_mating=5,
        initial_population=initial_pop,
        # PyGAD maximizes, so we negate our minimization objective
        fitness_func=lambda g, sol, idx: -1.0 * objectives.objective_core_logic(sol),
        gene_space=[{'low':0, 'high':1}]*num_params,
        random_seed=s
    )
    ga.run()
    # Return the original cost (negate the fitness)
    return -1.0 * ga.best_solution()[1]

def run_basinhopping(n, s):
    """Wrapper for the SciPy Basin-Hopping algorithm."""
    local_max = 20 # Max evals for local minimizer
    n_hops = max(1, n // local_max)
    res = basinhopping(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), niter=n_hops, 
                       T=config.OPT_CFG['params']['basinhopping']['T'],
                       stepsize=config.OPT_CFG['params']['basinhopping']['stepsize'], seed=s,
                       minimizer_kwargs={'method': 'L-BFGS-B', 'options': {'maxfun': local_max}})
    return res.fun

def run_dual_annealing(n, s):
    """Wrapper for the SciPy Dual Annealing algorithm."""
    res = dual_annealing(objectives.objective_core_logic, config.NORM_BOUNDS, maxfun=n,
                         initial_temp=config.OPT_CFG['params']['dual_annealing']['initial_temp'],
                         visit=config.OPT_CFG['params']['dual_annealing']['visit'],
                         accept=config.OPT_CFG['params']['dual_annealing']['accept'], seed=s)
    return res.fun

def run_hybrid_de(n, s):
    """Custom hybrid algorithm: Differential Evolution followed by L-BFGS-B."""
    # 1. Global Search (Differential Evolution)
    pop_size = 15 * len(config.PARAM_NAMES)
    target_de_evals = int(n * 0.7) # 70% budget for global search
    max_gen = max(0, (target_de_evals // pop_size) - 1)
    
    de_res = differential_evolution(objectives.objective_core_logic, config.NORM_BOUNDS, seed=s, 
                                    maxiter=max_gen, polish=False)
    
    # 2. Local Search (L-BFGS-B)
    remaining_evals = n - de_res.nfev
    
    if remaining_evals > 0 and de_res.x is not None:
        res = minimize(objectives.objective_core_logic, de_res.x, method='L-BFGS-B', 
                       bounds=config.NORM_BOUNDS, options={'maxfun': remaining_evals})
        return res.fun
    else:
        return de_res.fun

def get_optimizer_mapping():
    """
    Returns a dictionary mapping algorithm IDs to their respective functions.
    This centralizes the setup for all optimizers.
    """
    # These are imported here to keep them optional dependencies
    import cma
    # import pyswarms as ps
    from scipy.optimize import shgo, direct
    from skopt import gp_minimize
    from skopt.space import Real

    mapping = {
        '1': ('Bayesian-Opt', lambda n, s: gp_minimize(objectives.objective_core_logic, [Real(0,1)]*len(config.PARAM_NAMES), n_calls=n, n_initial_points=40, acq_func="EI", random_state=s).fun),
        '2': ('SHGO',         lambda n, s: shgo(objectives.objective_core_logic, config.NORM_BOUNDS, n=n//5, options={'maxfev':n}).fun),
        '3': ('Diff-Evol',    lambda n, s: differential_evolution(objectives.objective_core_logic, config.NORM_BOUNDS, seed=s, maxiter=max(1, int(np.ceil(n / (15 * len(config.PARAM_NAMES)))))).fun),
        '4': ('CMA-ES',       lambda n, s: cma.fmin(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), config.OPT_CFG['cma_sigma0'], options={'maxfevals':n, 'seed':s, 'verb_disp':0})[1]),
        '5': ('GA (PyGAD)',   run_ga),
        '6': ('PSO',          lambda n, s: ps.single.GlobalBestPSO(n_particles=20, dimensions=len(config.PARAM_NAMES), options=config.OPT_CFG['pso_options'], bounds=(np.zeros(len(config.PARAM_NAMES)), np.ones(len(config.PARAM_NAMES)))).optimize(lambda X: np.array([objectives.objective_core_logic(x) for x in X]), iters=n//20, verbose=False)[0]),
        '7': ('Dual-Anneal',  run_dual_annealing),
        '8': ('Basin-Hop',    run_basinhopping),
        '9': ('DIRECT',       lambda n, s: direct(objectives.objective_core_logic, config.NORM_BOUNDS, maxfun=n).fun),
        '10':('Hybrid-DE',    run_hybrid_de)
    }
    return mapping