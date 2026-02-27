import numpy as np
import pygad
from scipy.optimize import basinhopping, dual_annealing, differential_evolution, minimize, shgo

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives

def run_ga(n, s):
    """Wrapper for the PyGAD Genetic Algorithm."""
    num_params = len(config.PARAM_NAMES)
    ga_params = config.OPT_CFG.get('params', {}).get('ga_options', {'sol_per_pop': 20})
    sol_per_pop = ga_params.get('sol_per_pop', 20)
    
    # Manually create the initial population to avoid PyGAD errors
    initial_pop = np.random.uniform(low=0.0, high=1.0, size=(sol_per_pop, num_params))
    
    # Use budget 'n' for generations. Initial population (20) will be extra.
    num_generations = max(1, int(n / sol_per_pop))

    ga = pygad.GA(
        num_generations=num_generations,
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
    # Assume ~20 evals per hop for calculation, but do not enforce hard limit on local search
    n_hops = max(1, n // 20)
    
    # Critical Fix: Pass bounds to the local minimizer. 
    # Without this, the local search explores outside [0,1], hits the 1e6 penalty, 
    # sees a flat gradient, and terminates immediately, wasting the hop.
    minimizer_kwargs = {"method": "L-BFGS-B", "bounds": config.NORM_BOUNDS}
    
    res = basinhopping(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), niter=n_hops, 
                       T=config.OPT_CFG['params']['basinhopping']['T'],
                       stepsize=config.OPT_CFG['params']['basinhopping']['stepsize'], seed=s,
                       minimizer_kwargs=minimizer_kwargs)
    return res.fun

def run_dual_annealing(n, s):
    """Wrapper for the SciPy Dual Annealing algorithm."""
    res = dual_annealing(objectives.objective_core_logic, config.NORM_BOUNDS, maxfun=n,
                         initial_temp=config.OPT_CFG['params']['dual_annealing']['initial_temp'],
                         visit=config.OPT_CFG['params']['dual_annealing']['visit'],
                         accept=config.OPT_CFG['params']['dual_annealing']['accept'], seed=s)
    return res.fun

def run_diff_evol(n, s):
    """Wrapper for Differential Evolution with strict budget management."""
    dim = len(config.PARAM_NAMES)
    pop_mul = 15 # Standard multiplier
    
    # Use budget 'n' for evolution steps. Initialization (pop_mul * dim) will be extra.
    real_pop_size = pop_mul * dim
    max_iter = max(1, int(n / real_pop_size))
    
    return differential_evolution(objectives.objective_core_logic, config.NORM_BOUNDS, seed=s, 
                                  maxiter=max_iter, popsize=pop_mul).fun

def run_shgo(n, s):
    """Wrapper for SHGO with better budget control."""
    # SHGO's default 'simplicial' sampling can generate massive amounts of points 
    # in high dimensions (2^D). We switch to 'sobol' to strictly control sampling.
    
    # Use full budget 'n' for global sampling. Local searches will be extra.
    n_sampling = n
    
    res = shgo(objectives.objective_core_logic, config.NORM_BOUNDS, 
               n=n_sampling, 
               sampling_method='sobol') # Strict control over sampling count
    return res.fun

def run_hybrid_de(n, s):
    """Custom hybrid algorithm: Differential Evolution followed by L-BFGS-B."""
    # 1. Global Search (Differential Evolution)
    pop_size = 15 * len(config.PARAM_NAMES)
    target_de_evals = n # Use full budget for global search
    max_gen = max(0, (target_de_evals // pop_size) - 1)
    
    de_res = differential_evolution(objectives.objective_core_logic, config.NORM_BOUNDS, seed=s, 
                                    maxiter=max_gen, polish=False)
    
    # 2. Local Search (L-BFGS-B)
    if de_res.x is not None:
        res = minimize(objectives.objective_core_logic, de_res.x, method='L-BFGS-B', 
                       bounds=config.NORM_BOUNDS)
        return res.fun
    else:
        return de_res.fun

def run_direct(n, s):
    """Wrapper for DIRECT algorithm."""
    # Import inside function to match the pattern of optional dependencies
    from scipy.optimize import direct
    
    # Default to False (original DIRECT) for better global exploration
    params = config.OPT_CFG.get('params', {}).get('direct', {'locally_biased': False})
    is_locally_biased = params.get('locally_biased', False)
    
    res = direct(objectives.objective_core_logic, config.NORM_BOUNDS, maxfun=n, 
                 locally_biased=is_locally_biased)
    return res.fun

def run_bayesian_opt(n, s, estimator='GP'):
    """Wrapper for scikit-optimize's Bayesian Optimization."""
    # Import inside function to match the pattern of optional dependencies
    from skopt import gp_minimize, forest_minimize, gbrt_minimize
    from skopt.space import Real

    params = config.OPT_CFG.get('params', {}).get('bayesian_opt', {'initial_points_pct': 0.2})
    initial_points_pct = params.get('initial_points_pct', 0.2)
    n_initial = max(1, int(n * initial_points_pct)) # Calculate as percentage of budget 'n'
    
    func = objectives.objective_core_logic
    dims = [Real(0, 1)] * len(config.PARAM_NAMES)

    if estimator == 'RF':
        res = forest_minimize(func, dims, n_calls=n, n_initial_points=n_initial, base_estimator='RF', random_state=s, acq_func="EI")
    elif estimator == 'ET':
        res = forest_minimize(func, dims, n_calls=n, n_initial_points=n_initial, base_estimator='ET', random_state=s, acq_func="EI")
    elif estimator == 'GBRT':
        res = gbrt_minimize(func, dims, n_calls=n, n_initial_points=n_initial, random_state=s, acq_func="EI")
    else:
        res = gp_minimize(func, dims, n_calls=n, n_initial_points=n_initial, acq_func="EI", random_state=s)
        
    return res.fun

def run_cmaes(n, s):
    """Wrapper for CMA-ES with adjusted tolerances."""
    import cma
    
    cma_params = config.OPT_CFG.get('params', {}).get('cma_es', {'tolfun': 1e-11, 'tolx': 1e-11})
    # Lower tolerances to prevent early convergence stopping
    opts = {
        'maxfevals': n,
        'seed': s,
        'verb_disp': 0,
        'tolfun': cma_params.get('tolfun', 1e-11),
        'tolx': cma_params.get('tolx', 1e-11)
    }
    res = cma.fmin(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), config.OPT_CFG['cma_sigma0'], options=opts)
    return res[1]

def get_optimizer_mapping():
    """
    Returns a dictionary mapping algorithm IDs to their respective functions.
    This centralizes the setup for all optimizers.
    """
    # These are imported here to keep them optional dependencies
    import pyswarms as ps
    from scipy.optimize import direct

    mapping = {
        '1': ('Bayesian-GP',  lambda n, s: run_bayesian_opt(n, s, 'GP')),
        '2': ('SHGO',         run_shgo),
        '3': ('Diff-Evol',    run_diff_evol),
        '4': ('CMA-ES',       run_cmaes),
        '5': ('GA (PyGAD)',   run_ga),
        '6': ('PSO',          lambda n, s: ps.single.GlobalBestPSO(n_particles=config.OPT_CFG['pso_options']['n_particles'], dimensions=len(config.PARAM_NAMES), options=config.OPT_CFG['pso_options'], bounds=(np.zeros(len(config.PARAM_NAMES)), np.ones(len(config.PARAM_NAMES)))).optimize(lambda X: np.array([objectives.objective_core_logic(x) for x in X]), iters=n//config.OPT_CFG['pso_options']['n_particles'], verbose=False)[0]),
        '7': ('Dual-Anneal',  run_dual_annealing),
        '8': ('Basin-Hop',    run_basinhopping),
        '9': ('DIRECT',       run_direct),
        '10':('Hybrid-DE',    run_hybrid_de),
        '11':('Bayesian-RF',  lambda n, s: run_bayesian_opt(n, s, 'RF')),
        '12':('Bayesian-ET',  lambda n, s: run_bayesian_opt(n, s, 'ET'))
    }
    return mapping