import numpy as np
import pygad
from scipy.optimize import basinhopping, dual_annealing, differential_evolution, minimize, shgo

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives

def run_ga(n, s):
    """Wrapper for the PyGAD Genetic Algorithm."""
    num_params = len(config.PARAM_NAMES)
    sol_per_pop = 20
    
    # Manually create the initial population to avoid PyGAD errors
    initial_pop = np.random.uniform(low=0.0, high=1.0, size=(sol_per_pop, num_params))
    
    # Calculate generations to fit budget
    # Budget = Initial_Pop + (Generations * Offspring_Size)
    # Assuming offspring_size approx equals sol_per_pop (default behavior without keep_parents)
    remaining_budget = n - sol_per_pop
    num_generations = max(0, int(remaining_budget / sol_per_pop))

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

def run_diff_evol(n, s):
    """Wrapper for Differential Evolution with strict budget management."""
    # Scipy's differential_evolution total evaluations ~= (maxiter + 1) * popsize * N
    # The default popsize multiplier is 15. With N=6 parameters, default population is 90.
    # If budget n=100, initialization alone (90) consumes nearly all budget.
    # We adjust popsize multiplier and maxiter to fit the budget.
    
    dim = len(config.PARAM_NAMES)
    
    # Aim for at least 5 generations to allow some evolution
    min_gens = 5
    
    # Calculate max popsize multiplier that fits: (min_gens + 1) * (pop_mul * dim) <= n
    pop_mul = int(n / (dim * (min_gens + 1)))
    pop_mul = max(1, min(15, pop_mul)) # Clamp between 1 and 15
    
    real_pop_size = pop_mul * dim
    
    # Calculate maxiter to fill remaining budget: n = real_pop_size * (1 + maxiter)
    max_iter = max(1, int((n / real_pop_size) - 1))
    
    return differential_evolution(objectives.objective_core_logic, config.NORM_BOUNDS, seed=s, 
                                  maxiter=max_iter, popsize=pop_mul).fun

def run_shgo(n, s):
    """Wrapper for SHGO with better budget control."""
    # SHGO's default 'simplicial' sampling can generate massive amounts of points 
    # in high dimensions (2^D). We switch to 'sobol' to strictly control sampling.
    
    # In high dimensions (6D), sparse sampling misses the global basin.
    # We increase global sampling to 60% of budget to improve exploration.
    n_sampling = max(1, int(n * 0.6))
    
    # Limit local search budget. SHGO might launch multiple local searches.
    # We assume ~2 promising basins might be found and split remaining budget.
    local_maxfun = max(1, int((n - n_sampling) / 2))
    
    res = shgo(objectives.objective_core_logic, config.NORM_BOUNDS, 
               n=n_sampling, 
               sampling_method='sobol', # Strict control over sampling count
               minimizer_kwargs={'options': {'maxfun': local_maxfun}})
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

def run_bayesian_opt(n, s):
    """Wrapper for scikit-optimize's Bayesian Optimization."""
    # Import inside function to match the pattern of optional dependencies
    from skopt import gp_minimize
    from skopt.space import Real

    params = config.OPT_CFG.get('params', {}).get('bayesian_opt', {'n_initial_points': 40})
    n_initial = params.get('n_initial_points', 40)

    res = gp_minimize(
        objectives.objective_core_logic,
        [Real(0, 1)] * len(config.PARAM_NAMES),
        n_calls=n,
        n_initial_points=n_initial,
        acq_func="EI",
        random_state=s
    )
    return res.fun

def get_optimizer_mapping():
    """
    Returns a dictionary mapping algorithm IDs to their respective functions.
    This centralizes the setup for all optimizers.
    """
    # These are imported here to keep them optional dependencies
    import cma
    import pyswarms as ps
    from scipy.optimize import direct

    mapping = {
        '1': ('Bayesian-Opt', run_bayesian_opt),
        '2': ('SHGO',         run_shgo),
        '3': ('Diff-Evol',    run_diff_evol),
        '4': ('CMA-ES',       lambda n, s: cma.fmin(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), config.OPT_CFG['cma_sigma0'], options={'maxfevals':n, 'seed':s, 'verb_disp':0})[1]),
        '5': ('GA (PyGAD)',   run_ga),
        '6': ('PSO',          lambda n, s: ps.single.GlobalBestPSO(n_particles=config.OPT_CFG['pso_options']['n_particles'], dimensions=len(config.PARAM_NAMES), options=config.OPT_CFG['pso_options'], bounds=(np.zeros(len(config.PARAM_NAMES)), np.ones(len(config.PARAM_NAMES)))).optimize(lambda X: np.array([objectives.objective_core_logic(x) for x in X]), iters=n//config.OPT_CFG['pso_options']['n_particles'], verbose=False)[0]),
        '7': ('Dual-Anneal',  run_dual_annealing),
        '8': ('Basin-Hop',    run_basinhopping),
        '9': ('DIRECT',       run_direct),
        '10':('Hybrid-DE',    run_hybrid_de)
    }
    return mapping