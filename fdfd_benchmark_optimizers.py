import numpy as np
from scipy.optimize import basinhopping, dual_annealing, differential_evolution, minimize, shgo

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives

def run_ga(n, s):
    """Wrapper for the PyGAD Genetic Algorithm."""
    import pygad

    num_params = len(config.PARAM_NAMES)
    ga_params = config.OPT_CFG.get('params', {}).get('ga_options', {'sol_per_pop': 20})
    sol_per_pop = ga_params.get('sol_per_pop', 20)
    
    # Manually create the initial population to avoid PyGAD errors. Uses a
    # seeded local Generator (not the numpy *global* RNG) so this is
    # reproducible per-round like the rest of GA (already seeded via
    # random_seed=s below) instead of depending on whatever global RNG
    # state happened to exist beforehand -- previously this drew from
    # np.random.uniform directly, which made GA's initial population (only
    # that part; crossover/mutation were already properly seeded) the one
    # piece of GA's result that wasn't actually reproducible from the round
    # seed alone.
    rng = np.random.default_rng(s)
    initial_pop = rng.uniform(low=0.0, high=1.0, size=(sol_per_pop, num_params))
    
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
    bh_params = config.OPT_CFG.get('params', {}).get('basinhopping', {})
    niter_pct = bh_params.get('niter_pct', 0.2)
    n_hops = max(1, int(n * niter_pct))
    dim = len(config.PARAM_NAMES)

    # Critical Fix: Pass bounds to the local minimizer.
    # Without this, the local search explores outside [0,1], hits the 1e6 penalty,
    # sees a flat gradient, and terminates immediately, wasting the hop.
    #
    # Local minimizer is Nelder-Mead, not L-BFGS-B (as this used to be).
    # L-BFGS-B has no jac here, so every gradient step is a finite-difference
    # estimate -- and the FDFD objective is numerically noisy (mesh
    # discretization, eigensolver tolerance), which can make its line search
    # fail to satisfy the Wolfe conditions and never complete a single outer
    # iteration. Verified directly: with maxfun=maxiter=7, one such call
    # still ran 140 actual evaluations at nit=0 -- scipy's L-BFGS-B does not
    # enforce maxfun/maxiter as a hard cap within a stuck line search. This
    # is what produced an 82-minute single hop (vs this same algorithm's own
    # ~600s in every other round) and the memory growth that killed the
    # process mid-call, since process restarts only happen *between*
    # algorithms, not inside one. Nelder-Mead is gradient-free (sidesteps
    # the noisy-gradient pathology entirely) and was verified to respect
    # maxfev exactly (20 requested, 20 actual, still made real progress).
    # dim+1 is the minimum needed to form its initial simplex; n // n_hops
    # spreads the round's nominal budget evenly across hops, keeping the
    # total local-search budget in the same ballpark as `n` itself
    # (comparable to, e.g., GA's own ~1.3x overshoot) instead of unbounded.
    local_maxfun = max(dim + 1, n // n_hops)
    minimizer_kwargs = {
        "method": "Nelder-Mead", "bounds": config.NORM_BOUNDS,
        "options": {"maxfev": local_maxfun, "maxiter": local_maxfun},
    }

    res = basinhopping(objectives.objective_core_logic, [0.5]*len(config.PARAM_NAMES), niter=n_hops,
                       T=bh_params.get('T', 0.5),
                       stepsize=bh_params.get('stepsize', 0.2), seed=s,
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

def run_pso(n, s):
    """Wrapper for the PySwarms Particle Swarm Optimizer."""
    import pyswarms as ps

    dim = len(config.PARAM_NAMES)
    n_particles = config.OPT_CFG['pso_options']['n_particles']

    # PySwarms has no isolated-RNG/seed option anywhere in its API (checked
    # its source directly: the initial swarm/velocity generation -- done
    # eagerly inside GlobalBestPSO.__init__ via self.reset(), *before*
    # optimize() is ever called -- and every iteration's cognitive/social
    # velocity update both draw straight from the numpy *global* RNG via
    # np.random.uniform/random_sample). `s` was previously accepted by this
    # function and never used at all, so PSO's entire trajectory was
    # undetermined by the round seed. Seeding the global state is the only
    # way to make it reproducible per-round like every other algorithm
    # here -- and it must happen *before construction*, not just before
    # optimize(): seeding only around the optimize() call (an earlier
    # version of this fix) left the initial swarm itself unseeded and
    # results still weren't reproducible. Saving/restoring the state around
    # both keeps this fully self-contained regardless of whether the caller
    # isolates algorithms into separate processes (as this benchmark now
    # does) or not.
    prev_state = np.random.get_state()
    try:
        np.random.seed(s)
        optimizer = ps.single.GlobalBestPSO(
            n_particles=n_particles, dimensions=dim,
            options=config.OPT_CFG['pso_options'],
            bounds=(np.zeros(dim), np.ones(dim)))
        cost, _ = optimizer.optimize(
            lambda X: np.array([objectives.objective_core_logic(x) for x in X]),
            iters=max(1, n // n_particles), verbose=False)
    finally:
        np.random.set_state(prev_state)
    return cost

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
    mapping = {
        '1': ('Bayesian-GP',  lambda n, s: run_bayesian_opt(n, s, 'GP')),
        '2': ('SHGO',         run_shgo),
        '3': ('Diff-Evol',    run_diff_evol),
        '4': ('CMA-ES',       run_cmaes),
        '5': ('GA (PyGAD)',   run_ga),
        '6': ('PSO',          run_pso),
        '7': ('Dual-Anneal',  run_dual_annealing),
        '8': ('Basin-Hop',    run_basinhopping),
        '9': ('DIRECT',       run_direct),
        '10':('Bayesian-RF',  lambda n, s: run_bayesian_opt(n, s, 'RF')),
        '11':('Bayesian-ET',  lambda n, s: run_bayesian_opt(n, s, 'ET'))
    }
    return mapping