# Optimization Algorithm Configuration Parameters

This document explains the configuration parameters available in `fdfd_benchmark_config.json` for the various optimization algorithms. These parameters control the behavior, convergence speed, and exploration capabilities of the solvers.

## 1. Particle Swarm Optimization (PSO)

**Config Key:** `optimization.pso_options`

*   **`c1` (Cognitive Parameter)**
    *   **Default:** `0.5`
    *   **Effect:** Controls the attraction of a particle toward its *own* best known position found so far.
    *   **Impact:** Higher values promote independent exploration by particles. If too high, particles may wander excessively around local optima.
*   **`c2` (Social Parameter)**
    *   **Default:** `0.3`
    *   **Effect:** Controls the attraction of a particle toward the *swarm's* global best position.
    *   **Impact:** Higher values promote fast convergence to the current best solution. If too high, the swarm may collapse into a local minimum prematurely (loss of diversity).
*   **`w` (Inertia Weight)**
    *   **Default:** `0.9`
    *   **Effect:** Determines the momentum of the particle (how much of the previous velocity is retained).
    *   **Impact:**
        *   **High (> 0.8):** Promotes global exploration (particles fly through the space).
        *   **Low (< 0.5):** Promotes local exploitation (fine-tuning).
*   **`n_particles`**
    *   **Default:** `20`
    *   **Effect:** The number of particles in the swarm. A larger swarm explores more of the space simultaneously but reduces the number of iterations for a fixed budget.

## 2. Genetic Algorithm (PyGAD)

**Config Key:** `optimization.params.ga_options`

*   **`sol_per_pop`**
    *   **Default:** `20`
    *   **Effect:** The number of solutions (the "population size") in each generation. This is analogous to `n_particles` in PSO.

## 3. CMA-ES (Covariance Matrix Adaptation Evolution Strategy)

**Config Key:** `optimization.cma_sigma0`

*   **`cma_sigma0`**
    *   **Default:** `0.2` (Normalized scale 0.0-1.0)
    *   **Effect:** Sets the initial coordinate-wise standard deviation (step size) for the search distribution.
    *   **Impact:**
        *   **Large (e.g., 0.5):** The algorithm explores a wide area of the parameter space initially. Useful for multimodal landscapes (many local minima).
        *   **Small (e.g., 0.05):** The algorithm focuses on local optimization around the starting point (center).

**Config Key:** `optimization.params.cma_es`

*   **`tolfun`**: Tolerance for function value changes. Lower values (e.g., `1e-11`) prevent early stopping.
*   **`tolx`**: Tolerance for parameter changes. Lower values prevent early stopping when steps become small.

## 4. Basin Hopping

**Config Key:** `optimization.params.basinhopping`

*   **`niter_pct`**
    *   **Default:** `0.2` (20%)
    *   **Effect:** The number of basin-hopping iterations as a percentage of `n_evals`. This controls the number of global "hops".
*   **`T` (Temperature)**
    *   **Default:** `1.0` (or `0.05`)
    *   **Effect:** The temperature parameter for the Metropolis acceptance criterion.
    *   **Impact:** Controls the probability of accepting a "hop" to a worse solution. Higher `T` allows the algorithm to escape deep local minima but may prevent it from settling into the global minimum efficiently.
*   **`stepsize`**
    *   **Default:** `0.1`
    *   **Effect:** The maximum magnitude of the random displacement applied at each iteration.
    *   **Impact:** Large steps allow the algorithm to jump between distant basins of attraction. Small steps restrict it to nearby regions.

## 5. Dual Annealing

**Config Key:** `optimization.params.dual_annealing`

*   **`initial_temp`**
    *   **Default:** `5000`
    *   **Effect:** The starting temperature for the annealing schedule.
    *   **Impact:** A very high temperature ensures that almost any move is accepted at the start, allowing global exploration.
*   **`visit`**
    *   **Default:** `2.62`
    *   **Effect:** Parameter `q_v` for the visiting distribution.
    *   **Impact:** Controls the "tail" of the probability distribution for generating new trial points. Higher values make long-distance jumps less likely.
*   **`accept`**
    *   **Default:** `-5.0`
    *   **Effect:** Parameter `q_a` for the acceptance distribution.
    *   **Impact:** Controls the probability of accepting worse solutions.

## 6. General Parameters (All Algorithms)

**Config Key:** `optimization`

*   **`n_evals`**
    *   **Effect:** The total budget of simulations (function evaluations) allowed.
    *   **Impact:**
        *   **Genetic Algorithms / DE:** Determines the number of generations (`Generations ≈ n_evals / population_size`).
        *   **Direct / SHGO:** Determines the number of sampling points.
        *   **Bayesian:** Determines the number of calls to the objective function.
        *   **Trade-off:** Higher `n_evals` increases the chance of finding the global optimum but linearly increases execution time.
*   **`bounds_rectangular`**
    *   **Effect:** Sets the physical limits for the waveguide geometry (e.g., width, height).
    *   **Impact:** Constrains the optimizer to a feasible fabrication region.
*   **`weights` / `weights_nonlinear`**
    *   **Effect:** Coefficients for the cost function terms (e.g., Loss vs. Confinement).
    *   **Impact:**
        *   **High `W_P` (Power):** The optimizer will prioritize confining light in the core, potentially sacrificing other metrics.
        *   **High `W_L` (Loss):** The optimizer will prioritize minimizing the imaginary part of the effective index.

## 7. DIRECT (Dividing Rectangles)

**Config Key:** `optimization.params.direct`

*   **`locally_biased`**
    *   **Default:** `false` (in this project's wrapper)
    *   **Effect:** Controls the search strategy.
        *   **`false` (Original DIRECT):** Balances global exploration (searching in large, unexplored rectangles) and local exploitation (refining small, promising rectangles). This is better for finding the true global optimum in complex landscapes.
        *   **`true` (DIRECT-L):** Puts more emphasis on local exploitation. It will more aggressively refine the area around the current best solution. This can be faster if the global optimum is near the first good solution found, but it risks getting stuck in a local minimum.

## 8. Bayesian Optimization (scikit-optimize)

**Config Key:** `optimization.params.bayesian_opt`

*   **`initial_points_pct`**
    *   **Default:** `0.2` (20%)
    *   **Effect:** The fraction of the total evaluation budget (`n_evals`) to be used for initial random sampling.
    *   **Impact:**
        *   **High Value (e.g., 0.4):** Spends more of the budget on random exploration. Can be good if the function is very noisy or complex, but reduces the number of "intelligent" steps.
        *   **Low Value (e.g., 0.1):** Relies more on the surrogate model to guide the search. This is more efficient if the function is relatively smooth, allowing for faster convergence.
*   **`estimator`**
    *   **Default:** `"GP"`
    *   **Options:**
        *   `"GP"`: Gaussian Process. Standard, accurate for smooth functions, but slow ($O(N^3)$).
        *   `"RF"`: Random Forest. Faster ($O(N \log N)$), handles rugged landscapes well.
        *   `"ET"`: Extra Trees. Similar to RF but with more randomness.