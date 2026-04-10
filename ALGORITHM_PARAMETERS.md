# Optimization Algorithms Detail

This document provides technical details for the optimization algorithms available in the FDFD Photonic Optimization Benchmark.

## 1. Bayesian Optimization (GP, RF, ET, GBRT)
*   **Library:** `scikit-optimize` (`skopt`)
*   **Method:** Surrogate-based optimization. It builds a probability model of the objective function and selects the next point to evaluate by maximizing an acquisition function (Expected Improvement).
*   **Variants used:**
    *   **GP:** Gaussian Process (Best for smooth, continuous landscapes).
    *   **RF/ET:** Random Forest / Extra Trees (Better for high-dimensional or "rugged" surfaces).
*   **Key Logic:** Uses a percentage of the total budget for initial random sampling before building the model.

## 2. SHGO (Simplicial Homology Global Optimization)
*   **Library:** `scipy.optimize`
*   **Method:** A general-purpose global optimization algorithm based on simplicial homology. It is designed to find all local minima but is used here to find the global minimum.
*   **Configuration:** Switched to `sobol` sampling in the code to ensure strict budget control over the sampling points, avoiding the exponential growth (2^D) of the default simplicial method.

## 3. Differential Evolution (DE)
*   **Library:** `scipy.optimize`
*   **Method:** A population-based stochastic search algorithm. It creates new candidate solutions by combining existing ones using a formula based on the difference between randomly sampled population members.
*   **Configuration:** Implements strict budget management by calculating `maxiter` based on the population size (15 * Dimensions) to ensure it stays within the `n_evals` limit.

## 4. CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
*   **Library:** `cma`
*   **Method:** A state-of-the-art derivative-free optimization algorithm for non-linear, non-convex optimization. It adapts a multivariate normal search distribution.
*   **Configuration:** Tolerances (`tolfun`, `tolx`) are intentionally lowered to $10^{-11}$ to prevent the algorithm from terminating early before exhausting the evaluation budget.

## 5. Genetic Algorithm (GA)
*   **Library:** `pygad`
*   **Method:** Inspired by the process of natural selection. It uses techniques such as inheritance, mutation, selection, and crossover to evolve a population toward better solutions.
*   **Configuration:** Uses a manually initialized population to ensure stability. The number of generations is dynamically calculated based on the requested `n_evals`.

## 6. Particle Swarm Optimization (PSO)
*   **Library:** `pyswarms`
*   **Method:** Simulates the social behavior of a flock of birds or school of fish. Particles move through the search space guided by their own best-known position and the entire swarm's best-known position.
*   **Parameters:** Controlled via `c1` (cognitive), `c2` (social), and `w` (inertia) weights in the JSON config.

## 7. Dual Annealing
*   **Library:** `scipy.optimize`
*   **Method:** Combines Classical Simulated Annealing (CSA) and Fast Simulated Annealing (FSA) with a local search procedure.
*   **Use Case:** Highly effective for finding global minima in objective functions with many local minima.

## 8. Basin Hopping
*   **Library:** `scipy.optimize`
*   **Method:** A two-step iterative algorithm. It performs a random perturbation of the coordinates, followed by a local minimization.
*   **Critical Fix:** The implementation includes a local minimizer (`L-BFGS-B`) with explicit bounds. This prevents the local search from drifting into "penalty zones" (where the cost is $10^6$), which would otherwise waste evaluations on flat gradients.

## 9. DIRECT (Divided Rectangles)
*   **Library:** `scipy.optimize`
*   **Method:** A deterministic, derivative-free global optimization algorithm. It systematically partitions the search space into smaller hyper-rectangles to sample the objective function.
*   **Configuration:** Defaults to a "non-locally biased" version to favor global exploration over local refinement.

---

## Summary Table

| ID | Algorithm | Type | Best For... |
| :--- | :--- | :--- | :--- |
| 1 | Bayesian-GP | Surrogate | Expensive simulations, smooth landscapes |
| 2 | SHGO | Topographical | Identifying multiple potential minima |
| 3 | Diff-Evol | Evolutionary | Robustness in non-convex spaces |
| 4 | CMA-ES | Evolutionary | High-dimensional, complex landscapes |
| 5 | GA | Evolutionary | Discrete/combinatorial flavor (though used here for continuous) |
| 6 | PSO | Swarm | Rapid convergence in many dimensions |
| 7 | Dual-Anneal | Stochastic | Escaping deep local minima |
| 8 | Basin-Hop | Stochastic | Refinement of rough landscapes |
| 9 | DIRECT | Deterministic | Global exploration without randomness |
| 10 | Bayesian-RF | Surrogate | Landscapes with sharp transitions/discontinuities |

## Budget Management Note
All wrappers in `fdfd_benchmark_optimizers.py` have been designed to respect the `n_evals` parameter. For population-based algorithms (GA, DE, PSO), the number of iterations/generations is automatically scaled:

$$ \text{Iterations} = \frac{N_{evals}}{N_{population}} $$

If an algorithm inherently exceeds its budget during initialization (like DE's initial population), the main benchmark script (`fdfd_benchmark_benchmark.py`) truncates the history and scales the execution time linearly to maintain a fair comparison.