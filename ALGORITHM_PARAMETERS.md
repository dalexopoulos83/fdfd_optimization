# Optimization Algorithms & Configuration

This document covers the optimization side of the benchmark: the objective (cost) functions,
the design-parameter search space, and the 11 optimizer wrappers in
`fdfd_benchmark_optimizers.py` — what each one does and exactly which config keys control it.

## 1. Objective Modes

Every optimizer minimizes a single scalar `cost` returned by `objectives.objective_core_logic`,
which dispatches on `optimization.objective_mode` in `fdfd_benchmark_config.json`:

### `"core"` (standard) — `objective_standard_logic`
Balances low loss against high confinement in the waveguide (Si core + spacer combined, §Mode
Selection in `PHYSICS_METRICS.md`):

$$ \text{Cost} = W_L \cdot \text{Im}(n_{eff}) \cdot 10^4 \;-\; W_P \cdot \text{conf} + \text{penalty}(\text{conf}) $$

* `weights.W_L`, `weights.W_P` — set in `optimization.weights`.
* `weights.W_S` and `weights.W_Ratio` also exist in the shipped config but are **not read by
  any code path** — they are currently dead config keys, left over from an earlier cost formula.
* `penalty(conf)` is a **smooth sigmoid**, not a hard step — see `PHYSICS_METRICS.md` §5 for the
  full formula (`calc_confinement_penalty`) and why the hard `+2000` step it replaced broke
  gradient-based local search (Basin-Hopping, §8 below).
* Bound violations (`x_norm` outside $[0,1]$) and solver exceptions both short-circuit to a cost
  of `1e6` — this is also the value used to flag a run as "failed" downstream (e.g. in the
  ranking plot, `Avg Cost < 1e5` filters these out).

### `"nonlinear"` — `objective_nonlinear_logic`
Balances propagation length against nonlinear coefficient, on a log scale so both quantities
(which differ by orders of magnitude) contribute comparably:

$$ \text{Cost} = -\Big(w_p \log_{10}(L_{prop} + \epsilon) + w_g \log_{10}(\gamma + \epsilon)\Big) + \text{penalty}(\text{conf}), \qquad \epsilon = 10^{-2} $$

* `weights_nonlinear.W_Prop` ($w_p$), `weights_nonlinear.W_Gamma` ($w_g$) — default `0.5`/`0.5`.
* When $w_p = w_g$, minimizing this cost is equivalent to maximizing $\log_{10}(\text{FOM})$
  where $\text{FOM} = \gamma \cdot L_{prop}$ — see `PHYSICS_METRICS.md` §10.
* Same smooth confinement penalty and `1e6` failure value as the standard mode. This is the
  **shipped default** `objective_mode`.

Both cost functions also compute and record `FOM = \gamma \cdot L_{prop}` for tracking/plotting
regardless of which objective mode is active — it's always available in the FOM convergence plot
even when it isn't the thing directly being optimized.

## 2. Search Space

`config.PARAM_NAMES` / `RAW_BOUNDS` are derived from `optimization.bounds_rectangular`. All
optimizers search in **normalized $[0,1]^6$ space**; `simulation.denormalize` maps back to
physical units linearly per-parameter.

| Parameter | Physical bounds | Meaning |
| :--- | :--- | :--- |
| `w_wg` | $[0.30, 0.70]\ \mu m$ | Waveguide (Si core) width |
| `h_si` | $[0.20, 0.35]\ \mu m$ | Si core height |
| `h_spacer` | $[0.02, 0.10]\ \mu m$ | Low-index spacer (target confinement region) height |
| `h_metal` | $[0.05, 0.20]\ \mu m$ | Metal cap height |
| `n_target` | $[1.50, 3.00]$ | Effective-index target for the shift-invert eigensolve (§`PHYSICS_METRICS.md` §2) |
| `material_selector` | $[0.0, 3.99]$ | Floored+clipped index into `materials_list` |

`materials_list` (metal cap options, `simulation.SIM_CFG`):

| Index | Material | $n_{real}$ | $n_{imag}$ |
| :--- | :--- | :--- | :--- |
| 0 | Silver (Ag) | 0.1453 | 11.3587 |
| 1 | Gold (Au) | 0.559 | 9.81 |
| 2 | Copper (Cu) | 0.606 | 8.26 |
| 3 | Aluminum (Al) | 1.44 | 16.0 |

## 3. Algorithm Reference

| ID | Name | Library | Type |
| :--- | :--- | :--- | :--- |
| 1 | Bayesian-GP | `skopt` (`gp_minimize`) | Surrogate (Gaussian Process) |
| 2 | SHGO | `scipy.optimize` | Topographical / simplicial homology |
| 3 | Diff-Evol | `scipy.optimize` | Evolutionary (population) |
| 4 | CMA-ES | `cma` | Evolutionary (covariance adaptation) |
| 5 | GA (PyGAD) | `pygad` | Evolutionary (genetic algorithm) |
| 6 | PSO | `pyswarms` | Swarm intelligence |
| 7 | Dual-Anneal | `scipy.optimize` | Stochastic (simulated annealing) |
| 8 | Basin-Hop | `scipy.optimize` | Stochastic + local search |
| 9 | DIRECT | `scipy.optimize` | Deterministic (space partitioning) |
| 10 | Bayesian-RF | `skopt` (`forest_minimize`, Random Forest) | Surrogate (tree ensemble) |
| 11 | Bayesian-ET | `skopt` (`forest_minimize`, Extra Trees) | Surrogate (tree ensemble) |

(A `Bayesian-GBRT` estimator is implemented in `run_bayesian_opt` but not currently wired into
`get_optimizer_mapping`'s numbered list. A previous "Hybrid" algorithm has been removed from the
codebase entirely — commit `8c37caa`.)

**Optional dependencies must be imported lazily, inside each algorithm's own wrapper function —
not at module scope, and not inside `get_optimizer_mapping` either.** Two bugs from this:
`import pygad` used to sit at the top of `fdfd_benchmark_optimizers.py`, so simply importing the
module (needed to run *any* algorithm, not just GA) failed if `pygad` wasn't installed. Separately,
`get_optimizer_mapping` had a stray, unused `from scipy.optimize import direct` at its top —
`direct` was never referenced there (only the `run_direct` wrapper, which already does its own
lazy import, was), so this was pure dead weight that broke *every* algorithm, not just DIRECT,
on any SciPy older than 1.9 (`direct` was added in SciPy 1.9, which itself requires Python ≥3.8).
Both imports now live only inside their respective `run_*` functions, matching the existing
pattern already used for `skopt`, `pyswarms`, and `cma`.

### 1 / 10 / 11 — Bayesian Optimization (GP / RF / ET)
* **Method:** Surrogate-based optimization — fits a probabilistic model of the objective and
  picks the next point by maximizing an Expected-Improvement (`acq_func="EI"`) acquisition
  function.
* **Config:** `params.bayesian_opt.initial_points_pct` (default `0.2`) sets the fraction of the
  `n_evals` budget spent on random initial sampling before the surrogate model kicks in.
* **GP** suits smooth, continuous landscapes; **RF/ET** (tree-ensemble surrogates) tend to
  handle higher-dimensional or "rugged"/discontinuous landscapes better (relevant here because
  `material_selector` is a discretized parameter).

### 2 — SHGO (Simplicial Homology Global Optimization)
* **Method:** General-purpose global optimizer based on simplicial homology; used here purely
  for global-minimum search.
* **Config:** hardcoded to `sampling_method='sobol'` in `run_shgo` (rather than SHGO's default
  `'simplicial'` sampling) specifically to keep the sample count under strict control — the
  default simplicial sampler grows as $2^D$ in the number of dimensions and would blow the
  evaluation budget.

### 3 — Differential Evolution (DE)
* **Method:** Population-based stochastic search; new candidates are formed by combining
  existing population members via their vector differences.
* **Config:** population size is `popsize=15` (times the dimensionality, per SciPy's convention —
  here $15\times6=90$ individuals); `maxiter = max(1, n_evals / 90)` so the requested budget is
  respected as closely as SciPy's generation-based API allows.
* **Runs single-threaded in the benchmark** — see §4, "Why PSO/DE Aren't Parallelized Here".

### 4 — CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
* **Method:** Derivative-free optimizer for non-linear, non-convex problems; adapts a
  multivariate normal search distribution (covariance = local landscape shape) as it searches.
* **Config:** `cma_sigma0` (initial step size, default `0.3`); `params.cma_es.tolfun`/`tolx`
  (both default `1e-11`) are deliberately set far tighter than CMA-ES's usual defaults so the
  algorithm doesn't converge and stop early, leaving budget unused.

### 5 — Genetic Algorithm (PyGAD)
* **Method:** Selection/crossover/mutation-based search over a population of candidate solutions.
* **Config:** `params.ga_options.sol_per_pop` (default `20`); the initial population is created
  manually (`np.random.uniform`) rather than left to PyGAD's default initializer, and
  `num_generations = max(1, n_evals / sol_per_pop)`.

### 6 — Particle Swarm Optimization (PSO)
* **Method:** Particles move through the search space, pulled toward their own best-known
  position and the swarm's best-known position.
* **Config:** `pso_options` (`c1` cognitive weight, `c2` social weight, `w` inertia, `n_particles`
  — default `1.5 / 1.5 / 0.7 / 20`); `iters = max(1, n_evals // n_particles)`.
* **Bug fixed:** `iters` was previously `n_evals // n_particles` with no floor — with
  `n_evals < n_particles` (e.g. `n_evals=10`, the default `n_particles=20`), this evaluated to
  `0`, so PySwarms ran zero iterations and crashed (`AttributeError: 'float' object has no
  attribute 'copy'`) trying to report a `best_cost` that was never actually assigned an array
  value. Now floored at `1`, matching every other budget-scaled wrapper in this file
  (`run_diff_evol`, `run_basinhopping`).
* **Runs single-threaded in the benchmark** — see §4, "Why PSO/DE Aren't Parallelized Here".

### 7 — Dual Annealing
* **Method:** Combines Classical + Fast Simulated Annealing with a local search refinement step.
* **Config:** `params.dual_annealing.initial_temp`/`visit`/`accept` (default `5000 / 2.1 / -3.0`);
  `maxfun=n_evals` directly caps the function-evaluation budget.

### 8 — Basin Hopping
* **Method:** Alternates a random coordinate perturbation ("hop") with a local minimization.
* **Config:** `params.basinhopping.T`/`stepsize`/`niter_pct` (default `0.5 / 0.2 / 0.2`, so
  `n_hops = max(1, n_evals * 0.2)`). The local minimizer is explicitly `L-BFGS-B` **with bounds
  passed in** (`config.NORM_BOUNDS`) — without this, the local search can wander outside
  $[0,1]$, hit the flat `1e6` penalty region, see a zero gradient, and terminate immediately,
  wasting the hop.
* **This is the algorithm most exposed to the hard-vs-smooth confinement penalty (§1,
  `PHYSICS_METRICS.md` §5).** `L-BFGS-B` estimates gradients by finite differences; a hard
  `+2000` step right at the validity boundary makes that estimate meaningless, and in practice
  trapped every single evaluation of an entire run at the invalid-penalty plateau (confirmed:
  100/100 recorded evaluations in the ~1997–1998 range, never once finding a valid design). With
  the smooth sigmoid penalty, the same test setup found designs with cost as low as ~86 (down
  from ~1998) and 42/1015 evaluations in the meaningfully-valid range (vs. 0 before) — Basin
  Hopping can now actually climb toward validity instead of being stuck on a wall.

### 9 — DIRECT (DIvided RECTangles)
* **Method:** Deterministic, derivative-free global optimizer that recursively partitions the
  search space into hyper-rectangles.
* **Config:** `params.direct.locally_biased` (default `false`) — the non-locally-biased variant
  favors global exploration over local refinement, which suits a noisy/expensive black-box
  objective like an FDFD solve better than fast local convergence.

## 4. Why PSO/DE Aren't Parallelized Here

Both PSO and Differential Evolution are *generational* algorithms — every iteration evaluates an
entire population of independent candidates, which is naturally batchable. An earlier version of
this codebase parallelized exactly that (via `objectives.evaluate_batch`, a `multiprocessing.Pool`
that fans a batch of evaluations across CPU cores). It was reverted for the main benchmark loop:

* The benchmark records a **`Time`** column per algorithm (`fdfd_benchmark_benchmark.py`) and
  plots it (`Algorithm_Ranking.pdf`) as a direct comparison across all 11 algorithms.
* SHGO, Dual-Annealing, Basin-Hopping, DIRECT, CMA-ES, GA, and the Bayesian variants all
  evaluate one point at a time with sequential dependency (each choice depends on the previous
  result), so they cannot be batched/parallelized the same way without changing their algorithm.
* Parallelizing only PSO and DE would give those two an unfair multi-core hardware advantage in
  the `Time` metric, making cross-algorithm timing comparisons misleading rather than measuring
  genuine algorithmic efficiency.

So `run_pso`/`run_diff_evol` call `objectives.objective_core_logic` serially, exactly like every
other wrapper, keeping `Time` (and `FDFD Calls`, which was always comparable) apples-to-apples
across the whole comparison. `objectives.evaluate_batch` still exists and is used for the
**post-hoc** sensitivity and fabrication-tolerance study (`fdfd_benchmark_analysis.py`), which
runs once on the already-selected winning design — after the algorithm ranking is decided — so
parallelizing it doesn't affect any algorithm's `Time` score. See `CODE_ARCHITECTURE.md` for the
implementation details.

## 5. Budget Management

All wrappers respect `n_evals` as closely as each library's API allows. For population-based
algorithms (GA, DE, PSO), iterations/generations are computed as:

$$ \text{Iterations} = \frac{n_{evals}}{N_{population}} $$

Because initialization (and, for DE, the post-evolution polish step) can push the true evaluation
count above `n_evals`, `fdfd_benchmark_benchmark.py` truncates each run's recorded history to the
first `n_evals` entries and scales the reported `Time` linearly by
`n_evals / actual_evals` when an overrun occurred, so `Cost`/`Time` stay comparable to runs that
didn't overrun.

Every algorithm in a given round uses the same seed, `42 + round_index`, for reproducibility
across rounds (not across algorithms — different algorithm libraries consume randomness
differently, so identical seeds don't imply identical sampling sequences between algorithms).
