# Code Architecture & Implementation Notes

This document is for anyone modifying the code. It covers the module layout, the control/data
flow through one benchmark run, the FDFD solver's internal implementation, and the
parallelization design (including why it's scoped the way it is). For the physics being solved
see `PHYSICS_METRICS.md`; for the optimizer wrappers and their config see
`ALGORITHM_PARAMETERS.md`.

## 1. Module Map

```
fdfd_benchmark_benchmark.py   entry point: orchestrates the round/algorithm loop, writes output
        |
        +-- fdfd_benchmark_config.py       loads fdfd_benchmark_config.json (module-level globals)
        +-- fdfd_benchmark_optimizers.py   11 optimizer wrappers -> objectives.objective_core_logic
        |         |
        |         +-- fdfd_benchmark_objectives.py   cost functions + parallel batch evaluator
        |                   |
        |                   +-- fdfd_benchmark_simulation.py   builds geometry, calls the solver,
        |                             |                         computes gamma/GVD/confinement
        |                             +-- fdfd_2D_solver.py     the FDFD eigenmode solver (yee_grid)
        |
        +-- fdfd_benchmark_analysis.py     post-hoc sensitivity/tolerance study, plots, report
        +-- fdfd_benchmark_plotting.py     field/structure visualization (plotFields)

fdfd_regenerate_report.py     standalone: rebuild the full report from a saved results folder
fdfd_plot_results.py          standalone: lighter CSV/history-only summary plots, no solver re-runs
```

`fdfd_benchmark_config.py` reads the JSON once at import time into module-level globals
(`FULL_CFG`, `SIM_CFG`, `OPT_CFG`, `PARAM_NAMES`, `RAW_BOUNDS`, `NORM_BOUNDS`) — every other
module does `import fdfd_benchmark_config as config` and reads these directly, so there is no
config object passed around; it's process-wide shared state (this matters for the
multiprocessing design, §5).

## 2. Control Flow (One Benchmark Run)

`fdfd_benchmark_benchmark.py:main()`:

1. For each round $r$ (`optimization.n_rounds`) and each algorithm ID in `optimization.algorithms`:
   * Reset `objectives.convergence_history`/`fom_history`/`gamma_history`/`lp_history`/`x_history`
     (module-level lists).
   * Call the optimizer wrapper: `func(n_evals, 42 + r)`.
   * Truncate the recorded history to `n_evals` entries (population-based algorithms can slightly
     overrun the budget — see `ALGORITHM_PARAMETERS.md` §5) and scale elapsed time accordingly.
   * Record `{Algorithm, Round, Cost, Time, FOM, Gamma, Lp, FDFD Calls, RunDir, BestX}` and
     per-run `config.json`/`history.json` snapshots into a per-run output directory. `BestX` is
     the (JSON-encoded) normalized parameter vector of that run's best evaluation, taken from
     `x_history[best_idx]`; `history.json` also stores the full `x` trace for the run. This is
     what makes the report regenerable later purely from disk — see §9.
2. `df.to_csv(...)` writes `Benchmark_Detailed_Metrics.csv`, then `generate_full_report(df, out_dir)`
   runs: pick the global best cost across all rows, parse its `BestX` column back into a parameter
   vector (no more in-memory lookup — see the former `history_dict` quirk in §8, now removed).
3. Re-solve the winning design at full fidelity, compute all physical metrics
   (`PHYSICS_METRICS.md`), run the sensitivity check and fabrication-tolerance study, generate
   plots, and write `Optimization_Summary.txt`. `generate_full_report` is called both at the end
   of a live run and by `fdfd_regenerate_report.py` (§9) to rebuild the same report later from
   saved results alone. In `main()`, this call is wrapped in a `try/except` that writes any
   traceback to `Report_Generation_Error.log` in `out_dir` and reprints the regenerate-report
   command — the CSV and per-round histories are already safely on disk by this point regardless
   of whether the report step itself succeeds.

Every optimizer wrapper funnels every single FDFD evaluation through
`objectives.objective_core_logic(x_norm) -> cost`, which is also where evaluation history gets
recorded as a side effect (§4). This is the one chokepoint that makes the whole benchmark
comparable across 11 very different optimization libraries.

## 3. FDFD Solver Implementation (`fdfd_2D_solver.py`)

`yee_grid.__init__` runs a fixed pipeline for every geometry evaluated:

```
calc_e            -> sample material function on the doubled-index grid
calc_orth_vectors -> estimate interface normals at material boundaries (needs calc_boundaries/
                      calc_coarse_avg first)
calc_eavg         -> subpixel-average eps (real part) at boundary cells
calc_tensor        -> build the anisotropic effective-medium tensor (fxx, fyy, fxy, fyx, fzz)
calc_VU            -> discrete curl operators (Ux, Uy, Vx, Vy)
calc_matrices       -> calc_sG (trivial identity blocks) + calc_sF (material-tensor sparse
                        matrices) + calc_sQB (assembles the generalized eigenproblem Q, Bq)
```

then `.solve()` runs the shift-invert eigensolve and `calc_fields()` reconstructs
$E_x,E_y,E_z,H_x,H_y,H_z$ from the eigenvector. See `PHYSICS_METRICS.md` §2-3 for what these
steps mean physically; this section is about how they're coded.

* **Doubled-index grid.** Rather than tracking each field component on its own staggered array,
  the grid indexes run `0..2*Nx`/`0..2*Ny` and each field's physical location is a function of
  that shared integer index (`xEx`, `yHz`, etc.), so a single `(i, j)` pair addresses the right
  half-cell offset for whichever field you ask for.
* **Geometry as an ordered shape list.** `calldicts` is a plain list of dicts (`'rectangle'` or
  `'multilayer_rect'`); `calc_dist_e` paints them in order onto whatever `(x, y)` array it's
  given, later entries overwriting earlier ones. This is deliberately generic — it's what lets
  `calc_orth_vectors` estimate interface normals numerically (by re-evaluating the same painter
  function around a probe circle) instead of needing a closed-form normal for each shape type.
* **Sparse matrix construction.** `s_diags`/`s_diags_2D` build banded sparse matrices from
  `(diagonal offset, value)` pairs; `pq(dq)` is the vectorized version of "for each point in the
  grid, what's the flat index of its neighbor `dq` away" — it replaced a slower pure-Python
  `pq_slow` loop that has since been removed (§6).
* **Eigensolve cost.** For $N=100$ ($200\times200$ field grid), constructing one `yee_grid`
  instance takes roughly 200 ms and the shift-invert `eigs` call another ~350 ms on a typical
  desktop CPU — i.e. the eigensolve and the matrix-assembly pipeline are comparable in cost, and
  both scale with every single objective-function evaluation, since a new `yee_grid` is built
  from scratch for every candidate geometry (nothing is cached or incrementally updated between
  evaluations).

## 4. Objective Function Design (`fdfd_benchmark_objectives.py`)

The objective functions are split into three layers, specifically to support both plain serial
optimizers and the parallel batch evaluator without duplicating physics code:

* **`_standard_core(x_norm)` / `_nonlinear_core(x_norm)`** — pure functions: build the solver,
  solve, compute cost and FOM, return `(cost, fom_val, gamma, prop_dist)`. No global state is
  touched. These are the functions that actually run inside worker processes.
* **`objective_standard_logic` / `objective_nonlinear_logic`** — call the matching `_core`
  function, then append the result to the module-level `convergence_history` / `fom_history` /
  `gamma_history` / `lp_history` / `x_history` lists, and return just `cost` (the signature every
  optimizer library expects). This is what every *serial* optimizer wrapper calls, directly or via
  `objective_core_logic`'s dispatch. `x_history` records the normalized parameter vector for every
  evaluation, index-aligned with the other four lists — this is what lets `fdfd_benchmark_benchmark.py`
  recover "which parameters produced this run's best cost" as `x_history[best_idx]` instead of the
  old cost-keyed `history_dict` (removed; see below).
* **`evaluate_batch(X, pool=None)`** — runs `_evaluate_pure` (which dispatches to whichever
  `_core` function `objective_mode` selects) across a `multiprocessing.Pool`, then — back in the
  *calling* process, after `pool.map` returns — replays the same history-recording side effects
  that the serial path does. This last step matters: a worker process's writes to
  `convergence_history`/`x_history`/etc. are invisible to the parent process (separate memory), so
  if the recording happened inside the worker instead, the benchmark's convergence plots and
  best-parameter-vector recovery would silently see nothing. Currently
  `evaluate_batch` is used only by the post-hoc sensitivity/tolerance study
  (`fdfd_benchmark_analysis.py`) — see §5 for why it isn't used inside the main per-algorithm
  benchmark loop.

## 5. Parallelization: What's Parallel, What Isn't, and Why

`evaluate_batch` parallelizes cleanly because each FDFD solve is independent and CPU-bound. Two
things constrain where it's actually used:

* **Benchmark fairness.** The main per-algorithm loop measures wall-clock `Time` and compares it
  across all 11 optimizers. Only PSO and Differential Evolution are naturally batchable
  (population/generational algorithms); the other 9 evaluate one point at a time with sequential
  dependency and cannot be parallelized the same way. Parallelizing just PSO/DE inside that loop
  would give them an unfair multi-core advantage in the `Time` column, so `run_pso` and
  `run_diff_evol` deliberately call `objective_core_logic` serially, same as every other wrapper.
  `evaluate_batch` is instead used for the sensitivity/tolerance study, which runs once on the
  already-decided winning design *after* the algorithm ranking is final — parallelizing it has no
  effect on any algorithm's `Time` score. See `ALGORITHM_PARAMETERS.md` §4 for the full reasoning.
* **BLAS thread oversubscription.** When `evaluate_batch` *is* used, each worker process runs its
  own `yee_grid` construction and `eigs` solve, both of which call into NumPy/SciPy's linked BLAS
  library. If BLAS is left to its default multi-threaded behavior, `N` worker processes each
  spawning multiple BLAS threads oversubscribes the machine's cores and can make the "parallel"
  run slower than serial. `_limit_blas_threads` (set as the `Pool`'s `initializer`) pins each
  worker to a single BLAS thread (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS` all set to `'1'`) so the process-level parallelism is what actually uses
  the extra cores.
* **Windows/`spawn` semantics.** This project's multiprocessing is exercised on Windows, where
  `Pool` uses `spawn` rather than `fork` — each worker re-imports the whole module chain from
  scratch (including re-reading `fdfd_benchmark_config.json`). Two consequences: (1) any function
  passed to a `Pool` (`_evaluate_pure`, `_limit_blas_threads`) must be defined at module level so
  it's picklable by reference; a lambda or nested function won't work. (2) `Pool(...)` must only
  ever be constructed from code reached via an `if __name__ == "__main__":` guard in the entry
  script — `fdfd_benchmark_benchmark.py` already has one, so anything called from `main()` is safe.

## 6. Dead-Code / Performance Cleanups Already Applied

* **Removed an unused `np.linalg.pinv`-based computation** in `yee_grid.calc_sF`. The code
  previously computed `iFxx`, `iFyy`, `iFxy`, `iFyx` (the latter two via a full SVD-based matrix
  pseudo-inverse of the `fxy`/`fyx` tensor arrays) on every single solver construction, but
  nothing in the codebase ever read those attributes — only `iGxx`/`iGyy` (cheap identity
  matrices) are used in `calc_sQB`. Profiling showed this was pure wasted work (~5-7% of
  construction time); it's now gone with no change in solver output.
* **Removed `yee_grid.pq_slow`**, an unused pure-Python predecessor of the vectorized `pq`.
* The dominant cost in `yee_grid` construction is actually the per-boundary-point Python loops in
  `calc_orth_vectors` and `calc_eavg` (~78% of construction time in profiling at $N=100$) — these
  are candidates for vectorization (batching all boundary points into one `calc_dist_e` call
  instead of one call per point) but have **not** been changed; they're noted here as the next
  place to look if solver-construction speed becomes a bottleneck again.

## 6b. Other Correctness Fixes Applied

* **Subpixel tensor averaging was silently inert.** `calc_eavg` computed the boundary-averaged
  permittivity values (`eavg_col`/`eiavg_col`) but the lines writing them back into
  `self.eavg`/`self.eiavg` were commented out, so `averaging="tensor"` (the project default) was
  actually running as plain staircased permittivity (equivalent to `averaging="none"`) in every
  run of this project to date, while still paying the full cost of the boundary-averaging loop.
  The write-back is now restored (`fdfd_2D_solver.py`, `calc_eavg`). This changes numerical
  results for every geometry with a material interface (i.e. essentially all of them) — it is a
  correctness fix, not a no-op.
* **`Lx`/`Ly` are now read from config.** `simulation.get_solver_instance` previously hardcoded
  the rectangular structure's domain to $2.0\times2.0\ \mu m$; it now reads
  `simulation.Lx`/`Ly` from `fdfd_benchmark_config.json` (falling back to $2.0$ if unset). The
  shipped config uses $1.5\times1.5\ \mu m$, so this is also a behavior change, not just a wiring
  fix.
* **`eigs` was non-deterministic.** `yee_grid.solve` called `scipy.sparse.linalg.eigs` with no
  `v0` (so ARPACK draws a random Arnoldi start vector) and the library-default `ncv` (Krylov
  subspace size, only `max(2*nmodes+1, 20)`) — confirmed empirically: six repeated solves of the
  *identical* matrix returned three different eigenvalue pairs. Now passes a fixed-seed `v0` and
  `ncv=max(4*nmodes+1, 40)`; the same six repeated solves now return identical results. See
  `PHYSICS_METRICS.md` §4.
* **`calculate_gamma_vectorial`'s denominator guard was a magnitude threshold, not a validity
  check.** `if denominator < 1e-60: return 0.0` silently zeroed `gamma` for nearly every design,
  because `eigs`'s raw fields carry an arbitrary (non-physical) normalization that routinely put
  the denominator in the $10^{-70}$–$10^{-90}$ range regardless of design quality — the full
  $\gamma$ ratio is scale-invariant, so this threshold was never actually testing anything
  physical. Replaced with a check for an exact-zero or non-finite denominator only. See
  `PHYSICS_METRICS.md` §9.
* **Confinement validity was a near-meaningless peak-pixel comparison, then a spacer-only energy
  gate; now it spans the whole waveguide.** See `PHYSICS_METRICS.md` §5 for the full progression
  and the empirical evidence for each step (weak peak check → spacer-only integrated-energy
  margin → combined core+spacer margin) — the short version: gating on the spacer alone taught
  the optimizer to drain the Si core to satisfy the gate, which collapses the mode onto the lossy
  pure-SPP branch instead of a genuine hybrid mode.
* **Spacer material changed from SiO$_2$ to DDMEBT** (`simulation.get_solver_instance`,
  `calculate_gamma_vectorial`) — a nonlinear organic polymer, so the spacer is now a real
  contributor to $\gamma$ instead of a purely field-enhancement region with $n_2=0$. See
  `PHYSICS_METRICS.md` §1, §9.

## 7. PML Implementation

`yee_grid` terminates the domain with a PML (`calc_pml_tensor`/`_pml_stretch` in
`fdfd_2D_solver.py`); the physics is described in `PHYSICS_METRICS.md` §4. Notes for anyone
touching this code:

* **Implementation approach.** Rather than modifying the discrete curl operators (`Ux/Uy/Vx/Vy`)
  directly, PML is folded into the existing material-tensor machinery: the permittivity tensor
  `F` (already built per-point by `calc_tensor` for subpixel smoothing, §3) and the permeability
  terms `iGxx`/`iGyy` (previously hardcoded to the $\mu_r=1$ identity in `calc_sG`) get scaled by
  a complex coordinate-stretch factor. This reuses the solver's existing anisotropic-tensor
  infrastructure instead of adding a second, parallel mechanism.
* **The bug that took the longest to find, and its false-start fix.** The naive continuum
  tensor-PML rule says every diagonal component of both `F` and `iG` should pick up a
  reciprocal-of-the-direct-tensor stretch factor. The *first* attempt at this fix applied exactly
  that: `fxx`/`fyy`/`fzz` all divided by their respective `pml_gxx`/`pml_gyy`/`pml_gzz` factors
  (matching `iGxx`/`iGyy`'s existing `1.0/pml_g..` treatment) — reasoning that since `F=eps^-1`
  and `iG=mu^-1` are both already-inverted tensors, and PML's reflectionless property comes from
  stretching eps/mu identically, both should get the identical reciprocal treatment. This was
  **still wrong**, empirically: tested against a bare Si strip waveguide (a textbook case with a
  known, well-confined fundamental mode), it still returned ~0 real confinement across every
  `R0`/`dPML` combination tried, including very thick/gentle PML settings that should have been
  easy. Isolating which tensor component was responsible (`F` vs `iG`, `fxx`/`fyy` vs `fzz`, by
  selectively disabling PML on one at a time) found: **only `fzz` (and `iGxx`/`iGyy`, unchanged)
  should be stretched — `fxx`/`fyy` should be left exactly as `calc_tensor` built them, not
  stretched by any sign/reciprocal variant.** With that, the bare-Si-waveguide test matches the
  PML-free reference to 5 decimal places in $n_{eff}$, at both weak (`R0=0.5`) and the shipped
  aggressive default (`R0=1e-17`, `dPML=5`) settings, and shows genuine, `R0`-scaling absorption
  once a mode's tail is pushed into the PML region (verified by shrinking the domain so the
  evanescent tail overlaps it).
* **Why `fzz` and not `fxx`/`fyy`:** in `calc_sQB`, `fzz` is *sandwiched* between derivative
  operators (`Uy*Fzz*Vy`, `Ux*Fzz*Vx`), forming a proper div-grad operator, so it transforms as a
  true tensor component under the stretch. `fxx`/`fyy` instead multiply an already-differentiated
  quantity directly (`Fyy*Vx*Ux`, not `Vx*Fyy*Ux`) — a structurally different discretization that
  doesn't carry the same continuum tensor-transform meaning, so stretching them on top
  double-counts/misapplies the PML and corrupts the eigensolver into returning a dense cluster of
  spurious near-degenerate modes (confirmed with up to 30 requested eigenvalues near the target,
  none within 0.03 of the true, well-isolated guided-mode eigenvalue) instead of the true mode.
* **Validation method used:** compare a PML-terminated domain against a plain, PML-free reference
  at the *same grid spacing* — for the bare-Si-waveguide sanity case, and separately by re-running
  the full random-design confinement sweep (§ referenced from `PHYSICS_METRICS.md` §5) before and
  after: mean spacer confinement across 25 identical random designs went from ~0.0009% (max
  0.005%) to ~34.2% (max 57.3%). If this code is touched again, re-run both checks — a single
  "does it run" check is not sufficient; PML bugs here produced plausible-looking-but-wrong
  numbers (a valid-looking, fully real $n_{eff}$ on a mode with ~0 actual confinement), not
  crashes.
* **Previously-documented "known limitation" (spurious nearby eigenvalue at isolated
  parameter combinations, occasionally including negative-loss results) was written against the
  *first, incorrect* reciprocal-based fix above, not the corrected one.** Testing of the
  corrected fix (bare-Si-waveguide reference match, `R0`/`dPML` sweeps, the 25-design confinement
  sweep) has not reproduced that failure mode, but this hasn't been exhaustively swept across the
  full parameter space either — if a PML-enabled result still looks physically implausible (e.g.
  negative loss, or confinement far outside the range other nearby designs show), that remains
  the first thing to suspect.

## 8. Known Implementation Quirks

Worth knowing before changing anything nearby:

* **Bare `except:` blocks** around every solver call (in both `_standard_core`/`_nonlinear_core`
  and `yee_grid.solve`) collapse "the geometry is physically invalid" and "the solver code
  crashed / library bug / out-of-memory" into the identical `cost = 1e6` result. If an algorithm
  behaves oddly (e.g. every evaluation returns exactly `1e6`), check for a silent exception before
  assuming it's a bad search region — the exception message currently isn't surfaced anywhere in
  the objective-function path (`yee_grid.solve` does print a traceback; the objective wrappers do
  not).
* **(Fixed) `history_dict` cost-collision risk.** Older versions looked up the winning parameter
  vector via a cost-keyed dict (`objectives.history_dict[best_cost]`), which silently
  mis-attributed the parameter vector if two evaluations ever produced the exact same float cost.
  This is now `x_history[best_idx]` (index-aligned, no collision possible), persisted per round as
  `BestX` in `Benchmark_Detailed_Metrics.csv` and as the `x` array in each round's `history.json`.
  `history_dict` itself has been removed.
* **`weights.W_S` and `weights.W_Ratio`** exist in the shipped `fdfd_benchmark_config.json` but
  are not read by any code path (only `W_L`/`W_P` are used) — see `ALGORITHM_PARAMETERS.md` §1.

## 9. Output Artifacts

Each run of `fdfd_benchmark_benchmark.py` creates `Fiber_Opt_<timestamp>/` containing, per
algorithm/round, a subdirectory with `config.json` (a full snapshot of the config used, for
reproducibility) and `history.json` (truncated convergence/FOM/gamma/Lp history, plus the full
per-evaluation `x` design-vector trace); and, at the top level:

* `Benchmark_Detailed_Metrics.csv` (includes a `BestX` JSON-encoded design-vector column per row —
  see below), the convergence/FOM/gamma/Lp/ranking plots, and `Optimization_Summary.txt`/field
  plots for the single overall winning design.
* **`Best_Designs_Matrix.csv` + a rendered table image** — one row per algorithm's own best
  design (not just the single overall winner), geometry + key metrics.
* **Combined multi-panel comparison plots** (`plot_combined_normalized_fields`,
  `plot_combined_profiles` in `fdfd_benchmark_plotting.py`) — the normalized $|E|$ field map and
  the $y$-profile cut for every algorithm's own best design, one figure each, wrapped into a grid
  of up to 3 panels per row (not a single wide row) so it stays readable with 10+ algorithms.
* The GVD/dispersion-curve plot (`plot_dispersion_curve`, a 21-point wavelength sweep — 21 extra
  FDFD solves per run) has been **removed**; `calculate_gvd`'s scalar value is still computed and
  reported in `Optimization_Summary.txt`. See `PHYSICS_METRICS.md` §11.

### Regenerating the report later

All of the above (everything `generate_full_report(df, out_dir)` in `fdfd_benchmark_benchmark.py`
produces) can be rebuilt after the fact from `Benchmark_Detailed_Metrics.csv` + the per-round
`history.json` files alone — no need to re-run the optimization. Two scripts consume the same
on-disk results, for different purposes:

* **`fdfd_regenerate_report.py <results_dir>`** — calls `generate_full_report` directly, i.e.
  produces an *identical* report to what a live run generates: re-solves the winning design (and
  each algorithm's own best design) from its saved `BestX` vector, re-runs the sensitivity check
  and fabrication-tolerance study (fresh Monte-Carlo draws — `yield_pct` won't bit-for-bit match
  the original run, everything deterministic will), and regenerates every plot plus
  `Optimization_Summary.txt`. This is what to run after a `Report_Generation_Error.log` appears
  (see §2), or any time you want to refresh the report — e.g. after a plotting code change —
  without redoing the (expensive) benchmark. Requires `BestX` to be present in the CSV; older
  results folders that predate this column can't use it.
* **`fdfd_plot_results.py <results_dir>`** — a lighter, solver-free summary: CSV-derived bar
  charts (mean cost/time/FOM per algorithm) plus reconstructed convergence/FOM/gamma/Lp plots from
  `history.json`. No FDFD re-solves, so it works even without a `BestX` column, but it does not
  reproduce `Optimization_Summary.txt`, field plots, or the best-designs matrix.
