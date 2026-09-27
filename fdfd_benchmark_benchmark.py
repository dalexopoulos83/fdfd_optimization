import os
import sys
import time
import traceback
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Import from our new modules
import fdfd_benchmark_config as config
import fdfd_benchmark_simulation as simulation
import fdfd_benchmark_plotting as plotting
import fdfd_benchmark_objectives as objectives
import fdfd_benchmark_optimizers as optimizers
import fdfd_benchmark_analysis as analysis


def _load_round_histories(df, out_dir):
    """Reconstructs the per-algorithm convergence/FOM/Gamma/Lp history lists
    from each run's saved history.json, keyed off the basename of 'RunDir'
    (not the raw path, which may come from a different machine/OS than the
    one regenerating the report)."""
    convergence_data, fom_data, gamma_data, lp_data = {}, {}, {}, {}
    for _, row in df.iterrows():
        alg_name = row['Algorithm']
        run_dir = os.path.join(out_dir, os.path.basename(str(row['RunDir']).rstrip('/\\')))
        history_file = os.path.join(run_dir, 'history.json')
        if not os.path.exists(history_file):
            print(f"Warning: history.json not found for {alg_name} in {run_dir}")
            continue
        with open(history_file, 'r') as f:
            h = json.load(f)
        convergence_data.setdefault(alg_name, []).append(h.get('convergence', []))
        fom_data.setdefault(alg_name, []).append(h.get('fom', []))
        gamma_data.setdefault(alg_name, []).append(h.get('gamma', []))
        lp_data.setdefault(alg_name, []).append(h.get('lp', []))
    return convergence_data, fom_data, gamma_data, lp_data


def generate_full_report(df, out_dir):
    """
    Runs all post-benchmark analysis, plotting, and reporting from a results
    DataFrame (as saved to Benchmark_Detailed_Metrics.csv, which includes a
    'BestX' JSON-encoded normalized design vector per row) plus the on-disk
    per-round history.json files.

    This is the single source of truth for "what a completed benchmark run's
    final report looks like" -- it is called once at the end of a live run
    (main(), below) and can also be called later to regenerate the full
    report from saved results alone (see fdfd_regenerate_report.py), since
    everything it needs (BestX, history.json) is persisted to disk per round.
    """
    best_idx = df['Cost'].idxmin()
    best_cost = df.loc[best_idx, 'Cost']
    best_algo = df.loc[best_idx, 'Algorithm']
    best_x_norm = np.array(json.loads(df.loc[best_idx, 'BestX']))

    # 4. Final high-fidelity run of the winner
    print("\nAnalyzing the best result...")
    win_solver, radii = simulation.get_solver_instance(best_x_norm)
    win_solver.solve()

    conf, _, is_valid, best_mode = simulation.calculate_power_confinement(win_solver, *radii)
    neff_real = np.real(win_solver.neff_q[best_mode])
    neff_imag = np.abs(np.imag(win_solver.neff_q[best_mode]))
    loss_db = analysis.calculate_db_loss(neff_imag, config.SIM_CFG['wavelength'])
    prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * neff_imag) if neff_imag > 1e-12 else 0.0
    gamma = simulation.calculate_gamma_vectorial(win_solver, best_mode, radii, config.SIM_CFG['wavelength'])
    aeff = simulation.calculate_effective_mode_area(win_solver, best_mode)
    gvd = simulation.calculate_gvd(best_x_norm, config.SIM_CFG['wavelength'])

    w_m = config.SIM_CFG['wavelength'] * 1e-6
    k0 = 2 * np.pi / w_m
    beta = k0 * neff_real

    # 5. Post-Analysis and Reporting
    sens_dict = analysis.run_sensitivity_check(best_x_norm)
    yield_pct = analysis.run_tolerance_study(best_x_norm)

    # --- Generate Ranking Summary ---
    rank_summary = df.groupby('Algorithm').agg({'Cost': ['mean', 'std'], 'Time': 'mean', 'FDFD Calls': 'mean'})
    rank_summary.columns = ['Avg Cost', 'Std Cost', 'Avg Time (s)', 'Avg FDFD Calls']
    rank_summary = rank_summary.sort_values('Avg Cost')

    # Generate Plots
    convergence_data, fom_data, gamma_data, lp_data = _load_round_histories(df, out_dir)
    analysis.plot_convergence(convergence_data, out_dir, filename="Convergence_Plot.pdf")
    analysis.plot_fom_convergence(fom_data, out_dir, filename="FOM_Convergence_Plot.pdf")
    analysis.plot_gamma_convergence(gamma_data, out_dir, filename="Gamma_Convergence_Plot.pdf")
    analysis.plot_lp_convergence(lp_data, out_dir, filename="Lp_Convergence_Plot.pdf")
    analysis.plot_algorithm_ranking(rank_summary, out_dir, filename="Algorithm_Ranking.pdf")

    # Generate Final Report (Console + File)
    report_path = os.path.join(out_dir, "Optimization_Summary.txt")
    analysis.generate_final_report(report_path, best_cost, dict(zip(config.PARAM_NAMES, simulation.denormalize(best_x_norm))),
                                  neff_real, neff_imag, loss_db, sens_dict, yield_pct, rank_summary, is_valid, best_algo, prop_dist, gvd, gamma, k0, beta, aeff)

    # Plot the fields of the winning design
    print("Generating final field plots...")
    plotting.plotFields(win_solver, np.array([0]), config.SIM_CFG['nmodes'], best_mode, config.SIM_CFG['N'], config.SIM_CFG['N'],
                        config.SIM_CFG['Lx'], config.SIM_CFG['Ly'], 0, "Optimized_Design",
                        os.path.join(out_dir, "FieldPlot"), True, radii=radii)

    # 6. Per-Algorithm Best Designs: matrix + combined field/profile comparison
    print("\nAnalyzing best design per algorithm...")
    best_per_algo = df.loc[df.groupby('Algorithm')['Cost'].idxmin()]

    matrix_rows = []
    field_entries = []
    for _, row in best_per_algo.iterrows():
        algo_name = row['Algorithm']
        algo_cost = row['Cost']
        best_x_json = json.loads(row['BestX'])
        if best_x_json is None:
            # This algorithm never produced a single successful evaluation
            # in its best round (BestX logged as null) -- nothing to solve
            # or plot for it, so skip it rather than crashing the whole
            # per-algorithm comparison over one algorithm's total failure.
            print(f"  Skipping {algo_name}: no successful evaluation in its best round (BestX is null).")
            continue
        algo_x_norm = np.array(best_x_json)

        algo_solver, algo_radii = simulation.get_solver_instance(algo_x_norm)
        algo_solver.solve()
        _, _, algo_valid, algo_mode = simulation.calculate_power_confinement(algo_solver, *algo_radii)
        algo_neff_real = np.real(algo_solver.neff_q[algo_mode])
        algo_neff_imag = np.abs(np.imag(algo_solver.neff_q[algo_mode]))
        algo_loss_db = analysis.calculate_db_loss(algo_neff_imag, config.SIM_CFG['wavelength'])
        algo_prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * algo_neff_imag) if algo_neff_imag > 1e-12 else 0.0
        algo_gamma = simulation.calculate_gamma_vectorial(algo_solver, algo_mode, algo_radii, config.SIM_CFG['wavelength'])
        algo_aeff = simulation.calculate_effective_mode_area(algo_solver, algo_mode)

        algo_phys = dict(zip(config.PARAM_NAMES, simulation.denormalize(algo_x_norm)))
        matrix_row = {'Algorithm': algo_name, **algo_phys}
        if 'material_selector' in algo_phys and 'materials_list' in config.SIM_CFG:
            idx = int(np.clip(np.floor(algo_phys['material_selector']), 0, len(config.SIM_CFG['materials_list']) - 1))
            matrix_row['Material'] = config.SIM_CFG['materials_list'][idx]['name']
        matrix_row.update({
            'Cost': algo_cost, 'neff_real': algo_neff_real, 'neff_imag': algo_neff_imag,
            'Loss_dB_per_m': algo_loss_db, 'Prop_Length_um': algo_prop_dist,
            'Gamma': algo_gamma, 'Aeff_um2': algo_aeff,
            'FOM': algo_gamma * algo_prop_dist, 'Mode_Valid': algo_valid,
        })
        matrix_rows.append(matrix_row)

        field_entries.append({'name': algo_name, 'solver': algo_solver, 'mode': algo_mode, 'radii': algo_radii})

    best_designs_df = pd.DataFrame(matrix_rows)
    analysis.render_best_designs_matrix(best_designs_df, out_dir, filename="Best_Designs_Matrix")

    print("Generating combined per-algorithm field/profile comparison plots...")
    plotting.plot_combined_normalized_fields(field_entries, out_dir, filename="Combined_NormalizedE_Fields")
    plotting.plot_combined_profiles(field_entries, out_dir, filename="Combined_Profiles")

    print("\nFull report generation complete.")


def _resource_snapshot():
    """Best-effort resource snapshot for diagnosing the full-sweep's silent
    deaths (external kill, no Python traceback at all, at a point that
    keeps getting earlier as the run cycles through more distinct
    algorithms rather than repeating one). Every field is None where
    unavailable rather than raising -- `resource` is POSIX-only, and
    `psutil` may not be installed everywhere -- so this degrades gracefully
    (e.g. to RSS-only, or to nothing at all on Windows) instead of breaking
    the run it's trying to help debug.

    - rss_mb: this process's own memory footprint. Rising steadily across
      algorithms (not just within one) would point at a leak that
      compounds regardless of which library is running.
    - sys_avail_mb / sys_percent: whole-machine memory pressure -- distinct
      from rss_mb because the OOM killer's decision is about total system
      memory, not just this process; if something else on the machine is
      also under pressure, our own footprint alone wouldn't show that.
    - children: live child process count. Should return to 0 between
      algorithms (each `evaluate_batch` call closes its own Pool); a count
      that doesn't return to 0 points at leaked/zombie multiprocessing
      workers specifically.
    - open_fds: open file descriptor count. Each multiprocessing.Pool
      allocates POSIX semaphores/pipes; a steadily climbing count here is
      the other classic symptom of imperfect Pool cleanup, and can
      eventually contribute to memory/resource pressure on its own even
      well below the OS's open-file limit.
    """
    snap = {'rss_mb': None, 'sys_avail_mb': None, 'sys_percent': None,
            'children': None, 'open_fds': None}
    try:
        import resource
        snap['rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB -> MB on Linux
    except Exception:
        pass
    try:
        import psutil
        p = psutil.Process()
        snap['children'] = len(p.children(recursive=True))
        try:
            snap['open_fds'] = p.num_fds()  # POSIX only
        except Exception:
            pass
        vm = psutil.virtual_memory()
        snap['sys_avail_mb'] = vm.available / (1024 * 1024)
        snap['sys_percent'] = vm.percent
    except Exception:
        pass
    return snap


def _format_snapshot(snap, prefix=" | "):
    parts = []
    if snap['rss_mb'] is not None:
        parts.append(f"RSS: {snap['rss_mb']:.0f}MB")
    if snap['sys_avail_mb'] is not None:
        parts.append(f"SysAvail: {snap['sys_avail_mb']:.0f}MB ({100 - snap['sys_percent']:.0f}% free)")
    if snap['children'] is not None:
        parts.append(f"Children: {snap['children']}")
    if snap['open_fds'] is not None:
        parts.append(f"FDs: {snap['open_fds']}")
    return (prefix + " | ".join(parts)) if parts else ""


def _start_heartbeat(label, interval_s=60):
    """Background daemon thread that logs a resource snapshot every
    interval_s seconds while a potentially-long optimizer call is in
    flight (several algorithms here run 500-900+ seconds). Without this,
    a death mid-algorithm -- as opposed to cleanly between two algorithms,
    which is what we've seen so far -- would leave a multi-minute blind
    spot with no information in it at all. Returns a threading.Event;
    set() it once the call returns to stop the thread (always do this in
    a finally so it stops even if the call raises)."""
    import threading
    stop_event = threading.Event()

    def _loop():
        tick = 0
        while not stop_event.wait(interval_s):
            tick += 1
            print(f"  [heartbeat] {label} still running ({tick * interval_s}s)"
                  f"{_format_snapshot(_resource_snapshot())}", flush=True)

    threading.Thread(target=_loop, daemon=True).start()
    return stop_event


def _restart_process(out_dir):
    """Replaces the current process image with a fresh interpreter invocation
    of this same script (POSIX `exec`), resuming into `out_dir`.

    Diagnosed directly from a real run's per-algorithm RSS log: memory never
    drops between algorithms, and specific libraries (scikit-optimize/
    Bayesian-GP, scipy's shgo, scipy's differential_evolution, PyGAD) each
    permanently add several GB while others (CMA-ES, PySwarms/PSO, scipy's
    dual_annealing) add none -- none of these call into our own
    multiprocessing.Pool code, so this isn't a Pool-cleanup bug to fix; it's
    those libraries (or the C allocator underneath them) never returning
    that memory to the OS for the lifetime of the process. Restarting the
    whole process is the reliable fix regardless of *why* any given library
    holds onto memory: `exec` unconditionally hands everything back to the
    OS, and existing resume support (see _load_completed_round) picks up
    at the very next round/algorithm as if nothing happened. This is a
    no-op (returns normally) on non-POSIX platforms.
    """
    if not sys.platform.startswith(("linux", "darwin")):
        # Windows *has* os.execv, but it's a spawn+exit emulation, not a
        # true in-place replace -- unreliable here and irrelevant anyway,
        # since the actual multi-day runs are POSIX. No-op instead.
        return
    print(f"Restarting process to release memory back to the OS before the next algorithm...",
          flush=True)
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), out_dir])


def _load_completed_round(run_output_dir, name, round_num, n_evals):
    """Reconstructs a results row from an already-completed round/algorithm's
    history.json, if one exists with the expected number of evaluations.
    Returns None if it needs to be (re-)run. Elapsed Time can't be recovered
    this way (never written per-round, only inside the final CSV) -- resumed
    rows report Time as NaN, which only affects the informational 'Avg Time'
    stat, not Cost/BestX or anything the winner-analysis pipeline needs."""
    history_path = os.path.join(run_output_dir, 'history.json')
    if not os.path.exists(history_path):
        return None
    try:
        with open(history_path) as f:
            h = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    run_history = h.get('convergence', [])
    if len(run_history) < n_evals:
        return None  # truncated/interrupted mid-run -- must be re-run
    best_idx = int(np.argmin(run_history))
    return {
        'Algorithm': name, 'Round': round_num, 'Cost': run_history[best_idx],
        'Time': float('nan'), 'FOM': h.get('fom', [None])[best_idx],
        'Gamma': h.get('gamma', [None])[best_idx], 'Lp': h.get('lp', [None])[best_idx],
        'FDFD Calls': len(run_history), 'RunDir': run_output_dir,
        'BestX': json.dumps(h.get('x', [None])[best_idx]),
    }


def main(out_dir=None):
    """
    Main script to orchestrate the optimization benchmark.

    Resilient to a crash partway through -- a run of this same benchmark
    loop (single-algorithm re-run, same round-loop shape) has actually died
    silently after ~27.5 hours with no Python traceback, consistent with an
    external kill (OOM/system event) on a very long-lived process, not a
    code bug; the full 11-algorithm x 100-round sweep this runs is a much
    longer job (~5 days per grid density, per the original timing data) so
    the same risk applies with higher stakes. Each round/algorithm's result
    is written to the CSV immediately after it finishes, not just once at
    the very end, and passing an existing `out_dir` (or `python
    fdfd_benchmark_benchmark.py <existing_dir>` from the CLI) resumes from
    whatever round/algorithm pairs are already complete on disk (recognized
    by a full-length history.json) instead of redoing them.
    """
    # 1. Setup
    resuming = out_dir is not None and os.path.isdir(out_dir)
    if out_dir is None:
        out_dir = f"Fiber_Opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output will be saved to: {os.path.abspath(out_dir)}")
    if resuming:
        print("Resuming: reusing any round/algorithm already completed on disk.")

    csv_path = os.path.join(out_dir, "Benchmark_Detailed_Metrics.csv")
    results = []

    mapping = optimizers.get_optimizer_mapping()

    # 2. Run Benchmark Loop
    print(f"Benchmarking started...")
    for r in range(config.OPT_CFG['n_rounds']):
        for alg_id in config.OPT_CFG['algorithms']:
            if alg_id in mapping:
                name, func = mapping[alg_id]
                round_num = r + 1
                n_evals = config.OPT_CFG['n_evals']
                run_dir_name = f"round_{round_num:02d}_{name.replace(' ', '_').replace('(', '').replace(')', '')}"
                run_output_dir = os.path.abspath(os.path.join(out_dir, run_dir_name))

                resumed = _load_completed_round(run_output_dir, name, round_num, n_evals) if resuming else None
                if resumed is not None:
                    results.append(resumed)
                    print(f"Round {round_num} | {name.ljust(15)} | Cost: {resumed['Cost']:.4e} | (resumed from disk)")
                    continue

                os.makedirs(run_output_dir, exist_ok=True)
                objectives.convergence_history = [] # Reset history for this run
                objectives.fom_history = []  # Reset FOM history
                objectives.gamma_history = []  # Reset Gamma history
                objectives.lp_history = []  # Reset Lp history
                objectives.x_history = []  # Reset design-vector history
                start_t = time.time()
                snap_before = _resource_snapshot()

                # Save full configuration for reproducibility
                with open(os.path.join(run_output_dir, 'config.json'), 'w') as f:
                    json.dump(config.FULL_CFG, f, indent=4)

                # Run the optimization function
                heartbeat_stop = _start_heartbeat(f"Round {round_num} | {name}")
                try:
                    _ = func(n_evals, 42 + r)
                except Exception:
                    # A round-level exception (as opposed to an external
                    # kill, which no amount of Python-side handling can
                    # catch) is at least catchable -- log it and keep going
                    # instead of losing every other round/algorithm too.
                    err_path = os.path.join(run_output_dir, 'round_error.log')
                    with open(err_path, 'w') as f:
                        f.write(traceback.format_exc())
                    print(f"Round {round_num} | {name.ljust(15)} FAILED -- see {err_path}; continuing."
                          f"{_format_snapshot(_resource_snapshot())}")
                    results.append({
                        'Algorithm': name, 'Round': round_num, 'Cost': 1e7, 'Time': float('nan'),
                        'FOM': 0.0, 'Gamma': 0.0, 'Lp': 0.0, 'FDFD Calls': 0,
                        'RunDir': run_output_dir, 'BestX': json.dumps(None),
                    })
                    pd.DataFrame(results).to_csv(csv_path, index=False)
                    _restart_process(out_dir)
                    continue
                finally:
                    # Always stop the heartbeat thread, whether func()
                    # returned normally, raised (caught above), or -- this
                    # is the case we can't actually catch -- the process
                    # gets killed externally mid-call, in which case this
                    # finally never runs anyway and the heartbeat thread
                    # dies with the process, which is fine: it's a daemon
                    # thread with nothing left to clean up.
                    heartbeat_stop.set()

                elapsed = time.time() - start_t

                # --- Enforce Budget Limit on Results ---
                limit = n_evals

                # Truncate histories to the configured limit
                run_history = objectives.convergence_history[:limit]
                run_fom = objectives.fom_history[:limit]
                run_gamma = objectives.gamma_history[:limit]
                run_lp = objectives.lp_history[:limit]
                run_x = objectives.x_history[:limit]

                # Calculate metrics based ONLY on limited history
                if run_history:
                    best_idx = np.argmin(run_history)
                    score = run_history[best_idx]
                    fom_val = run_fom[best_idx]
                    gamma_val = run_gamma[best_idx]
                    lp_val = run_lp[best_idx]
                    best_x_this_round = run_x[best_idx]
                else:
                    score = 1e7
                    fom_val = 0.0
                    gamma_val = 0.0
                    lp_val = 0.0
                    best_x_this_round = None

                # Save histories for this specific run, including the full
                # design-vector trace (needed to regenerate the full report
                # -- e.g. the winner's field plots -- without re-running the
                # optimization).
                with open(os.path.join(run_output_dir, 'history.json'), 'w') as f:
                    json.dump({'convergence': run_history, 'fom': run_fom, 'gamma': run_gamma,
                               'lp': run_lp, 'x': run_x}, f, indent=4)

                # Scale time linearly if overrun occurred (for fair comparison)
                actual_evals = len(objectives.convergence_history)
                if actual_evals > limit:
                    elapsed = elapsed * (limit / actual_evals)

                results.append({
                    'Algorithm': name,
                    'Round': round_num,
                    'Cost': score,
                    'Time': elapsed,
                    'FOM': fom_val,
                    'Gamma': gamma_val,
                    'Lp': lp_val,
                    'FDFD Calls': actual_evals,
                    'RunDir': run_output_dir,
                    'BestX': json.dumps(best_x_this_round),
                })

                snap_after = _resource_snapshot()
                delta_str = ""
                if snap_before['rss_mb'] is not None and snap_after['rss_mb'] is not None:
                    delta_str = f" | dRSS: {snap_after['rss_mb'] - snap_before['rss_mb']:+.0f}MB"
                print(f"Round {round_num} | {name.ljust(15)} | Cost: {score:.4e} | Time: {elapsed:.2f}s"
                      f"{_format_snapshot(snap_after)}{delta_str}")

                # Written after every round/algorithm (not just once at the
                # end) so a crash -- even an unhandled/external one -- never
                # loses more than whatever's currently in progress.
                pd.DataFrame(results).to_csv(csv_path, index=False)

                # Restart before the next algorithm: several optimizer
                # libraries (see _restart_process's docstring) permanently
                # retain multiple GB each that this process would otherwise
                # carry for the rest of a multi-day sweep. On Windows this
                # is a no-op and the loop just continues in-process.
                _restart_process(out_dir)

    # 3. Process Final Results
    df = pd.DataFrame(results)
    if df.empty or 'Cost' not in df.columns or df['Cost'].isnull().all():
        print("No valid results were generated. Exiting analysis.")
        return

    # Save detailed metrics to CSV (includes 'BestX' -- enough on its own,
    # together with each round's history.json, to fully regenerate the
    # report later via fdfd_regenerate_report.py without re-running the
    # benchmark itself).
    df.to_csv(csv_path, index=False)

    try:
        generate_full_report(df, out_dir)
    except Exception:
        # The CSV + per-round history/config are already safely on disk at
        # this point. Don't let a failure here (e.g. a plotting or solver
        # hiccup on the winning design) look like silent data loss -- log it
        # and tell the user how to pick the report back up.
        err_path = os.path.join(out_dir, "Report_Generation_Error.log")
        with open(err_path, 'w') as f:
            f.write(traceback.format_exc())
        print(f"\nFull report generation FAILED -- see {err_path}")
        print(f"Results (CSV + per-round histories) are safe. Re-run:\n"
              f"  python fdfd_regenerate_report.py \"{os.path.abspath(out_dir)}\"")
        raise

    print("\nBenchmark complete.")

if __name__ == "__main__":
    import sys
    # Optional: `python fdfd_benchmark_benchmark.py <existing_out_dir>` resumes
    # that run instead of starting a fresh one -- see main()'s docstring.
    positional_args = [arg for arg in sys.argv[1:] if not arg.startswith('-')]
    main(out_dir=positional_args[0] if positional_args else None)
