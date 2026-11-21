import os
import sys
import time
import signal
import subprocess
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


def generate_full_report(df, out_dir, override_best_round=None, override_winner_idx=None):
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

    override_best_round: optional {algorithm_name: round_num} -- forces
    that algorithm's entry in Best_Designs_Matrix/the combined field plots
    to come from that specific round instead of its lowest-Cost one (e.g.
    when the lowest-Cost round turns out to be a degenerate mode by the
    core/gap balance diagnostic -- see calculate_core_gap_balance). Only
    affects which round represents that algorithm in the per-algorithm
    comparison; rank_summary (Avg/Std Cost etc.) is computed from the full
    df beforehand and is intentionally left untouched, since those stats
    describe the algorithm's behavior across all its rounds, not just the
    one chosen to represent it visually.

    override_winner_idx: optional df row index -- forces the single
    overall "winner" (Optimization_Summary.txt headline, FieldPlot_*, GVD,
    sensitivity/tolerance study) to come from that row instead of
    df['Cost'].idxmin(). Same rationale as override_best_round: the raw
    global min-cost row can be an invalid design under a validity gate
    added after the run (e.g. the near-cutoff-mode gate -- see
    calculate_power_confinement), and re-solving every row to find the
    best *valid* one here would be far too slow for routine report
    regeneration, so the caller is expected to have done that check
    externally and pass the resulting row index in.
    """
    best_idx = override_winner_idx if override_winner_idx is not None else df['Cost'].idxmin()
    best_cost = df.loc[best_idx, 'Cost']
    best_algo = df.loc[best_idx, 'Algorithm']
    best_x_norm = np.array(json.loads(df.loc[best_idx, 'BestX']))

    # 4. Final high-fidelity run of the winner
    print("\nAnalyzing the best result...")
    win_solver, radii = simulation.get_solver_instance(best_x_norm)
    win_solver.solve()

    conf, _, is_valid, _, best_mode = simulation.calculate_power_confinement(win_solver, *radii)
    # Diagnostic only (see calculate_core_gap_balance's docstring) -- how
    # much of the confined energy sits in the Si core vs. the plasmonic
    # gap, as opposed to just the combined core+gap number `conf` is. Does
    # not affect mode selection, validity, or the optimizer's cost at all.
    conf_core, conf_gap, gap_share = simulation.calculate_core_gap_balance(win_solver, best_mode, *radii)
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
                                  neff_real, neff_imag, loss_db, sens_dict, yield_pct, rank_summary, is_valid, best_algo, prop_dist, gvd, gamma, k0, beta, aeff,
                                  conf_core=conf_core, conf_gap=conf_gap, gap_share=gap_share)

    # Plot the fields of the winning design
    print("Generating final field plots...")
    plotting.plotFields(win_solver, np.array([0]), config.SIM_CFG['nmodes'], best_mode, config.SIM_CFG['N'], config.SIM_CFG['N'],
                        config.SIM_CFG['Lx'], config.SIM_CFG['Ly'], 0, "Optimized_Design",
                        os.path.join(out_dir, "FieldPlot"), True, radii=radii)

    # 6. Per-Algorithm Best Designs: matrix + combined field/profile comparison
    print("\nAnalyzing best design per algorithm...")
    best_per_algo = df.loc[df.groupby('Algorithm')['Cost'].idxmin()]
    if override_best_round:
        for algo_name, round_num in override_best_round.items():
            override_rows = df[(df['Algorithm'] == algo_name) & (df['Round'] == round_num)]
            if override_rows.empty:
                print(f"  Warning: override_best_round requested {algo_name} round {round_num}, "
                      f"but no such row exists in df -- keeping its lowest-Cost round instead.")
                continue
            best_per_algo = best_per_algo[best_per_algo['Algorithm'] != algo_name]
            best_per_algo = pd.concat([best_per_algo, override_rows.iloc[[0]]])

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
        _, _, algo_valid, _, algo_mode = simulation.calculate_power_confinement(algo_solver, *algo_radii)
        algo_conf_core, algo_conf_gap, algo_gap_share = simulation.calculate_core_gap_balance(algo_solver, algo_mode, *algo_radii)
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
            # algo_prop_dist is in um, algo_gamma in 1/(W*m): FOM = Gamma*Lp
            # needs Lp in meters, same *1e-6 as generate_final_report's FOM
            # line and both _core objective functions -- missing it here
            # made every Best_Designs_Matrix FOM column 1e6x too large.
            'FOM': algo_gamma * algo_prop_dist * 1e-6, 'Mode_Valid': algo_valid,
            # Diagnostic only (calculate_core_gap_balance) -- how the mode's
            # confined energy splits between the Si core and the plasmonic
            # gap. Not a validity gate and doesn't affect the optimizer's
            # cost; flags a design that's degenerated to one side even
            # though it passed the combined core+gap confinement gate.
            'Conf_Core_pct': algo_conf_core * 100, 'Conf_Gap_pct': algo_conf_gap * 100,
            'Gap_Share_pct': algo_gap_share * 100,
        })
        matrix_rows.append(matrix_row)

        field_entries.append({'name': algo_name, 'solver': algo_solver, 'mode': algo_mode, 'radii': algo_radii})

    best_designs_df = pd.DataFrame(matrix_rows)
    analysis.render_best_designs_matrix(best_designs_df, out_dir, filename="Best_Designs_Matrix")

    print("Generating combined per-algorithm field/profile comparison plots...")
    plotting.plot_combined_normalized_fields(field_entries, out_dir, filename="Combined_NormalizedE_Fields")
    plotting.plot_combined_profiles(field_entries, out_dir, filename="Combined_Profiles")

    print("\nFull report generation complete.")


def _resource_snapshot(pid=None):
    """Best-effort resource snapshot for diagnosing the full-sweep's silent
    deaths (external kill, no Python traceback at all). Every field is None
    where unavailable rather than raising -- `resource` is POSIX-only and
    only applies to the calling process (so only used for `pid=None`), and
    `psutil` may not be installed everywhere -- so this degrades gracefully
    instead of breaking the run it's trying to help debug.

    Each round now runs in its own child process (see _run_one_round/main)
    instead of doing the optimizer call in this supervisor process, so
    `pid` should normally be that child's pid: its RSS is what actually
    matters for OOM risk, and -- unlike a self-exec'd process reusing this
    supervisor's own PID -- a genuinely distinct pid is unambiguous, live
    memory, not a lifetime-of-the-PID high-water mark. `pid=None` (the
    supervisor's own usage) is only informational now; it should stay flat
    across rounds since no per-round work happens in this process anymore.

    - rss_mb: the target process's memory footprint.
    - sys_avail_mb / sys_percent: whole-machine memory pressure -- distinct
      from rss_mb because the OOM killer's decision is about total system
      memory, not just one process; if something else on the machine is
      also under pressure, rss_mb alone wouldn't show that.
    - children: live child process count of the target. Each
      `evaluate_batch` call closes its own Pool, so this should return to 0
      once a round's optimizer call finishes; a count that doesn't points
      at leaked/zombie multiprocessing workers specifically.
    - open_fds: open file descriptor count of the target. Each
      multiprocessing.Pool allocates POSIX semaphores/pipes; a steadily
      climbing count here is the other classic symptom of imperfect Pool
      cleanup.
    """
    snap = {'rss_mb': None, 'sys_avail_mb': None, 'sys_percent': None,
            'children': None, 'open_fds': None}
    if pid is None:
        try:
            import resource
            snap['rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB -> MB on Linux
        except Exception:
            pass
    try:
        import psutil
        p = psutil.Process(pid) if pid is not None else psutil.Process()
        snap['rss_mb'] = p.memory_info().rss / (1024 * 1024)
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


def _start_heartbeat(label, pid=None, interval_s=60):
    """Background daemon thread that logs a resource snapshot every
    interval_s seconds while a round's subprocess is in flight (several
    algorithms here run 500-900+ seconds). Without this, a death mid-round
    would leave a multi-minute blind spot with no information in it at all.
    Returns a threading.Event; set() it once the call returns to stop the
    thread (always do this in a finally so it stops even if the call
    raises)."""
    import threading
    stop_event = threading.Event()

    def _loop():
        tick = 0
        while not stop_event.wait(interval_s):
            tick += 1
            print(f"  [heartbeat] {label} still running ({tick * interval_s}s)"
                  f"{_format_snapshot(_resource_snapshot(pid))}", flush=True)

    threading.Thread(target=_loop, daemon=True).start()
    return stop_event


def _load_completed_round(run_output_dir, name, round_num, n_evals):
    """Reconstructs a results row from an already-completed round/algorithm's
    history.json, if one exists with the expected number of evaluations.
    Returns None if it needs to be (re-)run.

    This is now the single source of truth for turning a finished round's
    history.json into a results row -- both for a round that just finished
    in its own subprocess (see _run_one_round/main) and for one resumed from
    a previous, separately-launched invocation of this script.

    Elapsed Time is read from history.json's 'elapsed' key when present
    (written by _run_one_round); older history.json files from before that
    key existed fall back to NaN, which only affects the informational 'Avg
    Time' stat, not Cost/BestX or anything the winner-analysis pipeline
    needs."""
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
        'Time': h.get('elapsed', float('nan')), 'FOM': h.get('fom', [None])[best_idx],
        'Gamma': h.get('gamma', [None])[best_idx], 'Lp': h.get('lp', [None])[best_idx],
        'FDFD Calls': len(run_history), 'RunDir': run_output_dir,
        'BestX': json.dumps(h.get('x', [None])[best_idx]),
    }


def _run_one_round(alg_id, n_evals, seed, run_output_dir):
    """
    Runs exactly one (algorithm, round) pair to completion and writes its
    history.json -- the entire unit of work a --run-round child process
    performs (see main()'s docstring for why this now runs in its own
    process rather than inline in the supervisor).
    """
    mapping = optimizers.get_optimizer_mapping()
    name, func = mapping[alg_id]

    objectives.convergence_history = []
    objectives.fom_history = []
    objectives.gamma_history = []
    objectives.lp_history = []
    objectives.x_history = []

    start_t = time.time()
    _ = func(n_evals, seed)
    elapsed = time.time() - start_t

    # --- Enforce Budget Limit on Results ---
    limit = n_evals
    run_history = objectives.convergence_history[:limit]
    run_fom = objectives.fom_history[:limit]
    run_gamma = objectives.gamma_history[:limit]
    run_lp = objectives.lp_history[:limit]
    run_x = objectives.x_history[:limit]

    # Scale time linearly if overrun occurred (for fair comparison)
    actual_evals = len(objectives.convergence_history)
    if actual_evals > limit:
        elapsed = elapsed * (limit / actual_evals)

    # Save histories for this specific run, including the full design-vector
    # trace (needed to regenerate the full report -- e.g. the winner's field
    # plots -- without re-running the optimization) and the elapsed time (so
    # _load_completed_round can report real timing, not just NaN, whether
    # this round is picked up moments later by main() or resumed from a
    # separate invocation entirely).
    with open(os.path.join(run_output_dir, 'history.json'), 'w') as f:
        json.dump({'convergence': run_history, 'fom': run_fom, 'gamma': run_gamma,
                   'lp': run_lp, 'x': run_x, 'elapsed': elapsed}, f, indent=4)


def _run_round_worker(alg_id, n_evals, seed, run_output_dir):
    """
    Entry point for a `--run-round` child process (see main()). Runs
    _run_one_round and translates any exception into a round_error.log next
    to this round's history.json plus a non-zero exit code, so the
    supervisor can tell "this round's code raised" (error log present) apart
    from "this round's process was killed externally, e.g. OOM" (no error
    log, non-zero/negative return code) without needing to parse anything
    from stdout/stderr.
    """
    try:
        _run_one_round(alg_id, n_evals, seed, run_output_dir)
    except Exception:
        err_path = os.path.join(run_output_dir, 'round_error.log')
        with open(err_path, 'w') as f:
            f.write(traceback.format_exc())
        print(f"Round subprocess FAILED -- see {err_path}")
        sys.exit(1)


def main(out_dir=None):
    """
    Main script to orchestrate the optimization benchmark.

    Resilient to a crash partway through -- an earlier version of this loop
    ran every round's optimizer call directly in this supervisor process and
    died silently (no Python traceback, consistent with an external OOM
    kill) after accumulating memory across rounds: several optimizer
    libraries (scikit-optimize/Bayesian-GP, scipy's shgo and
    differential_evolution, PyGAD) were each found to permanently retain
    multiple GB per round that a same-process loop would carry for the rest
    of a multi-day, 11-algorithm x 100-round sweep. Each (algorithm, round)
    pair now runs in its own freshly-spawned child process (_run_round_worker,
    launched via `--run-round` below) instead -- the OS reclaims that
    process's memory unconditionally on exit, with no dependence on any
    library ever actually freeing what it allocated. A child killed
    externally (e.g. by the OOM killer) is visible directly as a negative
    return code (POSIX: -signal number) instead of a silent hang.

    Each round/algorithm's result is written to the CSV immediately after it
    finishes, not just once at the very end, and passing an existing
    `out_dir` (or `python fdfd_benchmark_benchmark.py <existing_dir>` from
    the CLI) resumes from whatever round/algorithm pairs are already
    complete on disk (recognized by a full-length history.json) instead of
    redoing them.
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
                name, _func = mapping[alg_id]
                round_num = r + 1
                n_evals = config.OPT_CFG['n_evals']
                seed = 42 + r
                run_dir_name = f"round_{round_num:02d}_{name.replace(' ', '_').replace('(', '').replace(')', '')}"
                run_output_dir = os.path.abspath(os.path.join(out_dir, run_dir_name))

                resumed = _load_completed_round(run_output_dir, name, round_num, n_evals) if resuming else None
                if resumed is not None:
                    results.append(resumed)
                    print(f"Round {round_num} | {name.ljust(15)} | Cost: {resumed['Cost']:.4e} | (resumed from disk)")
                    continue

                os.makedirs(run_output_dir, exist_ok=True)

                # Save full configuration for reproducibility
                with open(os.path.join(run_output_dir, 'config.json'), 'w') as f:
                    json.dump(config.FULL_CFG, f, indent=4)

                cmd = [sys.executable, os.path.abspath(__file__),
                       '--run-round', alg_id, str(n_evals), str(seed), run_output_dir]
                proc = subprocess.Popen(cmd)
                heartbeat_stop = _start_heartbeat(f"Round {round_num} | {name}", pid=proc.pid)
                try:
                    returncode = proc.wait()
                finally:
                    heartbeat_stop.set()

                if returncode != 0:
                    if returncode < 0:
                        try:
                            sig_desc = f"signal {-returncode} ({signal.Signals(-returncode).name})"
                        except ValueError:
                            sig_desc = f"signal {-returncode}"
                        reason = f"killed by {sig_desc}" + (" -- likely OOM" if -returncode == getattr(signal, 'SIGKILL', None) else "")
                    else:
                        reason = f"exit code {returncode}"
                    err_path = os.path.join(run_output_dir, 'round_error.log')
                    note = f"see {err_path}" if os.path.exists(err_path) else "no round_error.log -- killed externally"
                    print(f"Round {round_num} | {name.ljust(15)} FAILED ({reason}) -- {note}; continuing.")
                    results.append({
                        'Algorithm': name, 'Round': round_num, 'Cost': 1e7, 'Time': float('nan'),
                        'FOM': 0.0, 'Gamma': 0.0, 'Lp': 0.0, 'FDFD Calls': 0,
                        'RunDir': run_output_dir, 'BestX': json.dumps(None),
                    })
                    pd.DataFrame(results).to_csv(csv_path, index=False)
                    continue

                loaded = _load_completed_round(run_output_dir, name, round_num, n_evals)
                if loaded is None:
                    # Subprocess exited 0 but didn't leave a usable
                    # history.json -- treat it the same as any other failure
                    # rather than crashing the whole sweep over one round.
                    print(f"Round {round_num} | {name.ljust(15)} FAILED (no usable history.json despite exit 0); continuing.")
                    results.append({
                        'Algorithm': name, 'Round': round_num, 'Cost': 1e7, 'Time': float('nan'),
                        'FOM': 0.0, 'Gamma': 0.0, 'Lp': 0.0, 'FDFD Calls': 0,
                        'RunDir': run_output_dir, 'BestX': json.dumps(None),
                    })
                    pd.DataFrame(results).to_csv(csv_path, index=False)
                    continue

                results.append(loaded)
                print(f"Round {round_num} | {name.ljust(15)} | Cost: {loaded['Cost']:.4e} | Time: {loaded['Time']:.2f}s"
                      f"{_format_snapshot(_resource_snapshot())}")

                # Written after every round/algorithm (not just once at the
                # end) so a crash -- even an unhandled/external one -- never
                # loses more than whatever's currently in progress.
                pd.DataFrame(results).to_csv(csv_path, index=False)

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
    if len(sys.argv) > 1 and sys.argv[1] == '--run-round':
        # Internal: `python fdfd_benchmark_benchmark.py --run-round <alg_id>
        # <n_evals> <seed> <run_output_dir>` -- how main() spawns each
        # (algorithm, round) pair as its own child process. Not meant to be
        # invoked by hand.
        _, alg_id, n_evals_s, seed_s, run_output_dir = sys.argv[1:6]
        _run_round_worker(alg_id, int(n_evals_s), int(seed_s), run_output_dir)
    else:
        # Optional: `python fdfd_benchmark_benchmark.py <existing_out_dir>`
        # resumes that run instead of starting a fresh one -- see main()'s
        # docstring.
        positional_args = [arg for arg in sys.argv[1:] if not arg.startswith('-')]
        main(out_dir=positional_args[0] if positional_args else None)
