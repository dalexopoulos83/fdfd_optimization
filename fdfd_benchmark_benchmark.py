import os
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
        algo_x_norm = np.array(json.loads(row['BestX']))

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


def main():
    """
    Main script to orchestrate the optimization benchmark.
    """
    # 1. Setup
    out_dir = f"Fiber_Opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output will be saved to: {os.path.abspath(out_dir)}")

    results = []

    mapping = optimizers.get_optimizer_mapping()

    # 2. Run Benchmark Loop
    print(f"Benchmarking started...")
    for r in range(config.OPT_CFG['n_rounds']):
        for alg_id in config.OPT_CFG['algorithms']:
            if alg_id in mapping:
                name, func = mapping[alg_id]
                objectives.convergence_history = [] # Reset history for this run
                objectives.fom_history = []  # Reset FOM history
                objectives.gamma_history = []  # Reset Gamma history
                objectives.lp_history = []  # Reset Lp history
                objectives.x_history = []  # Reset design-vector history
                start_t = time.time()

                run_dir_name = f"round_{r+1:02d}_{name.replace(' ', '_').replace('(', '').replace(')', '')}"
                run_output_dir = os.path.abspath(os.path.join(out_dir, run_dir_name))
                os.makedirs(run_output_dir, exist_ok=True)

                # Save full configuration for reproducibility
                with open(os.path.join(run_output_dir, 'config.json'), 'w') as f:
                    json.dump(config.FULL_CFG, f, indent=4)

                # Run the optimization function
                _ = func(config.OPT_CFG['n_evals'], 42 + r)

                elapsed = time.time() - start_t

                # --- Enforce Budget Limit on Results ---
                limit = config.OPT_CFG['n_evals']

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
                    'Round': r+1,
                    'Cost': score,
                    'Time': elapsed,
                    'FOM': fom_val,
                    'Gamma': gamma_val,
                    'Lp': lp_val,
                    'FDFD Calls': actual_evals,
                    'RunDir': run_output_dir,
                    'BestX': json.dumps(best_x_this_round),
                })

                print(f"Round {r+1} | {name.ljust(15)} | Cost: {score:.4e} | Time: {elapsed:.2f}s")

    # 3. Process Final Results
    df = pd.DataFrame(results)
    if df.empty or 'Cost' not in df.columns or df['Cost'].isnull().all():
        print("No valid results were generated. Exiting analysis.")
        return

    # Save detailed metrics to CSV (includes 'BestX' -- enough on its own,
    # together with each round's history.json, to fully regenerate the
    # report later via fdfd_regenerate_report.py without re-running the
    # benchmark itself).
    df.to_csv(os.path.join(out_dir, "Benchmark_Detailed_Metrics.csv"), index=False)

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
    main()
