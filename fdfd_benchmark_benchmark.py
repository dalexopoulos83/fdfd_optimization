import os
import time
import pandas as pd
import numpy as np
from datetime import datetime

# Import from our new modules
import fdfd_benchmark_config as config
import fdfd_benchmark_simulation as simulation
import fdfd_benchmark_plotting as plotting
import fdfd_benchmark_objectives as objectives
import fdfd_benchmark_optimizers as optimizers
import fdfd_benchmark_analysis as analysis

def main():
    """
    Main script to orchestrate the optimization benchmark.
    """
    # 1. Setup
    out_dir = f"Fiber_Opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output will be saved to: {os.path.abspath(out_dir)}")

    results = []
    convergence_data = {}
    fom_data = {}
    
    mapping = optimizers.get_optimizer_mapping()

    # 2. Run Benchmark Loop
    print(f"🚀 Benchmarking started...")
    for r in range(config.OPT_CFG['n_rounds']):
        for alg_id in config.OPT_CFG['algorithms']:
            if alg_id in mapping:
                name, func = mapping[alg_id]
                objectives.convergence_history = [] # Reset history for this run
                objectives.fom_history = [] # Reset FOM history
                start_t = time.time()
                
                # Run the optimization function
                score = 1e7 # Default to high cost
                try:
                    score = func(config.OPT_CFG['n_evals'], 42 + r)
                except objectives.BudgetExceededError as e:
                    print(f"INFO: {name} hard-stopped by budget limit ({e}). Collecting partial results.")
                    # The optimizer was stopped. The best score is the minimum from the history.
                    if objectives.convergence_history:
                        valid_costs = [c for c in objectives.convergence_history if c < 1e7]
                        if valid_costs:
                            score = np.min(valid_costs)
                
                elapsed = time.time() - start_t
                
                # Calculate FOM for this specific run
                fom_val = 0.0
                
                # Optimization: Retrieve FOM from history instead of re-simulating
                if objectives.convergence_history:
                    # Find the index of the best cost (score) in the history
                    # We use argmin on history because 'score' from optimizer might have slight float diffs
                    best_idx = np.argmin(objectives.convergence_history)
                    best_hist_cost = objectives.convergence_history[best_idx]
                    if abs(best_hist_cost - score) < 1e-6 and best_idx < len(objectives.fom_history):
                        fom_val = objectives.fom_history[best_idx]

                results.append({'Algorithm': name, 'Round': r+1, 'Cost': score, 'Time': elapsed, 'FOM': fom_val})
                
                if name not in convergence_data:
                    convergence_data[name] = []
                convergence_data[name].append(list(objectives.convergence_history))
                
                if name not in fom_data:
                    fom_data[name] = []
                fom_data[name].append(list(objectives.fom_history))
                
                print(f"Round {r+1} | {name.ljust(15)} | Cost: {score:.4e} | Time: {elapsed:.2f}s")

    # 3. Process Final Results
    df = pd.DataFrame(results)
    if df.empty or 'Cost' not in df.columns or df['Cost'].isnull().all():
        print("⚠️ No valid results were generated. Exiting analysis.")
        return
        
    best_idx = df['Cost'].idxmin()
    best_cost = df.loc[best_idx, 'Cost']
    best_algo = df.loc[best_idx, 'Algorithm']
    best_x_norm = objectives.history_dict[best_cost]

    # Save detailed metrics to CSV
    df.to_csv(os.path.join(out_dir, "Benchmark_Detailed_Metrics.csv"), index=False)
    
    # 4. Final high-fidelity run of the winner
    print("\n🔬 Analyzing the best result...")
    win_solver, radii = simulation.get_solver_instance(best_x_norm)
    win_solver.solve()
    
    conf, _, is_valid, best_mode = simulation.calculate_power_confinement(win_solver, *radii)
    neff_real = np.real(win_solver.neff_q[best_mode])
    neff_imag = np.abs(np.imag(win_solver.neff_q[best_mode]))
    loss_db = analysis.calculate_db_loss(neff_imag, config.SIM_CFG['wavelength'])
    prop_dist = config.SIM_CFG['wavelength'] / (4 * np.pi * neff_imag) if neff_imag > 1e-12 else 0.0
    gamma = simulation.calculate_gamma_vectorial(win_solver, best_mode, radii, config.SIM_CFG['wavelength'])
    gvd = simulation.calculate_gvd(best_x_norm, config.SIM_CFG['wavelength'])

    w_m = config.SIM_CFG['wavelength'] * 1e-6
    k0 = 2 * np.pi / w_m
    beta = k0 * neff_real

    # 5. Post-Analysis and Reporting
    sens_dict = analysis.run_sensitivity_check(best_x_norm)
    yield_pct = analysis.run_tolerance_study(best_x_norm)
    rank_summary = df.groupby('Algorithm').agg({'Cost': ['mean', 'std'], 'Time': 'mean'})
    rank_summary.columns = ['Avg Cost', 'Std Cost', 'Avg Time (s)']
    rank_summary = rank_summary.sort_values('Avg Cost')

    # Generate Convergence Plots
    analysis.plot_convergence(convergence_data, out_dir)
    
    # Generate FOM Convergence Plot
    analysis.plot_fom_convergence(fom_data, out_dir)

    # Generate Ranking Plot
    analysis.plot_algorithm_ranking(rank_summary, out_dir)

    # Generate Dispersion Curve for the best result
    analysis.plot_dispersion_curve(best_x_norm, config.SIM_CFG['wavelength'], out_dir)

    # Generate Final Report (Console + File)
    report_path = os.path.join(out_dir, "Optimization_Summary.txt")
    analysis.generate_final_report(report_path, best_cost, dict(zip(config.PARAM_NAMES, simulation.denormalize(best_x_norm))), 
                                  neff_real, neff_imag, loss_db, sens_dict, yield_pct, rank_summary, is_valid, best_algo, prop_dist, gvd, gamma, k0, beta)

    # Plot the fields of the winning design
    print("🖼️  Generating final field plots...")
    plotting.plotFields(win_solver, np.array([0]), config.SIM_CFG['nmodes'], best_mode, config.SIM_CFG['N'], config.SIM_CFG['N'], 
                        config.SIM_CFG['Lx'], config.SIM_CFG['Ly'], 0, "Optimized_Design", 
                        os.path.join(out_dir, "FieldPlot"), True, radii=radii)

    print("\n✅ Benchmark complete.")

if __name__ == "__main__":
    main()