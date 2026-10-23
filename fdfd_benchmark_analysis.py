import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives
import fdfd_benchmark_simulation as simulation
def calculate_db_loss(n_imag, wavelength_um):
    """Converts the imaginary part of neff to Confinement Loss in dB/m."""
    wavelength_m = wavelength_um * 1e-6
    if n_imag <= 0: return 0.0
    return (40 * np.pi / (wavelength_m * np.log(10))) * n_imag

def run_sensitivity_check(best_x_norm):
    """Performs a local sensitivity analysis around the best found point.
    The +/- perturbation for every parameter is evaluated in one parallel batch."""
    epsilon = 0.01
    base_cost = objectives.objective_core_logic(best_x_norm)

    perturbed = []
    for i in range(len(config.PARAM_NAMES)):
        x_up = np.array(best_x_norm); x_up[i] = np.clip(x_up[i] + epsilon, 0, 1)
        x_dn = np.array(best_x_norm); x_dn[i] = np.clip(x_dn[i] - epsilon, 0, 1)
        perturbed.append(x_up)
        perturbed.append(x_dn)

    costs = objectives.evaluate_batch(np.array(perturbed))

    sens_results = {}
    for i, name in enumerate(config.PARAM_NAMES):
        cost_up, cost_dn = costs[2 * i], costs[2 * i + 1]
        grad = (abs(cost_up - base_cost) + abs(cost_dn - base_cost)) / (2 * epsilon)
        sens_results[name] = grad
    return sens_results

def run_tolerance_study(best_x_norm, n_samples=30):
    """Estimates fabrication yield by adding noise to the best parameters.
    The noisy samples are evaluated in one parallel batch.

    A sample passes if it keeps at least 75% of the nominal design's FOM
    (gamma * Lp) and is not caught by the validity penalty.

    The criterion used to be a fraction of the cost, which only works for
    one sign of cost: `1.25 * base_cost` failed every sample of a negative
    cost, and its `0.75 * base_cost` replacement failed every sample once
    the penalty tail made the cost positive (Fiber_Opt_20261011_113927:
    base 2.22, threshold 1.66, yield 0%). A percentage of a log-scale cost
    with a penalty offset has no physical meaning anyway; a percentage of
    the FOM does, and is the quantity the paper reports.
    """
    _, base_fom, _, _ = objectives._evaluate_pure(best_x_norm)
    fom_threshold = 0.75 * base_fom
    samples = np.array([np.clip(best_x_norm + np.random.normal(0, 0.02, len(config.PARAM_NAMES)), 0, 1) for _ in range(n_samples)])
    noisy_costs = objectives.evaluate_batch(samples)
    # evaluate_batch appends each sample's FOM to fom_history in order.
    noisy_foms = objectives.fom_history[-n_samples:]
    # The validity penalty is 1000 exactly at a gate boundary; anything near
    # that is an invalid mode whose FOM shouldn't count.
    passed = sum(1 for c, f in zip(noisy_costs, noisy_foms) if c < 100 and f >= fom_threshold)
    return (passed / n_samples) * 100

def plot_convergence(convergence_data, out_dir, filename="Convergence_Plot.pdf", max_evals=None):
    """Generates a plot of the average optimization convergence for each algorithm."""
    plt.figure(figsize=(10, 6))
    for alg_name, runs in convergence_data.items():
        processed_runs = []
        for run in runs:
            if max_evals is not None:
                run = run[:max_evals]
            
            if not run or np.min(run) > 1e5: continue
            cum_min = np.minimum.accumulate(run)
            processed_runs.append(cum_min)
        
        if not processed_runs: continue
        
        max_len = max(len(r) for r in processed_runs)
        padded_runs = [np.pad(r, (0, max_len - len(r)), 'edge') for r in processed_runs]
        
        avg_trace = np.mean(padded_runs, axis=0)
        plt.plot(avg_trace, label=alg_name, linewidth=2)
        
    plt.xlabel('Evaluations')
    plt.ylabel('Best Cost Found')
    plt.title('Algorithm Convergence (Avg over Rounds)')
    if plt.gca().get_lines():
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()

    base_path = os.path.join(out_dir, filename.rsplit('.', 1)[0])
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

def _plot_best_so_far(metric_data, out_dir, filename, ylabel, title, yscale='log', max_evals=None):
    """Generates a plot of the average best-found-so-far value of a per-eval metric,
    for each algorithm (used for FOM, Gamma and Lp convergence plots)."""
    plt.figure(figsize=(10, 6))
    for alg_name, runs in metric_data.items():
        processed_runs = []
        for run in runs:
            if max_evals is not None:
                run = run[:max_evals]

            if not run: continue
            # We want the maximum value found up to point i (cumulative max)
            cum_max = np.maximum.accumulate(run)
            processed_runs.append(cum_max)

        if not processed_runs: continue

        max_len = max(len(r) for r in processed_runs)
        padded_runs = [np.pad(r, (0, max_len - len(r)), 'edge') for r in processed_runs]

        avg_trace = np.mean(padded_runs, axis=0)
        plt.plot(avg_trace, label=alg_name, linewidth=2)

    plt.xlabel('Evaluations')
    plt.ylabel(ylabel)
    plt.title(title)
    if yscale:
        plt.yscale(yscale)
    if plt.gca().get_lines():
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()

    base_path = os.path.join(out_dir, filename.rsplit('.', 1)[0])
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

def plot_fom_convergence(fom_data, out_dir, filename="FOM_Convergence_Plot.pdf", max_evals=None):
    """Generates a plot of the average FOM convergence (max found so far) for each algorithm."""
    _plot_best_so_far(fom_data, out_dir, filename,
                       'Best FOM Found (1/W) [Log Scale]', 'FOM Convergence (Higher is Better)',
                       yscale='log', max_evals=max_evals)

def plot_gamma_convergence(gamma_data, out_dir, filename="Gamma_Convergence_Plot.pdf", max_evals=None):
    """Generates a plot of the average nonlinear coefficient (Gamma) convergence
    (max found so far) for each algorithm."""
    _plot_best_so_far(gamma_data, out_dir, filename,
                       'Best Gamma Found (1/(W.m)) [Log Scale]', 'Nonlinear Coefficient (Gamma) Convergence (Higher is Better)',
                       yscale='log', max_evals=max_evals)

def plot_lp_convergence(lp_data, out_dir, filename="Lp_Convergence_Plot.pdf", max_evals=None):
    """Generates a plot of the average propagation length (Lp) convergence
    (max found so far) for each algorithm."""
    _plot_best_so_far(lp_data, out_dir, filename,
                       'Best Propagation Length Found (um) [Log Scale]', 'Propagation Length (Lp) Convergence (Higher is Better)',
                       yscale='log', max_evals=max_evals)

def plot_algorithm_ranking(rank_df, out_dir, filename="Algorithm_Ranking.pdf"):
    """Generates bar charts for algorithm ranking by cost and time."""
    full_df = rank_df.reset_index()
    df = full_df[full_df['Avg Cost'] < 1e5].copy()
    
    if len(df) < len(full_df):
        print(f"Excluding {len(full_df) - len(df)} failed algorithms from ranking plot (Cost > 1e5).")

    if df.empty:
        print("No successful algorithms to plot for ranking.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.bar(df['Algorithm'], df['Avg Cost'], yerr=df['Std Cost'], capsize=5, color='skyblue', edgecolor='black', alpha=0.7)
    ax1.set_title('Average Cost (Lower is Better)')
    ax1.set_ylabel('Cost')
    ax1.set_xlabel('Algorithm')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    ax1.tick_params(axis='x', rotation=45)
    
    ax2.bar(df['Algorithm'], df['Avg Time (s)'], color='salmon', edgecolor='black', alpha=0.7)
    ax2.set_title('Average Execution Time')
    ax2.set_ylabel('Time (s)')
    ax2.set_xlabel('Algorithm')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()

    base_path = os.path.join(out_dir, filename.rsplit('.', 1)[0])
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

def render_best_designs_matrix(matrix_df, out_dir, filename="Best_Designs_Matrix"):
    """Saves the per-algorithm best-design matrix as CSV and as a rendered table image."""
    csv_path = os.path.join(out_dir, filename + ".csv")
    matrix_df.to_csv(csv_path, index=False)

    n_rows, n_cols = matrix_df.shape
    fig_height = 0.6 * (n_rows + 1)
    fig, ax = plt.subplots(figsize=(max(10, 1.6 * n_cols), max(2.5, fig_height)))
    ax.axis('off')

    cell_text = [[f"{v:.4g}" if isinstance(v, (int, float, np.floating)) and not isinstance(v, (bool, np.bool_)) else str(v)
                  for v in row]
                 for row in matrix_df.itertuples(index=False)]
    table = ax.table(cellText=cell_text, colLabels=matrix_df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    ax.set_title('Best Design per Algorithm', fontweight='bold', pad=20)
    plt.tight_layout()

    base_path = os.path.join(out_dir, filename)
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close(fig)

def generate_final_report(path, best_cost, best_phys, neff_real, neff_imag, loss_db, sens, yield_val, rank_df, is_valid, best_algo, prop_dist, gvd, gamma, k0, beta, aeff,
                           conf_core=None, conf_gap=None, gap_share=None):
    """Prints results to console and saves a summary file."""
    report_content = [
        "\n" + "="*65,
        "PHOTONIC DESIGN OPTIMIZATION SUMMARY",
        "="*65,
        f"Date/Time:       {datetime.now()}",
        f"Output Path:     {os.path.dirname(path)}",
        "-" * 65,
        f"[1] PERFORMANCE METRICS",
        f"    - Mode Validity:           {'VALID' if is_valid else 'INVALID'}",
        f"    - Best Algorithm:          {best_algo}",
        f"    - Best Objective Cost:     {best_cost:.6e}",
        f"    - Mode Index (Re[neff]):   {neff_real:.6f}",
        f"    - Extinction (Im[neff]):   {neff_imag:.6e}",
        f"    - k0 (1/m):                {k0:.4e}",
        f"    - beta (1/m):              {beta:.4e}",
        f"    - CONFINEMENT LOSS:        {loss_db:.4f} dB/m",
        f"    - PROPAGATION LENGTH:      {prop_dist:.4f} um",
        f"    - EFFECTIVE MODE AREA:     {aeff:.6f} um^2",
        f"    - NONLINEAR COEFF (gamma): {gamma:.4f} 1/(W.m) (for n2={config.SIM_CFG.get('n2_si', 4.5e-18):.1e} m^2/W)",
        f"    - NONLINEAR COEFF (gamma): {gamma * 1e3:.4e} 1/(W.km)",
        f"    - FIGURE OF MERIT (FOM):   {gamma * prop_dist * 1e-6:.4f} 1/W",
        f"    - GVD (Dispersion):        {gvd:.4f} ps/(nm.km)",
        f"    - Predicted Fab Yield:     {yield_val:.2f}%",
    ]
    if gap_share is not None:
        # Diagnostic only (calculate_core_gap_balance) -- not a validity
        # gate, not used by the optimizer's cost function. Flags whether
        # the winning mode is a genuinely balanced hybrid mode or one
        # that's degenerated almost entirely to the core or the gap; see
        # PHYSICS_METRICS.md Sec 5 for why that split matters physically.
        report_content.append(
            f"    - Core/Gap Confinement:    {conf_core*100:.1f}% / {conf_gap*100:.1f}% "
            f"(gap share {gap_share*100:.1f}%)")
    report_content.extend([
        "-" * 65,
        f"[2] WINNING GEOMETRY (Physical Units)",
    ])
    for name, val in best_phys.items():
        report_content.append(f"    - {name.ljust(18)}: {val:.4f}")
    
    if 'material_selector' in best_phys and 'materials_list' in config.SIM_CFG:
        idx = int(np.floor(best_phys['material_selector']))
        idx = np.clip(idx, 0, len(config.SIM_CFG['materials_list']) - 1)
        mat_name = config.SIM_CFG['materials_list'][idx]['name']
        report_content.append(f"    - {'Selected Material'.ljust(18)}: {mat_name}")

    # Spacer material is fixed (not an optimized variable), but naming it
    # explicitly here -- rather than leaving it as an anonymous n_ddmebt
    # number only visible in the source -- is what the winning-geometry
    # report was missing: it previously gave no self-documenting indication
    # that the spacer is DDMEBT, not SiO2.
    spacer_name = config.SIM_CFG.get('spacer_material_name', 'DDMEBT')
    spacer_n = config.SIM_CFG.get('n_ddmebt', 1.8)
    report_content.append(f"    - {'Spacer Material'.ljust(18)}: {spacer_name} (n={spacer_n:.3f})")

    report_content.extend([
        "-" * 65,
        f"[3] SENSITIVITY ANALYSIS",
    ])
    for name, val in sens.items():
        report_content.append(f"    - {name.ljust(18)}: {val:.4e}")
    if sens:
        report_content.append(f"    * Critical bottleneck: {max(sens, key=sens.get)}")
    
    report_content.extend([
        "-" * 65,
        f"[4] ALGORITHM RANKING (Cost: Lower is Better)",
        rank_df.to_string(),
        "="*65 + "\n"
    ])

    final_string = "\n".join(report_content)
    print(final_string)
    with open(path, "w") as f:
        f.write(final_string)