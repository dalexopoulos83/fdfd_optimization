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
    The noisy samples are evaluated in one parallel batch."""
    base_cost = objectives.objective_core_logic(best_x_norm)
    threshold = base_cost * 1.25
    samples = np.array([np.clip(best_x_norm + np.random.normal(0, 0.02, len(config.PARAM_NAMES)), 0, 1) for _ in range(n_samples)])
    noisy_costs = objectives.evaluate_batch(samples)
    return (sum(1 for c in noisy_costs if c < threshold) / n_samples) * 100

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
        print(f"⚠️  Excluding {len(full_df) - len(df)} failed algorithms from ranking plot (Cost > 1e5).")
    
    if df.empty:
        print("⚠️ No successful algorithms to plot for ranking.")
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

def plot_dispersion_curve(x_norm, center_lambda_um, out_dir):
    """Calculates and plots GVD over a wavelength range."""
    span_nm = 50
    span_um = span_nm / 1000.0
    num_points = 21
    
    lambdas_um = np.linspace(center_lambda_um - span_um, center_lambda_um + span_um, num_points)
    neffs = []
    
    print(f"Calculating Dispersion Curve over {len(lambdas_um)} points...")
    
    for l in lambdas_um:
        s, radii = simulation.get_solver_instance(x_norm, wavelength=l)
        if s is None:
            neffs.append(np.nan)
            continue
        try:
            s.solve()
            *_, best_mode = simulation.calculate_power_confinement(s, *radii)
            neffs.append(np.real(s.neff_q[best_mode]))
        except:
            neffs.append(np.nan)
            
    neffs = np.array(neffs)
    valid_mask = ~np.isnan(neffs)
    if np.sum(valid_mask) < 3:
        print("Not enough valid points to plot dispersion.")
        return

    l_valid = lambdas_um[valid_mask]
    n_valid = neffs[valid_mask]
    
    d1 = np.gradient(n_valid, l_valid)
    d2 = np.gradient(d1, l_valid)
    
    l_m = l_valid * 1e-6
    d2_si = d2 * 1e12
    D_si = -(l_m / config.C0) * d2_si
    D_eng = D_si * 1e6
    
    plt.figure(figsize=(8, 6))
    plt.plot(l_valid * 1000, D_eng, 'r-o', label='GVD', linewidth=2, markersize=6)
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Dispersion (ps/nm/km)')
    plt.title(f'Group Velocity Dispersion vs Wavelength\n(Center: {center_lambda_um*1000:.1f} nm)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    disp_path = os.path.join(out_dir, "Dispersion_Curve")
    plt.savefig(disp_path + ".pdf", format='pdf')
    plt.savefig(disp_path + ".jpg", format='jpg', dpi=300)
    plt.show()

def generate_final_report(path, best_cost, best_phys, neff_real, neff_imag, loss_db, sens, yield_val, rank_df, is_valid, best_algo, prop_dist, gvd, gamma, k0, beta):
    """Prints results to console and saves a summary file."""
    report_content = [
        "\n" + "="*65,
        "🏆 PHOTONIC DESIGN OPTIMIZATION SUMMARY",
        "="*65,
        f"Date/Time:       {datetime.now()}",
        f"Output Path:     {os.path.dirname(path)}",
        "-" * 65,
        f"[1] PERFORMANCE METRICS",
        f"    - Mode Validity:           {'✅ VALID' if is_valid else '❌ INVALID'}",
        f"    - Best Algorithm:          {best_algo}",
        f"    - Best Objective Cost:     {best_cost:.6e}",
        f"    - Mode Index (Re[neff]):   {neff_real:.6f}",
        f"    - Extinction (Im[neff]):   {neff_imag:.6e}",
        f"    - k0 (1/m):                {k0:.4e}",
        f"    - beta (1/m):              {beta:.4e}",
        f"    - CONFINEMENT LOSS:        {loss_db:.4f} dB/m",
        f"    - PROPAGATION LENGTH:      {prop_dist:.4f} um",
        f"    - NONLINEAR COEFF (gamma): {gamma:.4f} 1/(W.m) (for n2={config.SIM_CFG.get('n2_si', 4.5e-18):.1e} m^2/W)",
        f"    - NONLINEAR COEFF (gamma): {gamma * 1e3:.4e} 1/(W.km)",
        f"    - FIGURE OF MERIT (FOM):   {gamma * prop_dist * 1e-6:.4f} 1/W",
        f"    - GVD (Dispersion):        {gvd:.4f} ps/(nm.km)",
        f"    - Predicted Fab Yield:     {yield_val:.2f}%",
        "-" * 65,
        f"[2] WINNING GEOMETRY (Physical Units)",
    ]
    for name, val in best_phys.items():
        report_content.append(f"    - {name.ljust(18)}: {val:.4f}")
    
    if 'material_selector' in best_phys and 'materials_list' in config.SIM_CFG:
        idx = int(np.floor(best_phys['material_selector']))
        idx = np.clip(idx, 0, len(config.SIM_CFG['materials_list']) - 1)
        mat_name = config.SIM_CFG['materials_list'][idx]['name']
        report_content.append(f"    - {'Selected Material'.ljust(18)}: {mat_name}")
        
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