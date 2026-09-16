import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import json

import fdfd_benchmark_analysis as analysis # Import for plotting functions

def plot_benchmark_metrics(output_dir):
    """
    Reads the Benchmark Detailed Metrics CSV and generates a PDF report 
    comparing algorithm performance (Cost, Time, and FOM).
    """
    csv_path = os.path.join(output_dir, "Benchmark_Detailed_Metrics.csv")

    if not os.path.exists(csv_path):
        print(f"Error: Could not find '{csv_path}'. Ensure the directory contains the benchmark results.")
        return

    # 1. Load Data
    df = pd.read_csv(csv_path)
    
    # Filter out failed runs (Cost penalty 1e6) for better scaling
    df_clean = df[df['Cost'] < 1e5].copy()
    
    if df_clean.empty:
        print("No valid (successful) results found in the CSV to plot.")
        return

    # 2. Setup Plotting Style
    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 2, figsize=(18, 14)) # Increased figure size for better readability
    fig.suptitle(f"Optimization Benchmark Analysis\nSource: {os.path.basename(csv_path)}", fontsize=18)

    # 3. Plot: Average Cost per Algorithm (Ranking)
    # Grouping to get means and standard deviations for error bars
    summary = df_clean.groupby('Algorithm')['Cost'].agg(['mean', 'std']).sort_values('mean')
    axes[0, 0].bar(summary.index, summary['mean'], yerr=summary['std'], capsize=5, color='skyblue', edgecolor='black', alpha=0.8)
    axes[0, 0].set_title('Mean Cost (Lower is Better)')
    axes[0, 0].set_ylabel('Cost Value')
    axes[0, 0].tick_params(axis='x', rotation=30)

    # 4. Plot: Execution Time Comparison
    time_summary = df_clean.groupby('Algorithm')['Time'].mean().reindex(summary.index)
    axes[0, 1].bar(time_summary.index, time_summary, color='salmon', edgecolor='black', alpha=0.8)
    axes[0, 1].set_title('Average Execution Time')
    axes[0, 1].set_ylabel('Time (seconds)')
    axes[0, 1].tick_params(axis='x', rotation=30)

    # 5. Plot: Cost Convergence / Stability across Rounds
    # This shows if the algorithms are consistent across multiple benchmark rounds
    for algo in df_clean['Algorithm'].unique():
        algo_data = df_clean[df_clean['Algorithm'] == algo]
        axes[1, 0].plot(algo_data['Round'], algo_data['Cost'], marker='o', label=algo)
    
    axes[1, 0].set_title('Cost per Round (Consistency Check)')
    axes[1, 0].set_xlabel('Round Number')
    axes[1, 0].set_ylabel('Best Cost Found')
    axes[1, 0].legend()

    # 6. Plot: Figure of Merit (FOM) vs Algorithm
    fom_summary = df_clean.groupby('Algorithm')['FOM'].mean().reindex(summary.index)
    axes[1, 1].bar(fom_summary.index, fom_summary, color='lightgreen', edgecolor='black', alpha=0.8)
    axes[1, 1].set_title('Average Figure of Merit (Higher is Better)')
    axes[1, 1].set_ylabel('FOM (1/W)')
    axes[1, 1].set_yscale('log') # FOM often spans orders of magnitude
    axes[1, 1].tick_params(axis='x', rotation=30)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # Adjusted rect for suptitle
    
    # 7. Save Output
    base_summary_name = csv_path.replace('.csv', '_Summary_Plots')
    plt.savefig(base_summary_name + ".pdf", format='pdf')
    plt.savefig(base_summary_name + ".jpg", format='jpg', dpi=300)
    plt.close(fig)
    print("Summary plots saved (PDF/JPG).")

    # 7.1 Separate Plot: Average Cost
    fig_cost, ax_cost = plt.subplots(figsize=(10, 7))
    ax_cost.bar(summary.index, summary['mean'], yerr=summary['std'], capsize=5, color='skyblue', edgecolor='black', alpha=0.8)
    ax_cost.set_title('Mean Cost per Algorithm (Lower is Better)', fontsize=14)
    ax_cost.set_ylabel('Cost Value')
    plt.xticks(rotation=30)
    plt.tight_layout()
    cost_path = os.path.join(output_dir, "Separate_Average_Cost")
    fig_cost.savefig(cost_path + ".pdf", format='pdf')
    fig_cost.savefig(cost_path + ".jpg", format='jpg', dpi=300)
    plt.close(fig_cost)

    # 7.2 Separate Plot: Average Execution Time
    fig_time, ax_time = plt.subplots(figsize=(10, 7))
    ax_time.bar(time_summary.index, time_summary, color='salmon', edgecolor='black', alpha=0.8)
    ax_time.set_title('Average Execution Time per Algorithm', fontsize=14)
    ax_time.set_ylabel('Time (seconds)')
    plt.xticks(rotation=30)
    plt.tight_layout()
    time_path = os.path.join(output_dir, "Separate_Average_Time")
    fig_time.savefig(time_path + ".pdf", format='pdf')
    fig_time.savefig(time_path + ".jpg", format='jpg', dpi=300)
    plt.close(fig_time)
    
    # 8. Reconstruct and plot convergence data from individual run logs
    print("Reconstructing convergence plots from detailed run logs...")
    convergence_data = {}
    fom_data = {}
    gamma_data = {}
    lp_data = {}

    for index, row in df.iterrows():
        alg_name = row['Algorithm']
        # 'RunDir' in the CSV is an absolute path from wherever the benchmark
        # was originally run (e.g. a different machine/OS) -- only its
        # basename (the "round_NN_AlgName" folder) is portable, so re-join
        # it against output_dir instead of trusting the stored path directly.
        run_dir = os.path.join(output_dir, os.path.basename(str(row['RunDir']).rstrip('/\\')))

        history_file = os.path.join(run_dir, "history.json")
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history_log = json.load(f)

            convergence_data.setdefault(alg_name, []).append(history_log.get('convergence', []))
            fom_data.setdefault(alg_name, []).append(history_log.get('fom', []))
            gamma_data.setdefault(alg_name, []).append(history_log.get('gamma', []))
            lp_data.setdefault(alg_name, []).append(history_log.get('lp', []))
        else:
            print(f"Warning: History file not found for {alg_name} in {run_dir}")

    analysis.plot_convergence(convergence_data, output_dir, filename="Convergence_Plot_Reconstructed.pdf")
    analysis.plot_fom_convergence(fom_data, output_dir, filename="FOM_Convergence_Plot_Reconstructed.pdf")
    analysis.plot_gamma_convergence(gamma_data, output_dir, filename="Gamma_Convergence_Plot_Reconstructed.pdf")
    analysis.plot_lp_convergence(lp_data, output_dir, filename="Lp_Convergence_Plot_Reconstructed.pdf")
    plt.show()

if __name__ == "__main__":
    # Default to checking the current directory if no path is provided
    # Filter out system-injected arguments (like Jupyter's -f flag)
    positional_args = [arg for arg in sys.argv[1:] if not arg.startswith('-')]

    # SET YOUR PATH HERE: Change "." to your specific results directory
    target_dir = "C:/code/fdfd_optimization/Fiber_Opt_20260410_104014"
    if positional_args:
        target_dir = positional_args[0]

    if os.path.exists(target_dir):
        plot_benchmark_metrics(target_dir)
    else:
        print(f"Error: Directory '{target_dir}' does not exist.")