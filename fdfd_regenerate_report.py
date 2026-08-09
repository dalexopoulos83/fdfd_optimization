"""
Regenerates the full benchmark report (all plots, Optimization_Summary.txt,
Best_Designs_Matrix, field plots) for a results folder produced by
fdfd_benchmark_benchmark.py, using only what's already saved on disk:
Benchmark_Detailed_Metrics.csv (including the 'BestX' design-vector column)
plus each round's history.json.

Use this when the live run's automatic report generation failed partway
(see Report_Generation_Error.log in the results folder) or when you just
want to regenerate/refresh the report -- e.g. after a plotting change --
without re-running the (expensive) optimization itself.

For a lighter, solver-free summary (no FDFD re-solves, just CSV-derived
bar charts + reconstructed convergence plots), use fdfd_plot_results.py
instead.

Usage:
    python fdfd_regenerate_report.py <results_dir>
"""
import os
import sys

import pandas as pd

from fdfd_benchmark_benchmark import generate_full_report


def regenerate(out_dir):
    csv_path = os.path.join(out_dir, "Benchmark_Detailed_Metrics.csv")
    if not os.path.exists(csv_path):
        print(f"Error: '{csv_path}' not found.")
        return
    df = pd.read_csv(csv_path)
    if 'BestX' not in df.columns:
        print(f"Error: '{csv_path}' has no 'BestX' column -- this results folder "
              f"predates design-vector logging, so the full report can't be "
              f"regenerated from it (only the lighter fdfd_plot_results.py summary can).")
        return
    generate_full_report(df, out_dir)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fdfd_regenerate_report.py <results_dir>")
        sys.exit(1)
    regenerate(sys.argv[1])
