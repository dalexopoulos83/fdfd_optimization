"""
Generates the results, figures, and table data needed for the HPW
optimization-algorithm comparison paper, on top of the existing benchmarking
pipeline (fdfd_benchmark_benchmark.py / fdfd_benchmark_analysis.py).

Covers two kinds of publication asset:

1. Winning-design metrics (subcommand `winning-design`) -- Aeff and a
   trustworthy fabrication-yield figure for one grid density's winning
   design. The two historical result folders used in the paper
   (Fiber_Opt_20260812_164201, Fiber_Opt_20260822_074038) predate per-round
   BestX logging, so neither can be recomputed from disk; this instead
   re-runs *only* the already-identified winning algorithm (Bayesian-GP at
   N=150, GA (PyGAD) at N=180) for a configurable number of rounds and lets
   the existing `generate_full_report` pipeline -- which already computes
   Aeff, the corrected fabrication-yield criterion, and sensitivity -- do
   the rest. This is a fraction of the cost of a full 11-algorithm sweep.

2. Figures (subcommands `comparison-figures`, `fom-figures`, `schematic`) --
   the Optica-compliant "_v2" figures used in the paper: the two-run
   Algorithm_Cost/Time/Variance_Comparison charts, the per-run FOM
   convergence charts, and the corrected (DDMEBT, not SiO2) waveguide
   schematic. These read from *existing* full benchmark result folders
   (they need all 11 algorithms' data, which the winning-design re-run
   above does not produce) -- pass the two result folders you already have,
   or a fresh pair from full `fdfd_benchmark_benchmark.py` runs.

Usage:
    python fdfd_generate_publication_assets.py winning-designs
        # Zero-config: N=150 (Bayesian-GP) then N=180 (GA/PyGAD), 100 rounds
        # each, matching the paper's protocol. This is what you want most of
        # the time -- runs both grid densities back to back with no flags.
        # Add --rounds N to override the round count for both.

    python fdfd_generate_publication_assets.py winning-design --N 150 --algorithm 1 --rounds 100
    python fdfd_generate_publication_assets.py winning-design --N 180 --algorithm 5 --rounds 100
        # Same thing, one grid density / algorithm at a time, if you want
        # control over which one runs or a different algorithm/round count
        # for each.

    python fdfd_generate_publication_assets.py comparison-figures --run-a Fiber_Opt_20260812_164201 --run-b Fiber_Opt_20260822_074038
    python fdfd_generate_publication_assets.py fom-figures --run Fiber_Opt_20260812_164201 --label RunA --tag N150
    python fdfd_generate_publication_assets.py fom-figures --run Fiber_Opt_20260822_074038 --label RunB --tag N180
    python fdfd_generate_publication_assets.py schematic
    python fdfd_generate_publication_assets.py all --run-a Fiber_Opt_20260812_164201 --run-b Fiber_Opt_20260822_074038
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

import fdfd_benchmark_config as config
import fdfd_benchmark_objectives as objectives
import fdfd_benchmark_optimizers as optimizers
import fdfd_benchmark_analysis as analysis
from fdfd_benchmark_benchmark import generate_full_report

MM = 1 / 25.4  # inch per mm, for Optica line-weight/type-size specs

# ---------------------------------------------------------------------------
# Shared styling (dataviz-skill validated categorical palette; Optica
# Publishing Group figure guidelines: single column 6-8cm, two-column only
# if essential, >=300dpi/600dpi recommended, 7-9pt in-figure type, main
# lines ~0.3mm, assistant/grid lines ~0.15mm, no baked-in titles -- see
# PHYSICS_METRICS.md-adjacent discussion in the paper review thread).
# ---------------------------------------------------------------------------
# The two grid densities used in the paper and their already-identified
# winning algorithm ids (see get_optimizer_mapping()): N=150 -> Bayesian-GP,
# N=180 -> GA (PyGAD). Hardcoded here so `winning-designs` can run with zero
# required arguments.
PAPER_WINNING_DESIGNS = [(150, "1"), (180, "5")]

COLOR_A = "#2a78d6"    # categorical slot 1 (blue)
COLOR_B = "#eb6834"    # categorical slot 2 (orange)
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#ffffff"

ALGO_HUES = {
    "violet": "#4a3aa7", "blue": "#2a78d6", "aqua": "#1baf7a", "orange": "#eb6834",
    "yellow": "#eda100", "magenta": "#e87ba4", "green": "#008300", "red": "#e34948",
}
ALGO_STYLE = {
    "Bayesian-GP": (ALGO_HUES["violet"], "-"),
    "Bayesian-RF": (ALGO_HUES["blue"], "-"),
    "Bayesian-ET": (ALGO_HUES["aqua"], "-"),
    "GA (PyGAD)":  (ALGO_HUES["orange"], "-"),
    "DIRECT":      (ALGO_HUES["yellow"], "--"),
    "CMA-ES":      (ALGO_HUES["magenta"], "-"),
    "Diff-Evol":   (ALGO_HUES["green"], "-"),
    "PSO":         (ALGO_HUES["red"], "-"),
    "SHGO":        (ALGO_HUES["blue"], "--"),
    "Dual-Anneal": (ALGO_HUES["orange"], "--"),
    "Basin-Hop":   (INK_MUTED, ":"),
}


def _fix_font_cache():
    """This machine's matplotlib font cache resolves the bare family name
    "DejaVu Sans" to the Oblique variant unless the Regular/Bold files are
    re-registered explicitly first -- otherwise every figure's text renders
    italic. See the FOM/Algorithm-comparison figure work earlier in this
    project's history for how this was diagnosed."""
    font_dir = os.path.join(os.path.dirname(fm.__file__), "mpl-data", "fonts", "ttf")
    fm.fontManager.addfont(os.path.join(font_dir, "DejaVuSans.ttf"))
    fm.fontManager.addfont(os.path.join(font_dir, "DejaVuSans-Bold.ttf"))
    assert fm.findfont("DejaVu Sans").endswith("DejaVuSans.ttf"), fm.findfont("DejaVu Sans")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["font.style"] = "normal"
    plt.rcParams["axes.unicode_minus"] = True
    plt.rcParams["pdf.fonttype"] = 42  # embed real TrueType outlines, not Type3


# ---------------------------------------------------------------------------
# 1. Winning-design metrics (Aeff, corrected fabrication yield, sensitivity)
# ---------------------------------------------------------------------------
def _load_completed_round(run_output_dir, name, round_num, n_evals):
    """Reconstructs a results row from an already-completed round's
    history.json, if one exists and has the expected number of
    evaluations. Returns None if the round needs to be (re-)run. Elapsed
    Time can't be recovered this way (never written per-round, only inside
    the final CSV) -- resumed rounds report Time as NaN, which only affects
    the informational 'Avg Time' stat, not Cost/BestX/Aeff/yield."""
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
        return None  # truncated/interrupted mid-round -- must be re-run
    best_idx = int(np.argmin(run_history))
    return {
        'Algorithm': name, 'Round': round_num, 'Cost': run_history[best_idx],
        'Time': float('nan'), 'FOM': h.get('fom', [None])[best_idx],
        'Gamma': h.get('gamma', [None])[best_idx], 'Lp': h.get('lp', [None])[best_idx],
        'FDFD Calls': len(run_history), 'RunDir': run_output_dir,
        'BestX': json.dumps(h.get('x', [None])[best_idx]),
    }


def run_winning_design_experiment(N, algorithm_id, n_rounds, n_evals=None, out_dir=None):
    """Re-runs a single algorithm for n_rounds independent rounds at grid
    density N, then generates the full report (Optimization_Summary.txt
    with Aeff/yield/sensitivity, field plots, Best_Designs_Matrix) for the
    winning round via the existing generate_full_report pipeline.

    Resilient to a crash partway through (this class of long-running job
    has actually died mid-run before, silently, with no Python traceback --
    consistent with an external kill/OOM after many hours, not a code bug):
    each round's result is written to the CSV immediately after that round
    finishes, not just once at the very end, and passing an existing
    `out_dir` resumes from whatever rounds are already complete on disk
    (recognized by a full-length history.json) instead of redoing them.
    """
    config.SIM_CFG['N'] = N

    mapping = optimizers.get_optimizer_mapping()
    if algorithm_id not in mapping:
        raise ValueError(f"Unknown algorithm id {algorithm_id!r}. Valid ids: {sorted(mapping)}")
    name, func = mapping[algorithm_id]

    n_evals = n_evals or config.OPT_CFG['n_evals']
    safe_name = name.replace(' ', '_').replace('(', '').replace(')', '')

    resuming = out_dir is not None and os.path.isdir(out_dir)
    if out_dir is None:
        out_dir = f"Fiber_Opt_Winner_N{N}_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output will be saved to: {os.path.abspath(out_dir)}")
    print(f"Re-running only {name!r} for {n_rounds} round(s) at N={N} ({n_evals} evals/round)"
          f"{' (resuming: reusing any already-completed rounds on disk)' if resuming else ''}...")

    csv_path = os.path.join(out_dir, "Benchmark_Detailed_Metrics.csv")
    results = []
    for r in range(n_rounds):
        round_num = r + 1
        run_dir_name = f"round_{round_num:02d}_{safe_name}"
        run_output_dir = os.path.abspath(os.path.join(out_dir, run_dir_name))

        resumed = _load_completed_round(run_output_dir, name, round_num, n_evals) if resuming else None
        if resumed is not None:
            results.append(resumed)
            print(f"  Round {round_num}/{n_rounds} | Cost: {resumed['Cost']:.6e} | (resumed from disk)")
            continue

        os.makedirs(run_output_dir, exist_ok=True)
        objectives.convergence_history = []
        objectives.fom_history = []
        objectives.gamma_history = []
        objectives.lp_history = []
        objectives.x_history = []
        start_t = time.time()

        with open(os.path.join(run_output_dir, 'config.json'), 'w') as f:
            json.dump(config.FULL_CFG, f, indent=4)

        try:
            _ = func(n_evals, 42 + r)
        except Exception:
            # A round-level exception (as opposed to an external kill) is
            # at least catchable -- log it and keep going instead of losing
            # every other round's results too.
            import traceback
            err_path = os.path.join(run_output_dir, 'round_error.log')
            with open(err_path, 'w') as f:
                f.write(traceback.format_exc())
            print(f"  Round {round_num}/{n_rounds} FAILED -- see {err_path}; continuing to next round.")
            results.append({
                'Algorithm': name, 'Round': round_num, 'Cost': 1e7, 'Time': float('nan'),
                'FOM': 0.0, 'Gamma': 0.0, 'Lp': 0.0, 'FDFD Calls': 0,
                'RunDir': run_output_dir, 'BestX': json.dumps(None),
            })
            pd.DataFrame(results).to_csv(csv_path, index=False)
            continue
        elapsed = time.time() - start_t

        limit = n_evals
        run_history = objectives.convergence_history[:limit]
        run_fom = objectives.fom_history[:limit]
        run_gamma = objectives.gamma_history[:limit]
        run_lp = objectives.lp_history[:limit]
        run_x = objectives.x_history[:limit]

        if run_history:
            best_idx = int(np.argmin(run_history))
            score = run_history[best_idx]
            fom_val = run_fom[best_idx]
            gamma_val = run_gamma[best_idx]
            lp_val = run_lp[best_idx]
            best_x_this_round = run_x[best_idx]
        else:
            score, fom_val, gamma_val, lp_val, best_x_this_round = 1e7, 0.0, 0.0, 0.0, None

        with open(os.path.join(run_output_dir, 'history.json'), 'w') as f:
            json.dump({'convergence': run_history, 'fom': run_fom, 'gamma': run_gamma,
                       'lp': run_lp, 'x': run_x}, f, indent=4)

        actual_evals = len(objectives.convergence_history)
        if actual_evals > limit:
            elapsed = elapsed * (limit / actual_evals)

        results.append({
            'Algorithm': name, 'Round': round_num, 'Cost': score, 'Time': elapsed,
            'FOM': fom_val, 'Gamma': gamma_val, 'Lp': lp_val,
            'FDFD Calls': actual_evals, 'RunDir': run_output_dir,
            'BestX': json.dumps(best_x_this_round),
        })
        print(f"  Round {round_num}/{n_rounds} | Cost: {score:.6e} | Time: {elapsed:.2f}s")

        # Written after every round (not just once at the end) so a crash
        # -- even an unhandled/external one -- never loses more than the
        # single round in progress.
        pd.DataFrame(results).to_csv(csv_path, index=False)

    df = pd.DataFrame(results)
    if df.empty or df['Cost'].isnull().all():
        raise RuntimeError("No valid results were generated.")

    df.to_csv(csv_path, index=False)

    # generate_full_report's ranking table / per-algorithm matrix degrade
    # gracefully to a single row here; it still runs the winner analysis
    # (Aeff, corrected yield, sensitivity, field plots) exactly as a full
    # multi-algorithm benchmark would.
    generate_full_report(df, out_dir)
    print(f"\nDone. See {os.path.join(out_dir, 'Optimization_Summary.txt')} for "
          f"Aeff / fabrication yield / sensitivity for the Table 2/3 update.")
    return out_dir


def run_all_paper_winning_designs(n_rounds=100, n_evals=None):
    """Zero-configuration entry point: runs the winning-design experiment for
    both grid densities used in the paper (N=150 -> Bayesian-GP, N=180 ->
    GA (PyGAD)), back to back, at the full 100-round protocol by default --
    matching the original paper's methodology. Takes hours; run it, don't
    schedule it lightly."""
    print(f"Running both paper winning-design experiments "
          f"({n_rounds} rounds each, this will take a while)...\n")
    out_dirs = {}
    for N, algorithm_id in PAPER_WINNING_DESIGNS:
        print(f"=== N={N} ===")
        out_dirs[N] = run_winning_design_experiment(N, algorithm_id, n_rounds, n_evals)
        print()

    print("=" * 65)
    print("Both winning-design experiments complete.")
    for N, out_dir in out_dirs.items():
        print(f"  N={N}: {os.path.join(out_dir, 'Optimization_Summary.txt')}")
    print("=" * 65)
    return out_dirs


# ---------------------------------------------------------------------------
# 2. Algorithm comparison figures (Cost / Time / Variance, Run A vs Run B)
# ---------------------------------------------------------------------------
def _load_cost_time_summary(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "Benchmark_Detailed_Metrics.csv"))
    df = df[df["Cost"] < 1e5].copy()
    g = df.groupby("Algorithm").agg(
        cost_mean=("Cost", "mean"), cost_std=("Cost", "std"), time_mean=("Time", "mean"),
    )
    g["cost_var"] = g["cost_std"] ** 2
    return g


def _style_bar_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(0.15 * MM * 72)
    ax.tick_params(axis="x", colors=INK_SECONDARY, length=0, labelsize=8)
    ax.tick_params(axis="y", colors=INK_MUTED, length=0, labelsize=8)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.15 * MM * 72, zorder=0)
    ax.set_axisbelow(True)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontstyle("normal")


def _grouped_bars(ax, labels, vals_a, vals_b, err_a=None, err_b=None):
    n = len(labels)
    x = np.arange(n)
    width, gap = 0.36, 0.045
    xa, xb = x - (width / 2 + gap / 2), x + (width / 2 + gap / 2)
    ax.bar(xa, vals_a, width=width, color=COLOR_A, edgecolor=SURFACE, linewidth=0.15 * MM * 72, zorder=3)
    ax.bar(xb, vals_b, width=width, color=COLOR_B, edgecolor=SURFACE, linewidth=0.15 * MM * 72, zorder=3)
    eb_kwargs = dict(fmt="none", ecolor=INK_SECONDARY, elinewidth=0.3 * MM * 72,
                      capsize=2.2, capthick=0.3 * MM * 72, zorder=4, alpha=0.9)
    if err_a is not None:
        ax.errorbar(xa, vals_a, yerr=err_a, **eb_kwargs)
    if err_b is not None:
        ax.errorbar(xb, vals_b, yerr=err_b, **eb_kwargs)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontstyle="normal")
    ax.set_xlim(-0.7, n - 0.3)


def _add_bar_legend(ax, label_a, label_b):
    handles = [Patch(facecolor=COLOR_A, label=label_a), Patch(facecolor=COLOR_B, label=label_b)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), bbox_transform=ax.transAxes,
              frameon=False, fontsize=8, handlelength=1.2, handleheight=1.2, labelspacing=0.6,
              borderaxespad=0, labelcolor=INK_PRIMARY)


def _save_bar_figure(fig, ax, ylabel, out_dir, basename):
    ax.set_ylabel(ylabel, fontsize=9, color=INK_SECONDARY, fontstyle="normal")
    fig.subplots_adjust(left=0.09, right=0.86, top=0.96, bottom=0.22)
    for ext, dpi in (("pdf", None), ("jpg", 600)):
        kwargs = {"format": ext, "facecolor": fig.get_facecolor(), "bbox_inches": "tight", "pad_inches": 0.03}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(os.path.join(out_dir, f"{basename}.{ext}"), **kwargs)
    plt.close(fig)
    print(f"  wrote {basename}")


def generate_comparison_figures(run_a_dir, run_b_dir, label_a="Run A", label_b="Run B", out_dir="LaTeX_Figures"):
    """Algorithm_Cost/Time/Variance_Comparison_v2: both runs' full 11-algorithm
    Benchmark_Detailed_Metrics.csv, grouped bars ordered by Run A's own cost
    ranking. Variance is plotted as sigma^2 -- matching the "Std Cost" table
    column (sigma) requires halving instead if you want that consistency
    (see the paper-review thread on this)."""
    _fix_font_cache()
    os.makedirs(out_dir, exist_ok=True)

    summary_a = _load_cost_time_summary(run_a_dir)
    summary_b = _load_cost_time_summary(run_b_dir)
    order = summary_a.sort_values("cost_mean").index.tolist()
    summary_a, summary_b = summary_a.loc[order], summary_b.loc[order]

    figsize = (7.0, 4.3)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    _style_bar_axes(ax)
    _grouped_bars(ax, order, summary_a["cost_mean"].values, summary_b["cost_mean"].values,
                  err_a=summary_a["cost_std"].values, err_b=summary_b["cost_std"].values)
    ax.axhline(0, color=BASELINE, linewidth=0.15 * MM * 72, zorder=2)
    _add_bar_legend(ax, label_a, label_b)
    _save_bar_figure(fig, ax, "Average objective cost", out_dir, "Algorithm_Cost_Comparison_v2")

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    _style_bar_axes(ax)
    _grouped_bars(ax, order, summary_a["time_mean"].values, summary_b["time_mean"].values)
    _add_bar_legend(ax, label_a, label_b)
    _save_bar_figure(fig, ax, "Average wall-clock time per round (s)", out_dir, "Algorithm_Time_Comparison_v2")

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    _style_bar_axes(ax)
    _grouped_bars(ax, order, summary_a["cost_var"].values, summary_b["cost_var"].values)
    _add_bar_legend(ax, label_a, label_b)
    _save_bar_figure(fig, ax, "Cost variance σ²", out_dir, "Algorithm_Variance_Comparison_v2")


# ---------------------------------------------------------------------------
# 3. FOM convergence figure (one run, all algorithms)
# ---------------------------------------------------------------------------
def _load_round_fom_histories(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "Benchmark_Detailed_Metrics.csv"))
    fom_data = {}
    for _, row in df.iterrows():
        alg_name = row['Algorithm']
        rd = os.path.join(run_dir, os.path.basename(str(row['RunDir']).rstrip('/\\')))
        history_file = os.path.join(rd, 'history.json')
        if not os.path.exists(history_file):
            continue
        with open(history_file) as f:
            h = json.load(f)
        fom_data.setdefault(alg_name, []).append(h.get('fom', []))
    return fom_data


def _cummax_average_traces(fom_data):
    traces = {}
    for alg_name, runs in fom_data.items():
        processed = []
        for run in runs:
            if not run:
                continue
            processed.append(np.maximum.accumulate(run))
        if not processed:
            continue
        max_len = max(len(r) for r in processed)
        padded = [np.pad(r, (0, max_len - len(r)), 'edge') for r in processed]
        traces[alg_name] = np.mean(padded, axis=0)
    return traces


def generate_fom_convergence_figure(run_dir, tag, out_basename, out_dir="LaTeX_Figures"):
    """FOM_Convergence_Run{X}_v2 for one result folder, built directly from
    its own history.json files (cumulative-max FOM per round, averaged
    across rounds, per algorithm) -- Optica single-figure width, 600dpi,
    validated categorical palette + solid/dashed/dotted pairing so series
    stay distinguishable in grayscale."""
    _fix_font_cache()
    os.makedirs(out_dir, exist_ok=True)

    fom_data = _load_round_fom_histories(run_dir)
    traces = _cummax_average_traces(fom_data)
    missing = [a for a in ALGO_STYLE if a not in traces]
    if missing:
        print(f"  warning: no FOM history found for {missing} in {run_dir}; skipping them")

    fig_w, fig_h = 7.0, 3.55
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=600)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.095, 0.185, 0.605, 0.775])
    ax.set_facecolor(SURFACE)

    for name in ALGO_STYLE:
        if name not in traces:
            continue
        color, style = ALGO_STYLE[name]
        y = traces[name]
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=color, linestyle=style, linewidth=0.3 * MM * 72,
                solid_capstyle="round", dash_capstyle="round", zorder=3)

    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Evaluation", fontsize=9, color=INK_PRIMARY, labelpad=3)
    ax.set_ylabel("Best FOM found so far (1/W)", fontsize=9, color=INK_PRIMARY, labelpad=3)
    ax.tick_params(axis="both", which="major", labelsize=8, colors=INK_SECONDARY,
                    length=2.5, width=0.15 * MM * 72)
    ax.tick_params(axis="both", which="minor", length=1.3, width=0.1 * MM * 72, colors=INK_SECONDARY)
    ax.grid(True, which="major", axis="both", color=GRIDLINE, linewidth=0.15 * MM * 72, zorder=0)
    ax.grid(True, which="minor", axis="y", color=GRIDLINE, linewidth=0.08 * MM * 72, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.15 * MM * 72)
        spine.set_color(INK_MUTED)

    ax.text(0.02, 0.96, tag, transform=ax.transAxes, fontsize=8, fontweight="bold",
            color=INK_SECONDARY, ha="left", va="top")

    handles = [Line2D([0], [0], color=c, linestyle=s, linewidth=0.3 * MM * 72) for c, s in ALGO_STYLE.values()]
    fig.legend(handles, list(ALGO_STYLE.keys()), loc="center left", bbox_to_anchor=(0.725, 0.5),
               frameon=False, fontsize=8, labelcolor=INK_PRIMARY, handlelength=1.8,
               handletextpad=0.5, labelspacing=0.55, borderaxespad=0)

    for ext, dpi in (("pdf", None), ("jpg", 600)):
        kwargs = {"format": ext, "facecolor": fig.get_facecolor()}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(os.path.join(out_dir, f"{out_basename}.{ext}"), **kwargs)
    plt.close(fig)
    print(f"  wrote {out_basename}")


# ---------------------------------------------------------------------------
# 4. Waveguide schematic (DDMEBT spacer, distinct SiO2 substrate color)
# ---------------------------------------------------------------------------
def generate_waveguide_schematic(out_dir="LaTeX_Figures", out_basename="plasmonic_waveguide_v2"):
    _fix_font_cache()
    os.makedirs(out_dir, exist_ok=True)

    color_air = "#cde2fb"
    color_metal = ALGO_HUES["violet"]
    color_ddmebt = ALGO_HUES["aqua"]
    color_si = ALGO_HUES["yellow"]
    color_sio2_sub = ALGO_HUES["green"]

    W, H_SI, H_S, H_M, SUB_H = 1.0, 2.0, 0.4, 0.7, 1.25
    y_si0, y_si1 = 0.0, H_SI
    y_sp0, y_sp1 = y_si1, y_si1 + H_S
    y_m0, y_m1 = y_sp1, y_sp1 + H_M

    dim_x = W / 2 + 0.35
    dim_label_end = dim_x + 0.55
    legend_x0 = dim_label_end + 0.35
    legend_w, legend_h = 2.5, 2.3
    x_max = legend_x0 + legend_w + 0.2
    x_min = -x_max
    y_max = y_m1 + 0.9
    y_min = -SUB_H

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    fig.patch.set_facecolor(color_air)
    ax.set_facecolor(color_air)

    ax.add_patch(Rectangle((x_min, -SUB_H), x_max - x_min, SUB_H, facecolor=color_sio2_sub, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((-W / 2, y_si0), W, H_SI, facecolor=color_si, edgecolor="white", linewidth=1.2, zorder=2))
    ax.add_patch(Rectangle((-W / 2, y_sp0), W, H_S, facecolor=color_ddmebt, edgecolor="white", linewidth=1.2, zorder=2))
    ax.add_patch(Rectangle((-W / 2, y_m0), W, H_M, facecolor=color_metal, edgecolor="white", linewidth=1.2, zorder=2))
    ax.plot([x_min, x_max], [0, 0], color="white", linewidth=1.2, zorder=1.5)

    ax.text(0, (y_si0 + y_si1) / 2, "Si", ha="center", va="center", fontsize=16, color="white", fontweight="bold", zorder=3)
    ax.text(0, (y_m0 + y_m1) / 2, "Metal", ha="center", va="center", fontsize=13, color="white", fontweight="bold", zorder=3)
    ax.text(0, (y_sp0 + y_sp1) / 2, "DDMEBT", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold", zorder=3)
    ax.text(0, -SUB_H * 0.55, "SiO$_2$", ha="center", va="center", fontsize=14, color="white", fontweight="bold", zorder=3)
    ax.text(x_min + 0.35, y_max - 0.3, "Air", ha="left", va="top", fontsize=14, color=INK_PRIMARY, fontweight="bold", zorder=3)

    w_arrow_y = y_m1 + 0.5
    ax.add_patch(FancyArrowPatch((-W / 2, w_arrow_y), (W / 2, w_arrow_y), arrowstyle="<->",
                                  mutation_scale=14, color=INK_PRIMARY, linewidth=1.3, zorder=4))
    ax.plot([-W / 2, -W / 2], [y_m1, w_arrow_y], color=INK_PRIMARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
    ax.plot([W / 2, W / 2], [y_m1, w_arrow_y], color=INK_PRIMARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
    ax.text(0, w_arrow_y + 0.13, "$W$", ha="center", va="bottom", fontsize=13, color=INK_PRIMARY, zorder=4)

    def height_arrow(y0, y1, label):
        ax.add_patch(FancyArrowPatch((dim_x, y0), (dim_x, y1), arrowstyle="<->",
                                      mutation_scale=11, color=INK_PRIMARY, linewidth=1.1, zorder=4))
        ax.plot([W / 2, dim_x], [y0, y0], color=INK_PRIMARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
        ax.plot([W / 2, dim_x], [y1, y1], color=INK_PRIMARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
        ax.text(dim_x + 0.10, (y0 + y1) / 2, label, ha="left", va="center", fontsize=12, color=INK_PRIMARY, zorder=4)

    height_arrow(y_m0, y_m1, "$h_m$")
    height_arrow(y_sp0, y_sp1, "$h_s$")
    height_arrow(y_si0, y_si1, "$h_{si}$")

    legend_y1 = y_max - 0.05
    ax.add_patch(Rectangle((legend_x0, legend_y1 - legend_h), legend_w, legend_h,
                            facecolor="white", edgecolor="#c9c9c9", linewidth=1.0, zorder=5))
    ax.text(legend_x0 + 0.18, legend_y1 - 0.28, "Color Key:", fontsize=13, fontweight="bold",
            color=INK_PRIMARY, ha="left", va="center", zorder=6)

    legend_items = [("Air", color_air), ("Metal", color_metal), ("DDMEBT", color_ddmebt),
                     ("Si", color_si), ("SiO$_2$", color_sio2_sub)]
    row_h = (legend_h - 0.55) / len(legend_items)
    sw_size = row_h * 0.5
    for i, (label, color) in enumerate(legend_items):
        sw_y = legend_y1 - 0.62 - i * row_h
        ax.add_patch(Rectangle((legend_x0 + 0.18, sw_y - sw_size / 2), sw_size, sw_size,
                                facecolor=color, edgecolor="#999999", linewidth=0.6, zorder=6))
        ax.text(legend_x0 + 0.18 + sw_size + 0.16, sw_y, label, fontsize=12, color=INK_PRIMARY,
                ha="left", va="center", zorder=6)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    for ext, dpi in (("pdf", None), ("png", 600), ("jpg", 600)):
        kwargs = {"format": ext, "facecolor": fig.get_facecolor()}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(os.path.join(out_dir, f"{out_basename}.{ext}"), **kwargs)
    plt.close(fig)
    print(f"  wrote {out_basename}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    p_wd = sub.add_parser("winning-design", help="Re-run one algorithm to get Aeff/yield/sensitivity for its winning design")
    p_wd.add_argument("--N", type=int, required=True)
    p_wd.add_argument("--algorithm", required=True, help="e.g. 1=Bayesian-GP, 5=GA (PyGAD); see get_optimizer_mapping()")
    p_wd.add_argument("--rounds", type=int, default=100)
    p_wd.add_argument("--evals", type=int, default=None)
    p_wd.add_argument("--out", default=None)

    p_wda = sub.add_parser("winning-designs", help="Zero-config: run winning-design for both N=150 (Bayesian-GP) and N=180 (GA/PyGAD)")
    p_wda.add_argument("--rounds", type=int, default=100, help="Rounds per grid density (default 100, matching the paper's protocol)")
    p_wda.add_argument("--evals", type=int, default=None)

    p_cf = sub.add_parser("comparison-figures", help="Algorithm_Cost/Time/Variance_Comparison_v2 from two full result folders")
    p_cf.add_argument("--run-a", required=True)
    p_cf.add_argument("--run-b", required=True)
    p_cf.add_argument("--label-a", default="Run A")
    p_cf.add_argument("--label-b", default="Run B")
    p_cf.add_argument("--out-dir", default="LaTeX_Figures")

    p_ff = sub.add_parser("fom-figures", help="FOM_Convergence_Run{label}_v2 for one result folder")
    p_ff.add_argument("--run", required=True)
    p_ff.add_argument("--label", required=True, help="e.g. RunA -> FOM_Convergence_RunA_v2")
    p_ff.add_argument("--tag", required=True, help="small in-axes tag, e.g. N150")
    p_ff.add_argument("--out-dir", default="LaTeX_Figures")

    sub.add_parser("schematic", help="Corrected (DDMEBT) waveguide schematic")

    p_all = sub.add_parser("all", help="comparison-figures + fom-figures (both runs) + schematic")
    p_all.add_argument("--run-a", required=True)
    p_all.add_argument("--run-b", required=True)
    p_all.add_argument("--label-a", default="Run A")
    p_all.add_argument("--label-b", default="Run B")
    p_all.add_argument("--tag-a", default="N150")
    p_all.add_argument("--tag-b", default="N180")
    p_all.add_argument("--out-dir", default="LaTeX_Figures")

    args = p.parse_args()

    if args.command == "winning-design":
        run_winning_design_experiment(args.N, args.algorithm, args.rounds, args.evals, args.out)
    elif args.command == "winning-designs":
        run_all_paper_winning_designs(args.rounds, args.evals)
    elif args.command == "comparison-figures":
        generate_comparison_figures(args.run_a, args.run_b, args.label_a, args.label_b, args.out_dir)
    elif args.command == "fom-figures":
        generate_fom_convergence_figure(args.run, args.tag, f"FOM_Convergence_{args.label}_v2", args.out_dir)
    elif args.command == "schematic":
        generate_waveguide_schematic()
    elif args.command == "all":
        generate_comparison_figures(args.run_a, args.run_b, args.label_a, args.label_b, args.out_dir)
        generate_fom_convergence_figure(args.run_a, args.tag_a, "FOM_Convergence_RunA_v2", args.out_dir)
        generate_fom_convergence_figure(args.run_b, args.tag_b, "FOM_Convergence_RunB_v2", args.out_dir)
        generate_waveguide_schematic(args.out_dir)


if __name__ == "__main__":
    main()
