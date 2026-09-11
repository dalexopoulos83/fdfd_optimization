# FDFD Photonic Optimization Benchmark

This project provides a benchmarking framework for optimizing photonic waveguide geometries using a 2D Finite-Difference Frequency-Domain (FDFD) solver. It allows you to compare different optimization algorithms (Genetic Algorithms, Particle Swarm, Bayesian Optimization, etc.) on their ability to design waveguides with specific properties, such as high confinement, low loss, or high nonlinear coefficients.

## Project Structure

*   **`fdfd_benchmark_benchmark.py`**: The main entry point. Orchestrates the optimization loops, collects results, and triggers analysis.
*   **`fdfd_benchmark_config.py`**: Loads configuration from `fdfd_benchmark_config.json`.
*   **`fdfd_benchmark_simulation.py`**: Interface between the optimizer and the FDFD solver. Handles geometry construction.
*   **`fdfd_benchmark_objectives.py`**: Defines the cost functions (standard confinement or nonlinear optimization).
*   **`fdfd_benchmark_optimizers.py`**: Wrappers for various optimization libraries (SciPy, PyGAD, etc.).
*   **`fdfd_benchmark_analysis.py`**: Post-processing, sensitivity analysis, and report generation.
*   **`fdfd_benchmark_plotting.py`**: Visualization tools for fields and convergence curves.
*   **`fdfd_2D_solver.py`**: The core Maxwell's equations solver engine.
*   **`CODE_ARCHITECTURE.md`**: Module layout, solver internals, and parallelization design.
*   **`ALGORITHM_PARAMETERS.md`**: Detailed explanation of optimizer configuration.
*   **`PHYSICS_METRICS.md`**: Definitions of physical quantities (Loss, Gamma, FOM).
*   **`REPEATABILITY_METRIC.md`**: Explanation of how algorithm consistency is measured.

## Prerequisites

You will need Python 3.8+ and the following libraries.

### Core Dependencies
```bash
pip install numpy scipy pandas matplotlib pygad
```

### Optional Dependencies (for specific algorithms)
To enable all optimization algorithms (like Bayesian Optimization, CMA-ES, PSO), install these additional packages:
```bash
pip install scikit-optimize cma pyswarms
```

## Configuration

The simulation is controlled by a JSON file named `fdfd_benchmark_config.json` located in the same directory as the scripts.

### Example `fdfd_benchmark_config.json`

Create this file before running the code:

```json
{
    "simulation": {
        "wavelength": 1.55,
        "N": 80,
        "Lx": 2.0,
        "Ly": 2.0,
        "nmodes": 3,
        "n_target": 2.5,
        "n2_si": 4.5e-18,
        "rho_si": 1.27,
        "n3_real": 0.1453,
        "n3_imag": 11.3587
    },
    "optimization": {
        "n_rounds": 1,
        "n_evals": 100,
        "algorithms": ["3", "5", "8"],
        "objective_mode": "core",
        "bounds_rectangular": {
            "w_wg": [0.2, 1.0],
            "h_si": [0.1, 0.5],
            "h_spacer": [0.01, 0.2],
            "h_metal": [0.05, 0.2]
        },
        "weights": {
            "W_L": 1.0,
            "W_P": 10.0
        },
        "weights_nonlinear": {
            "W_Prop": 0.5,
            "W_Gamma": 0.5
        },
        "params": {
            "basinhopping": { "T": 1.0, "stepsize": 0.1 },
            "dual_annealing": { "initial_temp": 5000, "visit": 2.62, "accept": -5.0 },
            "pso_options": { "c1": 0.5, "c2": 0.3, "w": 0.9 }
        },
        "cma_sigma0": 0.2
    }
}
```

### Configuration Keys

*   **`simulation`**:
    *   `wavelength`: Operating wavelength in micrometers.
    *   `N`: Grid resolution (NxN). Higher is more accurate but slower.
    *   `Lx`, `Ly`: Simulation domain size in micrometers.
    *   `nmodes`: Number of modes to solve for.
    *   `dPML`, `order`, `R0`, `sigma_max`: PML boundary settings — see `PHYSICS_METRICS.md` §4.
        `dPML=0` disables the PML entirely.
    *   `n_ddmebt`, `n2_ddmebt`, `rho_ddmebt`: linear index / Kerr coefficient / vectorial-mixing
        parameter for the spacer material (DDMEBT) — see `PHYSICS_METRICS.md` §1, §9.
    *   `min_confinement_margin`: how much more energy the waveguide (Si core + spacer combined)
        must hold than everywhere else for a mode to count as valid — see `PHYSICS_METRICS.md` §5.
    *   `confinement_penalty_steepness`: steepness of the smooth cost penalty centered on that
        same threshold — see `PHYSICS_METRICS.md` §5.
*   **`optimization`**:
    *   `algorithms`: List of algorithm IDs to run — see `ALGORITHM_PARAMETERS.md` §3 for the
        full table (11 algorithms: Bayesian-GP/RF/ET, SHGO, Diff-Evol, CMA-ES, GA, PSO,
        Dual-Anneal, Basin-Hop, DIRECT).
    *   `n_evals`: Maximum number of function evaluations (simulations) allowed per run.
    *   `n_rounds`: Number of independent repeats per algorithm (different random seed each round).
    *   `bounds_rectangular`: Physical bounds for the geometry parameters (micrometers).
    *   `objective_mode`: `"core"` (standard confinement/loss) or `"nonlinear"` (maximize gamma * propagation length, the shipped default) — see `ALGORITHM_PARAMETERS.md` §1.

## Usage

1.  Ensure all files are in the same directory.
2.  Create the `fdfd_benchmark_config.json` file as described above.
3.  Run the benchmark script:

```bash
python fdfd_benchmark_benchmark.py
```

## Output

The script creates a timestamped directory (e.g., `Fiber_Opt_20231025_120000`) containing:

1.  **`Optimization_Summary.txt`**: A detailed report of the best design found, including physical metrics (Loss, Gamma, GVD) and fabrication yield estimates.
2.  **`Benchmark_Detailed_Metrics.csv`**: Raw data for every algorithm run.
3.  **Plots**:
    *   `Convergence_Plot.pdf`: Average convergence behavior of algorithms.
    *   `Algorithm_Ranking.pdf`: Bar charts comparing cost and execution time.
    *   `Dispersion_Curve.pdf`: Group Velocity Dispersion vs. Wavelength for the best design.
    *   `FieldPlot_*.pdf`: Visualizations of the electromagnetic fields (Ex, Ey, Hz, etc.) and the refractive index profile.

## Troubleshooting

*   **ImportError: fdfd_2D_solver**: Ensure `fdfd_2D_solver.py` is in the same directory.
*   **Missing Libraries**: If an algorithm (e.g., CMA-ES) fails to import, ensure you have installed the optional dependencies or remove that algorithm ID from the `algorithms` list in the config file.
*   **Memory Issues**: If the simulation crashes, try reducing `N` (grid resolution) in the config file.