# KAN-EGT

Discovering interpretable symbolic ODEs for cancer cell population dynamics using Kolmogorov-Arnold Networks (KANs) combined with Neural ODEs and Evolutionary Game Theory (EGT).

The pipeline trains KAN-ODE models on time-series data of competing drug-sensitive and drug-resistant cancer cell populations, extracts candidate symbolic equations via symbolic regression, and filters them for biological plausibility.

Three ODE systems are implemented: Lotka-Volterra (LV), competitive logistic growth, and Gompertz two-population competition.

## Repository Structure

### Training

Training scripts fit KAN-ODE models to synthetic trajectories generated from known ODE systems. All training runs on CPU (ODE solvers are sequential and cannot be GPU-parallelized).

| File | Description |
|------|-------------|
| `LV_driver_KANODE.jl` | Lotka-Volterra trainer, single initial condition. Adapted from Koenig et al. [1]. |
| `logistic_trainer_combos.jl` | Competitive logistic growth trainer, single initial condition. Includes early stopping and optimized training loop. |
| `logistic_driver_ic.jl` | Competitive logistic growth trainer with multi-initial-condition grid sampling. Trains on concatenated trajectories from multiple ICs to break collinearity between interaction and self-competition terms. |
| `gompertz_trainer_combos.jl` | Gompertz two-population competition trainer, single initial condition. Includes early stopping and optimized training loop. |
| `gompertz_driver_ic.jl` | Gompertz two-population competition trainer with multi-initial-condition grid sampling. |
| `train_ensemble.jl` | Trains multiple KAN-ODE models across hyperparameter configurations (grid size, hidden layer width) defined in `ensemble_config.json`. Currently implemented for LV; adaptable to other systems. Optional: the individual trainers above can be rerun manually with different hyperparameters. |
| `Activation_getter.jl` | Extracts learned activation functions from a trained 2-layer KAN (hidden + output layers). Used by the extraction pipeline. |
| `Activation_getter_3_layers.jl` | Extracts learned activation functions from a trained 3-layer KAN. |
| `pkg_install.jl` | Convenience script to install all Julia dependencies. |

### `src/` - KAN Layer Implementation

Custom Kolmogorov-Arnold Network layer implementation imported by all trainers and the extraction pipeline. Taken from the original KAN-ODE codebase by Koenig et al. [1].

| File | Description |
|------|-------------|
| `KolmogorovArnold.jl` | Main module definition. |
| `kdense.jl` | KAN dense layer implementation. |
| `utils.jl` | Shared utility functions. |
| `alternate.jl` | Alternate layer variant. |

### Equation Extraction

Symbolic regression pipeline that decomposes trained KAN-ODE models into candidate symbolic ODE equations. Run via `pipeline.jl` with a TOML configuration file:

```bash
julia pipeline.jl config.toml
```

The pipeline operates in six stages: load config, load trained KAN checkpoint (MAT format), generate reference trajectory data, extract per-node activations from the KAN, run symbolic regression, and write outputs.

Three activation extraction modes are supported, controlled by the TOML config:
- **Trajectory mode** (default): SR on the single training trajectory.
- **Multi-IC mode** (`use_multi_ic = true`): Concatenates activations across multiple initial conditions to break collinearity between interaction terms (e.g. x*y) and self-competition terms (e.g. x^2).
- **Grid mode** (`use_grid_sampling = true`): Evaluates the KAN on a uniform grid over the visited state space.

See the TOML config files for all available options.

| File | Description |
|------|-------------|
| `pipeline.jl` | Main entry point and orchestrator. Loads config, model checkpoint, and activations; dispatches to analysis and visualization; writes outputs. |
| `analysis.jl` | Core symbolic regression logic. Computes per-node variance-based importance, runs node-level SR (hidden layer: `h_i = f(x, y)`, output layer: `psi_i(h_i)`), composes node contributions into full `dx/dt` and `dy/dt` signals, and runs final SR with magnitude-based sample weighting and knee-point Pareto selection. Intermediate SR stages can be skipped via `skip_intermediate_sr = true`. |
| `io.jl` | Configuration loading (TOML), KAN checkpoint loading from MAT files (reconstructs Lux chain and parameter axes), reference ODE data generation for all three systems (LV, logistic, Gompertz) with optional IC override, and output serialization (JSON for the filtering pipeline, detailed text report with Pareto frontiers). |
| `visualizer.jl` | Optional activation plotting (config-gated via `[visualization] enabled`). Generates per-node Layer 1 activation curves and Layer 2 contribution plots. |
| `config.toml` | Extraction configuration for Lotka-Volterra. |
| `config_logistic.toml` | Extraction configuration for competitive logistic growth. |
| `config_gompterz_ic.toml` | Extraction configuration for Gompertz with multi-IC. |
| `output/` | Directory for extraction output files. |

### Filtering Pipeline

Python-based pipeline that evaluates extracted candidate equations for biological plausibility. Takes JSON files produced by the extraction pipeline (or manually constructed) and applies a series of filters grounded in EGT and population dynamics constraints.

**Filters applied:**

1. **Interaction filter**: Every equation must reference all state variables. Ensures no population evolves independently.
2. **Carrying capacity filter**: Bins total population and checks that total growth rate (dN/dt) decreases with increasing N. Passes if at least 60% of consecutive bin transitions show decreasing growth.
3. **Non-negativity filter**: All populations must remain non-negative throughout a forward simulation.
4. **Drug presence v1 (trajectory heuristic)**: Inspects the final 40% of the simulated trajectory. Passes if sensitive cells are declining in at least 70% of time steps and resistant cells never decline.
5. **Drug killing factor v2 (vector field)**: Evaluates sensitive cell growth rate at (x1, 0) across a range of x1 values (competition removed). Detects whether a drug killing effect is encoded independently of inter-population competition. Pass/fail interpretation depends on whether drug was present in the experiment, resolved interactively in the dashboard.

The filtering pipeline simulates each candidate ODE system forward using `scipy.integrate.solve_ivp` with blowup detection (terminal event at divergence or non-finite values).

```bash
cd Filtering_pipeline
uv run filtering_pipeline.py
```

The Streamlit dashboard provides interactive exploration of filter results, per-model drill-down, and trajectory simulation comparing extracted equations against ground truth.

```bash
uv run streamlit run dashboard.py
```

| File | Description |
|------|-------------|
| `filtering_pipeline.py` | Core filter logic: variable normalization, RHS construction from symbolic strings via SymPy, safe ODE simulation, and all five filters. Processes all JSON files in `demo_equations/` and writes combined results to `filter_results_all.json`. |
| `dashboard.py` | Streamlit dashboard. Runs the filtering pipeline via subprocess, displays pass/fail KPIs, per-filter pass rates, per-model equation inspection, and ground-truth vs. extracted trajectory simulation with error plots. |
| `demo_equations/` | Example JSON files showing the expected input format for the filtering pipeline. Includes examples of equations that pass and fail specific filter combinations. |
| `pyproject.toml` | Python project configuration and dependencies (managed with `uv`). |

## Setup

### Julia

Requires Julia 1.9+. From the repo root:

```bash
julia pkg_install.jl
```

Or activate the project environment directly:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

### Python (Filtering Pipeline)

Requires Python 3.10+. From `Filtering_pipeline/`:

```bash
pip install uv
uv sync
```

## References

[1] Koenig, B. C., Kim, S., & Deng, S. (2024). KAN-ODEs: Kolmogorov-Arnold network ordinary differential equations for learning dynamical systems and hidden physics. *Computer Methods in Applied Mechanics and Engineering*, 432, 117397. https://doi.org/10.1016/j.cma.2024.117397