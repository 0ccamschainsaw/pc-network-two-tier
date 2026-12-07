# Project Handoff Summary

## Purpose

This repository contains a hierarchical predictive-coding (PC) study based on
the original [PC-network-NeurIPs-2024](https://github.com/MLDawn/PC-network-NeurIPs-2024)
project. The original work implements a one-tier PC inference loop for a
Lotka-Volterra system. This repository extends the work with:

- a fast prey/predator Lotka-Volterra tier;
- a slow latent harmonic-oscillator tier;
- joint belief updates across both tiers;
- reproducible observation-noise and precision sweeps;
- OnHW pen-sensor dataset inspection utilities.

The present implementation is a research prototype, not a complete handwriting
recogniser.

## Read This First

Start with these files:

1. `README.md` - original repository instructions and OnHW loader overview.
2. `parameters.yaml` - simulation, inference, and sweep configuration.
3. `main.py` - original single-tier implementation.
4. `main_week2.py` - current two-tier implementation.
5. `functions/gradient.py` - combined belief-update gradient.
6. `run_noise_precision_sweep.py` - reproducible parameter sweep.
7. `plot_noise_precision_heatmap.py` - sweep visualisation.
8. `analysis/two_tier_noise_precision_full_w2v4/` - latest complete sweep data.

Before changing the model, read [Known limitations](#known-limitations). The
latency, bridge, latent-validation, and configuration issues listed there are
deliberate gaps rather than hidden bugs.

## Repository setup

The project README specifies Python 3.11.5.

```bash
cd PC-network-NeurIPs-2024
conda create -n pc-network python=3.11.5
conda activate pc-network
pip install -r requirements.txt
```

Run commands from `PC-network-NeurIPs-2024/`, not from the repository's parent
directory, because scripts open `parameters.yaml` and relative output paths
directly.

## Core model

### Original single-tier model

`main.py` implements the original one-tier PC network:

- reads `parameters.yaml`;
- builds a true hidden state;
- adds white or coloured observation noise;
- constructs generalized-coordinate precisions;
- computes prediction and dynamics errors;
- integrates the free-energy gradient with `solve_ivp`;
- accumulates Free Action;
- stores plots and result snapshots.

The original generative flows are in `functions/dynamics.py` and
`functions/lotka.py`. These include pullback, trigonometric, true and mismatched
Lotka-Volterra, linear, and pure-decay dynamics.

### Two-tier model

`main_week2.py` implements the current hierarchical experiment.

The level-1 state is prey and predator:

\[
(x_1,x_2)=(\text{prey},\text{predator})
\]

The level-2 state is a latent oscillator:

\[
(u,v)
\]

The latent oscillator modulates the prey growth rate:

\[
\alpha(t)=\alpha_0+A u(t)
\]

The fast dynamics are:

\[
\dot{x}_1=\alpha(t)x_1-\beta x_1x_2
\]

\[
\dot{x}_2=-\gamma x_2+\delta x_1x_2
\]

The slow dynamics are:

\[
\dot{u}=-\omega v,\qquad \dot{v}=\omega u
\]

Only prey and predator are observed. The latent oscillator is inferred indirectly
from their trajectories.

## Important file map

| File | Responsibility |
|---|---|
| `main.py` | Original single-tier entry point |
| `main_week2.py` | Two-tier entry point |
| `parameters.yaml` | Original and two-tier parameters |
| `functions/lotka.py` | Original Lotka-Volterra ground truth |
| `functions/lotka_week2.py` | Two-tier ground truth |
| `functions/dynamics.py` | LV and latent-oscillator flows |
| `functions/likelihood.py` | Observation projection |
| `functions/compute_D.py` | Single-tier and block-diagonal shift matrices |
| `functions/compute_autocov.py` | Generalized-coordinate autocovariance |
| `functions/compute_e_x.py` | Hidden-state prediction errors |
| `functions/compute_e_y.py` | Observation prediction errors |
| `functions/compute_vfe.py` | Variational Free Energy |
| `functions/gradient.py` | Single-tier and two-tier belief gradients |
| `functions/integrate_belief_update.py` | Fixed-step Euler belief integration |
| `functions/update_gen_y.py` | Observation update |
| `functions/compute_e_bridge.py` | Unintegrated bridge-error formula |
| `run_noise_precision_sweep.py` | Trial generation and aggregation |
| `plot_noise_precision_heatmap.py` | Heatmap generation |
| `OnHW_loader.py` | OnHW dataset loader |
| `onhw_stats.py` | OnHW statistics and plots |

## Execution flow

### Run the original model

```bash
python main.py
```

Configuration is read from `parameters.yaml`.

### Run the two-tier model

```bash
python main_week2.py
```

The script:

1. generates the two-tier ground truth;
2. adds observation noise;
3. constructs level-1 and level-2 precision matrices;
4. initializes fast and slow beliefs;
5. updates the stacked belief state over observation intervals;
6. stores prey/predator estimates and generates a plot.

### Run the main sweep

The latest complete grid is in
`analysis/two_tier_noise_precision_full_w2v4/`. Reproduce it with:

```bash
python run_noise_precision_sweep.py \
  --noise-x1-values 0.1 0.2 0.5 \
  --noise-x2-values 0.1 0.2 0.5 \
  --precision-values 1.0 1.5 2.0 3.5 \
  --repeats 3 \
  --output-dir analysis/two_tier_noise_precision_full_w2v4
```

For a smoke test:

```bash
python run_noise_precision_sweep.py \
  --noise-values 0.1 0.2 \
  --precision-values 1.0 2.0 \
  --repeats 1 \
  --max-observations 50 \
  --output-dir analysis/two_tier_smoke
```

Generate heatmaps from a completed sweep:

```bash
python plot_noise_precision_heatmap.py \
  --input-csv analysis/two_tier_noise_precision_full_w2v4/aggregated_results.csv \
  --metadata analysis/two_tier_noise_precision_full_w2v4/metadata.json \
  --output-dir analysis/two_tier_noise_precision_full_w2v4
```

## Sweep outputs

The sweep scripts create:

- `trial_results.csv` - every individual trial;
- `channel_aggregated_results.csv` - prey/predator aggregate metrics;
- `aggregated_results.csv` - equal-noise-grid compatibility aggregates;
- `baseline.json` - baseline trial values;
- `metadata.json` - sweep configuration and metric definitions;
- relative-change, variability, and correlation-distance heatmaps.

The primary metric is mean prey/predator state MSE:

\[
\mathrm{MSE}_{\text{state}}
=\frac12\left(\mathrm{MSE}_{x_1}+\mathrm{MSE}_{x_2}\right)
\]

Each parameter cell also reports prey MSE, predator MSE, RMSE, correlation
distance, trial standard deviation, and failure/non-finite status.

## Verified results

### Original single-tier parameter study

Recorded in `../vary_parameter_results.txt` relative to this project directory:

| Configuration | Pullback MSE | Trigonometric MSE |
|---|---:|---:|
| Default | 0.53 | 0.52 |
| `dt = 0.01` | 0.25 | 0.52 |
| `dt = 0.2` | 0.71 | 0.48 |
| Observation precision scale `0.1` | 3.17 | 5.68 |
| State/observation precision `0.1` | 2.86 | 4.94 |

### Two-tier baseline

The latest detailed run used seeds `42`, `43`, and `44`:

- noise: `sigma_x1 = 0.2`, `sigma_x2 = 0.2`;
- precision multiplier: `1.0`;
- mean state MSE: `0.107415`;
- standard deviation across seeds: `0.002232`;
- mean correlation distance: `0.020724`;
- prey MSE/RMSE: `0.153200` / `0.391390`;
- predator MSE/RMSE: `0.061631` / `0.248246`.

### Best tested two-tier cell

In `two_tier_noise_precision_full_w2v4`:

- noise: `0.1/0.1`;
- precision multiplier: `3.5`;
- mean state MSE: `0.018231`;
- mean correlation distance: `0.004104`;
- prey RMSE: `0.144203`;
- predator RMSE: `0.125159`;
- improvement relative to baseline MSE: `83.03%`.

The baseline and best-tested values indicate repeatable improvement over the
measured grid, but do not yet establish a globally optimal precision.

### Noise sensitivity

| Noise `x1/x2` | Precision | State MSE |
|---|---:|---:|
| 0.2/0.2 | 1.0 | 0.107415 |
| 0.2/0.2 | 3.5 | 0.036305 |
| 0.5/0.5 | 1.0 | 0.194974 |
| 0.5/0.5 | 3.5 | 0.164217 |

Increasing precision improves estimation at moderate and high noise, but high
noise remains a substantial error source.

## Known limitations

### 1. Bridge term is not active

`functions/compute_e_bridge.py` defines:

\[
\varepsilon_{\text{bridge}}
=\hat{\alpha}_1-(\alpha_0+A u)
\]

However, `functions/gradient.py` currently supplies `u` directly into the
level-1 flow and does not include this bridge error in the objective.

The implementation is therefore direct latent-to-flow coupling, not a complete
variational cross-tier bridge.

### 2. Latent oscillator is not directly scored

The sweeps measure only inferred prey and predator states. They do not yet
measure:

- latent `u` RMSE;
- latent `v` RMSE;
- phase error;
- oscillator-amplitude error.

Consequently, prey/predator MSE improvements do not prove that the latent
oscillator is accurately recovered.

### 3. The precision interpretation is incomplete

The sweep scales every precision matrix together. It does not isolate:

- observation-to-prior precision ratio;
- level-1-to-level-2 precision ratio;
- prey-versus-predator precision;
- inference gain relative to Euler step size.

The large MSE improvement may partly be faster convergence under the fixed
Euler step, rather than a pure confidence-weighting effect.

### 4. Configuration is partly duplicated

Much of `main_week2.py` is hardcoded even though many values also exist in
`parameters.yaml`.

Before a general refactor, identify every constant used in both locations and
ensure the script and YAML have one source of truth.

### 5. Integration is not convergence-tested

`integrate_belief_update.py` uses fixed-step Euler. Adaptive solvers had
conditioning issues, but Euler accuracy and stability have not been tested
systematically against step-size convergence.

Earlier noise `10.0` stress tests produced large errors and some failed or
non-finite trials.

### 6. Statistical coverage is limited

The detailed sweep uses:

- 3 seeds;
- 36 grid combinations;
- no confidence intervals;
- no varied initial-condition study;
- no longer-recording robustness study.

Treat `3.5` as a promising tested value, not a proven optimum.

## Recommended next implementation sequence

### Priority 1: activate and test the bridge

1. Modify `functions/gradient.py`.
2. Add an explicit bridge error to the level-1/level-2 free-energy objective.
3. Introduce an independently configurable bridge precision.
4. Compare three modes:
   - direct latent-to-flow coupling;
   - bridge error only;
   - direct coupling plus bridge error.
5. Add latent `u/v` RMSE and phase/amplitude error metrics.
6. Decide whether the bridge improves inference or duplicates direct coupling.

### Priority 2: add bidirectional hierarchy checks

Perturb the level-2 belief and verify that it moves level-1 inference. Perturb
the level-1 observation and verify that level-2 inference responds measurably.

This is the minimum test of genuine hierarchical coupling.

### Priority 3: validate the latent model

Add latent-state outputs to `main_week2.py` and sweep scripts:

- `u_mse`, `v_mse`;
- `u_rmse`, `v_rmse`;
- phase error;
- amplitude error;
- correlation distance for `u` and `v`.

Do not claim hierarchy recovery until these metrics are present.

### Priority 4: separate precision effects

Run at least:

1. a fixed overall scale with changing observation-to-prior ratio;
2. a fixed observation precision with changing state precision;
3. independent prey/predator precision;
4. changed inference-step count at the same precision.

This separates precision weighting from belief-convergence gain.

### Priority 5: numerical convergence

Compare Euler step sizes and, if stable, fixed-step RK alternatives. Add
explicit checks for:

- non-finite beliefs;
- exploding updates;
- failed trial reasons;
- convergence against simulation or observation step size.

### Priority 6: complete configuration

Move all two-tier values from `main_week2.py` into `parameters.yaml`:

- ground-truth parameters;
- latent-oscillator parameters;
- observation noise;
- precision matrices;
- integration step;
- inference steps;
- sweep values.

Add dimensional validation before inference.

## Project phases

The immediate work completed is:

- one-tier reproduction;
- two-tier toy model;
- sweep infrastructure;
- basic OnHW loader and inspection utilities.

It does not yet contain:

- the forward pen/IMU sensor model;
- calibrated synthetic IMU generation;
- stroke-level inference;
- character-level inference;
- real OnHW end-to-end recognition.

Resume later work only after the hierarchy and latent-state claims are verified
with direct ablation and latent metrics.

## GitHub upload structure

Use this structure for the public repository:

```text
PC-network-NeurIPs-2024/
├── README.md
├── PROJECT_SUMMARY.md
├── LICENSE
├── requirements.txt
├── parameters.yaml
├── tmp_params_test.yaml
├── main.py
├── main_week2.py
├── revise.py
├── run_noise_precision_sweep.py
├── plot_noise_precision_heatmap.py
├── OnHW_loader.py
├── onhw_stats.py
├── _inspect.py
├── data_utils/
│   └── params.py
├── functions/
│   ├── __init__.py
│   ├── add_noise.py
│   ├── compute_D.py
│   ├── compute_autocov.py
│   ├── compute_e_bridge.py
│   ├── compute_e_x.py
│   ├── compute_e_y.py
│   ├── compute_vfe.py
│   ├── dynamics.py
│   ├── generate_colored_noise.py
│   ├── generate_white_noise.py
│   ├── gradient.py
│   ├── initialise.py
│   ├── integrate_belief_update.py
│   ├── likelihood.py
│   ├── lotka.py
│   ├── lotka_week2.py
│   ├── plot_sensation_predictions.py
│   ├── plot_state_estimation.py
│   ├── plot_vfe.py
│   ├── seed.py
│   └── update_gen_y.py
├── analysis/
│   └── two_tier_noise_precision_full_w2v4/
│       ├── baseline.json
│       ├── metadata.json
│       ├── trial_results.csv
│       ├── aggregated_results.csv
│       ├── channel_aggregated_results.csv
│       ├── relative_change_matrix.csv
│       ├── mean_metric_matrix.csv
│       ├── std_metric_matrix.csv
│       ├── correlation_distance_matrix.csv
│       ├── correlation_distance_heatmap.png
│       ├── relative_performance_heatmap.png
│       └── variability_heatmap.png
├── example/
├── onhw_output/
│   └── dataset_summary.json
└── onhw-chars_2021-06-30.zip
```

Do not upload:

- `.idea/`
- `__pycache__/`
- `.pyc` files
- temporary test YAML files unless intentionally kept;
- routine local `logs/` unless needed as evidence;
- duplicate intermediate sweep folders;
- large `results/` or `example/` directories unless their contents are
  intentionally curated for demonstration;
- generated archives for obsolete sweep iterations.

Before the first upload, remove generated caches and ensure a `.gitignore`
contains at least:

```gitignore
.idea/
__pycache__/
*.py[cod]
*.log
.venv/
venv/
logs/
results/
analysis/*/
!analysis/two_tier_noise_precision_full_w2v4/
```

If `analysis/two_tier_noise_precision_full_w2v4/` should be reproducible and
public, keep it explicitly included as shown above.
