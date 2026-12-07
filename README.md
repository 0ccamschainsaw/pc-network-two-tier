# Predictive Coding Networks

This repository extends a one-layer predictive-coding implementation under
the Free Energy Principle with a two-tier Lotka-Volterra/latent-oscillator
experiment, reproducible noise and precision sweeps, and OnHW sensor-dataset
utilities.

The original reference implementation is:

- <https://github.com/MLDawn/PC-network-NeurIPs-2024>
- Bazargani et al., "Brain in the Dark: Design Principles for Neuromimetic
  Inference under the Free Energy Principle"

For a detailed project handoff, including current limitations and the
recommended continuation sequence, see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

## Project status

Implemented:

- reproduction of the original one-layer Free Energy Principle network;
- fast prey/predator Lotka-Volterra generative process;
- slow latent harmonic-oscillator tier;
- joint two-tier belief updates;
- fixed-step Euler belief integration;
- independent prey/predator observation-noise sweeps;
- shared precision-multiplier sweeps;
- mean and channel MSE/RMSE, correlation-distance, variability, and failure
  aggregation;
- OnHW variable-length sensor-recording loader and statistics utilities.

Not yet implemented:

- a complete active cross-tier bridge term;
- direct latent `u`/`v` validation in the sweep metrics;
- the pen/IMU forward sensor model;
- stroke-level predictive-coding inference;
- character or word recognition.

The active two-tier implementation uses direct latent-to-flow coupling:
`u` is passed directly into the prey growth rate. The separate
`functions/compute_e_bridge.py` bridge error is currently not included in
`functions/gradient.py`.

## Repository layout

```text
PC-network-NeurIPs-2024/
├── README.md
├── PROJECT_SUMMARY.md
├── requirements.txt
├── parameters.yaml
├── main.py
├── main_week2.py
├── run_noise_precision_sweep.py
├── plot_noise_precision_heatmap.py
├── OnHW_loader.py
├── onhw_stats.py
├── _inspect.py
├── functions/
├── data_utils/
├── analysis/
├── onhw_output/
└── onhw-chars_2021-06-30.zip
```

## Installation

The original repository documentation specifies Python 3.11.5.

```bash
git clone https://github.com/csndl-iitd/pda-pc-imu-drone.git
cd pda-pc-imu-drone/PC-network-NeurIPs-2024

conda create -n pc-network python=3.11.5
conda activate pc-network
pip install -r requirements.txt
```

Run the scripts from the `PC-network-NeurIPs-2024` directory. The scripts use
relative paths such as `parameters.yaml`, `functions/`, `analysis/`, and
`onhw_output/`.

## Original one-layer model

`main.py` reads `parameters.yaml`, generates a hidden-state trajectory,
creates noisy observations, updates the generalized-coordinate belief state,
accumulates Free Action, and writes the inferred states and plots.

```bash
python main.py
```

The original configuration has options for:

- pullback, trigonometric, true Lotka-Volterra, mismatched Lotka-Volterra,
  linear, and pure-decay dynamics;
- identity or custom likelihood functions;
- white or coloured observation noise;
- generalized-coordinate state and observation dimensions;
- simulation time step and total time;
- inference learning rate and number of steps.

The most relevant configuration sections are `optimizer`, `gp`, and `gm` in
`parameters.yaml`.

To run the trigonometric model instead of the pullback model, change:

```yaml
gm:
  dynamics: 'trigonometric'
```

## Two-tier Lotka-Volterra model

`main_week2.py` runs the fast prey/predator and slow latent-oscillator model.

```bash
python main_week2.py
```

The level-1 state is:

\[
(x_1,x_2)=(\text{prey},\text{predator})
\]

The level-2 state is the latent oscillator:

\[
(u,v)
\]

The prey growth rate is modulated by level 2:

\[
\alpha(t)=\alpha_0+A u(t)
\]

The model output includes comparisons of:

- inferred and true prey;
- inferred and true predator;
- inferred and true prey growth-rate belief;
- inferred and true latent `u`.

Only prey and predator are observed. The model does not currently score latent
`u` or `v` explicitly in the sweep metrics.

The two-tier settings are hardcoded in `main_week2.py` in the present
prototype. Some matching values also appear under `two_tier` in
`parameters.yaml`; configuration loading for this model remains future work.

## Noise and precision sweeps

`run_noise_precision_sweep.py` runs the two-tier model in isolated temporary
directories for every selected combination of:

- prey observation-noise sigma;
- predator observation-noise sigma;
- shared precision multiplier.

The default configuration is available under `two_tier.sweep` in
`parameters.yaml`.

### Detailed independent-channel sweep

The latest complete reported sweep grid is
`analysis/two_tier_noise_precision_full_w2v4/`.

```bash
python run_noise_precision_sweep.py \
  --noise-x1-values 0.1 0.2 0.5 \
  --noise-x2-values 0.1 0.2 0.5 \
  --precision-values 1.0 1.5 2.0 3.5 \
  --repeats 3 \
  --output-dir analysis/two_tier_noise_precision_full_w2v4
```

This uses seeds `42`, `43`, and `44`.

### Equal-noise shorthand

To apply the same noise sigma to both observed channels:

```bash
python run_noise_precision_sweep.py \
  --noise-values 0.1 0.2 0.4 0.8 \
  --precision-values 0.25 0.5 1.0 2.0 4.0 \
  --repeats 3 \
  --output-dir analysis/two_tier_noise_precision
```

### Smoke test

```bash
python run_noise_precision_sweep.py \
  --noise-values 0.1 0.2 \
  --precision-values 1.0 2.0 \
  --repeats 1 \
  --max-observations 50 \
  --output-dir analysis/two_tier_smoke
```

### Time-varying noise experiment

```bash
python run_noise_precision_sweep.py \
  --noise-values 0.1 0.2 0.4 \
  --precision-values 0.5 1.0 2.0 \
  --repeats 3 \
  --time-varying-noise \
  --output-dir analysis/two_tier_time_varying_noise
```

This modulates each observation-noise sigma sinusoidally from `0.5x` to
`1.5x` over one recording.

## Sweep metrics and outputs

The primary metric is mean prey/predator state MSE:

\[
\mathrm{MSE}_{\text{state}}
=\frac{1}{2}
\left(
\mathrm{MSE}_{x_1}+\mathrm{MSE}_{x_2}
\right)
\]

Additional outputs include:

- prey MSE and RMSE;
- predator MSE and RMSE;
- prey/predator correlation distance;
- mean correlation distance;
- sample standard deviation across seeds;
- failed and non-finite trial counts.

The sweep writes:

- `trial_results.csv`: one row per trial;
- `channel_aggregated_results.csv`: per-channel and state aggregates;
- `aggregated_results.csv`: equal-noise-grid compatibility results;
- `baseline.json`: baseline trials and mean;
- `metadata.json`: run parameters and metric definitions.

Each failed or non-finite trial is recorded rather than silently discarded.

## Heatmap generation

Generate plots after a sweep:

```bash
python plot_noise_precision_heatmap.py \
  --input-csv analysis/two_tier_noise_precision_full_w2v4/aggregated_results.csv \
  --metadata analysis/two_tier_noise_precision_full_w2v4/metadata.json \
  --output-dir analysis/two_tier_noise_precision_full_w2v4
```

Generated plots include:

- baseline-relative MSE heatmap;
- MSE variability heatmap;
- correlation-distance heatmap;
- correlation-distance variability heatmap.

Matrix CSV files are also generated for all plotted quantities.

## Reported two-tier results

The latest complete three-seed sweep used:

- prey noise: `0.1`, `0.2`, `0.5`;
- predator noise: `0.1`, `0.2`, `0.5`;
- precision multiplier: `1.0`, `1.5`, `2.0`, `3.5`;
- seeds: `42`, `43`, `44`.

At baseline noise `0.2/0.2` and precision `1.0`:

- mean state MSE: `0.107415`;
- sample standard deviation: `0.002232`;
- mean correlation distance: `0.020724`;
- prey MSE: `0.153200`;
- predator MSE: `0.061631`.

The best tested cell was noise `0.1/0.1` and precision `3.5`:

- mean state MSE: `0.018231`;
- improvement from baseline: `83.03%`;
- mean correlation distance: `0.004104`;
- prey RMSE: `0.144203`;
- predator RMSE: `0.125159`.

These results indicate that precision and noise affect observed-state
estimation, but more seeds and latent-state validation are required before
treating the best tested precision as a general optimum.

## OnHW dataset utilities

The downloaded `onhw-chars_2021-06-30.zip` can be used directly; it does not
need to be extracted.

```bash
python onhw_stats.py \
  onhw-chars_2021-06-30.zip \
  --fold onhw2_both_dep_0 \
  --split train \
  --samples 4 \
  --limit 1000
```

This writes plots and statistics under `onhw_output/`, including:

- a 13-channel time-series plot for each selected sample;
- `channel_statistics.csv`;
- `dataset_summary.json`.

Omit `--limit` to process the complete selected split.

These utilities are independent of the predictive-coding model and provide
groundwork for the later pen/IMU application.

## Single-tier output files

After `main.py` finishes, results are stored under `results/`. The output
directory name contains:

- generalized-coordinate dimensions;
- generative-process name;
- dynamics-flow name;
- observation-flow name;
- accumulated Free Action;
- mean squared error.

An example is:

```text
(2, 1, lotka, trigonametric, identity, 423.21, 0.52)
```

Generated plots include:

- `y.pdf`: noisy observations;
- `y[i].pdf`: observed and predicted sensations by channel;
- `x.pdf`: true hidden position;
- `xhat.pdf`: inferred hidden position;
- `x-xhat.pdf`: position error;
- `x'.pdf`: true hidden velocity;
- `x'hat.pdf`: inferred hidden velocity;
- `x'-x'hat.pdf`: velocity error;
- `fa.pdf`: accumulated Free Action;
- `vfe.pdf`: Variational Free Energy over inference.

Increasing `kx` introduces higher temporal derivatives in generalized
coordinates. The original report and results use `kx=2` and `ky=1`.

## Citation

If you use this repository, cite the original work:

```bibtex
@inproceedings{bazargani2024brain,
  title={Brain in the Dark: Design Principles for Neuromimetic Inference
         under the Free Energy Principle},
  author={Mehran Hossein Zadeh Bazargani and Szymon Urbas and Karl Friston},
  booktitle={The First Workshop on NeuroAI at the 38th Conference on Neural
             Information Processing Systems (NeurIPS 2024)},
  year={2024},
  url={https://openreview.net/forum?id=noN17FcjMB}
}
```
