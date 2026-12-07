"""Run a reproducible noise x precision sweep for the existing two-tier model.

Trials execute temporary copies of main_week2.py. The checked-in model and its
inference equations are never modified. Noise is the existing observation-noise
sigma; precision is one shared multiplier over the model's three existing tier
precision matrices.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "main_week2.py"
SEED_HELPER = ROOT / "functions" / "seed.py"
CONFIG = ROOT / "parameters.yaml"
DEFAULT_OUTPUT = ROOT / "analysis" / "two_tier_noise_precision"
METRIC = "state_mse"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-values", type=float, nargs="+",
                        help="Apply these noise sigmas to both x1 and x2 (shorthand)")
    parser.add_argument("--noise-x1-values", type=float, nargs="+")
    parser.add_argument("--noise-x2-values", type=float, nargs="+")
    parser.add_argument("--precision-values", type=float, nargs="+")
    parser.add_argument("--time-varying-noise", action="store_true",
                        help="Modulate each observation-noise sigma sinusoidally from 0.5x to 1.5x over one recording")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--max-observations", type=int, help="Limit inference steps for smoke tests")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def replace_once(text: str, old: str, new: str, description: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one {description} anchor, found {text.count(old)}")
    return text.replace(old, new, 1)


def run_trial(noise_x1: float, noise_x2: float, precision: float,
              seed: int, max_observations: int | None,
              time_varying_noise: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="two_tier_sweep_") as temporary:
        work = Path(temporary)
        functions_copy = work / "functions"
        shutil.copytree(ROOT / "functions", functions_copy)
        source = MODEL.read_text(encoding="utf-8")
        source = replace_once(source, "seed.generate()", f"seed.generate({seed})", "seed call")
        if time_varying_noise:
            noise_code = (
                "noise_modulation = 1.0 + 0.5 * torch.sin(\n"
                "    torch.linspace(0.0, 2.0 * torch.pi, x_obs.shape[0], dtype=x_obs.dtype)\n"
                ")\n"
                f"noise_sigma_x1 = {noise_x1!r} * noise_modulation.numpy()\n"
                f"noise_sigma_x2 = {noise_x2!r} * noise_modulation.numpy()\n"
                "y1 = x_obs.clone()\n"
                "y1[:, 0] = add_noise.add(x_obs[:, 0:1], mu=0.0, sigma=noise_sigma_x1, noise_type='white')[:, 0]\n"
                "y1[:, 1] = add_noise.add(x_obs[:, 1:2], mu=0.0, sigma=noise_sigma_x2, noise_type='white')[:, 0]"
            )
        else:
            noise_code = (
                "y1 = x_obs.clone()\n"
                f"y1[:, 0] = add_noise.add(x_obs[:, 0:1], mu=0.0, sigma={noise_x1!r}, noise_type='white')[:, 0]\n"
                f"y1[:, 1] = add_noise.add(x_obs[:, 1:2], mu=0.0, sigma={noise_x2!r}, noise_type='white')[:, 0]"
            )
        source = replace_once(
            source,
            "y1 = add_noise.add(x_obs, mu=0.0, sigma=0.2, noise_type='white')",
            noise_code,
            "per-channel observation noise",
        )
        for line in (
            "gen_pi_y1 = torch.kron(s_y1, torch.inverse(p_y1))",
            "gen_pi_x1 = torch.kron(s_x1, torch.inverse(p_x1))",
            "gen_pi_x2 = torch.kron(s_x2, torch.inverse(p_x2))",
        ):
            target, expression = line.split(" = ", maxsplit=1)
            scaled_line = f"{target} = {precision!r} * {expression}"
            source = replace_once(source, line, scaled_line, "precision matrix")
        source = replace_once(
            source,
            "print('Predator x2 RMSE: %.4f' % predator_rmse.item())",
            "state_estimates = torch.stack([torch.tensor(x1_estimates), torch.tensor(x2_estimates)], dim=1)\n"
            "state_errors = state_estimates - x_obs\n"
            "state_mse = torch.mean(state_errors ** 2)\n"
            "x1_mse = torch.mean(state_errors[:, 0] ** 2)\n"
            "x2_mse = torch.mean(state_errors[:, 1] ** 2)\n"
            "def correlation_distance(first, second):\n"
            "    first = first - torch.mean(first)\n"
            "    second = second - torch.mean(second)\n"
            "    denominator = torch.sqrt(torch.sum(first ** 2) * torch.sum(second ** 2))\n"
            "    return 1.0 - torch.sum(first * second) / denominator\n"
            "x1_correlation_distance = correlation_distance(state_estimates[:, 0], x_obs[:, 0])\n"
            "x2_correlation_distance = correlation_distance(state_estimates[:, 1], x_obs[:, 1])\n"
            "correlation_distance_mean = torch.mean(torch.stack([x1_correlation_distance, x2_correlation_distance]))\n"
            "print('SWEEP_METRIC=' + format(state_mse.item(), '.17g'))\n"
            "print('SWEEP_X1_MSE=' + format(x1_mse.item(), '.17g'))\n"
            "print('SWEEP_X2_MSE=' + format(x2_mse.item(), '.17g'))\n"
            "print('SWEEP_CORRELATION_DISTANCE=' + format(correlation_distance_mean.item(), '.17g'))\n"
            "print('SWEEP_X1_CORRELATION_DISTANCE=' + format(x1_correlation_distance.item(), '.17g'))\n"
            "print('SWEEP_X2_CORRELATION_DISTANCE=' + format(x2_correlation_distance.item(), '.17g'))",
            "observed-state MSE output",
        )
        if max_observations is not None:
            loop = "for i, obs in enumerate(tqdm(y1)):"
            slices = "".join(
                f"{name} = {name}[:{max_observations}]\n"
                for name in ("x_obs", "alpha_obs", "u_obs", "v_obs", "y1")
            ) + "\n"
            source = replace_once(source, loop, slices + loop, "inference loop")
        (work / "main_week2.py").write_text(source, encoding="utf-8")

        seed_source = SEED_HELPER.read_text(encoding="utf-8")
        for old, new in (
            ("torch.manual_seed(0)", "torch.manual_seed(seed)"),
            ("torch.cuda.manual_seed(0)", "torch.cuda.manual_seed(seed)"),
            ("torch.cuda.manual_seed_all(0)", "torch.cuda.manual_seed_all(seed)"),
        ):
            seed_source = replace_once(seed_source, old, new, "seed helper")
        (functions_copy / "seed.py").write_text(seed_source, encoding="utf-8")

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        result = subprocess.run(
            [sys.executable, "main_week2.py"], cwd=work, env=env,
            text=True, capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"Model failed at noise_x1={noise_x1}, noise_x2={noise_x2}, "
                f"precision={precision}, seed={seed}.\n"
                f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )
        metrics = {}
        for key, marker in (("state_mse", "SWEEP_METRIC"),
                            ("x1_mse", "SWEEP_X1_MSE"),
                            ("x2_mse", "SWEEP_X2_MSE"),
                            ("correlation_distance", "SWEEP_CORRELATION_DISTANCE"),
                            ("x1_correlation_distance", "SWEEP_X1_CORRELATION_DISTANCE"),
                            ("x2_correlation_distance", "SWEEP_X2_CORRELATION_DISTANCE")):
            matches = re.findall(rf"{marker}=([^\s]+)", result.stdout)
            if len(matches) != 1:
                raise RuntimeError(f"Unable to parse {marker}:\n{result.stdout}")
            metrics[key] = float(matches[0])
            if not math.isfinite(metrics[key]):
                return {
                    "status": "non_finite",
                    "failure_reason": f"Non-finite {key} returned by model",
                    "state_mse": None, "x1_mse": None, "x2_mse": None,
                    "correlation_distance": None, "x1_correlation_distance": None,
                    "x2_correlation_distance": None,
                    "x1_rmse": None, "x2_rmse": None,
                }
        metrics["x1_rmse"] = math.sqrt(metrics["x1_mse"])
        metrics["x2_rmse"] = math.sqrt(metrics["x2_mse"])
        metrics["status"] = "ok"
        metrics["failure_reason"] = ""
        return metrics


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    with CONFIG.open(encoding="utf-8") as stream:
        config = (yaml.safe_load(stream) or {})["two_tier"]
    sweep = config.get("sweep", {})
    observation_noise = config["observation_noise"]
    shared_baseline_noise = float(observation_noise["sigma"])
    baseline_noise_x1 = float(observation_noise.get("sigma_x1", shared_baseline_noise))
    baseline_noise_x2 = float(observation_noise.get("sigma_x2", shared_baseline_noise))
    baseline_precision = float(config["precision_scale"])
    if args.noise_values and (args.noise_x1_values or args.noise_x2_values):
        raise ValueError("Use --noise-values or the per-channel noise options, not both")
    default_noises = sweep.get("observation_noise_sigma", [0.1, shared_baseline_noise, 0.4, 0.8])
    noises_x1 = (args.noise_x1_values or args.noise_values
                 or sweep.get("observation_noise_sigma_x1", default_noises))
    noises_x2 = (args.noise_x2_values or args.noise_values
                 or sweep.get("observation_noise_sigma_x2", default_noises))
    precisions = args.precision_values or sweep.get("shared_precision_scale", [0.25, 0.5, baseline_precision, 2.0, 4.0])
    repeats = args.repeats if args.repeats is not None else int(sweep.get("repeats", 3))
    if repeats < 1 or (args.max_observations is not None and args.max_observations < 1):
        raise ValueError("Repeats and max observations must be positive")
    if any(value < 0 for value in [*noises_x1, *noises_x2]) or any(value <= 0 for value in precisions):
        raise ValueError("Noise must be non-negative and precision multipliers positive")
    noises_x1 = sorted(set(map(float, noises_x1)) | {baseline_noise_x1})
    noises_x2 = sorted(set(map(float, noises_x2)) | {baseline_noise_x2})
    precisions = sorted(set(map(float, precisions)) | {baseline_precision})
    seeds = [int(config["seed"]) + index for index in range(repeats)]

    trials = []
    for noise_x1 in noises_x1:
        for noise_x2 in noises_x2:
            for precision in precisions:
                for trial_id, seed in enumerate(seeds):
                    try:
                        scores = run_trial(noise_x1, noise_x2, precision, seed,
                                           args.max_observations, args.time_varying_noise)
                    except RuntimeError as error:
                        scores = {
                            "status": "failed",
                            "failure_reason": str(error).replace("\n", " | "),
                            "state_mse": None, "x1_mse": None, "x2_mse": None,
                            "correlation_distance": None, "x1_correlation_distance": None,
                            "x2_correlation_distance": None,
                            "x1_rmse": None, "x2_rmse": None,
                        }
                    trials.append({
                        "noise_x1_sigma": noise_x1, "noise_x2_sigma": noise_x2,
                        "precision_scale": precision, "seed": seed, "trial_id": trial_id,
                        **scores,
                    })
                    if scores["status"] == "ok":
                        print(
                            f"noise_x1={noise_x1:g} noise_x2={noise_x2:g} precision={precision:g} "
                            f"seed={seed} state_mse={scores['state_mse']:.8g} "
                            f"x1_rmse={scores['x1_rmse']:.8g} x2_rmse={scores['x2_rmse']:.8g}",
                            flush=True,
                        )
                    else:
                        print(
                            f"FAILED noise_x1={noise_x1:g} noise_x2={noise_x2:g} "
                            f"precision={precision:g} seed={seed}: {scores['status']} "
                            f"{scores['failure_reason']}",
                            flush=True,
                        )

    baseline_trials = [row for row in trials
                       if row["noise_x1_sigma"] == baseline_noise_x1
                       and row["noise_x2_sigma"] == baseline_noise_x2
                       and row["precision_scale"] == baseline_precision]
    baseline_scores = [row[METRIC] for row in baseline_trials if row["status"] == "ok"]
    if not baseline_scores:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "trial_results.csv", trials,
                  ["noise_x1_sigma", "noise_x2_sigma", "precision_scale", "seed", "trial_id",
                   "status", "failure_reason", "state_mse", "x1_mse", "x1_rmse", "x2_mse", "x2_rmse",
                   "correlation_distance", "x1_correlation_distance", "x2_correlation_distance"])
        raise RuntimeError("All baseline trials failed; cannot calculate baseline-relative results")
    baseline_mean = sum(baseline_scores) / len(baseline_scores)
    baseline_std = (sum((value - baseline_mean) ** 2 for value in baseline_scores) / (len(baseline_scores) - 1)) ** 0.5 if len(baseline_scores) > 1 else 0.0

    metric_names = ("state_mse", "x1_mse", "x2_mse", "x1_rmse", "x2_rmse",
                    "correlation_distance", "x1_correlation_distance", "x2_correlation_distance")
    channel_aggregates = []
    for noise_x1 in noises_x1:
        for noise_x2 in noises_x2:
            for precision in precisions:
                cell_trials = [row for row in trials
                               if row["noise_x1_sigma"] == noise_x1
                               and row["noise_x2_sigma"] == noise_x2
                               and row["precision_scale"] == precision
                               and row["status"] == "ok"]
                failed_count = repeats - len(cell_trials)
                aggregate = {
                    "noise_x1_sigma": noise_x1, "noise_x2_sigma": noise_x2,
                    "precision_scale": precision, "num_trials": len(cell_trials),
                    "failed_trials": failed_count,
                }
                for metric_name in metric_names:
                    values = [row[metric_name] for row in cell_trials]
                    mean = sum(values) / len(values) if values else float("nan")
                    std = (sum((value - mean) ** 2 for value in values) /
                           (len(values) - 1)) ** 0.5 if len(values) > 1 else (0.0 if values else float("nan"))
                    aggregate[f"mean_{metric_name}"] = mean
                    aggregate[f"std_{metric_name}"] = std
                channel_aggregates.append(aggregate)

    # Keep the existing 2D heatmap on the equal-noise diagonal for compatibility.
    aggregates = []
    for noise in sorted(set(noises_x1) & set(noises_x2)):
        for precision in precisions:
            cell = next(row for row in channel_aggregates
                        if row["noise_x1_sigma"] == noise
                        and row["noise_x2_sigma"] == noise
                        and row["precision_scale"] == precision)
            delta = cell["mean_state_mse"] - baseline_mean
            aggregates.append({
                "noise_sigma": noise, "precision_scale": precision,
                "mean_metric": cell["mean_state_mse"], "std_metric": cell["std_state_mse"],
                "mean_correlation_distance": cell["mean_correlation_distance"],
                "std_correlation_distance": cell["std_correlation_distance"],
                "num_trials": cell["num_trials"], "failed_trials": cell["failed_trials"],
                "baseline_metric": baseline_mean,
                "absolute_change": delta,
                "relative_change_percent": 100 * delta / abs(baseline_mean) if baseline_mean else "",
            })

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trial_results.csv", trials,
              ["noise_x1_sigma", "noise_x2_sigma", "precision_scale", "seed", "trial_id",
               "status", "failure_reason", "state_mse", "x1_mse", "x1_rmse", "x2_mse", "x2_rmse",
               "correlation_distance", "x1_correlation_distance", "x2_correlation_distance"])
    write_csv(output / "aggregated_results.csv", aggregates,
              ["noise_sigma", "precision_scale", "mean_metric", "std_metric", "num_trials", "failed_trials",
               "baseline_metric", "absolute_change", "relative_change_percent",
               "mean_correlation_distance", "std_correlation_distance"])
    write_csv(output / "channel_aggregated_results.csv", channel_aggregates,
              ["noise_x1_sigma", "noise_x2_sigma", "precision_scale", "num_trials", "failed_trials",
               *[field for metric_name in metric_names
                 for field in (f"mean_{metric_name}", f"std_{metric_name}")]])
    metadata = {
        "model": "two-tier Lotka-Volterra with latent oscillator (main_week2.py)",
        "metric": METRIC, "metric_direction": "lower_is_better",
        "metric_definition": "Mean squared error over prey and predator state estimates, averaged across both dimensions",
        "channel_metrics": {"x1": "prey MSE, RMSE, and correlation distance",
                    "x2": "predator MSE, RMSE, and correlation distance"},
        "correlation_distance_definition": "Per-channel Pearson correlation distance (1 - Pearson r) between inferred state estimates and observed states, averaged over the two channels",
        "noise_parameter": "Independent white-noise sigma for each observed state channel",
        "time_varying_noise": args.time_varying_noise,
        "noise_temporal_profile": (
            "Each channel sigma is multiplied by 1 + 0.5*sin(2*pi*t/(N-1)), giving a smooth one-cycle modulation from 0.5x to 1.5x"
            if args.time_varying_noise else "constant sigma over time"
        ),
        "failed_trial_handling": "Failed or non-finite model runs are recorded and excluded from metric aggregates; cells with no valid trials have NaN metrics",
        "precision_parameter": "shared multiplier for observation, level-1 state, and level-2 state precision matrices",
        "baseline_noise_x1_sigma": baseline_noise_x1, "baseline_noise_x2_sigma": baseline_noise_x2,
        "baseline_noise_sigma": baseline_noise_x1, "baseline_precision_scale": baseline_precision,
        "baseline_metric_mean": baseline_mean, "baseline_metric_std": baseline_std,
        "baseline_correlation_distance_mean": sum(row["correlation_distance"] for row in baseline_trials
                               if row["status"] == "ok") / len(baseline_scores),
        "noise_x1_values": noises_x1, "noise_x2_values": noises_x2,
        "precision_values": precisions, "seeds": seeds,
        "repeats": repeats, "max_observations": args.max_observations,
        "model_config": config, "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "baseline.json").write_text(json.dumps({
        "noise_x1_sigma": baseline_noise_x1, "noise_x2_sigma": baseline_noise_x2,
        "precision_scale": baseline_precision,
        "metric": METRIC, "trial_scores": baseline_scores, "mean": baseline_mean,
        "correlation_distance_trial_scores": [row["correlation_distance"] for row in baseline_trials
                               if row["status"] == "ok"],
        "correlation_distance_mean": sum(row["correlation_distance"] for row in baseline_trials
                          if row["status"] == "ok") / len(baseline_scores),
        "std": baseline_std, "seeds": seeds,
    }, indent=2), encoding="utf-8")
    subprocess.run([
        sys.executable, str(ROOT / "plot_noise_precision_heatmap.py"),
        "--input-csv", str(output / "aggregated_results.csv"),
        "--metadata", str(output / "metadata.json"), "--output-dir", str(output),
    ], check=True)
    print(f"Evaluated {len(trials)} trials; baseline observed-state MSE={baseline_mean:.8g}")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
