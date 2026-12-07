"""Regenerate two-tier baseline-relative and variability heatmaps from CSV."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

DEFAULT_DIR = Path("analysis") / "two_tier_noise_precision"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_DIR / "aggregated_results.csv")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_DIR / "metadata.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    return parser.parse_args()


def read_results(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    rows = []
    for row in source_rows:
        parsed = {
            "noise": float(row["noise_sigma"]),
            "precision": float(row["precision_scale"]),
            "mean": float(row["mean_metric"]),
            "std": float(row["std_metric"]),
        }
        if "mean_correlation_distance" in row:
            parsed["correlation_distance"] = float(row["mean_correlation_distance"])
            parsed["correlation_distance_std"] = float(row["std_correlation_distance"])
        rows.append(parsed)
    if not rows or any(math.isinf(row["mean"]) or math.isinf(row["std"]) for row in rows):
        raise ValueError(f"No valid aggregate results in {path}")
    return rows


def save_matrix(path: Path, values: np.ndarray, noises: list[float], precisions: list[float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["noise_sigma\\precision_scale", *precisions])
        for noise, row in zip(noises, values):
            writer.writerow([noise, *row.tolist()])


def log_coordinates(values: list[float]) -> np.ndarray:
    coordinates = np.asarray(values, dtype=float)
    positive = coordinates[coordinates > 0]
    if positive.size:
        coordinates[coordinates == 0] = float(np.min(positive)) / 10
    else:
        coordinates[:] = 1.0
    return coordinates


def log_edges(centers: np.ndarray) -> np.ndarray:
    if len(centers) == 1:
        return np.array([centers[0] / math.sqrt(10), centers[0] * math.sqrt(10)])
    midpoints = np.sqrt(centers[:-1] * centers[1:])
    return np.concatenate(([centers[0] ** 2 / midpoints[0]], midpoints,
                           [centers[-1] ** 2 / midpoints[-1]]))


def plot_matrix(values: np.ndarray, noises: list[float], precisions: list[float],
                output: Path, title: str, colorbar: str,
                baseline_noise: float, baseline_precision: float,
                diverging: bool, percent: bool = False) -> None:
    finite = values[np.isfinite(values)]
    maximum = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 1e-12)
    if diverging:
        image_args = {"cmap": "coolwarm", "vmin": -maximum, "vmax": maximum}
    else:
        image_args = {"cmap": "magma", "vmin": 0.0, "vmax": max(float(np.max(finite)), 1e-12)}
    x_centers = log_coordinates(precisions)
    y_centers = log_coordinates(noises)
    x_edges, y_edges = log_edges(x_centers), log_edges(y_centers)
    fig, axis = plt.subplots(figsize=(max(6, 1.25 * len(precisions) + 2),
                                   max(4, 0.8 * len(noises) + 1.5)))
    image = axis.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(values),
                            shading="flat", **image_args)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(x_centers, [f"{value:g}" for value in precisions])
    axis.set_yticks(y_centers, [f"{value:g}" for value in noises])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("Shared precision multiplier")
    axis.set_ylabel("Observation noise sigma")
    axis.set_title(title)
    bx, by = precisions.index(baseline_precision), noises.index(baseline_noise)
    axis.add_patch(plt.Rectangle((x_edges[bx], y_edges[by]),
                                 x_edges[bx + 1] - x_edges[bx],
                                 y_edges[by + 1] - y_edges[by],
                                 fill=False, edgecolor="black", linewidth=2.2))
    for y in range(len(noises)):
        for x in range(len(precisions)):
            value = values[y, x]
            label = "n/a" if not np.isfinite(value) else (f"{value:+.1f}%" if percent else f"{value:.4g}")
            text_color = "white" if diverging and np.isfinite(value) and abs(value) > maximum * 0.65 else "black"
            axis.text(x_centers[x], y_centers[y], label, ha="center", va="center",
                      fontsize=8, color=text_color)
    bar = fig.colorbar(image, ax=axis)
    bar.set_label(colorbar)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = read_results(args.input_csv)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    base_noise = float(metadata["baseline_noise_sigma"])
    base_precision = float(metadata["baseline_precision_scale"])
    base_metric = float(metadata["baseline_metric_mean"])
    noises = sorted({row["noise"] for row in rows})
    precisions = sorted({row["precision"] for row in rows})
    if base_noise not in noises or base_precision not in precisions:
        raise ValueError("Aggregated results do not include the configured baseline cell")
    means = np.full((len(noises), len(precisions)), np.nan)
    stds = np.full_like(means, np.nan)
    occupied = np.zeros_like(means, dtype=bool)
    for row in rows:
        y, x = noises.index(row["noise"]), precisions.index(row["precision"])
        if occupied[y, x]:
            raise ValueError("Duplicate noise/precision configuration in aggregate CSV")
        means[y, x], stds[y, x] = row["mean"], row["std"]
        occupied[y, x] = True
    if not occupied.all():
        raise ValueError("The aggregate CSV is missing one or more grid cells")

    delta = means - base_metric
    if base_metric:
        relative = 100 * delta / abs(base_metric)
        rel_title = "Observed-state MSE change from fixed baseline"
        rel_bar = "Change in observed-state MSE relative to baseline (%)"
        use_percent = True
    else:
        relative = delta
        rel_title = "Observed-state MSE difference from zero baseline"
        rel_bar = "Absolute change in observed-state MSE"
        use_percent = False

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_matrix(args.output_dir / "mean_metric_matrix.csv", means, noises, precisions)
    save_matrix(args.output_dir / "std_metric_matrix.csv", stds, noises, precisions)
    save_matrix(args.output_dir / "relative_change_matrix.csv", relative, noises, precisions)
    plot_matrix(relative, noises, precisions, args.output_dir / "relative_performance_heatmap.png",
                rel_title, rel_bar, base_noise, base_precision, use_percent, use_percent)
    plot_matrix(stds, noises, precisions, args.output_dir / "variability_heatmap.png",
                "Trial variability (sample standard deviation)", "Observed-state MSE standard deviation",
                base_noise, base_precision, False)
    if all("correlation_distance" in row for row in rows):
        correlation_distances = np.full_like(means, np.nan)
        correlation_stds = np.full_like(means, np.nan)
        for row in rows:
            y, x = noises.index(row["noise"]), precisions.index(row["precision"])
            correlation_distances[y, x] = row["correlation_distance"]
            correlation_stds[y, x] = row["correlation_distance_std"]
        save_matrix(args.output_dir / "correlation_distance_matrix.csv",
                    correlation_distances, noises, precisions)
        save_matrix(args.output_dir / "correlation_distance_std_matrix.csv",
                    correlation_stds, noises, precisions)
        plot_matrix(correlation_distances, noises, precisions,
                    args.output_dir / "correlation_distance_heatmap.png",
                    "Mean correlation distance (1 - Pearson r)",
                    "Correlation distance (lower is better)",
                    base_noise, base_precision, False)
        plot_matrix(correlation_stds, noises, precisions,
                    args.output_dir / "correlation_distance_variability_heatmap.png",
                    "Correlation-distance trial variability",
                    "Correlation-distance standard deviation",
                    base_noise, base_precision, False)
    print(f"Baseline observed-state MSE={base_metric:.8g} (noise={base_noise:g}, precision={base_precision:g})")
    print(f"Saved heatmaps and matrices to {args.output_dir}")


if __name__ == "__main__":
    main()
