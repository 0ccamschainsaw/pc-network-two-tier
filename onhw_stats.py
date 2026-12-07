"""Plot OnHW recordings and calculate basic per-channel statistics.

Example:
    python onhw_stats.py onhw-chars_2021-06-30.zip --samples 4 --limit 1000
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without needing a GUI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from OnHW_loader import OnHWDataset


def compute_statistics(dataset: OnHWDataset, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Compute per-channel min/max/mean/std without concatenating recordings."""
    n = len(dataset) if limit is None else min(limit, len(dataset))
    if n <= 0:
        raise ValueError("limit must be positive")
    channels = len(dataset.CHANNEL_NAMES)
    count = np.zeros(channels, dtype=np.int64)
    total = np.zeros(channels)
    total_sq = np.zeros(channels)
    minimum, maximum = np.full(channels, np.inf), np.full(channels, -np.inf)
    lengths: list[int] = []
    labels: Counter[str] = Counter()

    for sample in dataset[:n]:
        values = np.asarray(sample["data"], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != channels:
            raise ValueError(f"Sample {sample['index']} has shape {values.shape}; expected (?, {channels})")
        finite = np.isfinite(values)
        valid = np.where(finite, values, 0.0)
        count += finite.sum(axis=0)
        total += valid.sum(axis=0)
        total_sq += np.square(valid).sum(axis=0)
        minimum = np.minimum(minimum, np.where(finite, values, np.inf).min(axis=0))
        maximum = np.maximum(maximum, np.where(finite, values, -np.inf).max(axis=0))
        lengths.append(len(values))
        labels[sample["label"]] += 1

    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 0.0)
    stats = pd.DataFrame({"channel": dataset.CHANNEL_NAMES, "count": count, "min": minimum,
                          "max": maximum, "mean": mean, "std": np.sqrt(variance)})
    summary = {
        "fold": dataset.fold, "split": dataset.split, "recordings_processed": n,
        "recording_length": {"min": int(min(lengths)), "max": int(max(lengths)), "mean": float(np.mean(lengths))},
        "class_counts": dict(sorted(labels.items())),
    }
    return stats, summary


def plot_samples(dataset: OnHWDataset, count: int, output_dir: Path) -> list[Path]:
    """Write one all-channel figure for each of the first ``count`` samples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    for sample in dataset[:min(count, len(dataset))]:
        values = np.asarray(sample["data"])
        figure, axes = plt.subplots(13, 1, figsize=(12, 20), sharex=True, constrained_layout=True)
        for channel, axis in enumerate(axes):
            axis.plot(values[:, channel], linewidth=0.8)
            axis.set_ylabel(dataset.CHANNEL_NAMES[channel])
            axis.grid(alpha=0.25)
        axes[-1].set_xlabel("Time step")
        figure.suptitle(f"OnHW sample {sample['index']} — label '{sample['label']}'", fontsize=14)
        path = output_dir / f"sample_{sample['index']:05d}_label_{sample['label']}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        output_paths.append(path)
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute OnHW statistics and plot every channel.")
    parser.add_argument("source", type=Path, help="OnHW ZIP archive or extracted dataset directory")
    parser.add_argument("--fold", default="onhw2_both_dep_0")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--samples", type=int, default=4, help="Number of recordings to plot")
    parser.add_argument("--limit", type=int, default=None, help="Recordings included in stats; default: all")
    parser.add_argument("--output-dir", type=Path, default=Path("onhw_output"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    dataset = OnHWDataset(args.source, args.fold, args.split)
    stats, summary = compute_statistics(dataset, args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output_dir / "channel_statistics.csv", index=False)
    (args.output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plots = plot_samples(dataset, args.samples, args.output_dir)
    print(dataset.info())
    print(stats.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved {len(plots)} plot(s), channel_statistics.csv, and dataset_summary.json to {args.output_dir}")


if __name__ == "__main__":
    main()
