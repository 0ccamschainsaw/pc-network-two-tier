"""Lazy loader for the preprocessed OnHW-chars NumPy dataset.

Each fold contains X_train.npy, y_train.npy, X_test.npy, and y_test.npy.
An X item is a variable-length recording with shape (time_steps, 13).
"""
from __future__ import annotations

import argparse
import io
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np


class OnHWDataset:
    """Indexable view of one OnHW-chars fold/split, from a ZIP or directory."""

    CHANNEL_NAMES = (
        "Acc1_X", "Acc1_Y", "Acc1_Z", "Acc2_X", "Acc2_Y", "Acc2_Z",
        "Gyro_X", "Gyro_Y", "Gyro_Z", "Mag_X", "Mag_Y", "Mag_Z", "Force",
    )

    def __init__(self, source: str | Path, fold: str = "onhw2_both_dep_0", split: str = "train"):
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")
        self.source, self.fold, self.split = Path(source), fold, split
        if not self.source.exists():
            raise FileNotFoundError(f"OnHW dataset source does not exist: {self.source}")
        self._archive = self.source.is_file()
        if self._archive and self.source.suffix.lower() != ".zip":
            raise ValueError("source must be an extracted directory or a .zip archive")
        self._fold_path = self._locate_fold()
        self._validate_files()

    def _locate_fold(self) -> Path:
        if self._archive:
            target = f"/{self.fold}/X_{self.split}.npy"
            with ZipFile(self.source) as archive:
                matches = [name.rsplit("/", 1)[0] for name in archive.namelist() if name.endswith(target)]
            if len(matches) == 1:
                return Path(matches[0])
        else:
            if (self.source / f"X_{self.split}.npy").is_file():
                return self.source
            direct = self.source / self.fold
            if (direct / f"X_{self.split}.npy").is_file():
                return direct
            matches = list(self.source.rglob(f"{self.fold}/X_{self.split}.npy"))
            if len(matches) == 1:
                return matches[0].parent
        raise FileNotFoundError(f"Fold '{self.fold}' was not found in {self.source}")

    def _validate_files(self) -> None:
        for prefix in ("X", "y"):
            filename = f"{prefix}_{self.split}.npy"
            path = self._fold_path / filename
            if self._archive:
                with ZipFile(self.source) as archive:
                    if path.as_posix() not in archive.namelist():
                        raise FileNotFoundError(f"Missing {filename} in {self.source}")
            elif not path.is_file():
                raise FileNotFoundError(f"Missing {path}")

    @lru_cache(maxsize=2)
    def _load_array(self, prefix: str) -> np.ndarray:
        """Load an array on first use; object arrays require allow_pickle=True."""
        filename = f"{prefix}_{self.split}.npy"
        path = self._fold_path / filename
        if self._archive:
            with ZipFile(self.source) as archive:
                return np.load(io.BytesIO(archive.read(path.as_posix())), allow_pickle=True)
        return np.load(path, allow_pickle=True)

    @property
    def recordings(self) -> np.ndarray:
        return self._load_array("X")

    @property
    def labels(self) -> np.ndarray:
        return self._load_array("y")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int | slice) -> dict | list[dict]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return {"data": self.recordings[index], "label": str(self.labels[index]), "index": index}

    def info(self) -> str:
        return f"OnHW-chars fold={self.fold}, split={self.split}, recordings={len(self)}, channels=13"


# Compatibility with the initial loader name.
OnHWChars = OnHWDataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect an OnHW-chars fold.")
    parser.add_argument("source", type=Path, help="OnHW ZIP archive or extracted dataset directory")
    parser.add_argument("--fold", default="onhw2_both_dep_0")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()
    dataset = OnHWDataset(args.source, args.fold, args.split)
    print(dataset.info())
    print(f"First recording: shape={dataset[0]['data'].shape}, label={dataset[0]['label']}")
