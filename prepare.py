"""Download, validate, split, and cache the UCI APS Failure dataset.

This module is part of the fixed evaluation contract. Model-specific
preprocessing deliberately belongs in ``model.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
DATA_DIR = Path(__file__).resolve().parent / "artifacts" / "data"
ARCHIVE_PATH = DATA_DIR / "aps_failure_at_scania_trucks.zip"
RAW_TRAIN_PATH = DATA_DIR / "aps_failure_training_set.csv"
RAW_TEST_PATH = DATA_DIR / "aps_failure_test_set.csv"
CACHE_PATHS = {
    "train": DATA_DIR / "train.parquet",
    "val": DATA_DIR / "val.parquet",
    "test": DATA_DIR / "test.parquet",
}
MANIFEST_PATH = DATA_DIR / "cache_manifest.json"
CACHE_VERSION = 1
TARGET_COLUMN = "class"
EXPECTED_FEATURES = 170
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _download_archive() -> None:
    if ARCHIVE_PATH.exists() and ARCHIVE_PATH.stat().st_size > 0:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "aps-autoresearch/1.0"})
    temp_path = ARCHIVE_PATH.with_suffix(".zip.part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temp_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if temp_path.stat().st_size == 0:
            raise RuntimeError("downloaded archive is empty")
        os.replace(temp_path, ARCHIVE_PATH)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _extract_required_csvs() -> None:
    wanted = {
        RAW_TRAIN_PATH.name: RAW_TRAIN_PATH,
        RAW_TEST_PATH.name: RAW_TEST_PATH,
    }
    if all(path.exists() for path in wanted.values()):
        return

    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        missing = sorted(set(wanted) - set(members))
        if missing:
            raise RuntimeError(f"archive is missing expected files: {', '.join(missing)}")
        for basename, destination in wanted.items():
            if destination.exists():
                continue
            temp_path = destination.with_suffix(destination.suffix + ".part")
            with archive.open(members[basename]) as source, temp_path.open("wb") as output:
                shutil.copyfileobj(source, output)
            os.replace(temp_path, destination)


def _header_line(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for index, line in enumerate(stream):
            if line.strip().lower().startswith("class,"):
                return index
    raise ValueError(f"could not find CSV header in {path}")


def _load_source_csv(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(
        path,
        skiprows=_header_line(path),
        na_values=["na"],
        keep_default_na=True,
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} has no {TARGET_COLUMN!r} column")

    raw_target = frame.pop(TARGET_COLUMN).astype(str).str.strip().str.lower()
    unexpected = sorted(set(raw_target.unique()) - {"neg", "pos"})
    if unexpected:
        raise ValueError(f"unexpected target labels in {path.name}: {unexpected}")
    target = raw_target.map({"neg": 0, "pos": 1}).to_numpy(dtype=np.int8)

    if frame.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"expected {EXPECTED_FEATURES} features in {path.name}, found {frame.shape[1]}"
        )
    numeric = frame.apply(pd.to_numeric, errors="raise").astype(np.float32)
    return numeric, target


def _write_split(path: Path, features: pd.DataFrame, target: np.ndarray) -> None:
    cached = features.reset_index(drop=True).copy()
    cached[TARGET_COLUMN] = np.asarray(target, dtype=np.int8)
    temp_path = path.with_suffix(path.suffix + ".part")
    cached.to_parquet(temp_path, index=False)
    os.replace(temp_path, path)


def _manifest_is_valid() -> bool:
    if not MANIFEST_PATH.exists() or not all(path.exists() for path in CACHE_PATHS.values()):
        return False
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("cache_version") == CACHE_VERSION
        and manifest.get("random_state") == RANDOM_STATE
        and manifest.get("validation_size") == VALIDATION_SIZE
    )


def prepare_data(force: bool = False) -> None:
    """Create deterministic train/validation/test Parquet caches."""
    if not force and _manifest_is_valid():
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _download_archive()
    _extract_required_csvs()
    train_features, train_target = _load_source_csv(RAW_TRAIN_PATH)
    test_features, test_target = _load_source_csv(RAW_TEST_PATH)
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("training and test feature columns do not match")

    x_train, x_val, y_train, y_val = train_test_split(
        train_features,
        train_target,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=train_target,
    )
    _write_split(CACHE_PATHS["train"], x_train, y_train)
    _write_split(CACHE_PATHS["val"], x_val, y_val)
    _write_split(CACHE_PATHS["test"], test_features, test_target)

    digest = hashlib.sha256(ARCHIVE_PATH.read_bytes()).hexdigest()
    _atomic_json(
        MANIFEST_PATH,
        {
            "cache_version": CACHE_VERSION,
            "data_url": DATA_URL,
            "archive_sha256": digest,
            "random_state": RANDOM_STATE,
            "validation_size": VALIDATION_SIZE,
            "feature_count": EXPECTED_FEATURES,
            "rows": {
                "train": int(len(x_train)),
                "val": int(len(x_val)),
                "test": int(len(test_features)),
            },
            "positive_rows": {
                "train": int(np.sum(y_train)),
                "val": int(np.sum(y_val)),
                "test": int(np.sum(test_target)),
            },
        },
    )


def _read_split(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_parquet(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"cached split {path} has no target column")
    target = frame.pop(TARGET_COLUMN).to_numpy(dtype=np.int8)
    return frame, target


def load_splits() -> tuple[
    pd.DataFrame,
    np.ndarray,
    pd.DataFrame,
    np.ndarray,
    pd.DataFrame,
    np.ndarray,
]:
    """Return deterministic train, validation, and untouched official test splits."""
    prepare_data()
    x_train, y_train = _read_split(CACHE_PATHS["train"])
    x_val, y_val = _read_split(CACHE_PATHS["val"])
    x_test, y_test = _read_split(CACHE_PATHS["test"])
    return x_train, y_train, x_val, y_val, x_test, y_test


def main() -> None:
    prepare_data()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
