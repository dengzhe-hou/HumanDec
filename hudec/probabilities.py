"""The existing two-order probability mean and source-validation calibration."""
import json
import math
from pathlib import Path

import numpy as np

CATEGORIES = ["airplane", "bear", "bicycle", "bird", "boat", "bottle", "car", "cat",
              "chair", "clock", "dog", "elephant", "keyboard", "knife", "oven", "truck"]


def log_softmax(values):
    values = np.asarray(values)
    shifted = values - values.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def average_orders(forward, reverse, temperature):
    """Both arrays are in CATEGORIES order, including the reversed-option prompt."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return np.logaddexp(log_softmax(np.asarray(forward) / temperature),
                        log_softmax(np.asarray(reverse) / temperature)) - math.log(2.0)


def fit_temperature(forward, reverse, human_counts, grid):
    """Use source-validation responses only; reuse the returned value on test data."""
    counts = np.asarray(human_counts, dtype=np.float64)
    if counts.shape != np.asarray(forward).shape or counts.sum() <= 0:
        raise ValueError("Source-validation counts must match the choice-score array")
    losses = [float(-(counts * average_orders(forward, reverse, t)).sum() / counts.sum()) for t in grid]
    index = int(np.argmin(losses))
    return float(grid[index]), losses[index]


def save_predictions(path, ids, log_probs, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.asarray(ids, dtype=str), log_probs=np.asarray(log_probs),
                        metadata=np.asarray(json.dumps(metadata or {})))


def load_predictions(path, required_ids):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as values:
            ids = values["ids"].tolist()
            logp = values["log_probs"].copy()
            metadata = json.loads(str(values["metadata"])) if "metadata" in values else {}
    else:
        rows = [json.loads(line) for line in path.open() if line.strip()]
        ids = [row["id"] for row in rows]
        logp = np.asarray([row["log_probs"] for row in rows])
        metadata = {}
    if len(ids) != len(set(ids)):
        raise ValueError("Prediction IDs must be unique")
    if logp.shape != (len(ids), len(CATEGORIES)) or not np.isfinite(logp).all():
        raise ValueError("Expected finite log probabilities with shape [rows,16]")
    if not np.allclose(np.logaddexp.reduce(logp, axis=1), 0.0, atol=2e-5):
        raise ValueError("log_probs must be normalized, calibrated, two-order-averaged log probabilities")
    positions = {key: index for index, key in enumerate(ids)}
    missing = set(required_ids) - positions.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} required prediction rows, including {next(iter(missing))}")
    return logp[[positions[key] for key in required_ids]], dict(
        metadata=metadata, supplied_rows=len(ids), scored_rows=len(required_ids),
        unused_rows=len(ids)-len(required_ids))
