"""Replay saved, uncalibrated two-order readouts; this performs no model inference."""
import numpy as np
from hudec.probabilities import CATEGORIES


class Adapter:
    metadata = {"execution": "cached_raw_readout_replay", "live_model_inference": False}

    def __init__(self, raw_file):
        with np.load(raw_file, allow_pickle=False) as data:
            self.positions = {key: i for i, key in enumerate(data["ids"].tolist())}
            self.fwd = data["fwd"].copy()
            self.rev = data["rev"].copy()

    def score(self, row):
        values = (self.fwd if row["order"] == "fwd" else self.rev)[self.positions[row["id"]]]
        return values[[CATEGORIES.index(category) for category in row["categories"]]]
