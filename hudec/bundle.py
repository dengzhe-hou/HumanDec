"""Portable indices and fixed resampling plans, independent of model weights and image storage."""
import gzip
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Bundle:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "bundle.json").read_text())
        self._datasets = {}

    def protocol(self, name):
        return json.loads((self.root / "protocols" / (name + ".json")).read_text())

    def dataset(self, name):
        if name not in self._datasets:
            source = self.manifest["datasets"][name]
            items = read_jsonl(self.root / source["items"])
            trials = read_jsonl(self.root / source["trials"])
            self._datasets[name] = ({row["id"]: row for row in items}, trials)
        return self._datasets[name]

    def evaluation_rows(self, protocol):
        items, trials = self.dataset(protocol["dataset"])
        if protocol["prediction_unit"] == "stimulus":
            ids = protocol["test_ids"]
            allowed = set(ids)
            selected = [row for row in trials if row["stimulus"] in allowed]
            return ids, selected, [items[key] for key in ids]
        rows = read_jsonl(self.root / protocol["test_manifest"])
        by_id = {row["trial_id"]: row for row in trials}
        ids = [row["id"] for row in rows]
        selected = [by_id[key] for key in ids]
        stimuli = sorted({row["stimulus"] for row in selected})
        return ids, selected, [items[key] for key in stimuli]

    def sampling(self, protocol):
        with np.load(self.root / protocol["resampling_plan"], allow_pickle=False) as raw:
            return {key: raw[key].copy() for key in raw.files}

    def baseline(self, case_id):
        catalog = json.loads((self.root / "baseline_catalog.json").read_text())
        matches = [row for row in catalog if row["case_id"] == case_id]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous baseline {case_id}")
        return matches[0]

    def requests(self, protocol_name, image_roots, arm="no_history"):
        """Yield original semantic requests, with answers omitted from the current image."""
        from .inputs import requests
        yield from requests(self, protocol_name, image_roots, arm)
