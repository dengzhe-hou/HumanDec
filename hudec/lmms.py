"""Import lmms-eval multiple-choice log-likelihood samples for the existing HuDec scorer.

Each sample doc must retain hudec_id, hudec_order, and hudec_categories. The
framework's filtered_resps are16 (loglikelihood,is_greedy) pairs. Generation-only
answer files do not contain the probabilities needed for HuDec NLL.
"""
import json

import numpy as np

from .probabilities import CATEGORIES, average_orders, save_predictions


def import_samples(path, output, temperature, calibration_source):
    grouped = {}
    for line in open(path):
        row = json.loads(line)
        doc = row["doc"]
        target_id, order = doc["hudec_id"], doc["hudec_order"]
        categories = doc["hudec_categories"]
        if order not in ("fwd", "rev") or sorted(categories) != sorted(CATEGORIES):
            raise ValueError("Invalid HuDec option order in lmms sample")
        responses = row.get("filtered_resps")
        if not isinstance(responses, list) or len(responses) != 16:
            raise ValueError("HuDec requires16 option log-likelihoods, not a generated answer")
        if any(not isinstance(value, (list, tuple)) or len(value) != 2 or
               not isinstance(value[0], (int, float)) for value in responses):
            raise ValueError("Expected lmms multiple_choice filtered_resps of (loglikelihood,is_greedy)")
        values = np.asarray([responses[categories.index(category)][0] for category in CATEGORIES])
        pair = grouped.setdefault(target_id, {})
        if order in pair:
            raise ValueError("Duplicate target/order in lmms samples")
        pair[order] = values
    ids = sorted(grouped)
    if not ids or any(set(grouped[i]) != {"fwd", "rev"} for i in ids):
        raise ValueError("Both option orders are required for every target")
    logp = average_orders(np.stack([grouped[i]["fwd"] for i in ids]),
                          np.stack([grouped[i]["rev"] for i in ids]), temperature)
    save_predictions(output, ids, logp, dict(
        origin="lmms-eval multiple_choice filtered_resps", temperature=temperature,
        calibration_source=calibration_source, test_fitting=False,
        prompt_equivalence="Importer preserves supplied scores; native prompt/tokenization equivalence must be established by the model adapter"))
