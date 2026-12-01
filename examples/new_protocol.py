"""Prepare a source-separated 16-choice task for the HumanDec scorer."""
import argparse
import json
from pathlib import Path

import numpy as np

from hudec.probabilities import CATEGORIES, save_predictions


PROTOCOL = "local/visual-choice"
DATASET = "new-task"
SPLITS = ("train", "validation", "test")
DRAWS = 2000


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(source, output):
    spec = json.loads(source.read_text(encoding="utf-8"))
    items = spec["items"]
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items):
        raise ValueError("Item IDs must be unique")

    split_ids = {split: [] for split in SPLITS}
    split_by_source = {}
    for item in items:
        if item["category"] not in CATEGORIES:
            raise ValueError(f"Unsupported category for {item['id']}: {item['category']}")
        group, split = item["source_id"], item["split"]
        if split not in split_ids:
            raise ValueError(f"Unknown split for {item['id']}: {split}")
        if split_by_source.setdefault(group, split) != split:
            raise ValueError(f"Source image {group} occurs in more than one split")
        split_ids[split].append(item["id"])
    if any(not ids for ids in split_ids.values()):
        raise ValueError("Train, validation and test must each contain at least one item")

    trials = []
    for row in spec["trials"]:
        item = by_id[row["stimulus"]]
        if row["response"] not in CATEGORIES:
            raise ValueError(f"Unsupported response for {row['trial_id']}: {row['response']}")
        trials.append(dict(row, category=item["category"], condition=item["condition"]))
    if len({row["trial_id"] for row in trials}) != len(trials):
        raise ValueError("Trial IDs must be unique")

    test_ids = split_ids["test"]
    test_set = set(test_ids)
    test_trials = [row for row in trials if row["stimulus"] in test_set]
    if {row["stimulus"] for row in test_trials} != test_set:
        raise ValueError("Every test item needs at least one observer response")
    observers = sorted({row["subj"] for row in test_trials})
    groups = sorted({by_id[key]["source_id"] for key in test_ids})
    positions = {group: position for position, group in enumerate(groups)}
    stimulus_group = [positions[by_id[key]["source_id"]] for key in test_ids]
    seed = spec["resampling_seed"]
    rng = np.random.default_rng(seed)
    group_weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS)
    observer_weights = rng.multinomial(
        len(observers), np.full(len(observers), 1 / len(observers)), size=DRAWS
    )

    output.mkdir(parents=True, exist_ok=False)
    (output / "protocols" / "local").mkdir(parents=True)
    (output / "bundle.json").write_text(
        json.dumps(
            {
                "categories": CATEGORIES,
                "protocols": [PROTOCOL],
                "datasets": {DATASET: {"items": "items.jsonl", "trials": "trials.jsonl"}},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_jsonl(output / "items.jsonl", items)
    write_jsonl(output / "trials.jsonl", trials)
    (output / "splits.json").write_text(
        json.dumps(split_ids, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output / "resampling.npz",
        stimuli=np.asarray(test_ids),
        observers=np.asarray(observers),
        stimulus_group=np.asarray(stimulus_group),
        group_weights=group_weights,
        observer_weights=observer_weights,
    )
    protocol = {
        "name": PROTOCOL,
        "dataset": DATASET,
        "prediction_unit": "stimulus",
        "test_ids": test_ids,
        "split_index": "splits.json",
        "resampling_plan": "resampling.npz",
        "bootstrap": {
            "draws": DRAWS,
            "seed": seed,
            "stimulus_unit": "original source image",
            "observer_unit": "observer",
            "description": "Sample source images and observers independently with replacement.",
        },
        "accuracy_aggregation": "Equal weight per stimulus",
        "calibration": "Fit on validation responses only and keep fixed on test.",
    }
    (output / "protocols" / (PROTOCOL + ".json")).write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )

    for arm, top_choices in spec.get("synthetic_predictions", {}).items():
        probabilities = np.full((len(test_ids), len(CATEGORIES)), 0.3 / (len(CATEGORIES) - 1))
        for index, key in enumerate(test_ids):
            probabilities[index, CATEGORIES.index(top_choices[key])] = 0.7
        save_predictions(
            output / "predictions" / (arm + ".npz"),
            test_ids,
            np.log(probabilities),
            {"synthetic": True, "protocol": PROTOCOL},
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.spec, args.output))


if __name__ == "__main__":
    main()
