"""Rebuild HuDec scoring inputs from the authors' upstream releases."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re

from hudec.bundle import read_jsonl

HUMAN_PREFIX = re.compile(r"^\d+_[a-z0-9]+_s\d+_")


def model_vs_human(raw_data, categories):
    trials = []
    for path in sorted(raw_data.glob("*/*.csv")):
        dataset = path.parent.name
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for source_row in csv.DictReader(handle):
                row = {key.lower(): value for key, value in source_row.items()}
                response = row["object_response"]
                if response not in categories:
                    continue
                stimulus = HUMAN_PREFIX.sub("", row["imagename"])
                subject = f"{dataset}/{row['subj']}"
                session, trial = row["session"], int(row["trial"])
                trials.append(dict(
                    trial_id=f"{subject}/{session}/trial{trial}", subj=subject,
                    stimulus=f"{dataset}/{stimulus}", condition=stimulus.split("_")[0],
                    response=response, category=row["category"], session=session, trial=trial,
                ))
    return sorted(trials, key=lambda x: (*x["subj"].split("/", 1), x["session"], x["trial"]))


def image_net_16h(source_csv, seed_items):
    lookup = {(item["source"], item["condition"]): item for item in seed_items}
    trials, observers = [], {}
    with source_csv.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            source, condition = row["image_name"], str(int(float(row["noise_level"])))
            item = lookup[(source, condition)]
            subject = observers.setdefault(row["participant_id"], f"observer_{len(observers)}")
            truth = row["image_category"].lower().strip()
            response = row["participant_classification"].lower().strip()
            trials.append(dict(
                trial_id=f"ImageNet16H/row{index}", subj=f"ImageNet16H/{subject}",
                stimulus=item["id"], condition=condition, response=response, category=truth,
            ))
    return trials


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "xt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_dataset(root, dataset, seed_items, trials, categories):
    specification = json.loads((root / "bundle.json").read_text())["datasets"][dataset]
    paths = [root / specification["items"], root / specification["trials"]]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Scoring inputs for {dataset} already exist under {root}")
    truth = {item["id"]: item["category"] for item in seed_items}
    responses = Counter()
    for row in trials:
        if truth.get(row["stimulus"]) != row["category"] or row["response"] not in categories:
            raise ValueError(f"Unexpected upstream item/category for {row['stimulus']}")
        responses[row["stimulus"], row["response"]] += 1
    items = []
    for item in seed_items:
        counts = [responses[item["id"], c] for c in categories]
        items.append(dict(item, counts=counts, n=sum(counts)))
    write_rows(paths[0], items)
    write_rows(paths[1], trials)
    return {item["id"]: item for item in items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--mvh-raw-data", type=Path)
    parser.add_argument("--imagenet16h-csv", type=Path)
    args = parser.parse_args()
    if not (args.mvh_raw_data or args.imagenet16h_csv):
        parser.error("provide at least one upstream source")
    root = args.root
    core = root / "bundle"
    categories = json.loads((core / "bundle.json").read_text())["categories"]
    if args.mvh_raw_data:
        items = read_jsonl(core / "indices/model-vs-human.jsonl.gz")
        trials = model_vs_human(args.mvh_raw_data, categories)
        if len(trials) != 84523:
            raise ValueError(f"Expected 84,523 valid model-vs-human responses, got {len(trials)}")
        write_dataset(core, "model-vs-human", items, trials, categories)
        print("model-vs-human", len(items), len(trials))
    if args.imagenet16h_csv:
        items = read_jsonl(core / "indices/imagenet16h.jsonl.gz")
        trials = image_net_16h(args.imagenet16h_csv, items)
        observers = {t["subj"] for t in trials}
        if len(trials) != 28997 or len(observers) != 145:
            raise ValueError(f"Expected 28,997 ImageNet16H responses and 145 observers, got {len(trials)} and {len(observers)}")
        core_items = write_dataset(core, "imagenet16h", items, trials, categories)
        within = core / "within16h/scoring_bundle"
        if not within.is_dir():
            within = root / "within16h/scoring_bundle"
        within_items = read_jsonl(within / "indices/items.jsonl")
        within_trials = []
        for row in trials:
            stimulus = row["stimulus"].split("/", 1)[1]
            within_trials.append(dict(
                subj=row["subj"].split("/", 1)[1], stimulus=stimulus,
                source=core_items[row["stimulus"]]["source"], condition=row["condition"],
                category=row["category"], response=row["response"],
            ))
        write_dataset(within, "within16h", within_items, within_trials, categories)
        print("ImageNet16H core and within-dataset control", len(items), len(trials))


if __name__ == "__main__":
    main()
