"""Connect a local score adapter to the fixed group-choice protocols."""
import importlib
import json
from pathlib import Path

import numpy as np

from .inputs import stimulus_requests
from .probabilities import CATEGORIES, average_orders, fit_temperature, save_predictions
from .scoring import METRICS, evaluate


def source_validation(bundle, fold, image_roots):
    protocol = bundle.protocol("internal/" + fold)
    items, trials = bundle.dataset(protocol["dataset"])
    split = json.loads((bundle.root / protocol["split_index"]).read_text())
    ids = split["val"]
    positions = {key: i for i, key in enumerate(ids)}
    counts = np.zeros((len(ids), len(CATEGORIES)), dtype=np.float64)
    for trial in trials:
        if trial["stimulus"] in positions:
            counts[positions[trial["stimulus"]], CATEGORIES.index(trial["response"])] += 1
    if not len(ids) or (counts.sum(axis=1) == 0).any():
        raise ValueError("Every source-validation image needs observed human responses")
    rows = stimulus_requests(items, ids, image_roots[protocol["dataset"]])
    return ids, counts, rows


def collect_scores(adapter, rows, cache):
    """Adapter scores follow each request's displayed category order."""
    ids, forward, reverse = [], [], []
    for row in rows:
        key = (row["id"], row["order"])
        if key not in cache:
            scores = np.asarray(adapter.score(row))
            if scores.shape != (len(CATEGORIES),) or not np.isfinite(scores).all():
                raise ValueError("Adapter.score must return 16 finite scores, not a generated answer")
            categories = row["categories"]
            if len(categories) != len(CATEGORIES) or set(categories) != set(CATEGORIES):
                raise ValueError("Request categories must contain each canonical category once")
            cache[key] = scores[[categories.index(category) for category in CATEGORIES]]
        if row["order"] == "fwd":
            ids.append(row["id"])
            forward.append(cache[key])
        elif row["order"] == "rev":
            reverse.append(cache[key])
        else:
            raise ValueError("Expected fwd or rev request order")
    if len(forward) != len(reverse) or not ids:
        raise ValueError("Both option orders are required for every image")
    return ids, np.asarray(forward), np.asarray(reverse)


def load_adapter(factory, config):
    module, name = factory.split(":", 1)
    return getattr(importlib.import_module(module), name)(**config)


def _markdown(reports, name, calibration, path):
    lines = ["# HuDec model report", "",
             "Source-validation temperature is fixed for every test protocol.",
             "All four metrics retain the original paired 2000-draw intervals.", "",
             f"Model {name}. Temperature {calibration['temperature']:.9g}.", ""]
    for protocol, report in reports.items():
        lines.extend([f"## {protocol}", "", "| Metric | Point | 95% interval |",
                      "| --- | --- | --- |"])
        for metric in METRICS:
            row = report["arms"][name][metric]
            point = "undefined" if row["point"] is None else f"{row['point']:.6f}"
            ci = "undefined" if row["ci95"] is None else f"[{row['ci95'][0]:.6f}, {row['ci95'][1]:.6f}]"
            lines.append(f"| {metric} | {point} | {ci} |")
        for contrast, values in report["contrasts"].items():
            lines.extend(["", f"### {contrast}", "", "| Metric | Difference | 95% interval |",
                          "| --- | --- | --- |"])
            for metric in METRICS:
                row = values[metric]
                point = "undefined" if row["point"] is None else f"{row['point']:+.6f}"
                ci = "undefined" if row["ci95"] is None else f"[{row['ci95'][0]:+.6f}, {row['ci95'][1]:+.6f}]"
                lines.append(f"| {metric} | {point} | {ci} |")
        lines.append("")
    lines.extend(["NLL is lower-is-better. The other three metrics are higher-is-better.",
                  "A difference is the new model minus the named reference. Intervals containing zero and undefined results remain visible.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_adapter(bundle, protocol_names, adapter, image_roots, model_name, output_dir,
                reference_cases=(), adapter_name=""):
    output_dir = Path(output_dir)
    if (output_dir / "RUN.json").exists():
        raise FileExistsError("This output directory already contains a completed run; choose a new directory")
    protocols = [bundle.protocol(name) for name in protocol_names]
    if not protocols or len(protocol_names) != len(set(protocol_names)):
        raise ValueError("Choose distinct group-choice protocols")
    if any(p["prediction_unit"] != "stimulus" for p in protocols):
        raise ValueError("This example covers group choices; use the existing history interface for trial-level models")
    folds = {p["source_fold"] for p in protocols}
    if len(folds) != 1:
        raise ValueError("One source-fold checkpoint per run; run other folds separately")
    for protocol in protocols:
        if len(bundle.sampling(protocol)["group_weights"]) != 2000:
            raise ValueError("The fixed protocol requires 2000 paired draws")
    references = {}
    for case_id in reference_cases:
        row = bundle.baseline(case_id)
        if row["protocol"] not in protocol_names:
            raise ValueError("Reference case belongs to a protocol outside this run")
        references.setdefault(row["protocol"], []).append(row)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    fold = folds.pop()
    val_ids, counts, rows = source_validation(bundle, fold, image_roots)
    ids, fwd, rev = collect_scores(adapter, rows, cache)
    if ids != val_ids:
        raise ValueError("Source-validation readout coverage changed")
    temperature, val_nll = fit_temperature(fwd, rev, counts, bundle.manifest["temperature_grid"])
    calibration = dict(source_fold=fold, dataset="model-vs-human", split="val",
                       stimuli=len(ids), human_trials=int(counts.sum()),
                       temperature=temperature, human_nll=val_nll,
                       test_fitting=False, external_fitting=False)
    (output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
    reports, prediction_paths = {}, {}
    for name, protocol in zip(protocol_names, protocols):
        ids, fwd, rev = collect_scores(adapter, bundle.requests(name, image_roots), cache)
        if ids != protocol["test_ids"]:
            raise ValueError("Test readout coverage differs from the fixed protocol")
        path = output_dir / "predictions" / (name + ".npz")
        save_predictions(path, ids, average_orders(fwd, rev, temperature),
                         dict(model=model_name, adapter=adapter_name,
                              execution=getattr(adapter, "metadata", {}),
                              temperature=temperature, calibration_source="source-validation",
                              source_fold=fold, test_fitting=False, external_fitting=False,
                              option_orders=["fwd", "rev"]))
        arms = {model_name: path}
        comparisons = []
        for reference in references.get(name, []):
            key = reference["case_id"]
            if key == model_name:
                raise ValueError("Model name collides with reference case")
            arms[key] = bundle.root / reference["predictions"]
            comparisons.append((model_name, key))
        report = evaluate(bundle, name, arms, comparisons, intervals=True)
        destination = output_dir / "reports" / (name + ".json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False))
        reports[name], prediction_paths[name] = report, str(path)
        print(json.dumps({"scored": name, "stimuli": report["stimuli"],
                          "metrics": list(METRICS), "bootstrap_draws": 2000}), flush=True)
    raw_ids = list(dict.fromkeys(key[0] for key in cache))
    np.savez_compressed(output_dir / "raw_scores.npz", ids=np.asarray(raw_ids, dtype=str),
                        fwd=np.asarray([cache[(key, "fwd")] for key in raw_ids]),
                        rev=np.asarray([cache[(key, "rev")] for key in raw_ids]))
    summary = dict(model=model_name, adapter=adapter_name,
                   execution=getattr(adapter, "metadata", {}),
                   calibration=calibration, predictions=prediction_paths,
                   protocols=protocol_names, reference_cases=list(reference_cases),
                   metrics=list(METRICS), paired_bootstrap_draws=2000,
                   scientific_configuration_changed=False)
    (output_dir / "RUN.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    _markdown(reports, model_name, calibration, output_dir / "REPORT.md")
    return summary
