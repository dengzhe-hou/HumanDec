"""Original group and history request semantics, portable image-root mapping."""
from pathlib import Path

from .bundle import read_jsonl
from .probabilities import CATEGORIES


def requests(bundle, protocol_name, image_roots, arm):
    protocol = bundle.protocol(protocol_name)
    items, trials = bundle.dataset(protocol["dataset"])
    if arm not in ("no_history", "own_history", "other_history"):
        raise ValueError("History arm must be no_history, own_history, or other_history")

    def path(item):
        return str(Path(image_roots[protocol["dataset"]]) / item["image_path"])

    if protocol["prediction_unit"] == "stimulus":
        if arm != "no_history":
            raise ValueError("The group-choice protocol has no personal history")
        yield from stimulus_requests(items, protocol["test_ids"], image_roots[protocol["dataset"]])
        return
    by_trial = {row["trial_id"]: row for row in trials}
    for row in read_jsonl(bundle.root / protocol["test_manifest"]):
        target = by_trial[row["target"]]
        history = [] if arm == "no_history" else [by_trial[i] for i in row[arm]]
        image_paths = [path(items[t["stimulus"]]) for t in history] + [path(items[target["stimulus"]])]
        state = dict(task="Predict this observer's category choice for the current image.",
                     instructions="Earlier image-choice pairs, when provided, are past responses attributed to this observer. Use them as evidence about this observer.",
                     earlier_trials=[dict(image_number=i+1, observer_choice=t["response"]) for i,t in enumerate(history)],
                     current_image_number=len(image_paths))
        for order in (CATEGORIES, CATEGORIES[::-1]):
            yield dict(id=row["id"], order="fwd" if order == CATEGORIES else "rev", categories=list(order), request={
                "state": state, "images": image_paths,
                "questions": {"category": {"type": "choice",
                    "instructions": "Which category would this observer choose for the current image?",
                    "criteria": {c: "The observer chooses " + c + "." for c in order}}}})


def stimulus_requests(items, ids, image_root):
    """Source validation and test use the same label-free semantic request."""
    for target_id in ids:
        for order in (CATEGORIES, CATEGORIES[::-1]):
            yield dict(id=target_id, order="fwd" if order == CATEGORIES else "rev",
                       categories=list(order), request={
                "state": "The object to classify is in the attached image.",
                "images": [str(Path(image_root) / items[target_id]["image_path"])],
                "questions": {"category": {"type": "choice",
                    "instructions": "Which of these object categories is shown in the image?",
                    "criteria": {c: f"The image shows a {c}." for c in order}}}})
