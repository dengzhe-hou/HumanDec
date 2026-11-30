"""Replay the separate within-dataset control with its three reported metrics."""
import argparse
import json
from pathlib import Path
from hudec.bundle import Bundle
from hudec.scoring import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--model", choices=["qwen", "intern", "lfm", "d1"], default="qwen")
ap.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
ap.add_argument("--point-only", action="store_true")
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
human = "within16h-" + args.model + "-human-s" + str(args.seed)
correct = "within16h-" + args.model + "-correct-s" + str(args.seed)
predictions = {k: args.root / "predictions" / (k + ".npz") for k in [human, correct]}
result = evaluate(Bundle(args.root / "scoring_bundle"), "test", predictions,
                  [(human, correct)], intervals=not args.point_only)
metrics = ["nll", "accuracy", "wrong_label"]
for group in ["arms", "contrasts"]:
    for key in result[group]:
        result[group][key] = {m: result[group][key][m] for m in metrics}
result["reported_metrics"] = metrics
result["kappa_reported"] = False
result["control_note"] = "Median observer-condition group has five trials; original kappa records are retained separately."
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x") as f:
    json.dump(result, f, indent=2)
    f.write("\n")
print(json.dumps({"output": str(args.output), "reported_metrics": metrics,
                  "point_only": args.point_only, "new_model_inference": False}))
