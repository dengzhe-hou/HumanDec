"""Package an existing full HumanDec score report and its prediction file."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from hudec.scoring import METRICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model name or checkpoint identifier")
    parser.add_argument("--revision", required=True, help="Published checkpoint version or commit")
    parser.add_argument("--supervision", choices=["human", "correct", "unadapted", "class_average", "distillation", "shuffled"], required=True)
    parser.add_argument("--seed", type=int, help="Training seed, omitted for a shared or unadapted checkpoint")
    parser.add_argument("--arm", required=True, help="Prediction name used in the score command")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.predictions.suffix not in {".npz", ".jsonl"}:
        parser.error("--predictions must be a HumanDec NPZ or JSONL file")
    if not args.predictions.is_file():
        parser.error("--predictions file does not exist")
    if args.output.suffix != ".zip":
        parser.error("--output must end in .zip")

    report = json.loads(args.report.read_text(encoding="utf-8"))
    arm = report.get("arms", {}).get(args.arm)
    if arm is None:
        parser.error(f"the score report has no arm named {args.arm!r}")
    if any(arm[key]["bootstrap_draws"] != 2000 for key in METRICS):
        parser.error("run full scoring with the fixed 2,000 draws before packaging")

    metadata = {
        "model": args.model,
        "revision": args.revision,
        "protocol": report["protocol"],
        "supervision": args.supervision,
        "seed": args.seed,
        "arm": args.arm,
        "metrics": {key: arm[key]["point"] for key in METRICS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("metadata.json", json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        archive.write(args.report, "report.json")
        archive.write(args.predictions, "predictions" + args.predictions.suffix)
    print(args.output)


if __name__ == "__main__":
    main()
