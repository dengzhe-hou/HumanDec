import argparse
import json
from pathlib import Path

from .bundle import Bundle
from .scoring import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate human visual choice probabilities")
    parser.add_argument("--bundle", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    score = sub.add_parser("score")
    score.add_argument("--protocol", required=True)
    score.add_argument("--prediction", action="append", required=True, metavar="NAME=PATH")
    score.add_argument("--contrast", action="append", default=[], metavar="LEFT,RIGHT")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--point-only", action="store_true", help="Point-estimate diagnostic; does not replace the2000-draw evaluation")
    baseline = sub.add_parser("baseline")
    baseline.add_argument("--case", action="append", required=True)
    baseline.add_argument("--output", type=Path, required=True)
    baseline.add_argument("--point-only", action="store_true")
    for command in (score, baseline):
        command.add_argument("--grouping", choices=["coarse", "shared-exact"])
        command.add_argument("--reference-protocol", help="Other stimulus protocol defining shared observed human rates")
    importer = sub.add_parser("import-lmms")
    importer.add_argument("--samples", type=Path, required=True)
    importer.add_argument("--temperature", type=float, required=True)
    importer.add_argument("--calibration-source", required=True)
    importer.add_argument("--output", type=Path, required=True)
    visual = sub.add_parser("visual-score", help="Paired three-view decision-checkpoint diagnostics")
    visual.add_argument("--protocol", required=True)
    visual.add_argument("--config", type=Path, required=True)
    visual.add_argument("--output", type=Path, required=True)
    visual.add_argument("--point-only", action="store_true")
    requests = sub.add_parser("visual-requests", help="Export image requests without human response targets")
    requests.add_argument("--protocol", required=True)
    requests.add_argument("--view", choices=["original", "same_class_swap", "no_visual"], required=True)
    requests.add_argument("--image-roots", type=Path, required=True)
    requests.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = Bundle(args.bundle)
    if args.command == "visual-requests":
        from .visual import visual_requests
        roots = json.loads(args.image_roots.read_text())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as handle:
            for row in visual_requests(bundle, args.protocol, roots, args.view):
                handle.write(json.dumps(row)+"\n")
        print(str(args.output))
        return
    if args.command == "visual-score":
        from .visual import evaluate_visual_views
        config = json.loads(args.config.read_text())
        if config["protocol"] != args.protocol:
            raise ValueError("Config protocol differs from --protocol")
        report = evaluate_visual_views(bundle, args.protocol, config["prediction_views"], not args.point_only)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(str(args.output))
        return
    if args.command == "import-lmms":
        from .lmms import import_samples
        import_samples(args.samples, args.output, args.temperature, args.calibration_source)
        print(str(args.output))
        return
    if args.command == "list":
        print(json.dumps(dict(protocols=bundle.manifest["protocols"],
                              baseline_catalog="baseline_catalog.json"), indent=2))
        return
    if args.command == "baseline":
        cases = [bundle.baseline(case) for case in args.case]
        protocols = {row["protocol"] for row in cases}
        if len(protocols) != 1:
            raise ValueError("A paired comparison must use one shared protocol")
        predictions = {row["case_id"]: bundle.root / row["predictions"] for row in cases}
        comparisons = [(cases[0]["case_id"], row["case_id"]) for row in cases[1:]]
        protocol_name = protocols.pop()
    else:
        predictions = dict(value.split("=", 1) for value in args.prediction)
        comparisons = [value.split(",") for value in args.contrast]
        protocol_name = args.protocol
    if args.grouping:
        from .diagnostics import evaluate_grouped
        report = evaluate_grouped(bundle, protocol_name, predictions, comparisons, args.grouping,
                                  args.reference_protocol, not args.point_only)
    else:
        report = evaluate(bundle, protocol_name, predictions, comparisons, not args.point_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(str(args.output))


if __name__ == "__main__":
    main()
