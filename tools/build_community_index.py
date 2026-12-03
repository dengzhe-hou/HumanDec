"""Build the community leaderboard from reviewed HumanDec result packages."""

import json
from pathlib import Path


COMMUNITY = Path("docs/community")
METRICS = ("nll", "kappa", "wrong_label", "accuracy")


def read_entry(metadata_path):
    report_path = metadata_path.with_name("report.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        entry = {
            key: metadata[key]
            for key in ("model", "revision", "protocol", "supervision", "seed", "arm", "metrics")
        }
        arm = report["arms"][entry["arm"]]
        scored = {key: arm[key]["point"] for key in METRICS}
        if entry["protocol"] != report["protocol"] or entry["metrics"] != scored:
            raise ValueError("metadata protocol and metrics must match the specified report arm")
        if any(arm[key]["bootstrap_draws"] != 2000 for key in METRICS):
            raise ValueError("the report must contain the full 2,000 resampling draws")
        if not any(metadata_path.with_name(name).is_file() for name in ("predictions.npz", "predictions.jsonl")):
            raise ValueError("include predictions.npz or predictions.jsonl from the result package")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"{metadata_path}: {error}") from error

    entry["report_path"] = report_path.as_posix()
    return entry


def main():
    entries = [read_entry(path) for path in sorted(COMMUNITY.rglob("metadata.json"))]
    output = json.dumps({"entries": entries}, indent=2, ensure_ascii=False, allow_nan=False)
    (COMMUNITY / "results.json").write_text(output + "\n", encoding="utf-8")
    print(f"Indexed {len(entries)} reviewed packages")


if __name__ == "__main__":
    main()
