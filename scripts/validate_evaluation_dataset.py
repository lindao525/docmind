"""Offline inspection/export; defaults to dev and never executes a model."""

import argparse
import json
from pathlib import Path

from app.evaluation.dataset import DatasetError, load_release, summarize
from scripts.build_evaluation_dataset import DESTINATION, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--purpose", choices=("tuning", "final"), default="tuning")
    parser.add_argument("--export-inputs", type=Path)
    args = parser.parse_args()
    try:
        release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
        # This is an offline payload preview, not a claim that corpus ingest has occurred.
        payload = release.model_inputs(
            args.split, purpose=args.purpose, capabilities=("retrieval", "answer_generation")
        )
        if args.export_inputs:
            target = args.export_inputs.resolve()
            data = (ROOT / "data").resolve()
            if not target.is_relative_to(data):
                raise DatasetError("Exports must remain within project data")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
        report = summarize(release)
        report.update(
            selected_split=args.split,
            purpose=args.purpose,
            input_cases=len(payload["inputs"]),
            pending_capability_cases=payload["blocked"],
        )
        print(json.dumps(report, ensure_ascii=False))
    except (DatasetError, FileExistsError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
