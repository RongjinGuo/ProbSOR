"""Score saved predictions against ProbSOR-Bench."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--evaluate-masks", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()

    from evaluator import Evaluator, prediction_records

    with args.predictions.open(encoding="utf-8") as source:
        predictions = json.load(source)
    if not predictions:
        parser.error("The predictions file contains no images.")
    names = [image["name"] if "name" in image else image["image"] for image in predictions]
    if len(names) != len(set(names)):
        parser.error("The predictions file contains duplicate image IDs.")
    evaluator = Evaluator(args.data_dir / "psor.json", args.data_dir / "categories.json", names)
    for name, image in zip(names, predictions, strict=True):
        records = prediction_records(image, evaluate_masks=args.evaluate_masks)
        evaluator.update(name, records, evaluate_masks=args.evaluate_masks)
    report = json.dumps(evaluator.average(), indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
