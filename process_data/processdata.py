"""Extract benchmark image IDs in annotation order."""

import argparse
from pathlib import Path

from dataset import iter_annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    names = [record["image"] for record in iter_annotations(args.dataset_path)]
    args.output.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    print(f"Wrote {len(names)} image IDs to {args.output}")


if __name__ == "__main__":
    main()
