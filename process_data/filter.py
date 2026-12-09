"""Map a list of benchmark images to row indices in psor.json."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_ids", type=Path)
    parser.add_argument("subset_ids", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    names = args.benchmark_ids.read_text(encoding="utf-8").splitlines()
    index_by_name = {name: index for index, name in enumerate(names)}
    requested = [
        Path(line.strip()).stem.rsplit("_", 1)[-1]
        for line in args.subset_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indices = [index_by_name[name] for name in requested if name in index_by_name]
    args.output.write_text("".join(f"{index}\n" for index in indices), encoding="utf-8")
    print(f"Wrote {len(indices)} indices to {args.output}")
    missing = [name for name in requested if name not in index_by_name]
    if missing:
        print(f"Skipped {len(missing)} unknown image IDs: {', '.join(missing)}")


if __name__ == "__main__":
    main()
