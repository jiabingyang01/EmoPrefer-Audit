"""Merge sharded zero-shot predictions into the standard audit format."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge <experiment>_s<shard>.npz prediction files."
    )
    parser.add_argument("--input_dir", default="outputs")
    parser.add_argument("--experiment", required=True)
    parser.add_argument(
        "--output",
        default="",
        help="default: <input_dir>/<experiment>_f0_probs.npz",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob(f"{args.experiment}_s*.npz"))
    if not files:
        raise FileNotFoundError(
            f"no shard files matching {args.experiment}_s*.npz in {input_dir}"
        )

    records: dict[str, tuple[float, str]] = {}
    for path in files:
        arrays = np.load(path, allow_pickle=True)
        if not {"name", "p_a1", "gt"}.issubset(arrays.files):
            raise ValueError(
                f"{path} must contain name, p_a1, and gt arrays; found {arrays.files}"
            )
        for name, probability, label in zip(
            arrays["name"], arrays["p_a1"], arrays["gt"]
        ):
            key = str(name)
            if key in records:
                raise ValueError(f"duplicate sample {key!r} across shard files")
            records[key] = (float(probability), str(label))

    names = sorted(records)
    output = (
        Path(args.output)
        if args.output
        else input_dir / f"{args.experiment}_f0_probs.npz"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        name=np.asarray(names, dtype=object),
        p_a1=np.asarray([records[name][0] for name in names], dtype=float),
        gt=np.asarray([records[name][1] for name in names], dtype=object),
    )
    print(f"Merged {len(files)} shards and {len(names)} samples into {output}")


if __name__ == "__main__":
    main()
