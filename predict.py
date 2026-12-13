import argparse
import csv
import json
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np

from model import crop, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("detector.joblib"))
    args = parser.parse_args()
    bundle = joblib.load(args.weights)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                              dir=args.output.parent, prefix=f".{args.output.name}.")
    temporary_path = Path(temp.name)
    try:
        with temp as target, args.input.open(encoding="utf-8") as source:
            writer = csv.writer(target)
            writer.writerow(("id", "score", "pred"))
            rows = (json.loads(line) for line in source if line.strip())
            for batch in batched(rows, 64):
                scores = score(bundle["models"], [crop(row["text"]) for row in batch])
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite score")
                writer.writerows((row["id"], float(value), int(value >= bundle["threshold"]))
                                 for row, value in zip(batch, scores))
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
