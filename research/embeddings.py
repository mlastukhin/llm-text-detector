"""Encode the text column with multilingual E5."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


def select_text(text):
    return text if len(text) <= 1200 else text[:800] + "\n" + text[-400:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    model = SentenceTransformer(MODEL, revision=REVISION, device=args.device,
                                local_files_only=args.local)
    model.max_seq_length = 224
    for path in args.data:
        frame = pd.read_parquet(path, columns=["id", "text"])
        texts = ["passage: " + select_text(text) for text in frame.text]
        vectors = model.encode(texts, batch_size=24, normalize_embeddings=True, show_progress_bar=True)
        np.savez_compressed(args.out_dir / f"{path.stem}.npz", id=frame.id.to_numpy(dtype=str), vectors=vectors)


if __name__ == "__main__":
    main()
