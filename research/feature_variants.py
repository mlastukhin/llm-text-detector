"""Public-fold comparison of the organizer baseline and complementary lexical features."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import save_json, with_predictions
from train import groups_for
from evaluate import evaluate
from model import crop, diverse_model


def organizer():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                        sublinear_tf=True, min_df=3),
        LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--method", choices=("organizer", "diverse"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = pd.read_parquet(args.public)
    groups = groups_for(data)
    scores = np.empty(len(data))
    texts = data.text.str[:10000] if args.method == "organizer" else data.text.map(crop)
    fn = organizer if args.method == "organizer" else diverse_model
    for fold, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, data.label, groups), 1):
        model = fn().fit(texts.iloc[tr], data.label.iloc[tr])
        scores[va] = model.decision_function(texts.iloc[va])
        print(args.method, fold, flush=True)
    pred = with_predictions(data, scores)
    pred.to_csv(args.out / f"public_oof_{args.method}.csv", index=False)
    save_json(args.out / f"metrics_{args.method}.json", evaluate(data, pred))


if __name__ == "__main__":
    main()
