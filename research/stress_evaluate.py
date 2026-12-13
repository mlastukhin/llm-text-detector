"""Evaluate source-to-edited shifts and out-of-domain classification."""
import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import embed_classifier, save_json, vectors_for
from evaluate import core
from model import combine, crop


def describe_pairs(frame):
    original = frame[frame.variant == "original"].set_index("pair_id")
    modified = frame[frame.variant == "modified"].set_index("pair_id").loc[original.index]
    return dict(n_pairs=len(original), origin_positive=float(original.pred.mean()),
                modified_positive=float(modified.pred.mean()),
                mean_score_delta=float((modified.score - original.score).mean()),
                predicted_positive_to_negative=int(((original.pred == 1) & (modified.pred == 0)).sum()),
                predicted_negative_to_positive=int(((original.pred == 0) & (modified.pred == 1)).sum()),
                median_char_ngram_similarity=float(modified.similarity.median()))


def summarize(frame):
    result = {}
    for attack in ("edit", "paraphrase"):
        part = frame[frame.condition == attack]
        result[attack] = {"all": describe_pairs(part)}
        for lang, subset in part.groupby("lang"):
            result[attack][lang] = describe_pairs(subset)
        if attack == "edit":
            high_overlap = part[part.similarity >= .55]
            if len(high_overlap):
                result[attack]["char_similarity_ge_055"] = describe_pairs(high_overlap)
    rewrites = frame[frame.condition == "rewrite"]
    result["ood"] = {}
    for category, part in rewrites.groupby("category"):
        if part.label.nunique() != 2:
            continue
        result["ood"][category] = dict(n_docs=len(part), **core(part.label.to_numpy(), part.score.to_numpy(),
                                                               part.pred.to_numpy()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--public-vectors", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = pd.read_parquet(args.data)
    public = pd.read_parquet(args.public, columns=["id", "label"])
    bundle = joblib.load(args.weights)
    texts = data.text.map(crop)
    tfidf, style, diverse = (model.decision_function(texts) for model in bundle["models"])
    embedding = embed_classifier().fit(vectors_for(public, args.public_vectors), public.label)
    values = {
        "tfidf": (tfidf, 0),
        "style": (style, 0),
        "diverse": (diverse, 0),
        "embedding": (embedding.decision_function(vectors_for(data, args.vectors)), 0),
        "ensemble": (combine(tfidf, style, diverse), bundle["threshold"]),
    }
    if args.judge:
        judge = pd.read_csv(args.judge, dtype={"id": str}).set_index("id").score
        judge_scores = data.id.map(judge)
        if judge_scores.isna().any():
            raise ValueError("Missing zero-shot scores")
        values["judge"] = (judge_scores.to_numpy(), 0)
    records = []
    summary = {}
    cols = ["id", "pair_id", "variant", "lang", "category", "condition", "similarity", "label"]
    for method, (scores, threshold) in values.items():
        frame = data[cols].assign(method=method, score=scores, pred=(scores >= threshold).astype(int))
        records.append(frame)
        summary[method] = summarize(frame)
    save_json(args.out / "metrics_stress.json", summary)
    pd.concat(records).to_csv(args.out / "stress_predictions.csv", index=False)


if __name__ == "__main__":
    main()
