"""Test paraphrases with models that never saw the original text."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from compare import save_json
from generate import Server, get_model
from stress_generate import GEMMA, QWEN, make_stress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import combine, crop, diverse_model, lexical_model, style_model
from train import groups_for


def select(data, oof, seed, per_lang):
    joined = data.merge(oof[["id", "score"]], on="id", validate="1:1")
    candidates = joined[(joined.label == 1) & (joined.score >= 0)
                        & joined.length.between(500, 1400)]
    samples = []
    for lang in ("en", "ru"):
        part = candidates[candidates.lang == lang]
        if len(part) < per_lang:
            raise ValueError(f"Only {len(part)} candidates for {lang}")
        samples.extend(part.sample(per_lang, random_state=seed).to_dict("records"))
    return samples


def generate(data, oof, args):
    tasks = select(data, oof, 42, args.per_lang)
    outputs = []
    for i, editor in enumerate((QWEN, GEMMA)):
        records = [row for row in tasks if (GEMMA if "Qwen" in row["generator"] else QWEN) == editor]
        if len(records) == 0:
            continue
        server = Server(get_model(args.models, editor), 8030 + i, 8, args.pairs.with_suffix(f".{i}.log"))
        try:
            def process(row):
                source = dict(group_id=row["id"], text=row["text"], lang=row["lang"], category="public_web",
                              generator=row["generator"], title="", source_url=row["url"])
                return make_stress(("paraphrase", editor, source), server)

            with ThreadPoolExecutor(8) as pool:
                for pair in pool.map(process, records):
                    outputs.extend(pair)
        finally:
            server.close()
    return pd.DataFrame(outputs)


def evaluate_attacks(data, pairs, out):
    groups = groups_for(data)
    texts = data.text.map(crop)
    estimators = (lexical_model, style_model, diverse_model)
    methods = ("tfidf", "style", "diverse")
    outputs = []
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, data.label, groups)
    for i, (train, test) in enumerate(folds):
        part = pairs[pairs.group_id.isin(data.id.iloc[test])]
        if part.empty:
            continue
        scores = []
        test_texts = part.text.map(crop)
        for estimator in estimators:
            model = estimator().fit(texts.iloc[train], data.label.iloc[train])
            scores.append(model.decision_function(test_texts))
        for method, values in zip((*methods, "ensemble"), (*scores, combine(*scores))):
            outputs.append(part[["group_id", "variant", "lang", "generator", "source_generator", "similarity"]]
                           .assign(fold=i, method=method, score=values, pred=(values >= 0).astype(int)))
        print("fold", i, "pairs", len(part) // 2, flush=True)
    records = pd.concat(outputs)
    results = {}
    for method, part in records.groupby("method"):
        orig = part[part.variant == "original"].set_index("group_id")
        edit = part[part.variant == "modified"].set_index("group_id").loc[orig.index]
        results[method] = dict(n_pairs=len(orig), baseline_detection=orig.pred.mean(),
                               modified_detection=edit.pred.mean(), mean_score_delta=np.mean(edit.score-orig.score),
                               lost=int(((orig.pred == 1) & (edit.pred == 0)).sum()),
                               gained=int(((orig.pred == 0) & (edit.pred == 1)).sum()),
                               median_char_ngram_similarity=edit.similarity.median())
    records.to_csv(out / "public_attack_scores.csv", index=False)
    save_json(out / "metrics_public_attack.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-lang", type=int, default=14)
    args = parser.parse_args()
    data = pd.read_parquet(args.public)
    oof = pd.read_csv(args.oof, dtype={"id": str})
    if not args.pairs.exists():
        generate(data, oof, args).to_parquet(args.pairs, index=False)
    evaluate_attacks(data, pd.read_parquet(args.pairs), args.out)


if __name__ == "__main__":
    main()
