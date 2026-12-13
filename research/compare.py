"""Compare detectors on the same documents."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import core, evaluate
from model import combine, crop, diverse_model, lexical_model, style_model
from train import groups_for, threshold_for

METHODS = ("tfidf", "style", "embedding", "judge")


def native(value):
    return value.item() if isinstance(value, np.generic) else value


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native) + "\n", encoding="utf-8")


def vectors_for(frame, path):
    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        positions = pd.Index(archive["id"]).get_indexer(frame.id)
        if (positions < 0).any():
            raise ValueError(f"{path} lacks requested ids")
        return vectors[positions].astype(np.float32)


def embed_classifier():
    return LogisticRegression(C=10, class_weight="balanced", max_iter=500, random_state=42)


def with_predictions(data, values, threshold=0):
    return pd.DataFrame(dict(id=data.id, score=values, pred=(values >= threshold).astype(int)))


def public(args):
    data = pd.read_parquet(args.data)
    vectors = vectors_for(data, args.vectors)
    groups = groups_for(data)
    scores = np.empty(len(data))
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(vectors, data.label, groups):
        scores[va] = embed_classifier().fit(vectors[tr], data.label.iloc[tr]).decision_function(vectors[va])
    pred = with_predictions(data, scores)
    pred.to_csv(args.out / "public_oof_embedding.csv", index=False)
    save_json(args.out / "metrics_embedding.json", evaluate(data, pred))
    if args.judge:
        judge = pd.read_csv(args.judge, dtype={"id": str})
        save_json(args.out / "metrics_judge.json", evaluate(data, judge))


def scores_for(method, train, test, features, judge, paired=False):
    if method == "judge":
        scores = test.id.map(judge)
        if scores.isna().any():
            raise ValueError("Missing zero-shot scores")
        return scores.to_numpy()
    if method == "embedding":
        model = embed_classifier()
        if paired:
            model.set_params(class_weight=None)
        model.fit(features[train.index], train.label, sample_weight=train.pair_weight if paired else None)
        return model.decision_function(features[test.index])
    model = (lexical_model if method == "tfidf" else style_model)()
    options = {}
    if paired and method == "tfidf":
        model.set_params(logisticregression__class_weight=None)
        options["logisticregression__sample_weight"] = train.pair_weight
    elif paired:
        options["histgradientboostingclassifier__sample_weight"] = train.pair_weight
    model.fit(train.crop, train.label, **options)
    return model.decision_function(test.crop)


def matched(args):
    data = pd.read_parquet(args.data)
    data["crop"] = data.text.map(crop)
    features = vectors_for(data, args.vectors)
    judge = pd.read_csv(args.judge, dtype={"id": str}).set_index("id").score
    train, val, test = (data[data.split == split] for split in ("train", "val", "test"))
    results = {}
    pred_rows = []
    for method in METHODS:
        val_scores = scores_for(method, train, val, features, judge, paired=True)
        threshold = 0 if method == "judge" else threshold_for(val.label, val_scores, val.pair_weight)
        scores = scores_for(method, train, test, features, judge, paired=True)
        results[method] = {"threshold": threshold, **core(test.label.to_numpy(), scores, scores >= threshold)}
        results[method]["paired_weighted"] = {
            "pr_auc": average_precision_score(test.label, scores, sample_weight=test.pair_weight),
            "roc_auc": roc_auc_score(test.label, scores, sample_weight=test.pair_weight),
            "f1": f1_score(test.label, scores >= threshold, sample_weight=test.pair_weight),
        }
        pred_rows.append(with_predictions(test, scores, threshold).assign(method=method))
    pd.concat(pred_rows).to_csv(args.out / "corpus_test_predictions.csv", index=False)
    save_json(args.out / "metrics_corpus.json", {"sizes": data.groupby("split").size().to_dict(), "methods": results})


def logo(args):
    data = pd.read_parquet(args.data)
    data["crop"] = data.text.map(crop)
    data["group"] = groups_for(data)
    features = vectors_for(data, args.vectors)
    judge = pd.read_csv(args.judge, dtype={"id": str}).set_index("id").score if args.judge else None
    human = data[data.label == 0]
    _, hum_test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42).split(human, groups=human.group))
    human = human.iloc[hum_test]
    path = args.out / "metrics_unseen.json"
    if args.judge_only and (judge is None or not path.exists()):
        raise ValueError("--judge-only requires scores and the existing feature results")
    results = json.loads(path.read_text()) if args.judge_only else {}
    for generator in sorted(data.loc[data.label == 1, "generator"].unique()):
        test = pd.concat([human, data[(data.label == 1) & (data.generator == generator)]])
        train = data[(data.generator != generator) & ~data.group.isin(test.group)]
        n_llm = int(test.label.sum())
        if args.judge_only:
            entry = results[generator]
            if entry["n_human"] != len(human) or entry["n_llm"] != n_llm:
                raise ValueError(f"Cached split differs for {generator}")
            scores = {"judge": scores_for("judge", train, test, features, judge)}
        else:
            entry = results[generator] = {"n_human": len(human), "n_llm": n_llm, "methods": {}}
            methods = METHODS if judge is not None else METHODS[:-1]
            scores = {method: scores_for(method, train, test, features, judge) for method in methods}
            diverse = diverse_model().fit(train.crop, train.label).decision_function(test.crop)
            scores["diverse"] = diverse
            scores["ensemble"] = combine(scores["tfidf"], scores["style"], diverse)
        for method, values in scores.items():
            entry["methods"][method] = core(test.label.to_numpy(), values, values >= 0)
        print(generator, flush=True)
        save_json(path, results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("public", "matched", "logo"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"public": public, "matched": matched, "logo": logo}[args.experiment](args)


if __name__ == "__main__":
    main()
