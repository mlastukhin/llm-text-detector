import argparse
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from model import combine, crop, diverse_model, lexical_model, style_model


def group(row):
    url = str(row.url)
    parsed = urlsplit(url)
    return (parsed.netloc.lower() + parsed.path.rstrip("/")) if parsed.netloc else "text:" + row.text.strip()



def groups_for(data):
    groups = data.apply(group, axis=1)
    # Exact normalized duplicates share a group even when URLs differ.
    normalized = data.text.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    parents = {key: key for key in groups}

    def root(key):
        while parents[key] != key:
            key = parents[key]
        return key

    first = {}
    for key, duplicate in zip(groups, normalized):
        parents[root(key)] = root(first.setdefault(duplicate, key))
    return groups.map(root)

def threshold_for(labels, scores, weights=None):
    precision, recall, thresholds = precision_recall_curve(labels, scores, sample_weight=weights)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("detector.joblib"))
    parser.add_argument("--validation", type=Path, default=Path("public_oof.csv"))
    args = parser.parse_args()
    data = pd.read_parquet(args.public)
    groups = groups_for(data)
    texts = data.text.map(crop)
    labels = data.label.to_numpy()
    factories = (lexical_model, style_model, diverse_model)
    methods = ("tfidf", "style", "diverse")
    oof = np.empty((len(data), len(methods)))
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, labels, groups)
    for train, valid in splits:
        for column, factory in enumerate(factories):
            model = factory().fit(texts.iloc[train], labels[train])
            oof[valid, column] = model.decision_function(texts.iloc[valid])
    ensemble = combine(*oof.T)
    for name, scores in zip((*methods, "ensemble"), (*oof.T, ensemble)):
        pred = (scores >= 0).astype(int)
        path = args.validation.with_stem(args.validation.stem + "_" + name)
        pd.DataFrame(dict(id=data.id, score=scores, pred=pred)).to_csv(path, index=False)
    threshold = threshold_for(labels, ensemble)
    models = tuple(factory().fit(texts, labels) for factory in factories)
    joblib.dump(dict(models=models, threshold=threshold), args.weights, compress=3)


if __name__ == "__main__":
    main()
