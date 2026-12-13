"""Match originals and generated text by topic and length."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate import GENERATORS, clean, corpus_id

MIN_CHARS = 220
MAX_CHARS = 780


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def trimmed(text, size):
    if len(text) <= size:
        return text
    return text[:size + 1].rsplit(" ", 1)[0].strip()


def normalize(text):
    return " ".join(re.sub(r"\W+", " ", text.casefold()).split())


def assemble(sources, generated):
    attempts = {}
    for item in generated:
        if item["accepted"]:
            key = item["group_id"], item["lang"]
            attempts.setdefault(key, []).append(item)
    rows = []
    seen = set()
    for source in sources:
        options = sorted(attempts.get((source["group_id"], source["lang"]), []), key=lambda row: row["generator"])
        if not options:
            continue
        variants = [clean(source["text"])] + [item["generation"]["text"] for item in options]
        target = min(MAX_CHARS, *(len(text) for text in variants))
        if target < MIN_CHARS:
            continue
        matched = [trimmed(text, target) for text in variants]
        keys = [normalize(text) for text in matched]
        if keys[0] in seen:
            continue
        group = [dict(generator="human", mode="source", prompt=None, seed=None, temperature=None,
                      text=matched[0], label=0)]
        seen.add(keys[0])
        for item, text, key in zip(options, matched[1:], keys[1:]):
            if key in seen:
                continue
            group.append(dict(**{k: item[k] for k in ("generator", "mode")},
                              **{k: item["generation"][k] for k in ("prompt", "seed", "temperature")},
                              text=text, label=1))
            seen.add(key)
        if len(group) < 2:
            continue
        weight = len(group) - 1
        for row in group:
            metadata = {k: v for k, v in source.items() if k != "text"}
            rows.append(dict(**metadata, **row, id=corpus_id(source, row["generator"]),
                             url=source["source_url"], length=len(row["text"]),
                             pair_weight=float(weight if row["label"] == 0 else 1)))
    data = pd.DataFrame(rows)
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(4, 5), min_df=1).fit_transform(data.text)
    similar = (vectors @ vectors.T).tocoo()
    rejected_groups = set()
    for a, b, sim in zip(similar.row, similar.col, similar.data):
        if a >= b or sim < .91:
            continue
        left, right = data.iloc[a], data.iloc[b]
        if left.group_id != right.group_id:
            rejected_groups.add(right.group_id)
    data = data[~data.group_id.isin(rejected_groups)].reset_index(drop=True)
    for generator in GENERATORS:
        if generator not in set(data.generator):
            raise ValueError(f"No usable generation from {generator}")
    if not data.groupby("group_id").split.nunique().eq(1).all():
        raise ValueError("A topic crossed splits")
    return data


def confounds(data):
    data = data.copy()
    data["has_list_or_heading"] = data.text.str.contains(r"(?m)^\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)")
    data["lines"] = data.text.str.count(r"\n")
    data["words"] = data.text.str.split().str.len()
    numeric = ["length", "words", "has_list_or_heading", "lines"]
    categorical = ["lang", "category"]
    enc = ColumnTransformer([("number", StandardScaler(), numeric),
                             ("category", OneHotEncoder(handle_unknown="ignore"), categorical)])
    model = make_pipeline(enc, LogisticRegression(max_iter=1000))
    train, test = data[data.split == "train"], data[data.split == "test"]
    model.fit(train, train.label, logisticregression__sample_weight=train.pair_weight)
    scores = model.decision_function(test)
    prior = float(np.average(test.label, weights=test.pair_weight))
    labels = test.label
    group_meta = {}
    for col in ["lang", "generator", "mode", "split"]:
        group_meta[col] = {str(k): int(v) for k, v in Counter(data[col]).items()}
    cases = data.merge(data[data.label == 0][["group_id", "lang", "length"]].rename(columns={"length": "human_length"}),
                       on=["group_id", "lang"], how="inner").query("label == 1")
    gap = (cases.length - cases.human_length).abs()
    return dict(counts=group_meta, original_documents=int((data.label == 0).sum()),
                max_cross_class_char_gap=int(gap.max()), median_cross_class_char_gap=float(gap.median()),
                markdown_like_texts=int(data.has_list_or_heading.sum()),
                meta_only_weighted_pr_auc=average_precision_score(labels, scores, sample_weight=test.pair_weight),
                meta_only_weighted_roc_auc=roc_auc_score(labels, scores, sample_weight=test.pair_weight),
                weighted_base_rate=prior)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--generated", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    generated = [row for path in args.generated for row in read_jsonl(path)]
    data = assemble(read_jsonl(args.sources), generated)
    data.to_parquet(args.out, index=False)
    audit = confounds(data)
    for generator in GENERATORS:
        rows = [r for r in generated if r["generator"] == generator]
        audit.setdefault("generation_acceptance", {})[generator] = {
            lang: {"accepted": sum(r["accepted"] for r in rows if r["lang"] == lang),
                   "attempted": sum(r["lang"] == lang for r in rows)} for lang in ("en", "ru")
        }
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    main()
