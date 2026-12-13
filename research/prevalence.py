"""Estimate prevalence with held-out-classifier-error and crawl-cluster uncertainty."""
import argparse
from itertools import batched
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import crop, score
from train import groups_for

DRAWS = 2000


def score_records(dataset, weights):
    model = joblib.load(weights)
    with dataset.open(encoding="utf-8") as file:
        for batch in batched((json.loads(line) for line in file), 64):
            scores = score(model["models"], [crop(row["text"]) for row in batch])
            for row, value in zip(batch, scores):
                text = row.pop("text")
                row.pop("url", None)
                row["length_sampled"] = len(text)
                row["score"] = float(value)
                row["pred"] = int(value >= model["threshold"])
                yield row


def draws_from_clusters(frame, cluster, rng):
    groups = frame.groupby(cluster).pred.agg(["sum", "count"])
    values = groups.to_numpy()
    if len(groups) < 5:
        counts = groups["count"].to_numpy()
        point = groups["sum"].sum() / counts.sum()
        # A small number of observed clusters cannot support a stable cluster bootstrap.
        effective_n = counts.sum() ** 2 / np.square(counts).sum()
        return rng.beta(point * effective_n + .5, (1 - point) * effective_n + .5, size=DRAWS)
    sizes = rng.multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), size=DRAWS)
    sampled = sizes @ values
    return sampled[:, 0] / sampled[:, 1]


def estimates(crawl, labels, oof, threshold, rng):
    calibration = labels.merge(oof[["id", "score"]], on="id", validate="1:1")
    calibration["pred"] = (calibration.score >= threshold).astype(int)
    calibration["cluster"] = groups_for(calibration)
    rates = {}
    diagnostics = []
    for lang in sorted(crawl.lang.unique()):
        data = calibration[calibration.lang == lang]
        human, llm = data[data.label == 0], data[data.label == 1]
        fpr, tpr = human.pred.mean(), llm.pred.mean()
        rates[lang] = (fpr, tpr, draws_from_clusters(human, "cluster", rng),
                       draws_from_clusters(llm, "cluster", rng))
        diagnostics.append(dict(lang=lang, n_human=len(human), n_llm=len(llm), fpr=fpr, tpr=tpr))
    top_domains = crawl.domain.value_counts().head(15).index
    splits = list(crawl.assign(domain="ALL").groupby(["year", "lang", "domain"]))
    splits += list(crawl[crawl.domain.isin(top_domains)].groupby(["year", "lang", "domain"]))
    rows = []
    for (year, lang, domain), part in splits:
        raw = part.pred.mean()
        fpr, tpr, fpr_draws, tpr_draws = rates[lang]
        denom = tpr_draws - fpr_draws
        valid = denom > 0
        if tpr <= fpr or valid.mean() < .95:
            point = low = high = np.nan
        else:
            q = draws_from_clusters(part, "shard", rng)
            corrected = np.clip((q[valid] - fpr_draws[valid]) / denom[valid], 0, 1)
            low, high = np.quantile(corrected, [.025, .975])
            point = np.clip((raw - fpr) / (tpr - fpr), 0, 1)
        rows.append(dict(year=year, lang=lang, domain=domain, n_docs=len(part),
                         raw_share=raw, corrected_share=point, ci_low=low, ci_high=high))
    return pd.DataFrame(rows).sort_values(["year", "lang", "domain"]), pd.DataFrame(diagnostics)


def historical_sensitivity(crawl, diagnostics):
    historical = crawl[crawl.year < 2022].groupby("lang").pred.mean().rename("historic_alarm_rate")
    annual = crawl.groupby(["year", "lang"]).pred.agg(n_docs="count", raw_share="mean").reset_index()
    result = annual.merge(historical, on="lang", validate="m:1")
    result = result.merge(diagnostics[["lang", "tpr"]], on="lang", validate="m:1")
    denominator = result.tpr - result.historic_alarm_rate
    estimate = (result.raw_share - result.historic_alarm_rate) / denominator
    result["historic_corrected_share"] = estimate.where(denominator > 0).clip(0, 1)
    return result



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crawl", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    if not args.scores.exists():
        if args.crawl is None:
            parser.error("--crawl is required when the score cache does not exist")
        pd.DataFrame(score_records(args.crawl, args.weights)).to_parquet(args.scores, index=False)
    threshold = joblib.load(args.weights)["threshold"]
    labels = pd.read_parquet(args.labels)
    oof = pd.read_csv(args.oof, dtype={"id": str})
    crawl = pd.read_parquet(args.scores)
    estimates_frame, diagnostics = estimates(crawl, labels, oof, threshold, np.random.default_rng(42))
    estimates_frame.to_csv(args.out, index=False, float_format="%.8f")
    old = crawl[crawl.year < 2022].groupby("lang").agg(
        historic_n=("id", "count"), historic_alarm_rate=("pred", "mean"),
        historic_median_length=("length_sampled", "median")).reset_index()
    human_length = labels[labels.label == 0].groupby("lang").length.median().rename("public_human_median_length")
    diagnostics = diagnostics.merge(old, on="lang", how="left", validate="1:1").merge(human_length, on="lang", validate="1:1")
    diagnostics.to_csv(args.out.with_name("cc_calibration.csv"), index=False, float_format="%.8f")
    historical_sensitivity(crawl, diagnostics).to_csv(
        args.out.with_name("cc_historical_sensitivity.csv"), index=False, float_format="%.8f")
    print(crawl.groupby(["year", "lang"]).size().unstack(fill_value=0).to_string())
    print(diagnostics.to_string(index=False))


if __name__ == "__main__":
    main()
