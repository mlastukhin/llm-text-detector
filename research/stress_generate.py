"""Generate held-out paraphrases, light edits and out-of-domain rewrites."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from assemble import read_jsonl, trimmed
from generate import GENERATORS, Server, clean, corpus_id, generate_one, get_model

QWEN = GENERATORS[0]
GEMMA = GENERATORS[2]


def attacks(frame, per_lang):
    tasks = []
    for lang in ("en", "ru"):
        part = frame[(frame.split == "test") & (frame.lang == lang)]
        humans = part[part.label == 0].head(per_lang)
        llm = part[(part.label == 1) & part.group_id.isin(humans.group_id)]
        llm = llm.sort_values(["mode", "generator"]).drop_duplicates("group_id").head(per_lang)
        for condition, source in (("edit", humans), ("paraphrase", llm)):
            for row in source.to_dict("records"):
                name = GEMMA if row["generator"] == QWEN else QWEN
                tasks.append((condition, name, row))
    return tasks


def make_stress(task, server):
    condition, editor, source = task
    gen = generate_one(server, source, condition)
    if gen is None:
        return []
    texts = clean(source["text"]), clean(gen["text"])
    size = min(780, *(len(text) for text in texts))
    if size < 220:
        return []
    source_text, generated = (trimmed(text, size) for text in texts)
    if source_text.casefold() == generated.casefold():
        return []
    v = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform([source_text, generated])
    similarity = (v[0] @ v[1].T)[0, 0].item()
    meta = {key: source.get(key) for key in ("lang", "category", "title", "source_url", "source_license",
                                             "attribution", "revision_date", "group_id")}
    pair_id = corpus_id(source, condition)
    original_label = 1 if condition == "paraphrase" else 0
    target_label = original_label if condition == "edit" else 1
    rows = []
    for kind, text, label, name, prompt in [
        ("original", source_text, original_label, source.get("generator", "human"), None),
        ("modified", generated, target_label, editor, gen["prompt"]),
    ]:
        rows.append(dict(**meta, pair_id=pair_id, id=f"{pair_id}-{kind}", condition=condition,
                         variant=kind, source_generator=source.get("generator", "human"),
                         generator=name, text=text, length=len(text), similarity=similarity,
                         label=label, prompt=prompt, seed=gen["seed"] if prompt else None,
                         temperature=gen["temperature"] if prompt else None))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-lang", type=int, default=9)
    parser.add_argument("--generator", choices=(QWEN, GEMMA))
    parser.add_argument("--port", type=int, default=8021)
    args = parser.parse_args()
    base = attacks(pd.read_parquet(args.corpus), args.per_lang)
    ood = [("rewrite", GEMMA if i % 2 else QWEN, row)
           for i, row in enumerate(read_jsonl(args.sources))]
    tasks = base + ood
    rows = []
    for i, name in enumerate((QWEN, GEMMA)):
        if args.generator and name != args.generator:
            continue
        selected = [task for task in tasks if task[1] == name]
        server = Server(get_model(args.models, name), args.port + i, 8, args.out.with_suffix(f".{i}.log"))
        try:
            def generate(task):
                return make_stress(task, server)

            with ThreadPoolExecutor(8) as pool:
                for batch in pool.map(generate, selected):
                    rows.extend(batch)
        finally:
            server.close()
        accepted = sum(row["generator"] == name and row["variant"] == "modified" for row in rows)
        print(name, "requested", len(selected), "accepted", accepted, flush=True)
    pd.DataFrame(rows).to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
