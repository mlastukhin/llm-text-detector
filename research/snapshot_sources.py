"""Reproducibly sample bilingual leads from a fixed Wikimedia snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlencode

from crawl import fetch

DATASET = "wikimedia/wikipedia"
SNAPSHOT = "20231101"
OFFSETS = (0, 76, 182, 365, 620, 1024, 2500, 6230, 12400, 22500)


def page(task):
    lang, offset = task
    params = urlencode(dict(dataset=DATASET, config=f"{SNAPSHOT}.{lang}", split="train",
                            offset=offset, length=20))
    payload = json.loads(fetch(f"https://datasets-server.huggingface.co/rows?{params}"))
    return [(lang, item["row_idx"], item["row"]) for item in payload["rows"]]


def normalize(text):
    blocks = re.split(r"\n\s*\n", text.strip())
    paragraphs = []
    for block in blocks:
        if len(block.split()) < 12:
            if paragraphs:
                break
            continue
        paragraphs.append(" ".join(block.split()))
        if sum(map(len, paragraphs)) > 1400:
            break
    text = " ".join(paragraphs)
    if len(text) > 1400:
        text = text[:1400].rsplit(" ", 1)[0].rstrip()
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-lang", type=int, default=64)
    args = parser.parse_args()
    tasks = [(lang, offset) for lang in ("en", "ru") for offset in OFFSETS]
    with ThreadPoolExecutor(5) as pool:
        pages = list(pool.map(page, tasks))
    rows = []
    seen = set()
    for lang in ("en", "ru"):
        candidates = sorted((item for page_rows in pages for item in page_rows if item[0] == lang),
                            key=lambda item: hashlib.sha256(f"42:{item[1]}".encode()).digest())
        taken = 0
        for _, seq, row in candidates:
            title = row["title"]
            title_key = re.sub(r"\W+", "", title.casefold().split("(")[0])
            text = normalize(row["text"])
            key = " ".join(re.sub(r"\W+", " ", text.lower()).split())
            if (len(text.split()) < 74 or len(title_key) < 3 or title_key in seen or key in seen
                    or re.match(r"(?i)^(list of|список|хронология|перечень)", title)):
                continue
            seen.update((title_key, key))
            fold = taken % 5
            split = {3: "val", 4: "test"}.get(fold, "train")
            group_index = taken + (1000 if lang == "ru" else 0)
            rows.append(dict(group_id=f"wiki-{group_index:04}", category="encyclopedia", lang=lang,
                             title=title, split=split, source_url=row["url"],
                             source_dataset=DATASET, source_record_id=row["id"], source_row=seq,
                             revision_date=None, source_license="CC BY-SA 3.0", snapshot="2023-11-01",
                             text=text))
            taken += 1
            if taken == args.per_lang:
                break
        if taken != args.per_lang:
            raise RuntimeError(f"Only {taken} qualifying {lang} source documents")
    with args.out.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
