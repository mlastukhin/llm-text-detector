"""Sample randomly positioned windows of Common Crawl WET records."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import random
import re
import subprocess
from urllib.parse import urlsplit
import zlib

BASE = "https://data.commoncrawl.org/"
WINDOW = 2 ** 21
MAGIC = b"\x1f\x8b\x08"


def fetch(url, *args):
    return subprocess.check_output(["curl", "-fLsS", "--retry", "2", "--retry-all-errors", "--max-time", "22", *args, url])


def records(blob):
    cursor = 0
    while (start := blob.find(MAGIC, cursor)) >= 0:
        decoder = zlib.decompressobj(wbits=31)
        try:
            raw = decoder.decompress(blob[start:], 8_000_000)
        except zlib.error:
            cursor = start + 3
            continue
        if not decoder.eof:
            cursor = start + 3
            continue
        cursor = len(blob) - len(decoder.unused_data)
        head, sep, body = raw.partition(b"\r\n\r\n")
        if not sep or not head.startswith(b"WARC/"):
            continue
        fields = {}
        for line in head.decode("utf-8", errors="replace").splitlines()[1:]:
            name, _, value = line.partition(":")
            fields[name.lower()] = value.strip()
        if fields.get("warc-type") == "conversion":
            yield fields, body[:int(fields["content-length"])].decode("utf-8", errors="replace").strip()


def language(text, fields):
    field = fields.get("warc-identified-content-language", "").split(",")[0]
    if field:
        return {"rus": "ru", "eng": "en"}.get(field, "other")
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    size = max(sum(char.isalpha() for char in text), 1)
    if cyr / size >= 0.75:
        # Keep older Cyrillic records as a proxy for Russian.
        return "ru"
    return "en" if lat / size >= 0.85 else "other"


def slice_shard(task):
    year, crawl, path, seed, fixed_offset = task
    url = BASE + path
    rng = random.Random(seed)
    response = fetch(url, "-D", "-", "--range", "0-0") if fixed_offset is None else None
    if fixed_offset is None:
        sizes = re.findall(rb"(?im)^content-range:\s*bytes\s+0-0/(\d+)", response[:16000])
        if not sizes:
            raise ValueError(f"No range response for {path}")
        end = int(sizes[-1]) - 1
        offset = rng.randrange(max(1, end - WINDOW))
    else:
        offset = fixed_offset
        end = offset + WINDOW - 1
    blob = fetch(url, "--range", f"{offset}-{min(end, offset + WINDOW - 1)}")
    rows = []
    for fields, text in records(blob):
        url = fields.get("warc-target-uri", "")
        try:
            host = urlsplit(url).hostname or ""
        except ValueError:
            continue
        host = host.removeprefix("www.")
        if not host or len(text) < 200:
            continue
        rows.append(dict(year=year, crawl=crawl, shard=path, offset=offset, url=url, domain=host,
                         id=hashlib.sha256((str(year) + "\0" + url).encode()).hexdigest()[:24],
                         lang=language(text[:16000], fields), text=text[:30000]))
    print(year, crawl, len(rows), flush=True)
    return rows


def sample_tasks(shards, years, seed):
    index = json.loads(fetch("https://index.commoncrawl.org/collinfo.json"))
    rng = random.Random(seed)
    manifests = []
    for year in years:
        options = sorted(row["id"] for row in index if row["id"].startswith(f"CC-MAIN-{year}-"))
        selected = (options[len(options) // 4], options[3 * len(options) // 4])
        for crawl in selected:
            manifests.append((year, crawl))
    tasks = []
    with ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(fetch, f"{BASE}crawl-data/{crawl}/wet.paths.gz") for _, crawl in manifests]
        for (year, crawl), job in zip(manifests, jobs):
            try:
                paths = gzip.decompress(job.result()).decode().splitlines()
            except (subprocess.SubprocessError, OSError) as exc:
                print(crawl, exc, flush=True)
                continue
            tasks.extend((year, crawl, path, rng.randrange(2**32), None)
                         for path in rng.sample(paths, shards))
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--shards-per-crawl", type=int, default=6)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2018, 2027)))
    parser.add_argument("--seed", type=int, default=42018)
    parser.add_argument("--manifest", help="CSV of exact previously captured WET windows")
    args = parser.parse_args()
    if args.manifest:
        with open(args.manifest, newline="", encoding="utf-8") as file:
            tasks = [(int(row["year"]), row["crawl"], row["shard"], 0, int(row["offset"]))
                     for row in csv.DictReader(file)]
    else:
        tasks = sample_tasks(args.shards_per_crawl, args.years, args.seed)
    with ThreadPoolExecutor(12) as pool, open(args.out, "w", encoding="utf-8") as file:
        jobs = [pool.submit(slice_shard, task) for task in tasks]
        seen = set()
        for task, job in zip(tasks, jobs):
            try:
                rows = job.result()
            except (subprocess.SubprocessError, ValueError) as error:
                print(task[2], error, flush=True)
                continue
            for row in rows:
                if row["id"] not in seen:
                    seen.add(row["id"])
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
