"""Collect dated forum, code-in-text and scientific samples."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlencode

from bs4 import BeautifulSoup
from crawl import fetch, language

CUTOFF = 1609459199


def plain(markup):
    return " ".join(BeautifulSoup(markup or "", "lxml").get_text(" ", strip=True).split())


def stack_rows(site, domain, lang):
    for page in (1, 2, 3):
        options = dict(site=site, order="desc", sort="votes", todate=CUTOFF, page=page,
                       filter="withbody", pagesize=40)
        if domain == "code":
            options["tagged"] = "python"
        params = urlencode(options)
        payload = json.loads(fetch(f"https://api.stackexchange.com/2.3/questions?{params}"))
        for entry in payload["items"]:
            if entry.get("last_edit_date", entry["creation_date"]) > CUTOFF:
                continue
            if domain == "code" and "<code>" not in entry["body"]:
                continue
            text = plain(entry["body"])
            if not (50 <= len(text.split()) <= 500):
                continue
            if lang == "ru" and language(text, {}) != "ru":
                continue
            yield dict(group_id=f"stress-{site}-{entry['question_id']}", lang=lang, category=domain,
                       title=plain(entry["title"]), source_url=entry["link"],
                       attribution=plain(entry.get("owner", {}).get("display_name", "")),
                       source_license=entry.get("content_license", "See post"),
                       revision_date=datetime.fromtimestamp(entry.get("last_edit_date", entry["creation_date"]),
                                                            timezone.utc).date().isoformat(),
                       text=text[:1600].rsplit(" ", 1)[0] if len(text) > 1600 else text)
        if not payload.get("has_more"):
            break


def scientific_rows():
    params = urlencode(dict(query='JOURNAL:"Elife" AND FIRST_PDATE:[2016-01-01 TO 2020-12-31] AND OPEN_ACCESS:Y',
                            resultType="core", pageSize=20, format="json"))
    rows = json.loads(fetch(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"))
    for item in rows["resultList"]["result"]:
        text = plain(item.get("abstractText"))
        if len(text.split()) < 72 or not item.get("doi") or not item.get("firstPublicationDate"):
            continue
        yield dict(group_id=f"stress-science-{item['id']}", lang="en", category="science",
                   title=plain(item["title"]), source_url=f"https://doi.org/{item['doi']}",
                   attribution=item.get("authorString"), source_license="CC BY (eLife open access)",
                   revision_date=item["firstPublicationDate"],
                   text=text[:1600].rsplit(" ", 1)[0] if len(text) > 1600 else text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=12)
    args = parser.parse_args()
    sets = [
        stack_rows("english", "forum_qa", "en"),
        stack_rows("rus", "forum_qa", "ru"),
        stack_rows("stackoverflow", "code", "en"),
        stack_rows("codereview", "code", "en"),
        scientific_rows(),
    ]
    with args.out.open("w", encoding="utf-8") as file:
        for examples in sets:
            for _, row in zip(range(args.per_source), examples):
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
