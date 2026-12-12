#!/usr/bin/env python3
"""Module 3 -- download the public filings the retrieval experiment reads.

Every document is listed in retrieval/documents.json, with enough detail to
find it on SEC EDGAR without anyone typing an address:

    earnings releases   the 8-K with item 2.02 filed inside a date window;
                        the file saved is its exhibit 99.1
    annual / quarterly  the 10-K or 10-Q for a given period end date;
                        the file saved is its main document

Files land in data/filings/ (git-ignored: they are public, but large, and
anyone can download them again with this script). Documents already on disk
are skipped, so running this twice costs nothing.

If a rule matches no filing, or more than one, the script stops for that
document and prints what it found. It never guesses.

    python3 fetch_filing.py              # download whatever is missing
    python3 fetch_filing.py --list       # show what is listed and what is on disk

Needs SEC_USER_AGENT (your name and email, as the SEC asks).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE.parent / "sec_data_downloader", HERE / "sec_data_downloader"):
    if (candidate / "secedgar").is_dir():
        sys.path.insert(0, str(candidate))
        break

MANIFEST = HERE / "retrieval" / "documents.json"
FILINGS_DIR = HERE / "data" / "filings"


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    return json.loads(path.read_text())["documents"]


def local_path(doc: dict) -> Path:
    return FILINGS_DIR / f"{doc['doc_id']}.htm"


def pick_filing(filings: list, doc: dict):
    """Apply the document's rule to a list of filings. Returns (filing, problem)."""
    rule = doc["find"]
    form = rule["form"].upper()
    matches = [f for f in filings if f.form.upper() == form]
    if "item" in rule:
        matches = [f for f in matches if rule["item"] in (f.items or ())]
    if "filed_between" in rule:
        lo, hi = rule["filed_between"]
        matches = [f for f in matches if lo <= f.filing_date <= hi]
    if "period_end" in rule:
        matches = [f for f in matches if (f.report_date or "") == rule["period_end"]]
    if len(matches) == 1:
        return matches[0], ""
    found = ", ".join(f"{f.form} filed {f.filing_date} ({f.accession})" for f in matches) or "nothing"
    return None, f"rule matched {len(matches)} filings: {found}"


def fetch_one(client, doc: dict) -> str:
    from secedgar import find_earnings_exhibit, iter_filings, list_documents

    rule = doc["find"]
    since = rule.get("filed_between", ["2000-01-01"])[0]
    filings = list(iter_filings(client, doc["ticker"], forms=[rule["form"]], since=since))
    filing, problem = pick_filing(filings, doc)
    if filing is None:
        return f"SKIPPED {doc['doc_id']}: {problem}"

    if doc.get("file") == "exhibit-99.1":
        exhibit = find_earnings_exhibit(list_documents(client, filing))
        if exhibit is None:
            return f"SKIPPED {doc['doc_id']}: no exhibit 99.1 in {filing.accession}"
        url = exhibit.url
    else:
        url = filing.primary_document_url

    raw = client.get_bytes(url)
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    local_path(doc).write_bytes(raw)
    source = {"accession": filing.accession, "filed": filing.filing_date, "url": url}
    (FILINGS_DIR / f"{doc['doc_id']}.source.json").write_text(json.dumps(source, indent=2) + "\n")
    return f"SAVED   {doc['doc_id']}: {len(raw):,} bytes from {filing.form} filed {filing.filing_date} ({filing.accession})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show the list and what is on disk; download nothing")
    args = parser.parse_args(argv)

    docs = load_manifest()
    if args.list:
        for doc in docs:
            state = "on disk" if local_path(doc).exists() else "missing"
            print(f"{doc['doc_id']:<28} {doc['ticker']:<5} {doc['doc_type']:<18} {doc['period']:<8} {state}")
        return 0

    from secedgar import EdgarClient

    problems = 0
    with EdgarClient() as client:
        for doc in docs:
            if local_path(doc).exists():
                print(f"HAVE    {doc['doc_id']}")
                continue
            line = fetch_one(client, doc)
            problems += line.startswith("SKIPPED")
            print(line)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
