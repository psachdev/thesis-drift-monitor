#!/usr/bin/env python3
"""Module 3 -- the retrieval experiment.

Cuts every downloaded filing four ways, searches three ways, with and without
the filter, and scores each combination against your answer key:

    hit@3          the right paragraph is in the top 3 results
    near-miss@1    the top result is a paragraph that only looks right

    python3 retrieve.py                      # full experiment, prints the table
    python3 retrieve.py --no-meaning         # exact-word search only (no model needed)
    python3 retrieve.py --show q02           # top 3 chunks for one question, every method
    python3 retrieve.py --find "adjusted EBITDA" --doc bwxt-2026q3-release
                                             # help for writing the answer key
    python3 retrieve.py --read               # the AI reads only the winning chunk
                                             # for each question (costs a few cents)

Results are saved to data/retrieval/last-run.json so a run can be quoted later.
Nothing here changes the claims or the evidence log.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from retrieval.answer_key import (  # noqa: E402
    answerable, is_answer, is_near_miss, load_key, normalize, score_one, summarize,
)
from retrieval.chunking import METHODS as CHUNKERS  # noqa: E402
from retrieval.documents import load_blocks  # noqa: E402
from retrieval.search import search  # noqa: E402

MANIFEST = HERE / "retrieval" / "documents.json"
FILINGS_DIR = HERE / "data" / "filings"
KEY = HERE / "retrieval" / "answer_key.json"
OUT_DIR = HERE / "data" / "retrieval"

SEARCHES = ("words", "meaning", "both")


def load_documents(manifest: Path = MANIFEST, filings_dir: Path = FILINGS_DIR):
    """Return [(doc_id, blocks, meta)] for every listed document that is on disk."""
    docs, missing = [], []
    for doc in json.loads(manifest.read_text())["documents"]:
        path = filings_dir / f"{doc['doc_id']}.htm"
        if not path.exists():
            missing.append(doc["doc_id"])
            continue
        meta = {k: doc[k] for k in ("ticker", "company", "doc_type", "period") if k in doc}
        docs.append((doc["doc_id"], load_blocks(path), meta))
    return docs, missing


def build_chunks(docs, method: str):
    chunks = []
    for doc_id, blocks, meta in docs:
        chunks.extend(CHUNKERS[method](doc_id, blocks, meta))
    return chunks


def run_grid(docs, questions, searches, embed=None):
    """Every chunking method x search method x filter on/off. Returns rows for the table."""
    rows = []
    scored = [q for q in questions if q.scored_for_search]
    for method in CHUNKERS:
        chunks = build_chunks(docs, method)
        unanswerable = [q.qid for q in scored if not answerable(q, chunks)]
        for how in searches:
            for use_filter in (False, True):
                per_q = []
                for q in scored:
                    results = search(chunks, q.question, how,
                                     filters=q.filters if use_filter else None,
                                     embed=embed, k=10)
                    per_q.append(score_one(q, results))
                summary = summarize(per_q)
                rows.append({
                    "chunking": method, "search": how, "filter": use_filter,
                    "chunks": len(chunks), "split_answers": unanswerable,
                    **summary,
                    "per_question": [r.__dict__ for r in per_q],
                })
    return rows


def print_table(rows) -> None:
    print(f"{'cutting':<14} {'search':<8} {'filter':<7} {'chunks':>6}  {'right in top 3':>14}  {'near miss first':>15}")
    for r in rows:
        n = r["questions"]
        split = f"  ({len(r['split_answers'])} answers cut in two)" if r["split_answers"] else ""
        print(f"{r['chunking']:<14} {r['search']:<8} {'yes' if r['filter'] else 'no':<7} {r['chunks']:>6}  "
              f"{r['hit_at_3']:>6} of {n:<5}  {r['near_miss_first']:>7} of {n:<5}{split}")


def show_question(docs, q, searches, embed=None) -> None:
    print(f"{q.qid}: {q.question}")
    print(f"  trap: {q.trap or 'none'}\n")
    for method in CHUNKERS:
        chunks = build_chunks(docs, method)
        for how in searches:
            for use_filter in (False, True):
                results = search(chunks, q.question, how,
                                 filters=q.filters if use_filter else None, embed=embed, k=3)
                print(f"--- {method} / {how} / filter {'on' if use_filter else 'off'}")
                for rank, (chunk, score) in enumerate(results, 1):
                    tag = "RIGHT" if is_answer(chunk, q) else "NEAR MISS" if is_near_miss(chunk, q) else ""
                    preview = chunk.text.replace("\n", " / ")[:160]
                    print(f"  {rank}. [{chunk.chunk_id}] {score:.3f} {tag}\n     {preview}")
        print()


def find_phrase(docs, phrase: str, doc_id: str | None) -> None:
    """Print every heading-cut chunk containing the phrase. For writing the answer key."""
    wanted = normalize(phrase)
    chunks = build_chunks(docs, "headings")
    hits = [c for c in chunks if wanted in normalize(c.text) and (not doc_id or c.doc_id == doc_id)]
    for chunk in hits:
        print(f"=== {chunk.chunk_id}  (section: {chunk.heading or 'none'})\n{chunk.text}\n")
    print(f"{len(hits)} chunk(s) contain \"{phrase}\".")


def read_winners(docs, questions, embed, how: str, method: str) -> list[dict]:
    """The AI reads only the top chunk for each question, filter on."""
    import llm
    from retrieval.reader import read_chunk

    chunks = build_chunks(docs, method)
    out = []
    for q in questions:
        results = search(chunks, q.question, how, filters=q.filters, embed=embed, k=1)
        if not results:
            out.append({"qid": q.qid, "error": "no chunk found"})
            continue
        chunk = results[0][0]
        res = read_chunk(q.question, chunk, llm.complete_json, model=llm.MODEL_FAST)
        correct_refusal = q.expect == "not_found" and not res.accepted
        out.append({"qid": q.qid, "chunk_id": chunk.chunk_id, "right_chunk": is_answer(chunk, q),
                    "expect": q.expect, "correct_refusal": correct_refusal, **res.__dict__})
        verdict = ("refused (correct)" if correct_refusal else
                   "ACCEPTED" if res.accepted else
                   "quote NOT in passage, thrown away" if res.found else "not found")
        print(f"{q.qid}: {verdict}  value={res.value!r}  period={res.period!r}")
        if res.quote:
            print(f"      quote: {res.quote[:200]}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", default=str(KEY), help="answer key file")
    parser.add_argument("--no-meaning", action="store_true", help="exact-word search only")
    parser.add_argument("--show", metavar="QID", help="print the top 3 chunks for one question")
    parser.add_argument("--find", metavar="PHRASE", help="print chunks containing a phrase")
    parser.add_argument("--doc", help="limit --find to one document")
    parser.add_argument("--read", action="store_true", help="AI reads the top chunk for each question")
    parser.add_argument("--read-search", default="both", choices=SEARCHES)
    parser.add_argument("--read-chunking", default="context", choices=list(CHUNKERS))
    args = parser.parse_args(argv)

    docs, missing = load_documents()
    if missing:
        print(f"Not downloaded yet (run fetch_filing.py): {', '.join(missing)}")
    if not docs:
        print("No documents on disk. Nothing to search.")
        return 1

    if args.find:
        find_phrase(docs, args.find, args.doc)
        return 0

    key_path = Path(args.key)
    if not key_path.exists():
        print(f"No answer key at {key_path}. Copy retrieval/answer_key.template.json "
              "to retrieval/answer_key.json and mark the answers first.")
        return 1
    questions = load_key(key_path)

    embed = None
    searches = ("words",) if args.no_meaning else SEARCHES
    if not args.no_meaning:
        from retrieval.embed import local_embedder
        embed = local_embedder()

    if args.show:
        q = next((q for q in questions if q.qid == args.show), None)
        if q is None:
            print(f"No question {args.show} in the key.")
            return 1
        show_question(docs, q, searches, embed)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "documents": [d[0] for d in docs], "questions": len(questions)}

    if args.read:
        how = "words" if args.no_meaning else args.read_search
        record["read"] = read_winners(docs, questions, embed, how, args.read_chunking)
    else:
        rows = run_grid(docs, questions, searches, embed)
        print_table(rows)
        record["grid"] = rows

    out = OUT_DIR / ("last-read.json" if args.read else "last-run.json")
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nSaved to {out.relative_to(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
