"""The answer key: questions with the right paragraph marked by hand.

A key entry does not point at a chunk number, because chunk numbers change
with the chunking method. It names a short phrase that appears in the right
paragraph ("answer_contains"), and phrases that appear in the paragraphs that
only LOOK right ("near_miss_contains"). Any chunk that contains the answer
phrases counts as a hit, however the document was cut.

Two scores per run:

    hit@3          the right paragraph is in the top 3 results
    near-miss@1    the top result is a near miss: it contains a trap phrase
                   and not the answer (one quarter instead of the full year,
                   adjusted instead of reported, one division instead of the
                   whole company)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .chunking import Chunk

TOP_K = 3


def normalize(text: str) -> str:
    text = text.replace(" ", " ").replace("’", "'").replace("—", "-")
    text = text.replace("|", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class Question:
    qid: str
    question: str
    doc_id: str
    answer_contains: list[str]
    near_miss_contains: list[str] = field(default_factory=list)
    filters: dict = field(default_factory=dict)
    trap: str = ""
    expected_answer: str = ""
    notes: str = ""
    expect: str = "found"      # or "not_found": the document cannot answer it

    @property
    def scored_for_search(self) -> bool:
        return self.expect != "not_found"


def load_key(path: str | Path) -> list[Question]:
    data = json.loads(Path(path).read_text())
    out = []
    for row in data["questions"]:
        expect = row.get("expect", "found")
        if expect not in ("found", "not_found"):
            raise ValueError(f"{row.get('id')}: expect must be 'found' or 'not_found'")
        if expect == "found" and not row.get("answer_contains"):
            raise ValueError(f"{row.get('id')}: answer_contains is empty; mark the right paragraph first")
        out.append(Question(
            qid=row["id"],
            question=row["question"],
            doc_id=row["doc_id"],
            answer_contains=list(row["answer_contains"]),
            near_miss_contains=list(row.get("near_miss_contains", [])),
            filters=dict(row.get("filters", {})),
            trap=row.get("trap", ""),
            expected_answer=row.get("expected_answer", ""),
            notes=row.get("notes", ""),
            expect=expect,
        ))
    return out


def is_answer(chunk: Chunk, q: Question) -> bool:
    if not q.answer_contains:
        return False
    text = normalize(chunk.text)
    return chunk.doc_id == q.doc_id and all(normalize(p) in text for p in q.answer_contains)


def is_near_miss(chunk: Chunk, q: Question) -> bool:
    if is_answer(chunk, q):
        return False
    text = normalize(chunk.text)
    return any(normalize(p) in text for p in q.near_miss_contains)


@dataclass
class QuestionResult:
    qid: str
    hit_at_k: bool
    near_miss_first: bool
    rank: int | None           # 1-based rank of the first right chunk, if any
    top_chunk_id: str = ""


def score_one(q: Question, results: Sequence[tuple[Chunk, float]], k: int = TOP_K) -> QuestionResult:
    rank = next((i for i, (c, _s) in enumerate(results, start=1) if is_answer(c, q)), None)
    first = results[0][0] if results else None
    return QuestionResult(
        qid=q.qid,
        hit_at_k=rank is not None and rank <= k,
        near_miss_first=bool(first is not None and is_near_miss(first, q)),
        rank=rank,
        top_chunk_id=first.chunk_id if first else "",
    )


def summarize(results: Sequence[QuestionResult]) -> dict:
    n = len(results)
    return {
        "questions": n,
        "hit_at_3": sum(r.hit_at_k for r in results),
        "near_miss_first": sum(r.near_miss_first for r in results),
    }


def answerable(q: Question, chunks: Sequence[Chunk]) -> bool:
    """Is the marked phrase inside a single chunk at all?

    With fixed-size cutting the right paragraph can be split across two chunks.
    Then no search can score a hit, and the table should say so rather than
    blame the search.
    """
    return any(is_answer(c, q) for c in chunks)
