"""Three ways to search chunks, and a filter that runs before any of them.

    words    exact-word search (BM25, the classic scoring used by search
             engines): rewards chunks that contain the question's rarer words
    meaning  each chunk and the question become a list of numbers (an
             embedding); chunks whose numbers sit close to the question's win
    both     run both and merge the two rankings (reciprocal rank fusion:
             a chunk near the top of either list rises)

Meaning search is good at finding the right neighbourhood and bad at the exact
house: "adjusted" and "reported", "quarter" and "full year" sit close together.
Exact words are the opposite. That is why the two are combined.

The filter is the "address" idea from Module 2. Before searching, keep only
chunks from the right company, document type and period.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Sequence

from .chunking import Chunk

Embedder = Callable[[list[str]], list[list[float]]]

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "their this to was were what which with how did does do".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers. '13.2%' stays one token, so does 'ebitda'."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


# -- the filter ---------------------------------------------------------------


def apply_filter(chunks: Sequence[Chunk], filters: dict | None) -> list[Chunk]:
    """Keep chunks whose document metadata matches every filter value.

    Filters compare against chunk.meta (ticker, doc_type, period, doc_id).
    The special key 'section_contains' matches the chunk's heading, so
    'Commercial Operations' can narrow a release to one division.
    """
    if not filters:
        return list(chunks)
    kept = []
    for chunk in chunks:
        ok = True
        for key, wanted in filters.items():
            if key == "section_contains":
                ok = wanted.lower() in (chunk.heading + " " + chunk.text[:200]).lower()
            elif key == "doc_id":
                ok = chunk.doc_id == wanted
            else:
                ok = str(chunk.meta.get(key, "")).lower() == str(wanted).lower()
            if not ok:
                break
        if ok:
            kept.append(chunk)
    return kept


# -- exact words ----------------------------------------------------------------


class WordIndex:
    """BM25. k1 and b are the textbook defaults; nothing here is tuned."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.search_text)) for c in self.chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if not f:
                    continue
                norm = 1 - self.b + self.b * (length / self.avg_len if self.avg_len else 1)
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        ranked = sorted(zip(self.chunks, self.scores(query)), key=lambda x: -x[1])
        return [(c, s) for c, s in ranked[:k] if s > 0]


# -- meaning --------------------------------------------------------------------


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MeaningIndex:
    """Embeds every chunk once; a question is one more embedding and a sort."""

    def __init__(self, chunks: Sequence[Chunk], embed: Embedder):
        self.chunks = list(chunks)
        self.embed = embed
        self.vectors = embed([c.search_text for c in self.chunks]) if self.chunks else []

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = self.embed([query])[0]
        ranked = sorted(((c, cosine(q, v)) for c, v in zip(self.chunks, self.vectors)),
                        key=lambda x: -x[1])
        return ranked[:k]


# -- both -------------------------------------------------------------------------


def fuse(*rankings: list[tuple[Chunk, float]], k: int = 10, rrf_k: int = 60
         ) -> list[tuple[Chunk, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (60 + rank) over the lists.

    It uses only positions, not the raw scores, so a BM25 score of 14 and a
    cosine of 0.83 never have to be put on the same scale.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _score) in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            by_id[chunk.chunk_id] = chunk
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
    return [(by_id[cid], s) for cid, s in ranked]


def search(chunks: Sequence[Chunk], query: str, how: str, filters: dict | None = None,
           embed: Embedder | None = None, k: int = 10) -> list[tuple[Chunk, float]]:
    """One call for the experiment: filter, then search one of three ways."""
    pool = apply_filter(chunks, filters)
    if how == "words":
        return WordIndex(pool).search(query, k)
    if embed is None:
        raise ValueError(f"search method '{how}' needs an embedder")
    if how == "meaning":
        return MeaningIndex(pool, embed).search(query, k)
    if how == "both":
        return fuse(WordIndex(pool).search(query, 50), MeaningIndex(pool, embed).search(query, 50), k=k)
    raise ValueError(f"unknown search method: {how}")
