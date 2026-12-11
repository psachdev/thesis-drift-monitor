"""The model reads ONE chunk and answers one question about it.

Rules the model is given, and rules Python enforces afterwards:

- It must quote the exact sentence or table row its answer comes from.
- It must say which period that sentence covers (a quarter, nine months, a year).
- It may answer "not found". A wrong answer is worse than no answer.
- It does no arithmetic. If the passage gives 13.2% for the quarter and the
  question is about the year, that is "not found" (arithmetic is Module 4).

After the call, verify_quote() checks the quote really is in the chunk, word
for word (spacing and the table separators are ignored). A quote that is not
there means the answer is thrown away, however confident it sounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .answer_key import normalize
from .chunking import Chunk

SYSTEM = """You read one passage from a company filing and answer one question.
Use ONLY the passage. Do not calculate anything; copy figures exactly as written.
If the passage does not state the answer for exactly the period and measure asked,
answer found=false. A figure for a different period (one quarter instead of the
full year, last year instead of this year) or a different measure (reported
instead of adjusted, one division instead of the whole company) is NOT the answer.

Return JSON only:
{"found": true or false,
 "value": "the figure exactly as written, or empty",
 "quote": "the exact sentence or table row the value comes from, copied word for word, or empty",
 "period": "the period that quote covers, in the passage's own words, or empty",
 "reason": "one short sentence"}"""


@dataclass
class ReadResult:
    found: bool
    value: str
    quote: str
    period: str
    reason: str
    quote_verified: bool
    accepted: bool             # found AND the quote is really in the passage
    usage: dict


def verify_quote(quote: str, passage: str) -> bool:
    q = normalize(quote)
    return bool(q) and q in normalize(passage)


def read_chunk(question: str, chunk: Chunk, complete_json: Callable[..., dict],
               model: str) -> ReadResult:
    user = (f"Question: {question}\n\n"
            f"Passage (from {chunk.doc_id}, section: {chunk.heading or 'none'}):\n"
            f"<<<\n{chunk.text}\n>>>")
    raw = complete_json(SYSTEM, user, model=model, temperature=0.0)
    found = bool(raw.get("found"))
    quote = str(raw.get("quote") or "")
    verified = verify_quote(quote, chunk.text) if found else False
    return ReadResult(
        found=found,
        value=str(raw.get("value") or ""),
        quote=quote,
        period=str(raw.get("period") or ""),
        reason=str(raw.get("reason") or ""),
        quote_verified=verified,
        accepted=found and verified,
        usage=raw.get("_usage", {}),
    )
