"""Four ways to cut a document into chunks.

    fixed          every N characters, no regard for structure (the baseline)
    fixed-overlap  the same, but each chunk repeats the end of the one before
    headings       cut at headings; a table is always kept whole, together with
                   the short title or units line just above it
    context        "headings", plus a context line on top of each chunk:
                   company, document type, period and section

Each chunk keeps the metadata of its document (ticker, document type, period),
so search can filter on where a chunk sits before it looks at what it says.
That is Module 2's lesson applied to words: find it by its address, not by
its name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .documents import Block

DEFAULT_SIZE = 1200        # characters; roughly a long paragraph
DEFAULT_OVERLAP = 200
TITLE_LINE_MAX = 200       # a paragraph this short, just above a table, is its title


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str                       # what a person reads and what gets quoted
    heading: str = ""               # nearest heading above the chunk
    meta: dict = field(default_factory=dict)
    context: str = ""               # the extra line for the "context" method

    @property
    def search_text(self) -> str:
        """What the search sees. Only the 'context' method adds anything."""
        return f"{self.context}\n{self.text}" if self.context else self.text


def _plain_text(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks)


def chunk_fixed(doc_id: str, blocks: list[Block], meta: dict,
                size: int = DEFAULT_SIZE, overlap: int = 0) -> list[Chunk]:
    """Cut every `size` characters. Cuts land mid-sentence and mid-table on purpose."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = _plain_text(blocks)
    chunks, start, n = [], 0, 0
    step = size - overlap
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(Chunk(f"{doc_id}#f{n}", doc_id, piece, meta=dict(meta)))
            n += 1
        start += step
    return chunks


def chunk_by_heading(doc_id: str, blocks: list[Block], meta: dict,
                     max_chars: int = DEFAULT_SIZE) -> list[Chunk]:
    """Cut at headings. Paragraphs gather until max_chars. Tables stay whole."""
    chunks: list[Chunk] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            chunks.append(Chunk(f"{doc_id}#h{len(chunks)}", doc_id, "\n\n".join(buffer),
                                heading=heading, meta=dict(meta)))
            buffer.clear()

    for i, block in enumerate(blocks):
        if block.kind == "heading":
            flush()
            heading = block.text
            continue
        if block.kind == "table":
            # The short line just above a table is usually its title or units
            # ("(In thousands, except per share amounts)"). It belongs to the table.
            title = ""
            if buffer and len(buffer[-1]) <= TITLE_LINE_MAX:
                title = buffer.pop()
            flush()
            text = f"{title}\n{block.text}" if title else block.text
            chunks.append(Chunk(f"{doc_id}#h{len(chunks)}", doc_id, text,
                                heading=heading, meta=dict(meta)))
            continue
        if buffer and sum(len(b) for b in buffer) + len(block.text) > max_chars:
            flush()
        buffer.append(block.text)
    flush()
    return chunks


def context_line(meta: dict, heading: str) -> str:
    parts = [meta.get("company") or meta.get("ticker", ""),
             meta.get("doc_type", ""), meta.get("period", "")]
    line = " | ".join(p for p in parts if p)
    return f"{line} | Section: {heading}" if heading else line


def chunk_with_context(doc_id: str, blocks: list[Block], meta: dict,
                       max_chars: int = DEFAULT_SIZE) -> list[Chunk]:
    chunks = chunk_by_heading(doc_id, blocks, meta, max_chars)
    for chunk in chunks:
        chunk.chunk_id = chunk.chunk_id.replace("#h", "#c")
        chunk.context = context_line(meta, chunk.heading)
    return chunks


METHODS = {
    "fixed": lambda d, b, m: chunk_fixed(d, b, m),
    "fixed-overlap": lambda d, b, m: chunk_fixed(d, b, m, overlap=DEFAULT_OVERLAP),
    "headings": chunk_by_heading,
    "context": chunk_with_context,
}
