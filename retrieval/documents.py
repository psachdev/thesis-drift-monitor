"""Turn a filing into a list of blocks: headings, paragraphs and tables.

SEC earnings releases and annual reports are HTML written by many different
tools. Headings are rarely <h2>; more often a short line in bold. Tables carry
their title and units ("in millions", "unaudited") in the line just above them.
This module keeps those facts, because chunking and search both need them.

No network here. The file is already on disk (fetch_filing.py puts it there).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from lxml import html as lxml_html

BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "td", "tr", "table", "ul", "ol"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
SKIP_TAGS = {"script", "style", "head", "title"}
# Inline XBRL filings (the 10-K especially) open with a block of machine
# tagging codes inside <ix:header>, wrapped in a div styled display:none.
# A reader never sees it, so search should not either.
HIDDEN_TAGS = {"ix:header", "ix:hidden", "ix:references", "ix:resources"}
DISPLAY_NONE = re.compile(r"display\s*:\s*none", re.IGNORECASE)

# A bold line shorter than this, with no full stop at the end, reads as a heading.
MAX_HEADING_CHARS = 120


@dataclass(frozen=True)
class Block:
    kind: str          # "heading", "paragraph" or "table"
    text: str
    position: int      # order in the document, from 0


def clean(text: str) -> str:
    """One space between words, no non-breaking spaces, no stray edges."""
    text = text.replace(" ", " ").replace("​", "")
    return re.sub(r"\s+", " ", text).strip()


def _is_bold(element) -> bool:
    for node in element.iter():
        tag = node.tag if isinstance(node.tag, str) else ""
        if tag in ("b", "strong"):
            return True
        style = (node.get("style") or "").replace(" ", "").lower()
        if "font-weight:bold" in style or "font-weight:700" in style:
            return True
    return False


def _looks_like_heading(element, text: str) -> bool:
    tag = element.tag if isinstance(element.tag, str) else ""
    if tag in HEADING_TAGS:
        return True
    if not text or len(text) > MAX_HEADING_CHARS or text.endswith("."):
        return False
    return _is_bold(element)


def _table_text(table) -> str:
    """One line per row, cells joined with ' | ', empty cells dropped.

    Earnings tables split "$" and "13.2" and "%" into separate cells. Dropping
    the empty ones and joining the rest keeps a row readable by a person and
    searchable by a program.
    """
    lines = []
    for row in table.iter("tr"):
        cells = [clean(cell.text_content()) for cell in row if isinstance(cell.tag, str)
                 and cell.tag in ("td", "th")]
        cells = [c for c in cells if c]
        if not cells:
            continue
        merged: list[str] = []
        for cell in cells:
            # Glue "$" to the number after it and "%" or ")" to the number before it.
            if merged and (merged[-1] in ("$", "(", "$(") or cell in ("%", ")", "%)")):
                merged[-1] = merged[-1] + cell
            else:
                merged.append(cell)
        lines.append(" | ".join(merged))
    return "\n".join(lines)


XML_DECLARATION = re.compile(r"^\s*<\?xml[^>]*\?>", re.IGNORECASE)


def _is_hidden(element, tag: str) -> bool:
    """True for content a browser would not show: XBRL headers and display:none."""
    if tag.lower() in HIDDEN_TAGS:
        return True
    return bool(DISPLAY_NONE.search(element.get("style") or ""))


def _has_block_child(element) -> bool:
    return any(isinstance(child.tag, str) and child.tag in BLOCK_TAGS for child in element)


def html_to_blocks(raw: bytes | str) -> list[Block]:
    """Walk the page in reading order and emit headings, paragraphs and tables."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "ignore")
    # SEC filings in inline XBRL start with <?xml ... encoding="..."?>. lxml
    # refuses a text string that carries an encoding declaration, and the
    # text is already decoded, so drop the declaration (and any byte-order mark).
    raw = XML_DECLARATION.sub("", raw.lstrip("\ufeff"), count=1)
    root = lxml_html.fromstring(raw)
    blocks: list[Block] = []

    def emit(kind: str, text: str) -> None:
        if text:
            blocks.append(Block(kind=kind, text=text, position=len(blocks)))

    def walk(element) -> None:
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag in SKIP_TAGS or (tag and _is_hidden(element, tag)):
            return
        if tag == "table":
            text = _table_text(element)
            # Layout tables with a single cell are really paragraphs.
            if text and "|" not in text and "\n" not in text:
                emit("heading" if _looks_like_heading(element, text) else "paragraph", text)
            else:
                emit("table", text)
            return
        if tag in BLOCK_TAGS and not _has_block_child(element):
            text = clean(element.text_content())
            emit("heading" if _looks_like_heading(element, text) else "paragraph", text)
            return
        for child in element:
            walk(child)

    body = root.find("body")
    walk(body if body is not None else root)
    return blocks


def text_to_blocks(text: str) -> list[Block]:
    """Plain text: blank lines separate paragraphs; short lines in capitals are headings."""
    blocks: list[Block] = []
    for part in re.split(r"\n\s*\n", text):
        part = clean(part)
        if not part:
            continue
        kind = "heading" if len(part) <= MAX_HEADING_CHARS and part.isupper() else "paragraph"
        blocks.append(Block(kind=kind, text=part, position=len(blocks)))
    return blocks


def load_blocks(path: str | Path) -> list[Block]:
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() in (".htm", ".html", ".xhtml"):
        return html_to_blocks(raw)
    return text_to_blocks(raw.decode("utf-8", "ignore"))
