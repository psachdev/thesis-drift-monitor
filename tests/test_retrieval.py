"""Module 3 retrieval tests. No network, no model, no API key.

The fixture is a made-up company laid out like a real earnings release: a
quarter figure (13.2%) and a nine-month figure (12.6%) for the same measure,
which is exactly the trap the experiment measures.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.answer_key import Question, is_answer, is_near_miss, load_key, score_one, summarize  # noqa: E402
from retrieval.chunking import chunk_by_heading, chunk_fixed, chunk_with_context  # noqa: E402
from retrieval.documents import html_to_blocks, load_blocks, text_to_blocks  # noqa: E402
from retrieval.embed import CachedEmbedder  # noqa: E402
from retrieval.reader import read_chunk, verify_quote  # noqa: E402
from retrieval.search import WordIndex, apply_filter, fuse, search, tokenize  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
META = {"ticker": "EXMP", "company": "Example Corp", "doc_type": "earnings release", "period": "Q3 2026"}
OTHER = {"ticker": "OTHR", "company": "Other Co", "doc_type": "earnings release", "period": "Q3 2026"}


@pytest.fixture
def blocks():
    return load_blocks(FIX / "example_release.htm")


@pytest.fixture
def all_chunks(blocks):
    other = load_blocks(FIX / "other_release.htm")
    return chunk_with_context("exmp", blocks, META) + chunk_with_context("othr", other, OTHER)


def nine_month_q():
    return Question(
        qid="q02",
        question="Commercial Operations adjusted EBITDA margin for the nine months 2026",
        doc_id="exmp",
        answer_contains=["Commercial Operations adjusted EBITDA margin 13.2% 12.6%"],
        near_miss_contains=["adjusted EBITDA margin was 13.2% for the third quarter"],
        filters={"ticker": "EXMP"},
    )


def fake_embed(texts):
    """Bag of words over a tiny vocabulary: enough to test the plumbing, not meaning."""
    vocab = ["commercial", "government", "margin", "revenue", "decision", "plant", "nine", "quarter"]
    out = []
    for t in texts:
        c = Counter(tokenize(t))
        out.append([float(c[w]) for w in vocab] + [0.01])
    return out


# -- documents -------------------------------------------------------------------


def test_bold_lines_become_headings(blocks):
    headings = [b.text for b in blocks if b.kind == "heading"]
    assert "Commercial Operations" in headings
    assert "Outlook" in headings


def test_table_cells_are_glued_into_readable_rows(blocks):
    table = next(b for b in blocks if b.kind == "table")
    assert "Commercial Operations adjusted EBITDA margin | 13.2% | 12.6%" in table.text
    assert "$953.3" in table.text


def test_plain_text_paragraphs():
    out = text_to_blocks("RESULTS\n\nRevenue rose.\n\nMargin fell.")
    assert [b.kind for b in out] == ["heading", "paragraph", "paragraph"]


# -- chunking --------------------------------------------------------------------


def test_fixed_chunks_ignore_structure(blocks):
    chunks = chunk_fixed("exmp", blocks, META, size=200)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 for c in chunks)


def test_overlap_repeats_text(blocks):
    plain = chunk_fixed("exmp", blocks, META, size=200)
    overlapped = chunk_fixed("exmp", blocks, META, size=200, overlap=50)
    assert len(overlapped) > len(plain)
    assert overlapped[0].text[-40:] in overlapped[1].text


def test_overlap_must_be_smaller_than_size(blocks):
    with pytest.raises(ValueError):
        chunk_fixed("exmp", blocks, META, size=100, overlap=100)


def test_heading_chunks_keep_table_whole_with_its_units_line(blocks):
    chunks = chunk_by_heading("exmp", blocks, META)
    table = next(c for c in chunks if "Nine months 2026" in c.text)
    assert table.text.startswith("(Unaudited, in millions)")
    assert "Total revenue" in table.text
    assert table.heading == "Outlook"


def test_heading_chunks_remember_their_section(blocks):
    chunks = chunk_by_heading("exmp", blocks, META)
    commercial = next(c for c in chunks if "$314.2 million" in c.text)
    assert commercial.heading == "Commercial Operations"


def test_context_line_is_searched_but_not_quoted(blocks):
    chunk = next(c for c in chunk_with_context("exmp", blocks, META) if "$314.2" in c.text)
    assert chunk.context == "Example Corp | earnings release | Q3 2026 | Section: Commercial Operations"
    assert chunk.context in chunk.search_text
    assert chunk.context not in chunk.text


# -- search ----------------------------------------------------------------------


def test_tokens_keep_percentages_and_decimals():
    assert tokenize("Margin was 13.2% in Q3") == ["margin", "13.2%", "q3"]


def test_exact_words_find_the_rare_word(all_chunks):
    results = WordIndex(all_chunks).search("decision on the new manufacturing plant", k=3)
    assert "final decision on the new manufacturing plant" in results[0][0].text


def test_filter_keeps_only_matching_documents(all_chunks):
    kept = apply_filter(all_chunks, {"ticker": "EXMP"})
    assert kept and all(c.doc_id == "exmp" for c in kept)
    assert apply_filter(all_chunks, None) == all_chunks


def test_section_filter_uses_heading(all_chunks):
    kept = apply_filter(all_chunks, {"ticker": "EXMP", "section_contains": "Government"})
    assert kept and all("Government" in (c.heading + c.text[:200]) for c in kept)


def test_fusion_rewards_agreement():
    a, b, c = (type("C", (), {"chunk_id": x})() for x in "abc")
    fused = fuse([(a, 9.0), (b, 5.0)], [(b, 0.9), (c, 0.8)])
    assert fused[0][0] is b


def test_meaning_and_both_run_with_any_embedder(all_chunks):
    embed = CachedEmbedder(fake_embed)
    for how in ("meaning", "both"):
        results = search(all_chunks, "commercial margin nine months", how, embed=embed, k=3)
        assert len(results) == 3
    calls_after_first = embed.calls
    search(all_chunks, "commercial margin nine months", "meaning", embed=embed, k=3)
    assert embed.calls == calls_after_first  # nothing re-embedded


def test_meaning_search_needs_an_embedder(all_chunks):
    with pytest.raises(ValueError):
        search(all_chunks, "anything", "meaning")


# -- answer key and scoring ------------------------------------------------------


def test_answer_matches_however_the_document_was_cut(blocks):
    q = nine_month_q()
    by_heading = chunk_by_heading("exmp", blocks, META)
    assert sum(is_answer(c, q) for c in by_heading) == 1


def test_quarter_paragraph_is_the_near_miss(blocks):
    q = nine_month_q()
    para = next(c for c in chunk_by_heading("exmp", blocks, META) if "$314.2" in c.text)
    assert is_near_miss(para, q) and not is_answer(para, q)


def test_scores_count_hits_and_near_misses(all_chunks):
    q = nine_month_q()
    right = next(c for c in all_chunks if is_answer(c, q))
    trap = next(c for c in all_chunks if is_near_miss(c, q))
    hit = score_one(q, [(trap, 2.0), (right, 1.0)])
    assert hit.hit_at_k and hit.near_miss_first and hit.rank == 2
    miss = score_one(q, [(trap, 2.0)])
    assert not miss.hit_at_k and miss.rank is None
    assert summarize([hit, miss]) == {"questions": 2, "hit_at_3": 1, "near_miss_first": 2}


def test_key_refuses_unmarked_questions(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps({"questions": [{"id": "q1", "question": "?", "doc_id": "d", "answer_contains": []}]}))
    with pytest.raises(ValueError, match="mark the right paragraph"):
        load_key(path)


def test_key_allows_not_found_questions(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps({"questions": [
        {"id": "q1", "question": "?", "doc_id": "d", "expect": "not_found", "answer_contains": []}]}))
    q = load_key(path)[0]
    assert q.expect == "not_found" and not q.scored_for_search


def test_template_is_valid_json_with_unmarked_questions():
    data = json.loads((ROOT / "retrieval" / "answer_key.template.json").read_text())
    assert len(data["questions"]) >= 5


# -- the reader ------------------------------------------------------------------


def test_quote_check_ignores_spacing_and_table_bars():
    passage = "Commercial Operations adjusted EBITDA margin | 13.2% | 12.6%"
    assert verify_quote("Commercial Operations adjusted EBITDA margin 13.2%  12.6%", passage)
    assert not verify_quote("adjusted EBITDA margin was 12.9% for the year", passage)
    assert not verify_quote("", passage)


def test_reader_accepts_a_real_quote(all_chunks):
    chunk = next(c for c in all_chunks if "Nine months 2026" in c.text)
    fake = lambda *a, **k: {"found": True, "value": "12.6%", "period": "Nine months 2026",
                            "quote": "Commercial Operations adjusted EBITDA margin | 13.2% | 12.6%"}
    res = read_chunk("nine-month margin?", chunk, fake, model="test")
    assert res.accepted and res.quote_verified


def test_reader_throws_away_an_invented_quote(all_chunks):
    chunk = next(c for c in all_chunks if "Nine months 2026" in c.text)
    fake = lambda *a, **k: {"found": True, "value": "12.9%", "quote": "Full year margin was 12.9%"}
    res = read_chunk("full-year margin?", chunk, fake, model="test")
    assert res.found and not res.quote_verified and not res.accepted


def test_reader_may_say_not_found(all_chunks):
    fake = lambda *a, **k: {"found": False, "reason": "only quarter and nine months given"}
    res = read_chunk("full-year margin?", all_chunks[0], fake, model="test")
    assert not res.found and not res.accepted


# -- the experiment end to end ---------------------------------------------------


def test_grid_runs_on_fixture_documents():
    import retrieve

    docs = [("exmp", load_blocks(FIX / "example_release.htm"), META),
            ("othr", load_blocks(FIX / "other_release.htm"), OTHER)]
    rows = retrieve.run_grid(docs, [nine_month_q()], ("words",))
    assert len(rows) == 4 * 1 * 2          # four cuttings x one search x filter off/on
    filtered = [r for r in rows if r["chunking"] == "context" and r["filter"]][0]
    assert filtered["hit_at_3"] == 1


# -- fetching (rules only; no network) -------------------------------------------


class F:
    def __init__(self, form, filed, items=(), report=None, acc="0000000000-26-000001"):
        self.form, self.filing_date, self.items, self.report_date, self.accession = form, filed, items, report, acc


def test_fetch_rule_picks_exactly_one_filing():
    import fetch_filing

    doc = {"find": {"form": "8-K", "item": "2.02", "filed_between": ["2026-10-25", "2026-11-15"]}}
    filings = [F("8-K", "2026-11-03", ("2.02", "9.01")), F("8-K", "2026-11-05", ("8.01",)),
               F("8-K", "2026-08-04", ("2.02",))]
    picked, problem = fetch_filing.pick_filing(filings, doc)
    assert picked is filings[0] and not problem


def test_fetch_rule_refuses_to_guess():
    import fetch_filing

    doc = {"find": {"form": "10-Q", "period_end": "2026-09-30"}}
    two = [F("10-Q", "2026-11-04", report="2026-09-30", acc="a"), F("10-Q", "2026-11-20", report="2026-09-30", acc="b")]
    picked, problem = fetch_filing.pick_filing(two, doc)
    assert picked is None and "matched 2" in problem
    picked, problem = fetch_filing.pick_filing([], doc)
    assert picked is None and "matched 0" in problem


def test_document_list_is_well_formed():
    docs = json.loads((ROOT / "retrieval" / "documents.json").read_text())["documents"]
    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids))
    for d in docs:
        assert d["file"] in ("exhibit-99.1", "primary") and d["find"]["form"]


# --- SEC inline XBRL files start with an XML declaration ----------------------------

DECLARED = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p><b>Segment results</b></p><p>Margin was 13.2% for the quarter.</p>'
    '</body></html>'
)


def test_html_with_xml_declaration_as_text_and_bytes():
    for raw in (DECLARED, DECLARED.encode("utf-8"), "\ufeff" + DECLARED):
        texts = [b.text for b in html_to_blocks(raw)]
        assert "Margin was 13.2% for the quarter." in texts


def test_load_blocks_reads_declared_htm_file(tmp_path):
    path = tmp_path / "filing.htm"
    path.write_bytes(DECLARED.encode("utf-8"))
    assert any("13.2%" in b.text for b in load_blocks(path))


HIDDEN_HEADER = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html><body>'
    '<div style="display:none"><ix:header><ix:hidden>'
    '<ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>'
    'dei:EntityCentralIndexKey 0001486957 us-gaap:FairValueMeasurement'
    '</ix:hidden><ix:resources>xbrli:context c-1</ix:resources></ix:header></div>'
    '<p style="color: black">Item 1. Business</p>'
    '<p>We employed approximately 10,400 persons worldwide.</p>'
    '<span style="DISPLAY : NONE">hidden footnote marker</span>'
    '</body></html>'
)


def test_hidden_xbrl_header_and_display_none_are_skipped():
    blocks = html_to_blocks(HIDDEN_HEADER)
    text = " ".join(b.text for b in blocks)
    assert "10,400 persons" in text
    assert "Item 1. Business" in text
    for hidden in ("dei:", "us-gaap", "xbrli", "0001486957", "hidden footnote marker"):
        assert hidden not in text


def test_bare_ix_header_without_display_none_is_skipped():
    blocks = html_to_blocks("<html><body><ix:header><div>dei:Codes</div></ix:header><p>Kept</p></body></html>")
    assert [b.text for b in blocks] == ["Kept"]


class _FakeEngine:
    """Stands in for fastembed.TextEmbedding and records how it was called."""

    made: list[dict] = []

    def __init__(self, model, cache_dir=None, threads=None):
        self.record = {"model": model, "threads": threads, "batches": []}
        _FakeEngine.made.append(self.record)

    def embed(self, texts, batch_size=256):
        self.record["batches"].append(batch_size)
        for t in texts:  # a generator, like the real library
            yield [float(len(t)), 1.0, 0.5]


@pytest.fixture
def fake_fastembed(monkeypatch):
    import types
    module = types.ModuleType("fastembed")
    module.TextEmbedding = _FakeEngine
    monkeypatch.setitem(sys.modules, "fastembed", module)
    monkeypatch.delenv("EMBED_BATCH", raising=False)
    monkeypatch.delenv("EMBED_THREADS", raising=False)
    _FakeEngine.made.clear()
    return _FakeEngine


def test_local_embedder_uses_small_batches_by_default(fake_fastembed):
    from array import array
    from retrieval.embed import DEFAULT_BATCH, local_embedder
    embed = local_embedder()
    vectors = embed(["one chunk", "another chunk", "one chunk"])
    record = fake_fastembed.made[0]
    assert record["batches"] == [DEFAULT_BATCH] and DEFAULT_BATCH <= 32
    assert record["threads"] is None
    assert all(isinstance(v, array) and v.itemsize == 4 for v in vectors)
    assert list(vectors[0]) == list(vectors[2]) == [9.0, 1.0, 0.5]


def test_local_embedder_reads_batch_and_threads_from_environment(fake_fastembed, monkeypatch):
    from retrieval.embed import local_embedder
    monkeypatch.setenv("EMBED_BATCH", "4")
    monkeypatch.setenv("EMBED_THREADS", "1")
    local_embedder()(["a chunk"])
    assert fake_fastembed.made[0]["batches"] == [4]
    assert fake_fastembed.made[0]["threads"] == 1


def test_local_embedder_rejects_a_zero_batch(fake_fastembed, monkeypatch):
    from retrieval.embed import local_embedder
    monkeypatch.setenv("EMBED_BATCH", "0")
    with pytest.raises(ValueError):
        local_embedder()
