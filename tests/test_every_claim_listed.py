"""Every live claim must appear in the morning note.

The note walks theses.addresses.json, so a claim with no entry there vanishes
without a warning. Three BWXT claims did exactly that between November and
December 2026. These tests read the real files, not fixtures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_nightly import SKIPPED_COVERAGE  # noqa: E402

THESES = json.loads((ROOT / "theses.consolidated.json").read_text(encoding="utf-8"))["theses"]
MEASURES = json.loads((ROOT / "theses.addresses.json").read_text(encoding="utf-8"))["measures"]


def test_every_claim_has_an_address():
    addressed = {m["thesis_id"] for m in MEASURES}
    missing = [t["id"] for t in THESES if t["id"] not in addressed]
    assert not missing, f"claims missing from the morning note: {missing}"


def test_every_address_belongs_to_a_claim():
    claims = {t["id"] for t in THESES}
    orphans = [m["measure_id"] for m in MEASURES if m["thesis_id"] not in claims]
    assert not orphans, f"addresses with no claim: {orphans}"


def test_measure_ids_are_unique():
    ids = [m["measure_id"] for m in MEASURES]
    assert len(ids) == len(set(ids))


def test_settle_dates_match_the_claims():
    horizon = {t["id"]: t["check_horizon"] for t in THESES}
    wrong = [m["measure_id"] for m in MEASURES if m["resolves_by"] != horizon[m["thesis_id"]]]
    assert not wrong, f"settle date differs from the claim: {wrong}"


def test_unmeasured_claims_say_so():
    """No tagged concept means the nightly job skips it, so the note must say why."""
    silent = [m["measure_id"] for m in MEASURES
              if not m.get("concept_verified") and m.get("coverage") not in SKIPPED_COVERAGE]
    assert not silent, f"never checked and never explained: {silent}"
