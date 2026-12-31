"""The company-wide FY2027 claims: right year, right side of the line."""

import json
from pathlib import Path

import pytest

from resolver import Verdict
from run_nightly import Point, evaluate

ROOT = Path(__file__).resolve().parents[1]
MEASURES = {m["measure_id"]: m for m in json.loads(
    (ROOT / "theses.addresses.json").read_text(encoding="utf-8"))["measures"]}
WRITTEN = "2026-12-30"


def year(y, value):
    return {("", f"{y}-12-31", "annual"): Point(
        value, f"{y}-01-01", f"{y}-12-31", "annual", f"k{y}", f"{y + 1}-02-22")}


@pytest.mark.parametrize("measure_id, line", [
    ("B9-total-revenue-fy2027", 4_100_000_000),
    ("B10-net-income-fy2027", 468_000_000),
])
def test_only_the_fy2027_report_settles_it(measure_id, line):
    measure = MEASURES[measure_id]
    fy2026 = year(2026, line * 0.9)  # below the line, but the wrong year
    assert evaluate(measure, fy2026, WRITTEN)[0].verdict is Verdict.OPEN
    assert evaluate(measure, {**fy2026, **year(2027, line - 1)}, WRITTEN)[0].verdict is Verdict.FIRED
    assert evaluate(measure, {**fy2026, **year(2027, line)}, WRITTEN)[0].verdict is Verdict.SURVIVED


def test_total_revenue_does_not_use_the_abandoned_tag():
    assert MEASURES["B9-total-revenue-fy2027"]["concept_verified"] != "Revenues"
