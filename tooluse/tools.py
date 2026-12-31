"""The calculator. Small functions the AI may ask our program to run.

A "tool" is just a function plus a description of when to use it. The model
never runs anything: it replies "please call growth_percent with these two
numbers", our code runs it, and the result goes back into the conversation.

Every tool answers {"result": ...} or {"error": ...}. A bad request must never
crash the exam, because how the AI handles a bad request is part of the exam.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resolver import implied_required_growth  # noqa: E402


def add(numbers: list[float]) -> float:
    return sum(numbers)


def subtract(a: float, b: float) -> float:
    return a - b


def multiply(a: float, b: float) -> float:
    return a * b


def divide(a: float, b: float) -> float:
    return a / b


def growth_percent(new: float, old: float) -> float:
    return (new / old - 1) * 100


def percent_of(part: float, whole: float) -> float:
    return part / whole * 100


def rest_of_year_needed(last_year_total: float, target_growth_percent: float,
                        so_far_this_year: float, same_months_last_year: float) -> dict:
    """Module 2's own function, unchanged. The nightly job uses it every morning."""
    growth, detail = implied_required_growth(
        baseline_full_year=last_year_total,
        threshold_growth=target_growth_percent / 100,
        reported_this_year=[so_far_this_year],
        prior_year_same_periods=[same_months_last_year],
    )
    if growth is None:
        raise ValueError(detail)
    return {
        "amount_needed": last_year_total * (1 + target_growth_percent / 100) - so_far_this_year,
        "growth_needed_percent": growth * 100,
    }


def _spec(name: str, description: str, **params: str) -> dict:
    kinds = {"number": {"type": "number"},
             "numbers": {"type": "array", "items": {"type": "number"}}}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "object",
            "properties": {p: {**kinds["numbers" if p == "numbers" else "number"], "description": d}
                           for p, d in params.items()},
            "required": list(params), "additionalProperties": False}}}


SPECS = [
    _spec("add", "Add two or more numbers.", numbers="the numbers to add"),
    _spec("subtract", "a minus b.", a="start with this", b="take this away"),
    _spec("multiply", "a times b.", a="first number", b="second number"),
    _spec("divide", "a divided by b.", a="number on top", b="number underneath"),
    _spec("growth_percent", "How much something grew from old to new, in percent. Negative if it fell.",
          new="the later figure", old="the earlier figure"),
    _spec("percent_of", "What percent of the whole the part is. Use for margins and shares.",
          part="the part, for example profit", whole="the whole, for example sales"),
    _spec("rest_of_year_needed",
          "What the rest of the year must bring in for the full year to grow by a target. "
          "Returns the amount, and its growth over the same months last year.",
          last_year_total="last year's full-year figure",
          target_growth_percent="the full-year growth target, for example 45",
          so_far_this_year="this year's figure so far",
          same_months_last_year="last year's figure for those same months"),
]

FUNCTIONS = {"add": add, "subtract": subtract, "multiply": multiply, "divide": divide,
             "growth_percent": growth_percent, "percent_of": percent_of,
             "rest_of_year_needed": rest_of_year_needed}


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{value!r} is not a number")
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return float(value)


def call_tool(name: str, arguments: str) -> dict:
    """Run one request from the model. Never raises."""
    if name not in FUNCTIONS:
        return {"error": f"there is no tool called '{name}'"}
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be named")
        clean = {k: [_number(x) for x in v] if isinstance(v, list) else _number(v)
                 for k, v in args.items()}
        result = FUNCTIONS[name](**clean)
    except ZeroDivisionError:
        return {"error": "cannot divide by zero"}
    except (ValueError, TypeError, OverflowError) as exc:
        return {"error": str(exc)}
    if isinstance(result, dict):
        return {"result": {k: round(v, 4) for k, v in result.items()}}
    return {"result": round(result, 4)}
