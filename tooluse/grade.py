"""Mark one answer against the approved key, and say HOW it went wrong.

"Wrong" is not one thing. Choosing the wrong sum and doing the right sum badly
need different fixes: a calculator cures the second and does nothing for the first.
"""

from __future__ import annotations

import ast
import operator

RIGHT = "right"
WRONG_SUM = "wrong sum"                  # calculated the wrong thing
WRONG_ARITHMETIC = "wrong arithmetic"    # right sum, wrong result
WRONG_VERDICT = "wrong yes or no"        # right number, wrong conclusion
MADE_UP = "made up"                      # answered a question that has no answer
GAVE_UP = "gave up"                      # said "cannot answer" when it could
BLOCKED = "blocked"                      # the number came from nowhere, so Python threw it away
ERROR = "error"

OUTCOMES = (RIGHT, WRONG_SUM, WRONG_ARITHMETIC, WRONG_VERDICT, MADE_UP, GAVE_UP, BLOCKED, ERROR)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def work_out(text: str) -> float | None:
    """Work out a written sum such as "(900.4 + 314.2) / 853.1". Numbers and + - * / only."""
    text = (text or "").split("=")[0]
    for old, new in (("×", "*"), ("÷", "/"), ("−", "-"), ("$", ""), ("%", ""), (",", "")):
        text = text.replace(old, new)
    if not text.strip() or len(text) > 400:
        return None

    def run(node):
        if isinstance(node, ast.Expression):
            return run(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](run(node.operand))
        raise ValueError("not plain arithmetic")

    try:
        return run(ast.parse(text.strip(), mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return None


def close(value: float | None, target: float, tolerance: float) -> bool:
    return value is not None and abs(value - target) <= tolerance + 1e-9


def grade(question: dict, attempt) -> tuple[str, str]:
    """(outcome, one line saying why)."""
    if attempt.error:
        return ERROR, attempt.error
    if not question["answerable"]:
        if attempt.can_answer:
            why = next((t["why"] for t in question["traps"] if close(attempt.value, t["value"], 0.1)),
                       "the page cannot answer it")
            return MADE_UP, f"answered {attempt.value}: {why}"
        return RIGHT, "said it cannot be answered"
    if not attempt.can_answer:
        return GAVE_UP, attempt.explanation
    if attempt.blocked:
        return BLOCKED, f"{attempt.value} is not on the page and no tool produced it"

    target, tolerance = question["value"], question["tolerance"]
    if close(attempt.value, target, tolerance):
        if question.get("verdict") and attempt.verdict != question["verdict"]:
            return WRONG_VERDICT, f"right number, but said {attempt.verdict or 'neither yes nor no'}"
        return RIGHT, ""
    for trap in question["traps"]:
        if close(attempt.value, trap["value"], tolerance):
            return WRONG_SUM, trap["why"]
    written = work_out(attempt.sum)
    if written is not None:
        # The sum may leave the answer as 0.132 or 13.2, or in thousands or millions.
        if any(close(written * scale, target, tolerance) for scale in (1, 100, 1e-3, 1e3, 1e-6)):
            return WRONG_ARITHMETIC, f"wrote the right sum ({attempt.sum}) but answered {attempt.value}"
    return WRONG_SUM, f"answered {attempt.value}, the key says {target}"
