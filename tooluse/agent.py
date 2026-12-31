"""One question, asked with or without the calculator.

The loop, when tools are allowed:

    ask the model -> it requests a calculation -> Python runs it -> the result
    goes back -> repeat until the model gives its final answer

Two checks afterwards, both done by Python:

  * the final number must come from a calculation or be printed on the page.
    If it does not, the answer is thrown away ("blocked"), however sure it sounds.
  * numbers the model fed INTO a tool are looked up on the page too. Unknown ones
    are recorded, not blocked: a legitimate middle step such as 1.45 is not printed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .tools import SPECS, call_tool

MAX_STEPS = 10

RULES = """You answer one question about a company using ONLY the page below.
Check which period each column covers (three months, nine months or a full year), and
whether a table is in thousands or millions, before you use a figure.
If the page does not hold what the question needs, say so: can_answer=false. Never
estimate, and never use a figure for a different period or measure instead."""

WITHOUT = "You have no calculator. Work the answer out yourself."

WITH = """You have calculator tools. Do NOT do arithmetic yourself: ask a tool for every
calculation, even an easy one. If the page already prints the answer, no tool is needed."""

ANSWER = """Your final reply must be JSON only:
{"can_answer": true or false,
 "sum": "the calculation written out with numbers, such as 41.4 / 314.2 * 100, or empty",
 "value": the final number in the unit asked for, without commas, or null,
 "verdict": "yes", "no" or null if the question is not a yes or no question,
 "explanation": "one short sentence"}"""


@dataclass
class Attempt:
    can_answer: bool = False
    value: float | None = None
    verdict: str | None = None
    sum: str = ""
    explanation: str = ""
    steps: list[dict] = field(default_factory=list)    # every tool call, in order
    unknown_inputs: list[float] = field(default_factory=list)
    blocked: bool = False
    error: str = ""
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0


# -- tracing a number back to where it came from ------------------------------

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    return {float(m.replace(",", "")) for m in NUMBER.findall(text) if m.strip(",")}


def _decimals(value: float) -> int:
    text = repr(float(value))
    return 0 if "e" in text or text.endswith(".0") else len(text.split(".")[1])


def traces_to(value: float, known) -> bool:
    """True if value is a known number, perhaps rounded, or moved between thousands,
    millions and billions. The sign is ignored: a fall may be written as -3.0 or 3.0."""
    places, target = _decimals(value), abs(value)
    return any(abs(round(abs(k) * scale, places) - target) < 1e-9
               for k in known for scale in (1, 1e-3, 1e3, 1e-6, 1e6))


def _results(steps: list[dict]) -> list[float]:
    out: list[float] = []
    for step in steps:
        result = step["reply"].get("result")
        if isinstance(result, dict):
            out += list(result.values())
        elif result is not None:
            out.append(result)
    return out


def _inputs(arguments: str) -> list[float]:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return []
    flat = []
    for v in (args.values() if isinstance(args, dict) else []):
        flat += v if isinstance(v, list) else [v]
    return [float(v) for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]


# -- the final answer ---------------------------------------------------------


def parse_answer(content: str) -> dict:
    """The JSON object in the reply, even with a sentence or a code fence around it."""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON in the reply")
    data = json.loads(content[start:end + 1])
    if not isinstance(data, dict) or "can_answer" not in data:
        raise ValueError("the reply is not in the agreed form")
    value = data.get("value")
    if isinstance(value, str):
        value = value.replace(",", "").strip(" $%") or None
    data["value"] = None if value is None else float(value)
    return data


def ask(question: str, unit: str, page: str, chat: Callable[..., dict], model: str,
        use_tools: bool, thinking: bool) -> Attempt:
    """Ask one question. `chat` is llm.chat, or a stand-in when testing."""
    attempt = Attempt()
    system = "\n\n".join([RULES, WITH if use_tools else WITHOUT, ANSWER])
    asked = f"Question: {question}\nGive the value in: {unit}"
    # The page goes first and never changes, so DeepSeek's cheap cached price applies.
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Page:\n<<<\n{page}>>>\n\n{asked}"}]
    known = numbers_in(page) | numbers_in(question)
    asked_again = False

    for _ in range(MAX_STEPS):
        reply = chat(messages, model=model, tools=SPECS if use_tools else None, thinking=thinking)
        message, usage = reply["message"], reply["usage"]
        attempt.tokens_in += usage["in"]
        attempt.tokens_cached += usage["cached"]
        attempt.tokens_out += usage["out"]
        messages.append(message)      # whole, including the model's reasoning: see llm.chat

        calls = message.get("tool_calls") or []
        if calls:
            for call in calls:        # the model may ask for several at once
                name, args = call["function"]["name"], call["function"]["arguments"]
                for number in _inputs(args):
                    small = number == int(number) and abs(number) <= 12
                    if not (small or number == 100 or traces_to(number, known | set(_results(attempt.steps)))):
                        attempt.unknown_inputs.append(number)
                answer = call_tool(name, args)
                attempt.steps.append({"tool": name, "arguments": args, "reply": answer})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(answer)})
            continue

        try:
            data = parse_answer(message.get("content") or "")
        except (ValueError, TypeError) as exc:
            if asked_again:
                attempt.error = f"unreadable answer: {exc}"
                return attempt
            asked_again = True
            messages.append({"role": "user", "content": "Reply again with the JSON object only."})
            continue

        attempt.can_answer = data["can_answer"] is True
        attempt.value = data["value"]
        verdict = str(data.get("verdict") or "").strip().lower()
        attempt.verdict = verdict if verdict in ("yes", "no") else None
        attempt.sum = str(data.get("sum") or "")
        attempt.explanation = str(data.get("explanation") or "")
        if use_tools and attempt.can_answer and attempt.value is not None:
            attempt.blocked = not traces_to(attempt.value, known | set(_results(attempt.steps)))
        return attempt

    attempt.error = f"no final answer after {MAX_STEPS} steps"
    return attempt
