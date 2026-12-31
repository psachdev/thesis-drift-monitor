#!/usr/bin/env python3
"""The Module 4 exam: does a calculator help the AI, and does it pick the right sum?

    python3 exam.py --check                 work out the answer key again (no AI)
    python3 exam.py                         the exam: 15 questions, four ways
    python3 exam.py --runs 3                three times, to see whether answers change
    python3 exam.py --only t05 --details    one question, with every step shown

Four ways, because two things can help the AI and they must not be mixed up:

    head          no calculator, no thinking time    "in its head"
    paper         no calculator, thinking allowed     "with scratch paper"
    tools         calculator, no thinking time
    tools+paper   calculator and thinking

DeepSeek charges half price outside 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from llm import MODEL_SMART, LLMError, chat
from tooluse.agent import Attempt, ask
from tooluse.grade import OUTCOMES, RIGHT, grade, work_out

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "tooluse" / "questions.json"
PAGES = HERE / "tooluse" / "pages"
OUT = HERE / "data" / "tooluse" / "last-exam.json"

WAYS = {"head": (False, False), "paper": (False, True),
        "tools": (True, False), "tools+paper": (True, True)}      # (use_tools, thinking)

# US dollars per million tokens at the busy-hour rate, checked 2026-12-30: cached, new, out.
PRICES = {"deepseek-flash": (0.006, 0.30, 1.20), "deepseek-v4-pro": (0.044, 1.32, 3.96)}


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]


def load_page(company: str) -> str:
    return (PAGES / f"{company}.txt").read_text(encoding="utf-8")


def check_key(questions: list[dict]) -> bool:
    ok = True
    for q in questions:
        if not q["answerable"]:
            print(f"{q['id']}  cannot be answered (on purpose)")
            continue
        got = work_out(q["check"])
        good = got is not None and abs(got - q["value"]) <= max(q["tolerance"] / 2, 0.051)
        ok &= good
        print(f"{q['id']}  {'ok ' if good else 'BAD'}  key {q['value']}  worked out {got:.3f}  [{q['unit']}]")
    return ok


def one(q: dict, way: str, run: int, model: str, chat_fn) -> dict:
    use_tools, thinking = WAYS[way]
    for last_try in (False, True):
        try:
            attempt = ask(q["question"], q["unit"], load_page(q["company"]), chat_fn, model, use_tools, thinking)
            break
        except LLMError as exc:
            attempt = Attempt(error=str(exc))
            if last_try or "402" in str(exc) or "401" in str(exc):
                break
    outcome, why = grade(q, attempt)
    return {"id": q["id"], "way": way, "run": run, "outcome": outcome, "why": why, **asdict(attempt)}


def cost(rows: list[dict], model: str) -> float | None:
    if model not in PRICES:
        return None
    cached, new, out = PRICES[model]
    return sum(r["tokens_cached"] * cached + (r["tokens_in"] - r["tokens_cached"]) * new
               + r["tokens_out"] * out for r in rows) / 1e6


def report(rows: list[dict], ways: list[str], questions: list[dict], model: str) -> None:
    print(f"\n{'':14}{'right':>12}   how the others went")
    for way in ways:
        mine = [r for r in rows if r["way"] == way]
        count = Counter(r["outcome"] for r in mine)
        others = ", ".join(f"{o} {count[o]}" for o in OUTCOMES if o != RIGHT and count[o]) or "-"
        print(f"{way:14}{count[RIGHT]:>6} of {len(mine):<3}   {others}")

    print("\nQuestion by question (right answers / runs)")
    print("      " + "".join(f"{w:>13}" for w in ways))
    for q in questions:
        cells = []
        for way in ways:
            mine = [r for r in rows if r["way"] == way and r["id"] == q["id"]]
            cells.append(f"{sum(r['outcome'] == RIGHT for r in mine)}/{len(mine)}")
        print(f"{q['id']:6}" + "".join(f"{c:>13}" for c in cells))

    wrong = [r for r in rows if r["outcome"] != RIGHT]
    if wrong:
        print("\nEvery answer that was not right")
        for r in wrong:
            print(f"  {r['id']} {r['way']:12} run {r['run']}  {r['outcome'].upper()}: {r['why']}")

    tooled = [r for r in rows if WAYS[r["way"]][0]]
    if tooled:
        printed = {q["id"] for q in questions if q.get("printed") or not q["answerable"]}
        idle = [r for r in tooled if not r["steps"] and r["id"] not in printed and not r["error"]]
        odd = [r for r in tooled if r["unknown_inputs"]]
        failed = sum("error" in s["reply"] for r in tooled for s in r["steps"])
        print(f"\nCalculator: {sum(len(r['steps']) for r in tooled)} calculations, {failed} refused. "
              f"{len(idle)} answers needed one and did not use it. "
              f"{len(odd)} answers fed it a number that is not on the page.")
    spent = cost(rows, model)
    print(f"Tokens: {sum(r['tokens_in'] for r in rows):,} in "
          f"({sum(r['tokens_cached'] for r in rows):,} at the cached price), "
          f"{sum(r['tokens_out'] for r in rows):,} out."
          + (f" At most ${spent:.2f}, half that outside busy hours." if spent is not None else ""))


def show_steps(rows: list[dict], questions: dict[str, dict]) -> None:
    for r in rows:
        print(f"\n--- {r['id']} / {r['way']} / run {r['run']}: {r['outcome'].upper()} {r['why']}")
        print(f"    {questions[r['id']]['question']}")
        for step in r["steps"]:
            print(f"    asked {step['tool']} {step['arguments']} -> {json.dumps(step['reply'])}")
        print(f"    answer: can_answer={r['can_answer']} value={r['value']} verdict={r['verdict']} sum={r['sum']!r}")
        print(f"    said: {r['explanation']}")


def main(argv: list[str] | None = None, chat_fn=chat) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="work out the answer key again; no AI")
    p.add_argument("--runs", type=int, default=1, choices=range(1, 6))
    p.add_argument("--model", default=MODEL_SMART)
    p.add_argument("--ways", nargs="+", default=list(WAYS), choices=list(WAYS))
    p.add_argument("--only", metavar="ID", help="one question, for example t05")
    p.add_argument("--details", action="store_true", help="show every calculation the AI asked for")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)

    questions = load_questions()
    if args.check:
        good = check_key(questions)
        print("\nThe answer key adds up." if good else "\nThe answer key does NOT add up.")
        return 0 if good else 1
    if args.only:
        questions = [q for q in questions if q["id"] == args.only]
        if not questions:
            print(f"No question {args.only}. They run from t01 to t15.")
            return 1

    jobs = [(q, way, run) for run in range(1, args.runs + 1) for way in args.ways for q in questions]
    print(f"model {args.model}: {len(questions)} question(s) x {len(args.ways)} way(s) x {args.runs} run(s)", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rows = list(pool.map(lambda j: one(*j, args.model, chat_fn), jobs))

    if args.details:
        show_steps(rows, {q["id"]: q for q in questions})
    report(rows, args.ways, questions, args.model)

    # A single-question look must not replace the full exam's saved result.
    if not args.only:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        record = {"ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "model": args.model, "runs": args.runs, "ways": args.ways, "rows": rows}
        OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved to {OUT.relative_to(HERE)}")
    return 1 if rows and all(r["outcome"] == "error" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
