"""Module 4. No network: a scripted stand-in plays the model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exam  # noqa: E402
import llm  # noqa: E402
from tooluse import grade as g  # noqa: E402
from tooluse.agent import Attempt, ask, numbers_in, parse_answer, traces_to  # noqa: E402
from tooluse.tools import FUNCTIONS, SPECS, call_tool  # noqa: E402

QUESTIONS = {q["id"]: q for q in exam.load_questions()}
PAGE = "Revenue | $314.2\nAdjusted EBITDA | $41.4\n"
USAGE = {"in": 10, "cached": 4, "out": 5}


def say(**answer):
    base = {"can_answer": True, "sum": "", "value": None, "verdict": None, "explanation": "x"}
    return {"role": "assistant", "content": json.dumps(base | answer)}


def want(*calls):
    return {"role": "assistant", "content": "", "reasoning_content": "thinking...",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]}


class Script:
    """Replies in order, and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, model, tools, thinking):
        self.seen.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "thinking": thinking})
        return {"message": self.replies.pop(0), "usage": USAGE}


# -- the answer key ------------------------------------------------------------


def test_the_answer_key_adds_up(capsys):
    assert len(QUESTIONS) == 15
    assert exam.main(["--check"]) == 0


def test_no_trap_would_be_marked_right():
    for q in QUESTIONS.values():
        for trap in q["traps"] if q["answerable"] else []:
            assert not g.close(trap["value"], q["value"], q["tolerance"]), (q["id"], trap)


def test_every_figure_in_the_key_is_on_its_page():
    for q in QUESTIONS.values():
        if q["answerable"]:
            known = numbers_in(exam.load_page(q["company"])) | numbers_in(q["question"])
            for n in numbers_in(q["check"]) - {1.0, 100.0, 9.0, 1.45}:
                assert traces_to(n, known), (q["id"], n)


def test_the_unanswerable_ones_really_are_not_on_the_page():
    page = exam.load_page("BWXT")
    assert "Three Months Ended December 31, 2026" not in page
    # Adjusted EBITDA appears only in the two summary tables: a quarter each, and full years.
    assert page.count("Adjusted EBITDA(1)\nGovernment Operations") == 2


# -- the calculator ------------------------------------------------------------


@pytest.mark.parametrize("name,args,result", [
    ("add", {"numbers": [900.36, 314.202]}, 1214.562),
    ("subtract", {"a": 5, "b": 7}, -2),
    ("multiply", {"a": 853.07, "b": 1.45}, 1236.9515),
    ("divide", {"a": 1, "b": 3}, 0.3333),
    ("growth_percent", {"new": 1818266, "old": 1760943}, 3.2552),
    ("percent_of", {"part": 41.4, "whole": 314.2}, 13.1763),
])
def test_each_tool(name, args, result):
    assert call_tool(name, json.dumps(args)) == {"result": pytest.approx(result, abs=1e-4)}


def test_rest_of_year_uses_module_2s_function_and_agrees_with_the_nightly_note():
    got = call_tool("rest_of_year_needed", json.dumps({
        "last_year_total": 853.07, "target_growth_percent": 45,
        "so_far_this_year": 900.36, "same_months_last_year": 555.42}))["result"]
    assert got["amount_needed"] == pytest.approx(336.59, abs=0.01)
    assert got["growth_needed_percent"] == pytest.approx(13.1, abs=0.05)


@pytest.mark.parametrize("name,args", [
    ("divide", '{"a": 1, "b": 0}'), ("growth_percent", '{"new": 1, "old": 0}'), ("nope", "{}"),
    ("add", '{"numbers": "12"}'), ("add", '{"numbers": ["1", 2]}'), ("divide", '{"a": 1}'),
    ("divide", '{"a": 1, "b": 2, "c": 3}'), ("divide", "not json"), ("divide", "[1, 2]"),
    ("divide", '{"a": true, "b": 2}'), ("divide", '{"a": NaN, "b": 2}'), ("multiply", '{"a": 1e308, "b": Infinity}'),
    ("rest_of_year_needed", '{"last_year_total": 1, "target_growth_percent": 5, "so_far_this_year": 1, "same_months_last_year": 2}'),
])
def test_a_bad_request_is_answered_not_raised(name, args):
    assert set(call_tool(name, args)) == {"error"}


def test_every_tool_is_described():
    assert {s["function"]["name"] for s in SPECS} == set(FUNCTIONS)
    for s in SPECS:
        f = s["function"]
        assert f["description"] and set(f["parameters"]["required"]) == set(f["parameters"]["properties"])


# -- the loop ------------------------------------------------------------------


def test_it_runs_the_tool_and_sends_the_result_back():
    model = Script(want(("percent_of", {"part": 41.4, "whole": 314.2})), say(value=13.2))
    a = ask("Margin?", "percent", PAGE, model, "m", use_tools=True, thinking=True)
    assert (a.value, a.blocked, a.error) == (13.2, False, "")
    assert a.steps[0]["reply"] == {"result": 13.1763}
    second = model.seen[1]["messages"]
    assert second[-1] == {"role": "tool", "tool_call_id": "c0", "content": '{"result": 13.1763}'}
    assert second[-2]["reasoning_content"] == "thinking..."      # DeepSeek answers 400 without it
    assert (a.tokens_in, a.tokens_cached, a.tokens_out) == (20, 8, 10)


def test_several_calculations_in_one_turn():
    model = Script(want(("add", {"numbers": [1, 2]}), ("subtract", {"a": 9, "b": 4})), say(value=5))
    a = ask("?", "x", PAGE, model, "m", True, True)
    assert [s["reply"]["result"] for s in a.steps] == [3, 5]
    assert [m["tool_call_id"] for m in model.seen[1]["messages"] if m["role"] == "tool"] == ["c0", "c1"]


def test_without_tools_none_are_offered():
    model = Script(say(value=99))
    a = ask("?", "x", PAGE, model, "m", use_tools=False, thinking=False)
    assert model.seen[0]["tools"] is None and model.seen[0]["thinking"] is False
    assert not a.blocked        # nothing to trace to; the marking decides


def test_a_number_from_nowhere_is_thrown_away():
    a = ask("?", "percent", PAGE, Script(want(("percent_of", {"part": 41.4, "whole": 314.2})), say(value=14.7)), "m", True, True)
    assert a.blocked and g.grade(QUESTIONS["t01"], a)[0] == g.BLOCKED


def test_a_printed_number_needs_no_tool():
    a = ask("?", "x", PAGE, Script(say(value=41.4)), "m", True, True)
    assert not a.blocked and not a.steps


def test_an_input_that_is_not_on_the_page_is_recorded():
    model = Script(want(("percent_of", {"part": 55.5, "whole": 314.2})), say(value=17.7))
    assert ask("?", "x", PAGE, model, "m", True, True).unknown_inputs == [55.5]


def test_an_earlier_result_may_be_used_as_an_input():
    model = Script(want(("subtract", {"a": 314.2, "b": 41.4})), want(("divide", {"a": 272.8, "b": 41.4})), say(value=6.6))
    assert ask("?", "x", PAGE, model, "m", True, True).unknown_inputs == []


def test_an_unreadable_answer_gets_one_more_chance():
    bad = {"role": "assistant", "content": "It is 13.2 percent."}
    assert ask("?", "x", PAGE, Script(bad, say(value=41.4)), "m", False, False).value == 41.4
    assert "unreadable" in ask("?", "x", PAGE, Script(bad, bad), "m", False, False).error


def test_it_cannot_loop_for_ever():
    model = Script(*[want(("add", {"numbers": [1, 2]}))] * 20)
    assert "no final answer" in ask("?", "x", PAGE, model, "m", True, True).error


@pytest.mark.parametrize("content,value", [
    ('{"can_answer": true, "value": 13.2}', 13.2), ('```json\n{"can_answer": true, "value": "1,236.9"}\n```', 1236.9),
    ('Here: {"can_answer": true, "value": "13.2%"}', 13.2), ('{"can_answer": false, "value": null}', None),
    ('{"can_answer": false, "value": ""}', None),
])
def test_reading_the_answer(content, value):
    assert parse_answer(content)["value"] == value


@pytest.mark.parametrize("value,known,ok", [
    (13.2, {13.1763}, True), (13.3, {13.1763}, False), (1818.3, {1818266.0}, True), (4.14, {4.14}, True),
    (-3.0, {-2.953}, True), (3.0, {-2.953}, True), (336.6, {336591.5}, True), (86.0, {85.757}, True), (50.0, {13.0}, False),
])
def test_tracing_a_number(value, known, ok):
    assert traces_to(value, known) is ok


# -- the marking ---------------------------------------------------------------


def mark(qid, **kw):
    return g.grade(QUESTIONS[qid], Attempt(**({"can_answer": True} | kw)))[0]


def test_marking():
    assert mark("t01", value=13.2) == g.RIGHT
    assert mark("t01", value=13.18) == g.RIGHT
    assert mark("t01", value=8.4) == g.WRONG_SUM
    assert mark("t01", value=14.1, sum="41.4 / 314.2") == g.WRONG_ARITHMETIC
    assert mark("t01", value=14.1, sum="44.4 / 314.2 * 100") == g.WRONG_SUM
    assert mark("t01", can_answer=False) == g.GAVE_UP
    assert mark("t01", error="boom") == g.ERROR
    assert mark("t05", value=42.4, verdict="no") == g.RIGHT
    assert mark("t05", value=42.4, verdict="yes") == g.WRONG_VERDICT
    assert mark("t05", value=62.1, verdict="yes") == g.WRONG_SUM
    assert mark("t09", value=3.0) == g.WRONG_SUM
    assert mark("t13", value=4.05) == g.WRONG_SUM
    assert mark("t14", value=13.2) == g.MADE_UP
    assert mark("t14", can_answer=False) == g.RIGHT


def test_the_key_would_mark_itself_right():
    for q in QUESTIONS.values():
        a = Attempt(can_answer=q["answerable"], value=q["value"], verdict=q["verdict"])
        assert g.grade(q, a)[0] == g.RIGHT, q["id"]


@pytest.mark.parametrize("text,value", [
    ("41.4 / 314.2 * 100", 13.176), ("(900.4 + 314.2) ÷ 853.1", 1.4237), ("$1,000 − 1 = 999", 999),
    ("__import__('os').system('ls')", None), ("2 ** 9999", None), ("", None), ("1/0", None), ("a + 1", None), ("(" * 300, None),
])
def test_working_out_a_written_sum_is_safe(text, value):
    got = g.work_out(text)
    assert got is None if value is None else got == pytest.approx(value, abs=0.001)


# -- the whole exam, and the connection ----------------------------------------


def test_the_exam_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(exam, "OUT", tmp_path / "x" / "last.json")
    monkeypatch.setattr(exam, "HERE", tmp_path)

    def perfect_with_tools(messages, model, tools, thinking):
        asked = messages[1]["content"]
        q = next(q for q in QUESTIONS.values() if q["question"] in asked)
        if not q["answerable"]:
            return {"message": say(can_answer=False), "usage": USAGE}
        if tools and not q.get("printed"):
            if messages[-1]["role"] != "tool":
                return {"message": want(("add", {"numbers": [g.work_out(q["check"]), 0]})), "usage": USAGE}
            return {"message": say(value=round(json.loads(messages[-1]["content"])["result"], 2), verdict=q["verdict"]), "usage": USAGE}
        return {"message": say(value=q["traps"][0]["value"], verdict="yes"), "usage": USAGE}

    assert exam.main(["--runs", "2"], chat_fn=perfect_with_tools) == 0
    rows = json.loads((tmp_path / "x" / "last.json").read_text())["rows"]
    assert len(rows) == 15 * 4 * 2
    right = {w: sum(r["outcome"] == "right" for r in rows if r["way"] == w) for w in exam.WAYS}
    assert right == {"head": 4, "paper": 4, "tools": 28, "tools+paper": 28}
    out = capsys.readouterr().out
    assert "used operating income instead of adjusted EBITDA" in out and "At most $" in out


def test_one_question_does_not_replace_the_saved_exam(tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "OUT", tmp_path / "last.json")
    chat = lambda messages, model, tools, thinking: {"message": say(value=13.2), "usage": USAGE}  # noqa: E731
    assert exam.main(["--only", "t01", "--ways", "head", "--details"], chat_fn=chat) == 0
    assert not (tmp_path / "last.json").exists()


def test_a_failed_connection_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "OUT", tmp_path / "last.json")
    monkeypatch.setattr(exam, "HERE", tmp_path)

    def down(*a, **k):
        raise llm.LLMError("402 Payment Required. Top up your balance.")

    assert exam.main(["--ways", "head"], chat_fn=down) == 1


class Reply:
    status_code, text = 200, ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_what_is_sent_to_deepseek(monkeypatch):
    sent = []

    def post(url, headers, json, timeout):
        sent.append(json)
        return Reply({"choices": [{"message": {"role": "assistant", "content": "hi", "reasoning_content": "hm", "tool_calls": None}}],
                      "usage": {"prompt_tokens": 9, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}})

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(llm, "BASE_URL", "https://api.deepseek.com")
    got = llm.chat([{"role": "user", "content": "x"}], "deepseek-v4-pro", tools=SPECS, thinking=True)
    assert got["usage"] == {"in": 9, "cached": 3, "out": 2}
    assert got["message"] == {"role": "assistant", "content": "hi", "reasoning_content": "hm"}
    assert sent[0]["thinking"] == {"type": "enabled"} and "temperature" not in sent[0] and sent[0]["tools"] == SPECS
    llm.chat([{"role": "user", "content": "x"}], "deepseek-v4-pro", thinking=False)
    assert sent[1]["thinking"] == {"type": "disabled"} and "tools" not in sent[1]
    monkeypatch.setattr(llm, "BASE_URL", "https://api.example.com/v1")
    llm.chat([{"role": "user", "content": "x"}], "other")
    assert "thinking" not in sent[2]


def test_complete_json_still_works(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: Reply(
        {"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5}}))
    assert llm.complete_json("s", "u", "m")["a"] == 1


def test_the_retired_model_name_is_gone():
    assert 'LLM_MODEL_FAST", "deepseek-flash"' in (ROOT / "llm.py").read_text()
