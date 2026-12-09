"""Measure how many tokens each question in tests/questions.json uses.

Run from the project folder:
    pytest tests/test_tokens.py -s

The -s flag shows the per-question table. The server must be able to load
.env (OPENROUTER_API_KEY and SESSION_SECRET), because each question calls the model.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"
MAX_TOKENS_PER_ANSWER = 1800  # flag any single question (prompt + reply) that uses more than this


def load_questions() -> list[str]:
    if not QUESTIONS_FILE.exists():
        return []
    text = QUESTIONS_FILE.read_text(encoding="utf-8").strip()
    if not text:
        # An empty file is not valid JSON, so treat it as "no questions yet".
        return []
    data = json.loads(text)
    # Accept either a list of strings or a list of {"question": "..."} objects.
    return [item if isinstance(item, str) else item["question"] for item in data]


QUESTIONS = load_questions()
RESULTS: list[tuple[str, dict]] = []


@pytest.fixture(scope="module")
def server():
    import server as srv
    return srv


@pytest.fixture(autouse=True)
def skip_usage_database_writes(monkeypatch, server):
    # Token counts come back from generate_answer_details(), so the test doesn't
    # need to write them to mindspace.db.
    monkeypatch.setattr(server, "record_usage", lambda user_id, response: None)


@pytest.mark.skipif(not QUESTIONS, reason="tests/questions.json is empty")
@pytest.mark.parametrize("question", QUESTIONS)
def test_tokens_per_question(server, question):
    result = server.generate_answer_details(question, [], user_id=0)
    RESULTS.append((question, result))

    print(
        f"\n{result['total_tokens']:>6} total | "
        f"{result['prompt_tokens']:>6} prompt | "
        f"{result['completion_tokens']:>5} reply | "
        f"{result['finish_reason']:<6} | {question[:50]}"
    )
    # Show the full reply so you can read it when you run with -s.
    print(f"Reply:\n{result['answer']}\n")

    assert result["answer"].strip(), "The model returned an empty reply."
    assert result["finish_reason"] != "length", (
        "The reply was cut off at the output limit (800 tokens)."
    )
    assert result["total_tokens"] > 0, "No token usage was reported."
    assert result["total_tokens"] <= MAX_TOKENS_PER_ANSWER, (
        f"{result['total_tokens']} tokens is more than the {MAX_TOKENS_PER_ANSWER} limit."
    )


@pytest.mark.skipif(not QUESTIONS, reason="tests/questions.json is empty")
def test_zz_summary():
    # Named "zz" so pytest runs it after the per-question tests.
    if not RESULTS:
        pytest.skip("No questions were measured.")
    count = len(RESULTS)
    total = sum(r["total_tokens"] for _, r in RESULTS)
    prompt = sum(r["prompt_tokens"] for _, r in RESULTS)
    reply = sum(r["completion_tokens"] for _, r in RESULTS)
    cut_off = [q for q, r in RESULTS if r["finish_reason"] == "length"]
    most_q, most_r = max(RESULTS, key=lambda item: item[1]["total_tokens"])
    print("\n" + "-" * 60)
    print(f"Questions measured:    {count}")
    print(f"Total tokens:          {total}")
    print(f"Average per question:  {total / count:.0f}")
    print(f"Average prompt tokens: {prompt / count:.0f} (system prompt, glossary, history, question)")
    print(f"Average reply tokens:  {reply / count:.0f}")
    print(f"Highest:               {most_r['total_tokens']} ({most_q[:50]})")
    print(f"Cut off at limit:      {len(cut_off)}")
    for q in cut_off:
        print(f"  - {q[:60]}")
