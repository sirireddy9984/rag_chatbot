"""Tests the ask -> tool -> answer loop with a fake model, so Ollama is not needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag


class FakeResponse:
    def __init__(self, message):
        self.message = message

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": self.message}


def tool_call(arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": arguments}}]}


def fake_model(monkeypatch, replies):
    replies = iter(replies)
    monkeypatch.setattr(rag.requests, "post", lambda *a, **k: FakeResponse(next(replies)))


def test_uses_calculator_then_answers(monkeypatch):
    fake_model(monkeypatch, [tool_call({"expression": "2 + 3"}), {"role": "assistant", "content": "5"}])
    result = rag.ask_with_tools("What is 2 + 3?", ["text"])
    assert result["answer"] == "5"
    assert result["steps"][0]["result"] == "5"


def test_ignores_calculator_call_without_numbers(monkeypatch):
    fake_model(monkeypatch, [tool_call({"expression": "Priya"})])
    monkeypatch.setattr(rag, "ask_ollama", lambda q, c: "Priya")
    assert rag.ask_with_tools("Who is the manager?", ["text"]) == {"answer": "Priya", "steps": []}


def test_stops_after_max_steps(monkeypatch):
    fake_model(monkeypatch, [tool_call({"expression": "1 + 1"})] * rag.MAX_STEPS)
    result = rag.ask_with_tools("Loop?", ["text"])
    assert "could not finish" in result["answer"]
    assert len(result["steps"]) == rag.MAX_STEPS
