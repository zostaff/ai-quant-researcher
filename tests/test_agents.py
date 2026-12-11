"""Tests for agent JSON parsing and the memory store.

We do NOT hit the live Claude API in tests. Instead, we test the parsing
robustness of `extract_first_json` and the SQLite memory store directly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_quant_lab.agents.base import extract_first_json
from ai_quant_lab.agents.hypothesis import _payload_to_hypothesis
from ai_quant_lab.agents.memory import ResearchMemory, TrialRecord


def test_extract_json_from_plain_object():
    payload = extract_first_json('{"a": 1, "b": [1, 2]}')
    assert payload == {"a": 1, "b": [1, 2]}


def test_extract_json_from_fenced_markdown():
    text = 'Here is the result:\n```json\n{"verdict": "pass"}\n```\nOK.'
    payload = extract_first_json(text)
    assert payload == {"verdict": "pass"}


def test_extract_json_from_unfenced_text():
    text = "I think the strategy is:\n{\"hypothesis_id\": \"x\", \"value\": 3.14}\nEnd."
    payload = extract_first_json(text)
    assert payload["hypothesis_id"] == "x"
    assert payload["value"] == pytest.approx(3.14)


def test_extract_json_failure_raises():
    with pytest.raises(ValueError):
        extract_first_json("no json here, just words")


def test_hypothesis_payload_parsing():
    payload = {
        "hypothesis_id": "mom_21",
        "title": "Vanilla momentum",
        "rationale": "Established factor.",
        "spec": {"signal": "21d return", "direction": "long"},
        "expected_sharpe_range": [0.3, 0.8],
        "works_in_regime": "trending",
        "breaks_in_regime": "mean-reverting",
    }
    h = _payload_to_hypothesis(payload)
    assert h.hypothesis_id == "mom_21"
    assert h.expected_sharpe_range == (0.3, 0.8)


def test_memory_record_and_count(tmp_path: Path):
    db = tmp_path / "memory.db"
    with ResearchMemory(db) as memory:
        assert memory.n_trials() == 0
        memory.record(
            TrialRecord(
                hypothesis_id="h1",
                hypothesis_text="title",
                rationale="r",
                code="pass",
                metrics={"sharpe_ratio": 1.0},
                accepted=True,
                n_trials_at_time=0,
                iteration=0,
            )
        )
        assert memory.n_trials() == 1
        survivors = memory.survivors()
        assert len(survivors) == 1
        assert survivors[0].accepted is True


def test_memory_summary_for_prompt_handles_empty(tmp_path: Path):
    db = tmp_path / "memory.db"
    with ResearchMemory(db) as memory:
        assert "no prior trials" in memory.summarize_for_prompt()


def test_model_routing(monkeypatch):
    from ai_quant_lab.config import Settings
    from ai_quant_lab.agents import critic

    monkeypatch.delenv("AI_QUANT_LAB_MODEL", raising=False)
    monkeypatch.delenv("AI_QUANT_LAB_CRITIC_MODEL", raising=False)
    assert Settings().critic_model == "claude-opus-5-5"
    monkeypatch.setenv("AI_QUANT_LAB_MODEL", "custom-model")
    assert Settings().critic_model is None
    monkeypatch.setenv("AI_QUANT_LAB_CRITIC_MODEL", "custom-critic")
    monkeypatch.setattr(critic, "settings", Settings())
    assert critic.CriticAgent().model == "custom-critic"
    assert critic.CriticAgent(model="explicit").model == "explicit"


@pytest.mark.parametrize("model,legacy", [
    ("claude-opus-5-5", False), ("claude-sonnet-5-5", False), ("claude-sonnet-4-6", True)
])
def test_messages_request_with_real_sdk(monkeypatch, model, legacy):
    import json
    import anthropic
    try:
        import httpx2 as httpx  # Anthropic SDK 2.x
    except ImportError:
        import httpx  # Anthropic SDK 0.x/1.x
    from ai_quant_lab.agents import base

    def reply(request):
        body = json.loads(request.content)
        assert body["model"] == model
        assert ("temperature" in body) is legacy
        assert body["max_tokens"] == 450
        return httpx.Response(200, json={
            "id": "test", "model": model, "type": "message", "role": "assistant",
            "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 1},
        })

    sdk = anthropic.Anthropic
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: sdk(http_client=client, **kw))
        monkeypatch.setattr(base.settings, "anthropic_api_key", "test")
        result = base.call_claude("system", [base.AgentMessage("user", "check")],
                                  model=model, max_tokens=450)
    assert result.text == "OK"


def test_feedback_migrates_existing_database(tmp_path):
    import sqlite3
    path = tmp_path / "existing.db"
    with ResearchMemory(path) as memory:
        memory.record(TrialRecord("old", "legacy", "original", "", {}, False))
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE trials DROP COLUMN feedback")
    with ResearchMemory(path) as memory:
        assert memory.history()[0].feedback == ""
        memory.record(TrialRecord("next", "test", "", "", {}, False,
                                  rejection_reason="critic", feedback="No causal mechanism"))
        assert "No causal mechanism" in memory.summarize_for_prompt()
        assert memory.n_trials() == 2
