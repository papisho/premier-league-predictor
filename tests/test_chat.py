"""Ask AI grounding and external-mode detection (no live provider calls)."""
from __future__ import annotations

import pandas as pd
import pytest

from plpred.chat import (
    CLAUDE_MODEL,
    GPT_CHAT_MODEL,
    GPT_WEB_MODEL,
    GEMINI_MODEL,
    build_model_context,
    chat_completion,
    search_web,
    wants_external,
)


def test_wants_external_phrase():
    assert wants_external("use external: who is injured?") is True
    assert wants_external("Use External please") is True
    assert wants_external("what is our Smart hit rate?") is False
    assert wants_external("normal question", toggle=True) is True


def test_build_model_context_from_log_only():
    log = pd.DataFrame([
        {
            "kickoff": pd.Timestamp("2026-12-05"),
            "gameweek": 14,
            "home": "Chelsea",
            "away": "Liverpool",
            "pick": "A",
            "result": "H",
            "correct": 0,
            "rps": 0.3,
            "best_label": "Liverpool or draw",
            "best_correct": 0,
            "goals_pick": "Over 2.5 goals",
            "goals_correct": 1,
            "btts_pick": "BTTS yes",
            "btts_correct": 0,
            "smart_label": "Liverpool win",
            "smart_side": "A",
            "smart_correct": 0,
        },
        {
            "kickoff": pd.Timestamp("2026-12-13"),
            "gameweek": 15,
            "home": "Arsenal",
            "away": "Bournemouth",
            "pick": "H",
            "result": pd.NA,
            "correct": pd.NA,
            "p_h": 0.5,
            "best_label": "Arsenal or draw",
            "goals_pick": "Over 1.5 goals",
            "btts_pick": "BTTS yes",
            "smart_label": pd.NA,
            "smart_side": pd.NA,
        },
    ])
    ctx = build_model_context(log)
    assert "MODEL_CONTEXT" in ctx
    assert "1X2 pick accuracy" in ctx
    assert "Smart market" in ctx
    assert "Chelsea vs Liverpool" in ctx
    assert "Arsenal vs Bournemouth" in ctx
    assert "Upcoming" in ctx


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200, text: str = ""):
        self._payload = payload
        self.status_code = status
        self.text = text or ""

    def json(self):
        return self._payload


class _FakeClient:
    posts: list[dict] = []

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, headers=None, json=None):
        _FakeClient.posts.append({"url": url, "headers": headers or {}, "json": json or {}})
        return _FakeClient.response


@pytest.fixture
def fake_http(monkeypatch):
    _FakeClient.posts = []
    _FakeClient.response = _FakeResponse({})
    monkeypatch.setattr("plpred.chat.httpx.Client", _FakeClient)
    return _FakeClient


def test_model_only_claude_uses_current_model(fake_http):
    fake_http.response = _FakeResponse({"content": [{"type": "text", "text": "from the log"}]})
    reply = chat_completion(
        "Claude",
        "sk-ant-test",
        [{"role": "user", "content": "hit rate?"}],
        model_context="MODEL_CONTEXT: n=1",
    )
    assert reply == "from the log"
    sent = fake_http.posts[-1]
    assert sent["url"].endswith("/v1/messages")
    assert sent["json"]["model"] == CLAUDE_MODEL
    assert "tools" not in sent["json"]
    assert "duckduckgo" not in sent["url"]


def test_model_only_gpt_uses_chat_completions(fake_http):
    fake_http.response = _FakeResponse({"choices": [{"message": {"content": "log only"}}]})
    chat_completion("GPT", "sk-test", [{"role": "user", "content": "hi"}], model_context="MODEL_CONTEXT")
    sent = fake_http.posts[-1]
    assert sent["url"].endswith("/v1/chat/completions")
    assert sent["json"]["model"] == GPT_CHAT_MODEL
    assert "tools" not in sent["json"]


def test_search_web_openai_requires_native_tool(fake_http):
    fake_http.response = _FakeResponse({
        "output": [
            {"type": "web_search_call", "status": "completed"},
            {
                "type": "message",
                "content": [{
                    "type": "output_text",
                    "text": "Tottenham named a strong side.",
                    "annotations": [{
                        "type": "url_citation",
                        "url": "https://example.com/spurs",
                        "title": "BBC Sport",
                        "start_index": 0,
                        "end_index": 0,
                    }],
                }],
            },
        ]
    })
    text, sources = search_web("GPT", "sk-test", "what's the spurs lineup?")
    sent = fake_http.posts[-1]
    assert sent["url"].endswith("/v1/responses")
    assert "duckduckgo" not in sent["url"]
    assert sent["json"]["model"] == GPT_WEB_MODEL
    assert sent["json"]["tools"] == [{"type": "web_search"}]
    assert sent["json"]["tool_choice"] == "required"
    assert "Premier League" in sent["json"]["instructions"]
    assert "Tottenham" in text
    assert sources == [{"url": "https://example.com/spurs", "title": "BBC Sport"}]


def test_search_web_claude_tool_and_model(fake_http):
    fake_http.response = _FakeResponse({
        "content": [
            {"type": "web_search_tool_result", "content": [{"type": "web_search_result", "url": "https://bbc.co.uk"}]},
            {
                "type": "text",
                "text": "Arsenal are favourites.",
                "citations": [{
                    "type": "web_search_result_location",
                    "url": "https://www.bbc.co.uk/sport",
                    "title": "BBC",
                }],
            },
        ]
    })
    text, sources = search_web("Claude", "sk-ant-test", "consensus on today's match?")
    sent = fake_http.posts[-1]
    assert sent["json"]["model"] == CLAUDE_MODEL
    assert sent["json"]["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
    assert "Arsenal" in text
    assert sources[0]["url"] == "https://www.bbc.co.uk/sport"


def test_search_web_gemini_google_search_tool(fake_http):
    fake_http.response = _FakeResponse({
        "candidates": [{
            "content": {"parts": [{"text": "Hull host Spurs tonight."}]},
            "groundingMetadata": {
                "webSearchQueries": ["Hull Tottenham lineup"],
                "groundingChunks": [{"web": {"uri": "https://example.com/hull", "title": "Sky"}}],
                "groundingSupports": [{
                    "segment": {"endIndex": len("Hull host Spurs tonight.".encode("utf-8"))},
                    "groundingChunkIndices": [0],
                }],
            },
        }]
    })
    text, sources = search_web("Gemini", "gem-test", "hull lineup")
    sent = fake_http.posts[-1]
    assert sent["url"].endswith(f"{GEMINI_MODEL}:generateContent")
    assert "key=" not in sent["url"]
    assert sent["json"]["tools"] == [{"google_search": {}}]
    assert sources[0]["title"] == "Sky"
    assert "[1]" in text


def test_search_web_http_error_mentions_permissions(fake_http):
    fake_http.response = _FakeResponse({}, status=404, text='{"error":"model not found"}')
    with pytest.raises(ValueError, match="Open-web search is unavailable"):
        search_web("Claude", "sk-ant-test", "lineup?")
