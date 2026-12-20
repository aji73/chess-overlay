"""Unit tests for the free-tier Gemini move explainer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors

from explainer import (
    DEFAULT_MODEL,
    DisallowedModelError,
    MoveExplainer,
    build_prompt,
    validate_model,
)


SAMPLE_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


class _FakeModels:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None) -> None:
        self.response_text = response_text
        self.exc = exc
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(text=self.response_text)


class _FakeClient:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None) -> None:
        self.models = _FakeModels(response_text=response_text, exc=exc)


def test_strict_model_lock_defaults_and_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert validate_model() == "gemini-3.5-flash-lite"
    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"

    assert validate_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    assert validate_model("gemma-4-27b-it") == "gemma-4-27b-it"

    for forbidden in ("gemini-4-neon", "gemini-2.5-pro", "gemini-3-pro", "gpt-4o"):
        with pytest.raises(DisallowedModelError):
            validate_model(forbidden)

    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-neon")
    with pytest.raises(DisallowedModelError):
        MoveExplainer(api_key="dummy")


def test_prompt_is_ultra_concise_and_constrained() -> None:
    prompt = build_prompt(SAMPLE_FEN, "Qxf7#", ["Qxf7#"])
    assert SAMPLE_FEN in prompt
    assert "Best move: Qxf7#" in prompt
    assert "PV: Qxf7#" in prompt
    assert "Do not invent or suggest alternative moves." in prompt
    assert len(prompt) < 350


def test_explainer_returns_explanation_with_mock_client() -> None:
    client = _FakeClient(
        response_text="Qxf7# delivers immediate checkmate on the vulnerable f7 square. "
        "The bishop on c4 protects the queen, leaving Black's king with no escape."
    )
    explainer = MoveExplainer(api_key="test-key", model="gemini-3.5-flash-lite", client=client)
    res = explainer.explain(SAMPLE_FEN, "Qxf7#", ["Qxf7#"])

    assert res.status == "ok"
    assert res.model == "gemini-3.5-flash-lite"
    assert "checkmate" in res.text.lower()
    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == "gemini-3.5-flash-lite"


def test_explainer_handles_http_429_gracefully() -> None:
    api_err = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}},
    )
    client = _FakeClient(exc=api_err)
    explainer = MoveExplainer(api_key="test-key", model="gemini-3.5-flash-lite", client=client)

    res = explainer.explain(SAMPLE_FEN, "Qxf7#", ["Qxf7#"])
    assert res.status == "rate_limited"
    assert "429" in res.text
    assert "Stockfish" in res.text


def test_explainer_handles_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    explainer = MoveExplainer(api_key="", model="gemma-4-27b-it")
    res = explainer.explain(SAMPLE_FEN, "Qxf7#", ["Qxf7#"])
    assert res.status == "missing_key"
    assert "GEMINI_API_KEY" in res.text
