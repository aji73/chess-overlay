"""Free-tier Gemini natural-language chess move explainer using google-genai."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence, Union

from google import genai
from google.genai import errors, types

DEFAULT_MODEL = "gemini-3.5-flash-lite"
ALLOWED_FREE_MODELS = frozenset(
    {
        "gemini-3.5-flash-lite",
        "gemma-4-27b-it",
    }
)


class DisallowedModelError(ValueError):
    """Raised when a configured Gemini model is outside the strict free-tier allowlist."""


@dataclass(frozen=True)
class ExplanationResult:
    """Result from requesting a plain-English explanation of Stockfish's best move."""

    text: str
    model: str
    status: Literal["ok", "rate_limited", "missing_key", "error"]
    error_detail: Optional[str] = None


def validate_model(model: Optional[str] = None) -> str:
    """Resolve and strictly validate the model against the free-tier allowlist."""
    candidate = (model if model is not None else os.getenv("GEMINI_MODEL", "")).strip()
    if not candidate:
        return DEFAULT_MODEL
    if candidate not in ALLOWED_FREE_MODELS:
        allowed = ", ".join(sorted(ALLOWED_FREE_MODELS))
        raise DisallowedModelError(
            f"Model '{candidate}' is not allowed. "
            f"Strict free-tier lock only permits: {allowed}."
        )
    return candidate


def build_prompt(fen: str, best_move_san: str, pv_san: Union[Sequence[str], str]) -> str:
    """Construct an ultra-concise prompt containing only FEN, best move, and PV."""
    pv_text = pv_san if isinstance(pv_san, str) else " ".join(pv_san)
    return (
        f"FEN: {fen}\n"
        f"Best move: {best_move_san}\n"
        f"PV: {pv_text}\n"
        "Explain in 2-3 short plain-English sentences why this move is best "
        "(mention tactical motifs, threats, or positional ideas). "
        "Do not invent or suggest alternative moves."
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


class MoveExplainer:
    """Explains Stockfish's recommended move using strictly allowlisted free-tier Gemini models."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.model = validate_model(model)
        self._api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def explain(
        self,
        fen: str,
        best_move_san: str,
        pv_san: Union[Sequence[str], str],
    ) -> ExplanationResult:
        """Request a 2-3 sentence explanation with graceful HTTP 429 fallback."""
        if self._client is None and not self._api_key:
            return ExplanationResult(
                text=(
                    "GEMINI_API_KEY is not configured. "
                    "Add a free-tier key in .env to enable move explanations."
                ),
                model=self.model,
                status="missing_key",
            )

        prompt = build_prompt(fen, best_move_san, pv_san)
        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=180,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return ExplanationResult(
                    text="Explanation unavailable for this move.",
                    model=self.model,
                    status="error",
                    error_detail="Empty response text from Gemini API.",
                )
            return ExplanationResult(
                text=text,
                model=self.model,
                status="ok",
            )
        except errors.APIError as exc:
            if _is_rate_limit_error(exc):
                return ExplanationResult(
                    text=(
                        "Free-tier Gemini quota reached (HTTP 429). "
                        "Stockfish's best move and evaluation remain available above."
                    ),
                    model=self.model,
                    status="rate_limited",
                    error_detail=str(exc),
                )
            return ExplanationResult(
                text=f"Gemini API error ({getattr(exc, 'code', 'unknown')}). Stockfish analysis is shown above.",
                model=self.model,
                status="error",
                error_detail=str(exc),
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                return ExplanationResult(
                    text=(
                        "Free-tier Gemini quota reached (HTTP 429). "
                        "Stockfish's best move and evaluation remain available above."
                    ),
                    model=self.model,
                    status="rate_limited",
                    error_detail=str(exc),
                )
            return ExplanationResult(
                text="Could not reach Gemini API. Stockfish analysis is shown above.",
                model=self.model,
                status="error",
                error_detail=str(exc),
            )
