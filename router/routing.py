"""Request-based intent detection and model/agent selection for model='auto'."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

# pyrefly: ignore[missing-import]
import httpx

from config import RouterConfig
from memory.tokens import flatten_message_content

_VIDEO_PATTERN = re.compile(
    r"\b(?:"
    r"(?:generate|create|make|render|produce)\s+(?:a\s+|an\s+|me\s+a\s+)?(?:short\s+)?(?:ai\s+)?(?:video|clip|animation|mp4)"
    r"|text[\s-]+to[\s-]+video"
    r"|t2v"
    r"|wan\s*2\.1"
    r")\b",
    re.IGNORECASE,
)

_SQL_PATTERN = re.compile(
    r"\b(?:sql|postgres(?:ql)?|sqlite|mysql|select\s+.+\s+from|join\s+table|create\s+table|pgvector)\b",
    re.IGNORECASE,
)

_REVIEW_PATTERN = re.compile(
    r"\b(?:code\s+review|review\s+(?:this|my)\s+code|find\s+bugs|security\s+(?:audit|review|issues))\b",
    re.IGNORECASE,
)

_JSON_PATTERN = re.compile(
    r"\b(?:extract\s+json|return\s+(?:only\s+)?valid\s+json|convert\s+to\s+json|json\s+schema)\b",
    re.IGNORECASE,
)

_CODE_PATTERN = re.compile(
    r"\b(?:write\s+(?:a\s+)?(?:python|rust|go|js|typescript|bash|function|script|class|api)|debug\s+this|refactor\s+this|fix\s+(?:this|the)\s+code|```)\b",
    re.IGNORECASE,
)

_TRANSLATE_PATTERN = re.compile(
    r"\b(?:translate\s+(?:this|the\s+following)|how\s+do\s+you\s+say)\b",
    re.IGNORECASE,
)

_SUMMARY_PATTERN = re.compile(
    r"\b(?:summarize|tl;dr|bullet[\s-]+point\s+summary)\b",
    re.IGNORECASE,
)

_AUDIO_PATTERN = re.compile(
    r"\b(?:"
    r"(?:text[\s-]+to[\s-]+speech|tts|read\s+(?:this\s+)?aloud|speak\s+(?:this|aloud)|synthesize\s+speech)"
    r"|(?:transcribe\s+(?:this\s+)?audio|speech[\s-]+to[\s-]+text|asr)"
    r")\b",
    re.IGNORECASE,
)

_CLASSIFIER_SYSTEM_PROMPT = (
    "Classify the user request into exactly one label from: "
    "video, code, sql, json, review, summary, translate, chat. "
    "Reply with only the single lowercase label."
)

_LABEL_TO_TARGET = {
    "video": "wan2.1-t2v-1.3b",
    "code": "coder",
    "sql": "sql-assistant",
    "json": "json-extractor",
    "review": "code-reviewer",
    "summary": "summarizer",
    "translate": "translator",
    "chat": "general-assistant",
}


@dataclass(frozen=True)
class RouteDecision:
    target_id: str
    modality: str  # "video" | "chat"
    reason: str


def _has_audio_input(payload: dict[str, Any]) -> bool:
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"input_audio", "audio"}:
                    return True
    return False


def _extract_latest_user_prompt(payload: dict[str, Any]) -> str:
    messages = payload.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            text = flatten_message_content(msg.get("content")).strip()
            if text:
                return text
    return ""


def _pick_available(
    config: RouterConfig,
    preferred: str,
    allowed_models: list[str] | None,
) -> str:
    if preferred in config.models or preferred in config.agents:
        if not allowed_models or preferred in allowed_models:
            return preferred
    if not allowed_models or config.default_model in allowed_models:
        return config.default_model
    return allowed_models[0]


async def _classify_with_llm(
    config: RouterConfig,
    client: httpx.AsyncClient,
    user_text: str,
) -> str | None:
    backend_url = config.models.get(config.summary_model_id)
    if not backend_url or not user_text:
        return None
    try:
        resp = await client.post(
            f"{backend_url}/v1/chat/completions",
            json={
                "model": config.summary_model_id,
                "messages": [
                    {"role": "system", "content": _CLASSIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text[:600]},
                ],
                "temperature": 0.0,
                "max_tokens": 8,
            },
            timeout=5.0,
        )
        if resp.status_code != 200:
            return None
        choices = resp.json().get("choices") or []
        raw = ((choices[0].get("message") or {}).get("content", "") if choices else "").strip().lower()
        label = raw.split()[0].strip(".,:;!?") if raw else ""
        return _LABEL_TO_TARGET.get(label)
    except Exception:
        return None


async def select_target_for_request(
    config: RouterConfig,
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    allowed_models: list[str] | None = None,
) -> RouteDecision:
    """Select the best model or virtual agent based on the user's latest prompt."""
    user_text = _extract_latest_user_prompt(payload)

    if _VIDEO_PATTERN.search(user_text):
        video_id = config.default_video_model
        if video_id in config.models and (not allowed_models or video_id in allowed_models):
            return RouteDecision(target_id=video_id, modality="video", reason="rule:video")

    if _has_audio_input(payload) or _AUDIO_PATTERN.search(user_text):
        audio_id = config.default_audio_model
        if audio_id in config.models and (not allowed_models or audio_id in allowed_models):
            return RouteDecision(target_id=audio_id, modality="chat", reason="rule:audio")

    if payload.get("tools"):
        chosen = _pick_available(config, "qwen2.5-1.5b", allowed_models)
        return RouteDecision(target_id=chosen, modality="chat", reason="rule:tools")

    rule_checks = (
        (_REVIEW_PATTERN, "code-reviewer", "rule:review"),
        (_SQL_PATTERN, "sql-assistant", "rule:sql"),
        (_JSON_PATTERN, "json-extractor", "rule:json"),
        (_CODE_PATTERN, "coder", "rule:code"),
        (_TRANSLATE_PATTERN, "translator", "rule:translate"),
        (_SUMMARY_PATTERN, "summarizer", "rule:summary"),
    )
    for pattern, candidate, reason in rule_checks:
        if pattern.search(user_text):
            chosen = _pick_available(config, candidate, allowed_models)
            return RouteDecision(target_id=chosen, modality="chat", reason=reason)

    if config.auto_route_classifier and user_text:
        classified = await _classify_with_llm(config, client, user_text)
        if classified:
            if classified in config.video_models and (
                not allowed_models or classified in allowed_models
            ):
                return RouteDecision(target_id=classified, modality="video", reason="llm:video")
            chosen = _pick_available(config, classified, allowed_models)
            return RouteDecision(target_id=chosen, modality="chat", reason="llm:classifier")

    fallback = _pick_available(config, "general-assistant", allowed_models)
    return RouteDecision(target_id=fallback, modality="chat", reason="default")
