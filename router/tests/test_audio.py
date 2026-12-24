"""Tests for audio routing (LFM3-Audio-2B), /v1/audio/transcriptions, and /v1/audio/speech."""

from __future__ import annotations

import json

import httpx
import pytest
from asgi_lifespan import LifespanManager

from config import RouterConfig
from routing import select_target_for_request
from tests.conftest import build_test_app


def _make_audio_config() -> RouterConfig:
    return RouterConfig(
        default_model="llama-3.2-1b",
        models={
            "llama-3.2-1b": "http://llama-3.2-1b:8080",
            "qwen2.5-1.5b": "http://qwen2.5-1.5b:8080",
            "all-minilm-l6-v2": "http://all-minilm-l6-v2:8080",
            "lfm3-audio-2b": "http://lfm3-audio-2b:8080",
        },
        embedding_models={"all-minilm-l6-v2"},
        audio_models={"lfm3-audio-2b"},
        agents={"general-assistant": {"backend": "llama-3.2-1b"}},
        database_url="",
    )


@pytest.mark.asyncio
async def test_select_target_detects_audio_input_and_prompts():
    cfg = _make_audio_config()
    async with httpx.AsyncClient() as client:
        d_input = await select_target_for_request(
            cfg,
            client,
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<__media__>"},
                            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                        ],
                    }
                ],
            },
        )
        assert d_input.target_id == "lfm3-audio-2b"
        assert d_input.reason == "rule:audio"

        d_tts = await select_target_for_request(
            cfg,
            client,
            {"model": "auto", "messages": [{"role": "user", "content": "Read this aloud: hello"}]},
        )
        assert d_tts.target_id == "lfm3-audio-2b"
        assert d_tts.reason == "rule:audio"


@pytest.mark.asyncio
async def test_audio_transcriptions_and_speech_endpoints():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lfm3-audio-2b":
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "hello world"}}]},
                )
            if request.url.path == "/tts":
                body = json.loads(request.content.decode("utf-8"))
                assert body["input"] == "Hello CortexLoom"
                return httpx.Response(200, content=b"RIFF_WAV_BYTES", headers={"content-type": "audio/wav"})
        return httpx.Response(404)

    app, _ = build_test_app(auth_mode="dev")
    async with LifespanManager(app):
        app.state.config.models["lfm3-audio-2b"] = "http://lfm3-audio-2b:8080"
        app.state.config.audio_models.add("lfm3-audio-2b")
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
            r_stt = await client.post(
                "/v1/audio/transcriptions",
                files={"file": ("sample.wav", b"FAKE_WAV", "audio/wav")},
                data={"model": "lfm3-audio-2b", "language": "English"},
            )
            assert r_stt.status_code == 200
            assert r_stt.json() == {"text": "hello world"}

            r_tts = await client.post(
                "/v1/audio/speech",
                json={"model": "lfm3-audio-2b", "input": "Hello CortexLoom"},
            )
            assert r_tts.status_code == 200
            assert r_tts.content == b"RIFF_WAV_BYTES"
