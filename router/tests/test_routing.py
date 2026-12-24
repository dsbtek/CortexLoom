"""Tests for request-based model selection (model='auto') and video generation endpoints."""

from __future__ import annotations

import json

import httpx
import pytest
from asgi_lifespan import LifespanManager

from config import RouterConfig
from routing import select_target_for_request
from tests.conftest import build_test_app


def _make_config() -> RouterConfig:
    return RouterConfig(
        default_model="llama-3.2-1b",
        models={
            "llama-3.2-1b": "http://llama-3.2-1b:8080",
            "qwen2.5-1.5b": "http://qwen2.5-1.5b:8080",
            "all-minilm-l6-v2": "http://all-minilm-l6-v2:8080",
            "wan2.1-t2v-1.3b": "http://video-gen:8080",
        },
        embedding_models={"all-minilm-l6-v2"},
        video_models={"wan2.1-t2v-1.3b"},
        agents={
            "coder": {"backend": "qwen2.5-1.5b"},
            "code-reviewer": {"backend": "qwen2.5-1.5b"},
            "sql-assistant": {"backend": "qwen2.5-1.5b"},
            "json-extractor": {"backend": "qwen2.5-1.5b"},
            "summarizer": {"backend": "llama-3.2-1b"},
            "translator": {"backend": "llama-3.2-1b"},
            "general-assistant": {"backend": "llama-3.2-1b"},
        },
        database_url="",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "expected_target", "expected_modality"),
    [
        ("Generate a short video of ocean waves crashing at sunset", "wan2.1-t2v-1.3b", "video"),
        ("Write a Python function to merge two sorted lists", "coder", "chat"),
        ("Write a PostgreSQL query with pgvector cosine distance", "sql-assistant", "chat"),
        ("Extract JSON from this invoice text", "json-extractor", "chat"),
        ("Review this code for security issues", "code-reviewer", "chat"),
        ("Summarize the following meeting notes", "summarizer", "chat"),
        ("Translate this paragraph into French", "translator", "chat"),
        ("What is the capital of Japan?", "general-assistant", "chat"),
    ],
)
async def test_select_target_for_request_rules(prompt: str, expected_target: str, expected_modality: str):
    cfg = _make_config()
    async with httpx.AsyncClient() as client:
        decision = await select_target_for_request(
            cfg,
            client,
            {"model": "auto", "messages": [{"role": "user", "content": prompt}]},
        )
    assert decision.target_id == expected_target
    assert decision.modality == expected_modality


@pytest.mark.asyncio
async def test_auto_route_chat_sets_header():
    app, _ = build_test_app(auth_mode="dev")
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Write a Python function to reverse a string"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-routed-model"] == "coder"
            assert resp.headers["x-route-reason"] == "rule:code"


@pytest.mark.asyncio
async def test_video_generation_endpoint_and_auto_route():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "video-gen":
            if request.url.path == "/generate":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    202,
                    json={"job_id": "vid_test123", "status": "queued", "prompt": body["prompt"]},
                )
            if request.url.path == "/jobs/vid_test123":
                return httpx.Response(200, json={"job_id": "vid_test123", "status": "completed"})
            if request.url.path == "/jobs/vid_test123/video":
                return httpx.Response(200, content=b"FAKE_MP4_BYTES", headers={"content-type": "video/mp4"})
        return httpx.Response(404)

    app, _ = build_test_app(auth_mode="dev")
    app.state  # ensure FastAPI instance
    async with LifespanManager(app):
        app.state.config.models["wan2.1-t2v-1.3b"] = "http://video-gen:8080"
        app.state.config.video_models.add("wan2.1-t2v-1.3b")
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
            r_chat = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Create a video of a cat walking in snow"}],
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.headers["x-routed-model"] == "wan2.1-t2v-1.3b"
            assert r_chat.json()["video_job"]["job_id"] == "vid_test123"

            r_status = await client.get("/v1/videos/vid_test123")
            assert r_status.status_code == 200
            assert r_status.json()["status"] == "completed"

            r_content = await client.get("/v1/videos/vid_test123/content")
            assert r_content.status_code == 200
            assert r_content.content == b"FAKE_MP4_BYTES"
