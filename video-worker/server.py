"""On-demand stable-diffusion.cpp (sd-cli) video generation sidecar."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

MODELS_DIR = Path(os.getenv("VIDEO_MODELS_DIR", "/models/video"))
OUTPUT_DIR = Path(os.getenv("VIDEO_OUTPUT_DIR", "/videos"))
SD_CLI_BIN = os.getenv("SD_CLI_BIN", "/usr/local/bin/sd-cli")
DEFAULT_THREADS = max(1, int(os.getenv("VIDEO_THREADS", "4")))

DIFFUSION_MODEL = MODELS_DIR / os.getenv(
    "VIDEO_DIFFUSION_MODEL", "Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf"
)
T5XXL_MODEL = MODELS_DIR / os.getenv(
    "VIDEO_T5XXL_MODEL", "umt5-xxl-encoder-Q4_K_M.gguf"
)
VAE_MODEL = MODELS_DIR / os.getenv("VIDEO_VAE_MODEL", "wan_2.1_vae.safetensors")


class VideoGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: str = Field(
        default="blurry, distorted, low quality, static, watermark",
        max_length=1000,
    )
    width: int = Field(default=512, ge=128, le=1280)
    height: int = Field(default=320, ge=128, le=720)
    frames: int = Field(default=17, ge=5, le=81)
    steps: int = Field(default=15, ge=1, le=50)
    cfg_scale: float = Field(default=6.0, ge=1.0, le=20.0)
    sampling_method: str = Field(default="euler")
    fps: int = Field(default=16, ge=1, le=60)
    threads: int = Field(default=DEFAULT_THREADS, ge=1, le=32)
    seed: int = Field(default=-1)

    @field_validator("width", "height")
    @classmethod
    def must_be_multiple_of_16(cls, v: int) -> int:
        if v % 16 != 0:
            raise ValueError("width and height must be multiples of 16")
        return v

    @field_validator("frames")
    @classmethod
    def must_follow_wan_cadence(cls, v: int) -> int:
        if (v - 1) % 4 != 0:
            raise ValueError("frames must follow 4n + 1 (e.g., 17, 33, 49)")
        return v


@dataclass
class VideoJob:
    job_id: str
    request: VideoGenerateRequest
    status: str = "queued"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started_at: str | None = None
    completed_at: str | None = None
    elapsed_seconds: float | None = None
    output_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model": "wan2.1-t2v-1.3b",
            "status": self.status,
            "prompt": self.request.prompt,
            "width": self.request.width,
            "height": self.request.height,
            "frames": self.request.frames,
            "steps": self.request.steps,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
        }


jobs: dict[str, VideoJob] = {}
job_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
worker_task: asyncio.Task[None] | None = None
active_job_id: str | None = None


def _missing_models() -> list[str]:
    required = [DIFFUSION_MODEL, T5XXL_MODEL, VAE_MODEL]
    return [p.name for p in required if not p.is_file()]


async def _run_sd_cli(job: VideoJob) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / f"{job.job_id}.mp4"
    req = job.request

    cmd = [
        SD_CLI_BIN,
        "-M",
        "vid_gen",
        "--diffusion-model",
        str(DIFFUSION_MODEL),
        "--t5xxl",
        str(T5XXL_MODEL),
        "--vae",
        str(VAE_MODEL),
        "-p",
        req.prompt,
        "-n",
        req.negative_prompt,
        "-W",
        str(req.width),
        "-H",
        str(req.height),
        "--video-frames",
        str(req.frames),
        "--fps",
        str(req.fps),
        "--steps",
        str(req.steps),
        "--cfg-scale",
        str(req.cfg_scale),
        "--sampling-method",
        req.sampling_method,
        "--threads",
        str(req.threads),
        "--seed",
        str(req.seed),
        "--fa",
        "--vae-tiling",
        "-o",
        str(out_file),
    ]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    if proc.returncode != 0:
        tail = (stdout or b"").decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"sd-cli exited with code {proc.returncode}: {tail}")
    if not out_file.is_file():
        raise RuntimeError("sd-cli completed without producing output video")
    job.output_path = str(out_file)


async def _worker_loop() -> None:
    global active_job_id
    while True:
        job_id = await job_queue.get()
        job = jobs.get(job_id)
        if job is None:
            job_queue.task_done()
            continue

        active_job_id = job_id
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()
        try:
            missing = _missing_models()
            if missing:
                raise RuntimeError(f"Missing video model files: {', '.join(missing)}")
            await _run_sd_cli(job)
            job.status = "completed"
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.elapsed_seconds = round(time.monotonic() - t0, 2)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            active_job_id = None
            job_queue.task_done()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global worker_task
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    worker_task = asyncio.create_task(_worker_loop(), name="video-worker")
    try:
        yield
    finally:
        if worker_task is not None:
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="CortexLoom Video Generation Worker", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    missing = _missing_models()
    cli_ok = Path(SD_CLI_BIN).is_file() or shutil.which(SD_CLI_BIN) is not None
    status = "ok" if (cli_ok and not missing) else "degraded"
    return {
        "status": status,
        "cli_available": cli_ok,
        "missing_models": missing,
        "busy": active_job_id is not None,
        "active_job_id": active_job_id,
        "queue_depth": job_queue.qsize(),
    }


@app.post("/generate", status_code=202)
async def generate_video(req: VideoGenerateRequest) -> dict[str, Any]:
    missing = _missing_models()
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Video models missing in {MODELS_DIR}: {', '.join(missing)}",
        )
    job_id = f"vid_{uuid.uuid4().hex[:12]}"
    job = VideoJob(job_id=job_id, request=req)
    jobs[job_id] = job
    try:
        job_queue.put_nowait(job_id)
    except asyncio.QueueFull as exc:
        jobs.pop(job_id, None)
        raise HTTPException(status_code=429, detail="Video generation queue is full") from exc
    return job.to_dict()


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown video job '{job_id}'")
    return job.to_dict()


@app.get("/jobs/{job_id}/video")
async def download_video(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown video job '{job_id}'")
    if job.status != "completed" or not job.output_path:
        raise HTTPException(
            status_code=409,
            detail=f"Video job '{job_id}' is '{job.status}', not completed",
        )
    path = Path(job.output_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Generated video file not found")
    return FileResponse(path=path, media_type="video/mp4", filename=f"{job_id}.mp4")
