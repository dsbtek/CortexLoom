# Speech-to-Text (STT), Text-to-Speech (TTS) & Two-Way Voice Chat (`LFM3-Audio-2B`)

This guide covers running **LiquidAI/LFM3-Audio-2B-GGUF** (`Q4_K_M`) for Speech-to-Text (ASR), Text-to-Speech (TTS), and live two-way voice chat—both integrated into **CortexLoom** (`--profile audio`) and as a standalone `llama.cpp` server on **8 GB RAM** hosts.

---

## 1. Overview & Memory Budget

- **Primary Model**: `LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M` (~1.4 GB combined on disk: ~1.10 GB language/audio backbone + ~0.30 GB `Q8_0` audio projector `mmproj`)
- **Optional Higher-Fidelity (`Q8_0`)**: ~2.15–2.4 GB total on disk (suitable when baseline OS usage is near 2 GB)
- **Runtime**: `llama.cpp` v0.8.0+ (`ghcr.io/ggml-org/llama.cpp:server` or `llama serve`), which provides `/v1/realtime` WebSocket and `/tts`
- **Context Cap**: `4096` tokens (`-c 4096`) instead of the 32K maximum to bound KV-cache memory
- **System RAM**:
  - **8 GB standalone host**: ~4–5.5 GB free after OS/browser overhead; keeping total AI usage under ~3 GB avoids disk swapping and audio stuttering.
  - **16 GB CortexLoom host**: Fits comfortably alongside `llama-3.2-1b`, `qwen2.5-1.5b`, and `all-minilm-l6-v2` (~3.6–4.3 GiB combined).
- **Concurrency**: 1 active voice session at a time on CPU.

---

## 2. Integrated CortexLoom Setup (Recommended)

### 2.1 Download / Cache Audio Models into `./models/audio/`

Audio models are cached under `./models/audio/` inside the same `./models` directory used by all CortexLoom services:

```bash
chmod +x scripts/download-models.sh
./scripts/download-models.sh --with-audio
# Or download only audio models:
./scripts/download-models.sh --audio-only
```

> [!NOTE]
> If `hf` / `huggingface-cli` is not installed locally, `lfm3-audio-2b` automatically downloads and caches `LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M` (plus its matching `mmproj`) into `./models/audio/` on first startup via `LLAMA_CACHE=/models/audio`.

### 2.2 Start CortexLoom with the `audio` Profile

```bash
docker compose --profile audio up -d --build
# Or run both audio and video profiles together:
docker compose --profile audio --profile video up -d --build
```

Verify health and registered models:

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/v1/models
```

### 2.3 Router Audio Endpoints

#### Speech-to-Text (`POST /v1/audio/transcriptions`)

```bash
curl -s -X POST http://localhost:8080/v1/audio/transcriptions \
  -F "file=@speech.wav" \
  -F "model=lfm3-audio-2b" \
  -F "language=English"
```

#### Text-to-Speech (`POST /v1/audio/speech`)

```bash
curl -s -X POST http://localhost:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm3-audio-2b",
    "input": "Hello from CortexLoom local speech synthesis."
  }' \
  --output speech.wav
```

#### Live Two-Way Voice (`WebSocket /v1/realtime`)

Connect any OpenAI-compatible realtime WebSocket client to:

```text
ws://localhost:8080/v1/realtime?model=lfm3-audio-2b
```

#### Auto-Routing (`model: "auto"`)

Requests to `POST /v1/chat/completions` with `"model": "auto"` automatically route to `lfm3-audio-2b` (`X-Routed-Model: lfm3-audio-2b`, `X-Route-Reason: rule:audio`) when messages include an `input_audio` content part or explicit TTS/ASR instructions.

---

## 3. Standalone Deployment on 8 GB RAM (`llama.cpp`)

If you are running a minimal 8 GB host without the full CortexLoom stack, run `llama serve` directly. Passing `-hf` automatically downloads both the main GGUF weights and the matching `mmproj` audio projector.

### Step 1: Install `llama.cpp` (macOS / Linux)

```bash
curl -LsSf https://llama.app/install.sh | sh
```

### Step 2: Launch the Local Voice Server

```bash
llama serve -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M -c 4096 --temp 0 --port 8080
```

### Step 3: Connect a Client

1. Open `http://localhost:8080` in a web browser for interactive voice chat, or attach a custom client to `ws://localhost:8080/v1/realtime`.
2. Close unused browser tabs before starting a session to preserve free RAM.

### Runtime Parameters & Supported Languages

| Parameter / Setting | Value | Purpose |
| --- | --- | --- |
| `-hf` | `LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M` | Loads backbone and matching `mmproj` audio projector |
| `-c` | `4096` | Caps context window to protect 8 GB RAM |
| `--temp` | `0` | Uses greedy decoding for text tokens |
| `--port` | `8080` | Exposes the web UI and `/v1/realtime` endpoint |
| Audio sampling defaults | `temperature 1.0`, `top_k 128`, `repetition_penalty 1.1` | Built-in defaults for generated speech |
| Supported languages | English, French, Spanish, Japanese | Languages covered natively by `LFM3-Audio-2B` |

---

## 4. Alternative Architecture: Modular Pipeline

Use a chained pipeline when you need languages outside `LFM3-Audio-2B` or want a specific TTS voice model:

| Stage | Model | Approximate Footprint | Function |
| --- | --- | --- | --- |
| **VAD** | `Silero-VAD-v5` | 310K parameters | Segments microphone input into utterances so STT stays idle during silence |
| **STT** | `Whisper-Tiny` (or `Whisper-Small`) | 37.8M parameters (or ~182 MB) | Transcribes detected speech segments into text |
| **LLM** | `Qwen2.5-3B-GGUF` (`Q4_K_M`) | 1.93 GB file | Generates conversational responses at `-c 4096` |
| **TTS** | `Kokoro-82M` (or `Tiny-Voca` 4.5M) | 82M parameters (or ~18 MB) | Synthesizes streamed response sentences on CPU |

### Operational Trade-Offs
- **Extra memory overhead**: Running separate processes adds roughly 0.5–1 GB above raw model weights.
- **Turn-taking latency**: Passing audio and text across four stages introduces slightly higher reply delay than the single-process `LFM3-Audio-2B` server.

---

## 5. Troubleshooting

- **Audio crackles or stalled turns**: Verify the server was started with `-c 4096` (not 32K), confirm only one conversation is active, and close background browser tabs or heavy desktop apps.
- **High memory usage on `Q8_0`**: Switch back to `LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M` to reclaim roughly 0.75–1.0 GB of weight memory.
- **Missing `/v1/realtime` endpoint**: Confirm your installed `llama.cpp` binary (or Docker image) is v0.8.0 or newer (`ghcr.io/ggml-org/llama.cpp:server`).
