Two-Way Local Voice Chat on 8 GB RAM (llama.cpp)


1. Overview

This guide documents how to run low-memory, two-way (speech-in, speech-out) voice chat on a host with 8 GB of total system RAM. Because the operating system and browser typically consume 2.5–4 GB, total AI memory usage should stay under ~3 GB to avoid disk swapping and audio stuttering.
The primary deployment uses LiquidAI/LFM3-Audio-2B-GGUF at Q4_K_M quantization inside a single llama.cpp server process. A modular multi-stage alternative is included for setups requiring extra languages or custom voices.

2. System Requirements & Memory Budget

• System RAM: 8 GB total (~4–5.5 GB available after OS and browser overhead)
• Runtime: llama.cpp v0.8.0 or newer (includes the /v1/realtime WebSocket endpoint for live two-way voice chat)
• Primary Model Footprint (Q4_K_M): ~1.4 GB combined on disk (1.10 GB language/audio backbone plus ~0.30 GB Q8_0 audio projector mmproj)
• Optional Higher-Fidelity Footprint (Q8_0): ~2.15–2.4 GB total on disk (suitable when baseline OS usage is near 2 GB)
• Context Cap: 4096 tokens (-c 4096) instead of the 32K maximum to bound KV-cache memory
• Concurrency: 1 active voice session at a time

3. Primary Deployment: All-in-One (LFM3-Audio-2B)

Passing -hf instructs llama.cpp to download both the main GGUF weights and the matching mmproj audio projector automatically.

Step 1: Install llama.cpp (macOS / Linux)

bash
curl -LsSf install.sh | sh
Use code with caution.
(Run the official llama.cpp installer script from llama.app.)

Step 2: Launch the Local Voice Server

bash
llama serve -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M -c 4096 --temp 0 --port 8080
Use code with caution.

Step 3: Connect a Client

1. Open localhost on port 8080 in a web browser for interactive voice chat, or attach a custom client to the server's /v1/realtime WebSocket endpoint.
2. Close unused browser tabs before starting a session to preserve free RAM.

Runtime Parameters & Supported Languages


Parameter / Setting	Value	Purpose
-hf
	LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M	Loads backbone and matching mmproj audio projector
-c
	4096	Caps context window to protect 8 GB RAM
--temp
	0	Uses greedy decoding for text tokens
--port
	8080	Exposes the web UI and /v1/realtime endpoint
Audio sampling defaults
	temperature 1.0, top_k 128, repetition penalty 1.1	Built-in defaults for generated speech
Supported languages
	English, French, Spanish, Japanese	Languages covered natively by LFM3-Audio-2B


4. Alternative Architecture: Modular Pipeline

Use a chained pipeline when you need languages outside LFM3-Audio-2B or want a specific TTS voice model.

Stage	Model	Approximate Footprint	Function
VAD
	Silero-VAD-v5	310K parameters	Segments microphone input into utterances so STT stays idle during silence
STT
	Whisper-Tiny (or Whisper-Small)	37.8M parameters (or ~182 MB)	Transcribes detected speech segments into text
LLM
	Qwen2.5-3B-GGUF (Q4_K_M)	1.93 GB file	Generates conversational responses at -c 4096
TTS
	Kokoro-82M (or Tiny-Voca 4.5M)	82M parameters (or ~18 MB)	Synthesizes streamed response sentences on CPU


Operational Trade-Offs

• Extra memory overhead: Running separate processes adds roughly 0.5–1 GB above raw model weights.
• Turn-taking latency: Passing audio and text across four stages introduces slightly higher reply delay than the single-process LFM3-Audio-2B server.

5. Troubleshooting on 8 GB Hosts

• Audio crackles or stalled turns: Verify the server was started with -c 4096 (not 32K), confirm only one conversation is active, and close background browser tabs or heavy desktop apps.
• High memory usage on Q8_0: Switch back to LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M to reclaim roughly 0.75–1.0 GB of weight memory.
• Missing /v1/realtime endpoint: Confirm your installed llama.cpp binary is v0.8.0 or newer.