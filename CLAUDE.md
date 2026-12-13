# Starling

Multi-app monorepo for real-time **ASR** (Voxtral-Mini-4B-Realtime), **TTS** (Voxtral-4B-TTS-2603), **OCR + document understanding** (GLM-OCR + Qwen3-8B extraction; see `apps/ocr-server/CLAUDE.md`) and **multi-speaker "podcast" TTS** (VibeVoice-1.5B; see `apps/podcast-server/CLAUDE.md`). Voxtral TTS runs on **both** speech apps:
- **vllm-server**: Python/vllm-omni reference implementation (production-stable, full HTTP API + chat-template integration).
- **burn-server**: Native Rust/Candle port (Phase 2 — end-to-end pipeline shipped 2026-05-02). FMA + codec architecture validated bit-exact against upstream; AR LLM forward pass validated on real 4B-param weights. Pre-tokenized HTTP API at `/api/tts/synthesize-codes`. Tokenizer/chat-template integration is the gating follow-up.

## Monorepo Structure
```
starling/
  frontend/                          # Shared web UI (served by all apps)
  media/                             # Shared audio files
  models/                            # Shared model weights
    download.sh                      # Universal model downloader (BF16 + Q4)
    cache/bf16/                      # SafeTensors (~9 GB) — vllm-server & burn-server BF16
    cache/q4/                        # GGUF Q4_0 (~2.5 GB) — burn-server Q4 & WASM
    cache/q4/chunks/                 # 64 MB shards for browser ArrayBuffer limit
    cache/tokenizer/                 # Tekken tokenizer (shared)
  scripts/
    benchmark_voxtral.py             # Quality benchmark
  apps/
    vllm-server/                     # App 1: Python/vLLM (BF16, GPU only)
    burn-server/                     # App 2: Rust/Candle+Burn (BF16+Q4, GPU + WASM)
    ocr-server/                      # App 3: Python/FastAPI OCR + extraction (GPU; mock engine without)
    podcast-server/                  # App 4: Python/FastAPI multi-speaker TTS (VibeVoice-1.5B; mock engine without)
```

Additional shared dirs used by ocr-server: `models/cache/ocr/` (GLM-OCR + Qwen3-8B-FP8, via `models/download.sh --ocr-only`), `media/ocr/{doc_id}/` (originals + page rasters), `results/ocr/{run_id}/` (markdown/JSON artifacts + bench CSVs; gitignored), `tools/ocr-bench.py` (bake-off bench).

## Apps

Each app has its own `CLAUDE.md` beside its code: ports, setup, structure, and the implementation notes and traps
paid for in the field. Claude Code loads it when a session first **reads a file** under that folder. A search, a
build or a command there loads nothing, and neither does work in another folder: in those cases open the file
yourself before you change or diagnose anything.

| App | Its file | Open it yourself before |
|---|---|---|
| vllm-server (Python/FastAPI + vLLM, ASR + TTS, port 8090) | `apps/vllm-server/CLAUDE.md` | running or debugging the vLLM path: setup, the ASR notes (context rotation every 200 commits), the TTS notes (the lifecycle, the limits of voice cloning); work on `frontend/js/modules/tts-player.js` or on a Playwright test that reads `window.__ttsPlayerState` (Web Audio and not MSE, and the player's audio fixes) |
| burn-server (Rust/Candle-Native + Burn, port 8091) | `apps/burn-server/CLAUDE.md` | work on `libs/voxtral-core`, `libs/ggml-matmul` (its build prerequisites), `apps/wasm-engine` or `frontend/js/wasm/` (none of them loads it); choosing a backend (candle-native, candle-native-flash, candle-cpu); a benchmark; the native Voxtral-4B-TTS port, its voice-cloning constraint and its golden fixtures, which `apps/vllm-server/scripts/dump_tts_*.py` capture; the Q4 padding workaround; the WASM browser constraints; anything on the Q4 browser path, where Burn/wgpu is broken and is not to be invested in further |
| ocr-server (Python/FastAPI, OCR + structured extraction) | `apps/ocr-server/CLAUDE.md` | starting vLLM for OCR or for extraction under WSL2 on the RTX 5090 (the quirks are encoded in both start scripts, do not debug them again); `models/download.sh --ocr-only`; the glmocr SDK; work on `frontend/js/modules/ocr*.js` (the frontend never polls jobs, and the jobs table resyncs on a WebSocket reconnect) or on `tests/e2e/specs/ocr.spec.ts`; the API contract, which is the stable boundary of a future Rust port |
| podcast-server (Python/FastAPI, multi-speaker "podcast" TTS) | `apps/podcast-server/CLAUDE.md` | setup, the voice prompts, the mock engine, the structure; processing, aligning or publishing its audio anywhere (one pass with no turn timings: do not render per line) |

What podcast-server says about marks and publishing binds work on its audio anywhere in the repository. It stands in `apps/podcast-server/CLAUDE.md`, in the note "Responsible use", with its reasons:**Never add processing aimed at removing or masking a mark.** Every WAV carries an INFO "AI-generated speech" tag. Publishing VibeVoice audio commercially is an owner decision, not a code one.

## Shared Infrastructure

### Model Storage
All apps use `STARLING_MODELS_DIR` (default: `./models/cache/`).
- `models/download.sh` downloads both BF16 and Q4 variants
- vllm-server's `start-vllm.sh` auto-detects shared BF16 weights
- burn-server loads from Q4 or BF16 path directly

### Frontend
Shared `frontend/` served by all apps. Same API contract as parakeet-rs:
- `GET /api/models` — Available models
- `GET /api/modes` — Transcription modes
- `GET /api/media` — Media file listing
- `POST /api/media/upload` — File upload
- `POST /api/sessions` — Create session
- `WS /ws/{session_id}` — Subtitle streaming + WebRTC signaling

### Config
All env vars prefixed `VOXTRAL_` for vllm-server, `BURN_` for burn-server, `OCR_` for ocr-server, `PODCAST_` for podcast-server.
- `VOXTRAL_VLLM_URL` — vLLM WebSocket URL (default: ws://localhost:8001/v1/realtime)
- `VOXTRAL_PORT` — vllm-server port (default: 8090)
- `BURN_PORT` — burn-server port (default: 8091)
- `BURN_BACKEND` — GPU backend: candle-native, cuda, candle, wgpu (default: wgpu)
- `BURN_QUANT` — Quantization: bf16, q4 (default: q4)
- `STARLING_MODELS_DIR` — Shared model cache (default: ./models/cache)
- `TURN_SERVER` — TURN relay server URL
- `TURN_SHARED_SECRET` — COTURN ephemeral credentials shared secret
- `FORCE_RELAY` — Force TURN relay mode (true/false)

## Transcription Modes
- **speedy** — Low-latency, pause-based word confirmation
- **growing_segments** — Word-by-word PARTIAL updates toward FINAL sentences
- **pause_segmented** — Segment audio by pauses, transcribe each chunk once

## Benchmark
```bash
python3 scripts/benchmark_voxtral.py --duration 300
```

## llama.cpp Voxtral Port (WIP)

Local fork at `~/gjovanov/llama.cpp` (issue: ggml-org/llama.cpp#20914).
Adds `LLM_ARCH_VOXTRAL` with encoder RoPE, causal attention, dual-stream summation.

**Status:** Both models load, encoder produces meaningful embeddings with RoPE + causal mask.
Output contains real words from audio but not yet correct transcription.

**Remaining:** ADA-RmsNorm decoder graph (`src/models/voxtral.cpp`) + autoregressive prev_token feedback.

**Build:** `cd ~/gjovanov/llama.cpp/build-cpu && make -j16 llama-mtmd-cli`
**Test:** `llama-mtmd-cli -m /tmp/voxtral-text-f16.gguf --mmproj <mmproj.gguf> --audio <file.wav> -p "Transcribe this audio." -n 256 --no-warmup`

## Related Projects
- [parakeet-rs](https://github.com/gjovanov/parakeet-rs) — Rust ASR server using ONNX (Parakeet TDT, Canary 1B) and whisper.cpp. Shares frontend and API contract.
- [voxtral-mini-realtime-rs](https://github.com/TrevorS/voxtral-mini-realtime-rs) — Reference Rust implementation of Voxtral inference with Burn/WebGPU. burn-server is derived from this. **Note: their reported "Q4 GGUF native 0.416 RTF" is GPU/Vulkan on DGX Spark (GB10), NOT CPU.** "Native" in their vocabulary means non-WASM, not non-GPU. `Cargo.toml` default features `["wgpu", "native-tokenizer"]`, `e2e_bench.rs` hardcodes `type Backend = Wgpu`, `src/gguf/tensor.rs` has no CPU Q4 path. Don't compare CPU candle-cpu numbers to those.
- [voxtral.c](https://github.com/antirez/voxtral.c) — Pure C implementation by antirez. candle-native engine architecture matches this reference.
