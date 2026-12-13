<!-- Moved word for word out of the root CLAUDE.md, where it stood under "Apps". Claude Code loads this file when a
     session first reads a file under apps/burn-server/; the root file says when to open it by hand. -->

### burn-server (Rust/Candle-Native + Burn)
- **Port**: 8091
- **Backends**: candle-native (BF16 CUDA), Burn/wgpu (Q4), Burn/CUDA (BF16)
- **Architecture**: Axum HTTP server + pure candle CUDA inference + WebRTC
- Runs model directly on GPU (no separate model server process)
- Real-time streaming: ~300ms per 0.5s audio commit

#### candle-native Backend (Primary — BF16 CUDA, candle 0.9)
Pure candle implementation matching [voxtral.c](https://github.com/antirez/voxtral.c) architecture. Produces identical transcription output.

**Key architecture details:**
- **Interleaved RoPE** (GPT-J style): pairs `(x[0],x[1]), (x[2],x[3])` — NOT split-half NeoX
- **Silence padding**: left=32×1280 + right=17×1280 zeros around audio before mel
- **Streaming prefix**: BOS(1) + STREAMING_PAD(32)×38 = 39 tokens with audio at prefix positions
- **Autoregressive decode**: prev_token fed back as text embedding
- **Encoder**: CausalConv → 32 layers (interleaved RoPE, sliding window 750) → 4x reshape → adapter
- **Decoder**: 26 layers (GQA 32h/8kv, interleaved RoPE, ADA FFN, sliding window 8192)
- **Incremental streaming**: encoder KV cache persists across commits, only new conv frames processed
- **Boundary safety**: 8-frame margin at conv edge — boundary mel frames may shift with new audio
- **No right-padding on intermediate commits** — only final flush gets right-pad
- **Context rotation**: decoder KV caches reset every ~1250 positions (~100s) for constant decode speed

#### candle-native-flash Backend (Fastest — BF16 CUDA, candle 0.10 + FlashAttention v2)
Same architecture as candle-native but with fused CUDA kernels for 1.75× faster decode:
- **candle-core 0.10.2** + **candle-flash-attn 0.10.2** (FlashAttention v2 with native GQA)
- **Fused RmsNorm**: `candle_nn::ops::rms_norm` — 1 CUDA kernel replaces 7 ops (53 calls/step)
- **Fused interleaved RoPE**: `candle_nn::rotary_emb::rope_i` — 1 kernel replaces ~36 ops (26 calls/step)
- **Zero-copy RoPE reshape**: for seq=1 decode, reshape instead of transpose+contiguous (no GPU copy)
- **Pre-cast BF16 RoPE tables**: cos/sin cast to BF16 at load time, not per-step
- **flash_attn_varlen decode**: avoids KV cache contiguous copies via squeeze(0) contiguous view
- **Disabled CUDA event tracking**: single-stream inference, no cross-stream sync needed
- **GPU argmax**: transfers 1 u32 instead of 131K floats per decode step

**Performance (candle-native-flash, BF16, RTX 5090, 300s audio):**
| Metric | candle-native (0.9) | candle-native-flash (0.10) | Speedup |
|--------|--------------------|-----------------------------|---------|
| Decode/step | 25.7ms | **14.6ms** | **1.76×** |
| Encode (300s) | 7.0s | **4.6s** | 1.52× |
| Total (300s) | 106.1s | **60.9s** | **1.74×** |
| Text tokens | 692 | 691 | identical |

**Decode step breakdown (14.6ms, profiled):**
- Attention (QKV + RoPE + flash_attn + output proj): ~6ms (41%)
- FFN (gate+up + SiLU + mul + down): ~7ms (45%)
- Norms + residuals + ADA: ~2ms (14%)
- ~74% is candle dispatch overhead (~22μs/op × ~500 ops), ~26% is GPU compute (bandwidth-limited)

**Streaming performance (incremental, per 0.5s commit):**
- ~6 new adapter tokens per commit
- ~200ms total (mel+conv+encoder+decoder) with flash backend
- Text appears every 0.5-1s

#### candle-cpu Backend (CPU-only, Q4 GGUF) — STREAMING with KV resets
Pure CPU inference using Q4 GGUF weights + streaming engine with periodic KV cache resets.
- **candle-cpu-ggml**: ggml graph API with AVX-512 + VNNI + BF16 native matmul

**Prerequisites for candle-cpu-ggml:**
```bash
# Build ggml static libraries from llama.cpp (one-time)
cd ~/gjovanov/llama.cpp
mkdir -p build-cpu && cd build-cpu
cmake .. -DGGML_CUDA=OFF -DGGML_CPU=ON -DGGML_AVX512=ON \
  -DGGML_AVX512_VNNI=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
make -j$(nproc) ggml
```

**Performance (AMD Ryzen 9 9955HX3D, 16c/32t, 96MB L3, DDR5-5600, streaming 0.5s commits, 300s audio):**

Three decode modes available (recommended: speculative):

| Mode | Env | Speed | Text quality |
|------|-----|-------|--------------|
| **Speculative** ⭐ | `VOXTRAL_SPEC=1` | **1.50× RT** | ✅ Full German content |
| Sequential | (default) | 1.81× RT | ✅ Correct |
| Batched | `VOXTRAL_BATCH=6` | 0.86× RT | ❌ Broken ("Jahre Der" only) |

**Speculative decoding** (Leviathan et al. 2023, adapted for Voxtral's dual-stream):
1. DRAFT pass: batched forward, all N positions share `prev_token` (cheap, wrong)
2. TRUNCATE: roll back KV cache via `KVCache::truncate_to`
3. VERIFY pass: batched forward with corrected text embeddings (`text_ids = [prev_token, draft[0], …, draft[N-2]]`)
4. ACCEPT up to first mismatch + sequential fallback for rejected positions

Per-commit cost: 2 batched forwards (~150ms each) + 0-2 sequential fallback steps. Real speedup ~17% over pure sequential because acceptance rate is high for ASR (audio dominates the prediction).

**Key streaming engine fixes (all modes):**
1. **Periodic encoder KV reset** (`VOXTRAL_ENC_RESET=150`): prevents encoder from growing past L3 cache
2. **Periodic decoder KV reset** (`VOXTRAL_DEC_RESET=300`): bounds decoder attention cost
3. **Incremental mel + conv caching**: only new audio processed per commit

**Phase profiling (`VOXTRAL_PROFILE_PHASES=1`):** per-commit `[PHASES]` log line with draft/verify/fallback/truncate/reset breakdown. Used to validate optimization hypotheses before implementing them. Findings on Ryzen 9 9955HX3D, 60s broadcast_1.wav:
- Truncate is **0ms** (uses tensor `narrow()` views, no copy)
- Reset commits are **fast** (~370ms encode-only), NOT P90 spikes
- P90 driven 100% by **acceptance rate**: 25% of commits hit acc≤3 → 4-5 sequential fallbacks @ 120ms each
- Decode time split: draft 39%, verify 39%, fallback 21%

**Things ruled out by profiling (don't re-attempt):**
- ❌ Ring-buffer KV cache — truncate has no cost to save
- ❌ Async KV-reset — resets aren't slow
- ❌ Jacobi/lookahead fallback — measured: same mean, +70ms P90 worse. Hard commits gain only 1 position per Jacobi iter at higher per-iter cost (~180ms batched vs ~120ms sequential). Reverted; comment in `speculative_decode` documents why.
- ❌ Padding M=6→8 — memory-bandwidth bound, no compute headroom
- ❌ Pipeline encoder/decoder — encoder is only 24% of mean total

**Streaming vs one-shot CPU**: streaming (1.56× RT) is **2.27× faster** than one-shot `transcribe()` (3.54× RT) on the same audio. KV resets + speculative + incremental encoder beat the monolithic encode (54.7s for 30s audio) and 429-step sequential decode of the one-shot path. There is no "streaming overhead" to claw back.

**Ceiling for this CPU/Q4/streaming stack: ~1.40× RT.** Further wins require architectural changes (Q4_K_M weights, layer culling, hybrid CPU+GPU), not algorithmic batching tricks.

**Environment variables:**
- `VOXTRAL_SPEC=1` — enable speculative decoding (RECOMMENDED)
- `VOXTRAL_BATCH=6` — batched (broken quality, only for benchmarking)
- `VOXTRAL_PROFILE_PHASES=1` — per-commit phase histogram (draft/verify/fallback/truncate/reset)
- `GGML_THREADS=16` — thread count for ggml matmul (default: 16)
- `VOXTRAL_ENC_RESET=150` — encoder KV cache reset threshold
- `VOXTRAL_DEC_RESET=300` — decoder KV cache reset threshold
- `CANDLE_PROFILE=1` — per-component timing (decoder_forward, lm_head)
- `VOXTRAL_PROMPT_LEN=39` — streaming prefix length (TrevorS uses 38, no quality difference)

#### Setup & Run
```bash
cd apps/burn-server

# Edit .env for your setup:
#   BURN_QUANT=q4                    # Q4 for CPU, bf16 for GPU
#   BURN_BACKEND=candle-cpu          # CPU streaming (or candle-native-flash for GPU)
#   TURN_SERVER=turn:your-turn-server:3478
#   TURN_SHARED_SECRET=your-secret
#   FORCE_RELAY=true

# One-stop build (reads BURN_BACKEND from .env):
./init.sh                # ASR only (default)
./init.sh --tts          # ASR + TTS routes (adds the voxtral-tts cargo feature)
./init.sh --tts --no-model
                         # Build only (skip the 17 GB model download)

# Or build manually:
# GPU BF16:    cargo build --release --features candle-native-flash
# CPU Q4:      RUSTFLAGS="-C target-cpu=native" cargo build --release --features candle-cpu-ggml
# With TTS:    append ,voxtral-tts to the --features list (or use `./init.sh --tts`).

# Start the server (port 8091)
./start.sh
# Server logs are tee'd to /tmp/burn-server.log (override via BURN_LOG_FILE env var).
# Inspect with: grep -aE "Speakers|CandleNative|Error" /tmp/burn-server.log
```

**Sessions stuck in `error` state**: a transient inference-engine failure during
`POST /api/sessions/:id/start` lands the session in `SessionState::Error` with
no recovery path. The frontend may show a permanently-grey "Recording" button
even after the underlying issue clears. Workaround:
`curl -X DELETE http://localhost:8091/api/sessions/<id>` and create a fresh one.
See `transcription/session.rs::run_speakers_session` lines 295-302 for the
two error-entry points (engine `create_session()` failure or `spawn_blocking`
join error). `SessionInfo` does not currently carry an `error_msg` field —
the actual failure string is only in the server stdout log.

**For CPU streaming with the frontend:**
```bash
# Set .env: BURN_BACKEND=candle-cpu, BURN_QUANT=q4
./init.sh          # builds with candle-cpu-ggml feature + AVX-512
./start.sh         # starts server on :8091
# Open http://localhost:8091 in browser → record/upload audio via WebRTC
```

#### Benchmark
```bash
# candle-native (0.9, baseline)
cargo build --release --features candle-native --bin benchmark
CANDLE_STREAMING=1 ./target/release/benchmark --backend candle-native --audio ../../media/broadcast_1.wav --models-dir ../../models/cache --duration 300

# candle-native-flash (0.10 + FlashAttention v2, fastest GPU)
cargo build --release --features candle-native-flash --bin benchmark
CANDLE_STREAMING=1 ./target/release/benchmark --backend candle-native-flash --audio ../../media/broadcast_1.wav --models-dir ../../models/cache --duration 300

# candle-cpu-ggml (CPU streaming engine — correct quality at 1.68× RT)
RUSTFLAGS="-C target-cpu=native" cargo build --release --features candle-cpu-ggml --bin benchmark
GGML_THREADS=16 ./target/release/benchmark --backend candle-cpu-engine \
  --audio ../../media/broadcast_1.wav --models-dir ../../models/cache --duration 300

# Batched mode (faster 0.76× RT but has duplicated tokens):
# Note: batched mode requires the older commit path — see engine.rs history.

# Profile CPU streaming breakdown (per-commit enc/dec timing)
CANDLE_PROFILE=1 GGML_THREADS=16 ./target/release/benchmark --backend candle-cpu-engine \
  --audio ../../media/broadcast_1.wav --models-dir ../../models/cache --duration 20

# Profile decode step breakdown (per-section GPU timing)
CANDLE_STREAMING=1 CANDLE_PROFILE=1 ./target/release/benchmark --backend candle-native-flash --audio ../../media/broadcast_1.wav --models-dir ../../models/cache --duration 5

# F32 mode (for debugging, matches voxtral.c exactly)
CANDLE_NATIVE_F32=1 ./target/release/benchmark --backend candle-native --audio /tmp/broadcast_5s.wav --models-dir ../../models/cache
```

#### burn-server Structure
```
apps/burn-server/
  src/
    main.rs                              # Axum server entry point
    config.rs                            # CLI args + env config
    inference/
      mod.rs                             # InferenceEngine/InferenceSession traits
      candle_native/
        mod.rs                           # Module declaration
        model.rs                         # Full Voxtral model (encoder+decoder+transcribe)
        engine.rs                        # Incremental streaming InferenceSession
      candle_native_flash/
        mod.rs                           # Module declaration
        model.rs                         # Fused kernels (RmsNorm, RoPE, FlashAttn v2)
        engine.rs                        # Streaming session (same API as candle_native)
      candle_cpu/
        mod.rs                           # Module declaration
        model.rs                         # CPU Q4 model (ggml graph API or candle QMatMul)
        engine.rs                        # Streaming session for CPU
      bf16/                              # Burn BF16 backend (burn-candle)
      q4/                                # Burn Q4 backend (wgpu)
    transcription/
      session.rs                         # Session runner (FFmpeg → inference → subtitles)
      streaming.rs                       # Sentence splitting
    audio/
      mel.rs                             # Mel spectrogram (Slaney, matching Whisper)
      pad.rs                             # Audio padding (left/right silence)
      ffmpeg.rs                          # FFmpeg PCM extraction
      opus.rs                            # Opus encoding for WebRTC
    server/
      routes.rs                          # REST API + TURN credentials
      ws.rs                              # WebSocket + WebRTC signaling
      state.rs                           # AppState, sessions
    web/                                 # WebRTC utilities
  Cargo.toml                             # Features: candle-native, candle-native-flash, candle-cpu, candle-cpu-ggml, cuda, candle, voxtral-tts
libs/
  ggml-matmul/                           # FFI wrapper for ggml's AVX-512 Q4 matmul
    csrc/ggml_matmul_wrapper.c           # C wrapper using ggml graph compute API
    src/lib.rs                           # Rust FFI bindings
    build.rs                             # Links pre-built llama.cpp ggml static libs
```

#### Native Rust Voxtral-4B-TTS port (`voxtral-tts` feature)

Phase 2 (2026-04-26 → 2026-05-02): full Voxtral-4B-TTS-2603 port from
the upstream `vllm-omni` Python reference to native Rust + candle 0.10.
End-to-end pipeline runs on the real 4B-param checkpoint.

**Build:**
```bash
cd apps/burn-server
./init.sh --tts                                          # production build (one-stop)
# Equivalent manual invocation if `--tts` is composed with a non-default ASR backend:
cargo build --release --features "candle-native-flash,voxtral-tts"

cargo test  --release --features voxtral-tts --lib voxtral_tts::
cargo run   --release --features voxtral-tts --bin dump-tts-weights
```

**Code layout** (`apps/burn-server/src/inference/voxtral_tts/`):
```
weights.rs            # Inventory + safetensors validator (386 tensors)
voice.rs              # Voice embedding loader (.safetensors, 20 voices)
flow_matching/
  args.rs / model.rs / golden_tests.rs
                      # FMA velocity field — F32 BIT-EXACT vs upstream
codec/
  args.rs / conv.rs / attention.rs / transformer.rs / quantizer.rs
  model.rs / golden_tests.rs
                      # 8-block decoder — single-frame BIT-EXACT through
                      # every block; multi-frame matches within bf16
                      # autocast precision
ar_llm/
  args.rs / model.rs / forward.rs / embed.rs
                      # 26-layer GQA + interleaved RoPE + KV cache;
                      # tied embeddings; voice-prefix injection;
                      # multi-codebook step-input embedding
autoregressor.rs      # AR LLM ↔ FMA loop with END_AUDIO halt
pipeline.rs           # TtsPipeline::load + ::synthesize end-to-end
tokenizer.rs          # Tekken BPE loader (Phase 2-H)
chat_template.rs      # Voxtral-TTS prompt builder (Phase 2-H)
text.rs               # Long-form sentence splitter (Phase 3-A)
refs.rs               # Voice-ref storage + audit log (Phase 3-E1)
```

**HTTP routes** (gated on `voxtral-tts` feature, served on burn-server's port 8091):
- `GET    /api/tts/voices`              → 20 built-in voices + cloned voices (Phase 3-E1)
- `GET    /api/tts/config`              → 24 kHz, 12.5 fps, 1920 samples/frame, 37 codebooks
- `GET    /api/tts/status`              → lifecycle snapshot — `state` (idle/starting/ready), `loaded`, `inflight_synths`, `last_activity_secs`, `engine`, `idle_unload_secs`, ... (Phase 3-D + 3-B)
- `POST   /api/tts/synthesize`          → text-input synthesis (Phase 2-H, long-form/per-sentence streaming Phase 3-A); `voice_ref_id` field returns 501 (see voice-cloning constraint above)
- `POST   /api/tts/synthesize-codes`    → pre-tokenized synthesis escape hatch
- `GET    /api/tts/output[/{name}]`     → list / fetch saved WAV files
- `DELETE /api/tts/output/{name}`       → delete a saved WAV
- `POST   /api/tts/voices/upload`       → multipart voice-ref upload (Phase 3-E1)
- `DELETE /api/tts/voices/{ref_id}`     → delete a cloned voice ref (Phase 3-E1)

**Lifecycle** (Phase 3-D): pipeline loads on the first `/api/tts/*` hit; auto-unloads after `BURN_TTS_IDLE_UNLOAD_SECS` (default 600 s) of no activity; reloads on the next call. In-flight synth count is tracked implicitly via `Arc::strong_count` on the stored pipeline `Arc` (no separate counter; the watcher only unloads when no caller holds a reference). See `tts_routes.rs::TtsLifecycleState`.

**Long-form** (Phase 3-A): `POST /api/tts/synthesize` runs the upstream sentence splitter, synthesizes one sentence at a time, and streams per-sentence PCM through an `mpsc::Sender` → `Body::from_stream`. `BURN_TTS_LONG_MAX_SECS` (default 180 s) caps the total wall-clock; client disconnect closes the receiver and aborts the synth task.

**Voice cloning** (Phase 3-E1 + 3-E2): storage half is shipped — uploaded refs round-trip through `/api/tts/voices/upload` and `DELETE /api/tts/voices/{ref_id}`, audit-logged, listed alongside builtins via `/api/tts/voices`. Synthesis half (`voice_ref_id` on `/synthesize`) returns 501 because the open-source Voxtral-4B-TTS-2603 checkpoint omits `audio_tokenizer.input_proj.*` + `audio_tokenizer.encoder_blocks.*` (the codec encoder needed to tokenise reference audio). `cargo run --release --features voxtral-tts --bin dump-tts-weights` reports cloning capability at the bottom of its output.

**Golden references** (committed under `apps/burn-server/test_data/tts_golden/`):
- 6 FMA fixtures (3 inputs × 2 dtypes) — synthetic `llm_hidden` → audio_codes (F32 bit-exact)
- 6 codec fixtures — synthetic codes → 24 kHz PCM with per-block intermediates (single-frame bit-exact)
- 6 e2e WAV/JSON pairs — real text → audio via the running vllm-omni HTTP API (seed-dependent, audible-only sanity)
- 6 prompt_ids fixtures — chat-template byte-exact regression
- Capture scripts under `apps/vllm-server/scripts/dump_tts_*.py`
- `convert_npz_to_safetensors.py` + `convert_voice_embeddings_to_safetensors.py`

**Phase 3 status (2026-05-10):**
- ✅ Phase 3-A: sentence splitter + long-form synthesize route
- ✅ Phase 3-B: frontend backend identity badge (`engine` field on `/api/tts/status`)
- ✅ Phase 3-D: idle-unload lifecycle (default 600 s)
- ✅ Phase 3-E1: voice-ref storage + upload/delete routes
- ✅ Phase 3-E2: documented upstream constraint — synthesis blocked until Mistral ships encoder weights
- 🔜 Phase 3-C: F32 bit-exact e2e regression — needs upstream-side per-step `torch.randn` capture script (~½ day Python). FMA single-step bit-exactness anchor is already shipped; only the AR-loop noise replay sidecar is missing. `pipeline.synthesize` already accepts a replay-able `noise: &Tensor`, so the Rust-side path is in place.
- 🔜 Phase 3-F: per-frame streaming via codec windowed-decode (~2-3 days). Per-sentence streaming is in place from Phase 3-A; this is the additional within-sentence latency improvement. High-risk because the codec is stateful (sliding-window transformers + ConvTranspose1d right-trim). Recommended approach: K=10 frame windows with explicit carry-state across calls.

**Architecture notes** (re-derive from `project_voxtral_tts_model_inventory` memory):
- 386 BF16 tensors across 4 modules: AR LLM (234), audio_tokenizer/codec (116), acoustic_transformer/FMA (33), mm_audio_embeddings (2), final norm (1).
- AR LLM = ASR-Mini decoder shape minus ADA (no audio-feature conditioning); reuses 90% of `candle_native_flash` patterns. RoPE θ=1M (interleaved), GQA 32h/8kv, dim=3072, hidden=9216, vocab=131072, tied embeddings.
- FMA: 3 layers, RoPE θ=10k (unused — bidirectional over a 3-token window of `[x, t_emb, llm_hidden]`), 8-step Euler integration with CFG α=1.2.
- Codec: weight-norm parametrised convs + ALiBi/qk_norm/layer-scale transformer blocks; sliding window 16→32→64→128 doubling per ×2 upsample.

#### Q4 Padding Workaround
The upstream left-pads audio with 32 silence tokens. After mel/conv/reshape, this covers only 16 of 38 decoder prefix positions. BF16 handles this fine, but Q4_0 makes the decoder sensitive to speech content in the prefix. Left padding is increased to 76 tokens → exactly 38 decoder positions of silence, covering the full streaming prefix.

#### WASM Browser Constraints
- 2 GB ArrayBuffer limit → sharded cursor reads
- 4 GB address space → two-phase loading
- 1.5 GiB embedding table → Q4 on GPU + CPU byte lookups
- No sync GPU readback → `into_data_async().await`
- 256 workgroup invocation limit → patched CubeCL

#### Q4 Browser Path: Burn/wgpu Is Broken (do not invest more)

**TL;DR**: voxtral-core's Q4-on-Burn/wgpu produces semantically wrong output (English-biased, not the source language) on every dzn/WebGPU driver tested. After exhaustive bisection (2026-04-26/27) we proved the bug is *cumulative fp32 accumulation drift* across 26 decoder layers — a class of bug the WGSL spec **explicitly permits**. There is no portable fix. Pivot to **ggml-WASM** (compile candle-cpu's exact CPU path to wasm32 with WASM SIMD) is the recommended product path. Don't chase more workarounds in the Burn/wgpu Q4 stack.

**Symptom**: streaming German news audio, the wasm engine emits coherent English ("Thank you. If you're interested in what's the most important thing about the West..."), with German finally emerging only after 12-15 commits of context. Server `candle-cpu-engine` (ggml on the SAME PCM exported from the browser) produces correct German throughout.

**What we ruled out (each verified with a dedicated test on RTX 5090 via dzn):**
| Hypothesis | Verdict | Evidence |
|---|---|---|
| Audio resampling | ✅ innocent | "Download decoded PCM" button (`frontend/js/wasm/wasm-ui.js`) → server candle-cpu transcribes the dump as correct German |
| Mel computation | ✅ innocent | `voxtral-core/src/audio/mel.rs` byte-identical to `apps/burn-server/src/audio/mel.rs` |
| Shared layer code (RoPE/attn/RmsNorm/etc.) | ✅ innocent | All files byte-identical to BF16 path |
| Q4 fused dequant+matmul WGSL kernel | ✅ bit-exact | `q4_matmul_correctness` bin tests 8 weights up to K=9216 → max abs err ≤ 3e-6 |
| Burn fp32 matmul on dzn (single op) | ✅ bit-exact | `burn_matmul_precision` bin tests RmsNorm/lm_head/QK/attn-V shapes → all OK |
| Full RmsNorm composition (mul + matmul + div + sqrt + broadcast) | ✅ bit-exact | Same bin → OK |
| GQA `expand_kv` reshape pattern | ✅ correct | Same bin → OK |
| Tiled vs naive Q4 dispatch | ✅ neutral | Always-naive same English bias |
| Browser WebGPU vs Linux dzn | ✅ same bug | Native dzn reproduces identically |
| Burn 0.20→0.21 / cubecl 0.9→0.10 upgrade | ❌ no fix | Identical broken output. Side win: 18% perf. |
| burn::tensor::activation::softmax (DZN max_dim/sum_dim broken) | ❌ FIXED | Replaced with `gpu_softmax` (matmul-based) at `q4/model.rs:142,194` — bumps quality from full English to partial German |
| `cpu_softmax` (max-shifted, mathematically correct) | ❌ counter-intuitive | Produces FULL English output (worse than `gpu_softmax`); confirms gpu_softmax's `clamp(-100, 80)` is *accidentally* compensating for some other drift |

**What we proved is the actual root cause** — DIAG_LOGITS dump comparison at the same audio position:
- candle-cpu (correct): logit range `[-30, +11]`, STREAMING_PAD/STREAMING_WORD clearly dominate at silent positions
- Q4-wgpu (broken): logit range `[-30, +3]`, **compressed** — STREAMING_PAD doesn't dominate, random English text tokens win after the mask

The hidden-state magnitude through 26 decoder layers drifts on dzn — not from any single buggy op (we verified each one) but from cumulative fp32 accumulation order across ~500 ops/token. **WGSL spec does not guarantee bit-deterministic fp32 across implementations.** Different drivers will produce different drift profiles; there is no universal patch.

**Diagnostic infra to keep** (already committed, useful for any future Q4-wgpu work):
- `libs/voxtral-core/src/bin/q4_incremental_test.rs` — runs the same code as wasm-engine on Linux dzn, ~2s repro of any wasm bug, no browser needed
- `libs/voxtral-core/src/bin/q4_matmul_correctness.rs` — bit-exactness regression test for the Q4 WGSL kernel (any future kernel changes must pass this)
- `libs/voxtral-core/src/bin/burn_matmul_precision.rs` — Burn fp32 matmul precision tests on dzn, useful for ruling out single-op regressions
- `DIAG_LAYERS=1` in `q4/model.rs::forward_hidden_with_cache` — per-layer L2/min/max/first4 dump, gated by cfg(not(target_arch="wasm32"))
- `DIAG_LOGITS=<base_path>` in both `voxtral-core/q4/incremental_engine.rs` and `apps/burn-server/src/inference/candle_cpu/engine.rs` — dumps first 16 emission logits as `<base>.NN.bin` for cross-engine offline diff
- "Download decoded PCM" button in `frontend/js/wasm/wasm-ui.js` — exports browser's resampled audio as 16 kHz mono WAV for server-side comparison
- Vendored `apps/burn-server/patches/cubecl-wgpu-0.10.0-pre.3/` (currently inactive on Burn 0.20) — restores the `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER` instance flag fix needed for dzn on wgpu 26 if we ever migrate to Burn 0.21

**Real fix shipped**: `libs/voxtral-core/src/q4/model.rs:142,194` — Q4 attention now uses `gpu_softmax` (matmul-based, DZN-safe) instead of `burn::tensor::activation::softmax` (uses broken `max_dim`/`sum_dim` on dzn). This raises wasm output quality from full English hallucination to partial German (German emerges after ~12 streaming commits). Not a complete fix but a real improvement; suitable to ship while we work on the proper ggml-WASM port.

**Next step for browser ASR**: Path D (ggml-WASM). Compile ggml's exact CPU path to wasm32 with WASM SIMD. Quality matches server (deterministic accumulation order is the *reason* candle-cpu works), ~3-5× RT in browser, predictable across drivers. ~1 week of work. Path C (custom WGSL flash kernels) becomes optional "fast mode" later if we want browser realtime — but on a clean foundation, not built atop the broken Burn/wgpu stack.

**Don't re-litigate**:
- ❌ Trying to "fix" Burn/wgpu Q4 numerics. We've patched 4 layers of DZN bugs already; each one was a workaround. Cumulative drift cannot be patched away in a portable way.
- ❌ Upgrading Burn — 0.21 doesn't fix it, and even if a hypothetical future version did, browser drivers would still each have their own drift.
- ❌ Removing the STREAMING_PAD mask in argmax — `cpu_softmax` test proved unmasked Q4-wgpu output is no better; it's just differently wrong.
- ❌ More single-op precision tests in voxtral-core. Every primitive op is bit-correct in isolation; the bug is in their composition.
