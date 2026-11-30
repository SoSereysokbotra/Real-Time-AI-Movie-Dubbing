# Agent Handoff — Real-Time English → Khmer Movie Dubbing

**Handoff Date:** 2026-12-01  
**Branch / Remote:** `main` → `https://github.com/SoSereysokbotra/Real-Time-AI-Movie-Dubbing.git`  
**Latest Verified Test Suite:** `.venv\Scripts\python -m pytest -q` → **61 passed** (`26.18s`)  
**Owner Scope Decision:** Complete **Phases 0–5 only**; **Phase 6** (quantitative WER/COMET/MOS + cloud/extension packaging) is intentionally **skipped** per owner request.

---

## 1. Current Status (Where We Left Off)

- **Phases 0–4:** Complete and exit criteria verified (see [PROGRESS.md](PROGRESS.md)).
- **Phase 5 (`streaming/server.py` + `streaming/static/index.html`):** Built, tested via FastAPI `TestClient` + live GPU WebSocket, **plus** browser video upload (`POST /api/upload`), post-upload Demucs separation (`POST /api/separate/{clip_name}`), and critical playback fixes (`ISSUE-006`, `ISSUE-007`).
- **One Unchecked Item:** In [PROGRESS.md](PROGRESS.md#L54), **Phase 5 Exit** (`press Play → ~4 s buffer → live Khmer dub + subtitles`) is still `[ ]` because:
  1. Automated Chrome testing was blocked (`C:\Users\TUF\AppData\Local\Google\Chrome\User Data\DevToolsActivePort` not enabled).
  2. The owner hit missing Khmer audio on their test upload (`Video_Project_1.mp4`) before `ISSUE-007` (`22c10cf`) fixed the Chrome Web Audio `audioOrigin` timing race and `edge-tts` lead/trail silence trimming. **Waiting for the owner to re-test in Chrome (hard-refresh `Ctrl+F5` after restarting server).**

---

## 2. What Has Been Built (Architecture & File Map)

### Offline Pipeline (`run_offline_dub.py` + `pipeline/`)
All stages fit on a **4 GB VRAM RTX 3050 Laptop** by loading **one GPU model at a time** and freeing CUDA cache in `finally:` blocks:
- [pipeline/config.py](pipeline/config.py) — Single source of truth for all sample rates, model names, clamps, VRAM thresholds, live WebSocket lookahead/concurrency, and upload constraints (`MAX_UPLOAD_MB = 500`, `ALLOWED_VIDEO_EXTENSIONS`).
- [pipeline/audio_io.py](pipeline/audio_io.py) — `probe_audio`, `extract_audio` (**returns `ExtractedAudio` dataclass, not a tuple**), `to_asr_wav`, `mux_audio_into_video`, and SMPTE 5.1 center-channel (`c2`) dialogue shortcut.
- [pipeline/separation.py](pipeline/separation.py) — Demucs `htdemucs` splitting 48 kHz stereo `vocals.wav` + `no_vocals.wav` (~550 MB VRAM).
- [pipeline/asr.py](pipeline/asr.py) — `faster-whisper small` (`float16`, Silero VAD `threshold=0.25`, `min_silence_duration_ms=400`, `_split_segment_on_gaps` at `>= 1.0s`).
- [pipeline/diarization.py](pipeline/diarization.py) — `microsoft/wavlm-base-plus-sv` (FP16) speaker clustering + autocorrelation F0 pitch gender classifier (`male < 165 Hz <= female`) → `speakers.json`.
- [pipeline/translate.py](pipeline/translate.py) — Two backends:
  - `llm` (offline default): 4-bit `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` (`~2.7 GB` VRAM) using 3-line history, speaker gender, glossary (`data/glossaries/`), and syllable-budget retry.
  - `nllb`: `facebook/nllb-200-distilled-600M` (`float16`, fast literal fallback), plus `normalize_khmer_text` (Unicode NFC, no spaces between Khmer words).
- [pipeline/tts.py](pipeline/tts.py) — Per-speaker `edge-tts` (`km-KH-PisethNeural` / `km-KH-SreymomNeural` + pitch/rate offsets for same-gender characters), Khmer text/number/symbol normalization (`normalize_for_tts`), glossary substitution, Windows IPv4 + `SelectorEventLoop` handling.
- [pipeline/mixer.py](pipeline/mixer.py) — FFmpeg `atempo` clamped `1.00–1.30×`, `-8.0 dB` envelope ducking, `20 ms` fades, `-1.0 dBFS` peak normalization.

### Benchmarks (`benchmarks/`)
- [benchmarks/profile_rtf.py](benchmarks/profile_rtf.py) — Stage latency/RTF/VRAM profiler (`output/profile_rtf.{md,json}`). Established that on RTX 3050, `separation`, `asr`, `diarization`, `mixer` are all `<= 0.318×` RTF, while offline `translate` (`Qwen3-4B`: `0.92–0.93×`) and sequential `edge-tts` (`1.14–1.27×`) exceed `0.50×`.
- [benchmarks/benchmark_voice_cloning.py](benchmarks/benchmark_voice_cloning.py) — Tested local `muyleanging/VoxPocket-TTS-Khmer` in an **isolated `.venv_clone`** (`voxcpm==2.0.3`, `bfloat16`). Works (`RTF=1.094–1.548`, `2.7–2.9 GB` VRAM), owner accepted current `edge-tts` baseline for local dev and deferred higher-quality voice cloning until later (cloud/Phase 6+ scaling).

### Real-Time Streaming Engine & Local Web Player (`streaming/`)
- [streaming/ring_buffer.py](streaming/ring_buffer.py) — Fixed-capacity circular `RingBuffer` (`O(1)` memory, integer sample timeline = `0.000 ms` drift), stateful ONNX CPU `StreamingSileroVAD` (`< 1 ms` per `500 ms` frame), `StreamingVADChunker`.
- [streaming/worker.py](streaming/worker.py) —
  - `LocalAgreementASR` (sliding-window `faster-whisper small` prefix stabilization).
  - `ClauseSegmenter` (punctuation / pauses / Wait-$k=10$ avoiding dangling words `_DANGLING_WORDS`).
  - `StreamingTranslator` (`NLLB-200-600M` default alongside Whisper inside `4 GB` VRAM — ~`1.5 GB` CUDA headroom; `reset_context()` for session reuse).
  - `DeadlineController` (3-tier: optional primary TTS → concurrent `edge-tts` with `trim_tts_silence()` → smooth 60 ms crossfade back to original audio + Khmer subtitle).
  - Shared `fit_event_audio_48k`, `render_mixed_timeline`, `render_window_48k` (`0.25s` padded cross-window context), `AsyncStreamingDubPipeline`.
  - Phase 4 Exit verified: 10-minute (`600.00s`) async GPU stream ran in `82.97s` (`RTF=0.138`), `avg_delay=3.067s` (`<= 4.5s`), `drift=0.000 ms`.
- [streaming/server.py](streaming/server.py) — FastAPI + WebSocket server:
  - `ModelPool`: keeps one shared `Whisper + NLLB` pair loaded in background on startup, uses `pool.load_lock` to temporarily unload streaming models when `Demucs` runs on upload/separate so `4 GB` VRAM never OOMs, then reloads them cleanly.
  - Endpoints: `GET /` (`Cache-Control: no-store`), `GET /api/health`, `GET /api/clips`, `GET /api/video/{clip}`, `POST /api/upload` (saves into `output/uploads/`), `POST /api/separate/{clip}`, `WS /ws/dub/{clip}` (snappy `1.0–2.2s` VAD chunks, `concurrency=6`, `w_end + max_chunk_sec + 0.5s` window lookahead).
- [streaming/static/index.html](streaming/static/index.html) — Web UI with upload bar + Demucs checkbox (default checked), Separate M&E button, clip/TTS selectors, Pre-roll buffer slider (`6.0s` default, `3.5–8.0s`), `<video muted>` synced to `48 kHz` Web Audio (`audioClockLocked` + `sessionId` + synchronous `ws.onmessage`), Khmer/English subtitle overlay, A/V sync readout.

---

## 3. Critical Environment & Bug Traps (Do Not Repeat)

Read [ISSUES.md](ISSUES.md) (`ISSUE-001` through `ISSUE-007`) and [AGENTS.md](AGENTS.md) before modifying anything:
1. **Python 3.10 only:** System default `python` is 3.13 — always invoke `.venv\Scripts\python`. Do **not** touch `.venv` with `.venv_clone` packages (`voxcpm`).
2. **PowerShell 5.1 shell:** Does not support `&&`. Chain commands with `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }` and set `$env:PYTHONIOENCODING='utf-8'` when printing Khmer.
3. **Hugging Face & VRAM safety:** Keep `HF_HUB_DISABLE_XET=1` and `DISABLE_SAFETENSORS_CONVERSION=1`. Never load `Qwen3-4B` or `Demucs` at the same time as `Whisper + NLLB` on this 4 GB laptop; clear local model refs to `None` in `finally:` before `gc.collect(); torch.cuda.empty_cache()`.
4. **Remote `edge-tts` realities:** Needs IPv4 `TCPConnector(family=socket.AF_INET)`, `WindowsSelectorEventLoopPolicy` on Windows, Khmer `។` stripping, silence trimming (`~230 ms` lead / `~900 ms` trail raw silence), and `~6.0s` web pre-roll because Bing Speech RTT from here is `0.8–2.6s`.
5. **Sample data rules:** Never alter `data/samples/{clip1_clean_30s,clip2_movie_30s,clip3_dialogue_60s}.mp4`. Uploaded test videos live in `output/uploads/` (currently `output/uploads/Video_Project_1.mp4`, already separated via Demucs).

---

## 4. Known Limitations & Next Opportunities

1. **Confirm Phase 5 Exit in real Chrome:** Have the owner restart the server cleanly, hard-refresh (`Ctrl+F5`) `http://127.0.0.1:8000/`, play `Video_Project_1` (`10/10` dubbed verified on backend WebSocket with `avg_delay=1.382s`), and confirm audio plays smoothly from start to finish — then tick `[x] Exit` in [PROGRESS.md](PROGRESS.md#L54).
2. **Live mode uses single voice (`km-KH-PisethNeural`):** Multi-speaker `diarization` + male/female switching is only in offline [run_offline_dub.py](run_offline_dub.py), not yet wired into live `streaming/worker.py`.
3. **Live mode uses literal `NLLB-200-600M`:** Slang/idioms are translated literally (e.g., `Video_Project_1` clause 8 `"I'm not retarded."` translated awkwardly by NLLB) compared to offline `Qwen3-4B` + 3-line dialogue context. Running real-time LLM MT or custom glossary/API MT requires a larger GPU or cloud API.
4. **Voice quality & `edge-tts` latency:** Owner noted earlier they are not fully satisfied with Microsoft `edge-tts` voices long term and want better naturalness/cloning once moving beyond local laptop constraints.
5. **Container compatibility:** `POST /api/upload` accepts `.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`, though Chrome's `<video>` cannot decode some `.mkv` H.265/AC3 tracks directly without remuxing to H.264 `.mp4`.

---

## 5. Exact Commands for Claude

```powershell
# Run full automated test suite (61 tests, ~26s, no GPU needed)
.venv\Scripts\python -m pytest -q

# Start local Phase 5 Web Player server (http://127.0.0.1:8000)
$env:PYTHONIOENCODING='utf-8'; .venv\Scripts\python -m streaming.server

# Run full-quality offline pipeline (Demucs + Whisper + Diarization + Qwen3-4B + multi-voice TTS)
.venv\Scripts\python run_offline_dub.py data/samples/clip3_dialogue_60s.mp4

# Run Phase 4 10-minute async stream exit benchmark
.venv\Scripts\python -m streaming.worker output/clip3_dialogue_60s/vocals_16k.wav --tts synthetic --benchmark-minutes 10.0
```
