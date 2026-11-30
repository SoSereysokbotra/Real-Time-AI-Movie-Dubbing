# Progress Tracker

Agents: read this first every session, and update it after every finished step.
Only tick a box after you have actually run the check.

**Current phase:** Phase 5 — Web player prototype

---

## Phase 0 — Toolchain & Test Dataset
- [x] ffmpeg + ffprobe installed and on PATH (`ffmpeg -version` works in a new PowerShell)
- [x] `.venv` created with Python 3.10
- [x] CUDA PyTorch installed (`torch.cuda.is_available()` → True)
- [x] `requirements.txt` created with pinned versions (torch, faster-whisper, edge-tts, soundfile, numpy, scipy, pytest)
- [x] `.gitignore` (`.venv/`, `output/`, `.env`, `__pycache__/`, large media) + `git init`
- [x] `data/samples/clip1_clean_30s.mp4`
- [x] `data/samples/clip2_movie_30s.mp4`
- [x] `data/samples/clip3_dialogue_60s.mp4`

## Phase 1 — "Hello Khmer" offline POC (clip1)
- [x] `pipeline/config.py`
- [x] `pipeline/audio_io.py` — extract 16 kHz mono + 48 kHz WAV, mux audio back into video
- [x] `pipeline/asr.py` — faster-whisper small → segments.json
- [x] `pipeline/translate.py` — English → spoken Khmer
- [x] `pipeline/tts.py` — edge-tts `km-KH-PisethNeural`
- [x] `pipeline/mixer.py` — atempo clamp 1.0–1.3, place on 48 kHz timeline
- [x] `run_offline_dub.py` — end to end
- [x] **Exit:** `run_offline_dub.py data/samples/clip1_clean_30s.mp4` → playable, in-sync Khmer MP4 (owner listened)

## Phase 2 — Keep music & SFX (clip2)
- [x] 5.1 center-channel shortcut in `audio_io.py`
- [x] `pipeline/separation.py` (Demucs / MDX-Net), VRAM freed after
- [x] ASR runs on `vocals.wav`
- [x] Sidechain ducking in mixer
- [x] **Exit:** clip2 dub has clear Khmer + original music/SFX underneath

## Phase 3 — Multi-speaker & natural Khmer (clip3)
- [x] `pipeline/diarization.py` + pitch-based gender guess
- [x] Voice routing per speaker (Piseth / Sreymom + offsets)
- [x] Context-window translation (previous 3 lines + speaker) + syllable budget
- [x] Text normalization before TTS
- [x] (Benchmark) Khmer voice-cloning model test
- [x] **Exit:** clip3 alternates distinct voices with natural pronouns *(owner reviewed local outputs; accepted as baseline to polish further later)*

## Phase 4 — Profiling & streaming
- [x] `benchmarks/profile_rtf.py`
- [x] `streaming/ring_buffer.py` + Silero VAD
- [x] `streaming/worker.py` streaming ASR + clause translation
- [x] Deadline + fallback controller
- [x] **Exit:** 10-min stream, avg delay ≤ 4.5 s, no drift

## Phase 5 — Web player prototype
- [x] `streaming/server.py` (FastAPI + WebSocket) + minimal web UI
- [ ] **Exit:** press Play → ~4 s buffer → live Khmer dub + subtitles

---

## Measurements (RTF, latency, VRAM)

| Date | Stage | Clip | RTF | Peak VRAM | Notes |
|---|---|---|---|---|---|
| 2026-11-25 | audio_io | clip1_clean_30s | 0.010 | 0 MB (CPU) | Extracted 16k mono + 48k stereo WAV in 0.31s |
| 2026-11-25 | asr | clip1_clean_30s | 0.304 | not measured (ct2 float16) | 5 segments in 9.12s (`small`, `cuda`, `float16`) |
| 2026-11-26 | translate | clip1_clean_30s | 0.931 | 1319 MB | Local NLLB-200-distilled-600M (`float16`, cached), 5 segments in 25.24s |
| 2026-11-26 | tts | clip1_clean_30s | 0.964 | 0 MB (cloud) | edge-tts `km-KH-PisethNeural`, 5/5 48 kHz WAVs in 26.13s |
| 2026-11-26 | mixer | clip1_clean_30s | 0.008 | 0 MB (CPU) | Speed-fitted (`1.00–1.30x`), 48 kHz stereo WAV normalized to -1.0 dB in 0.23s |
| 2026-11-26 | run_offline_dub | clip1_clean_30s | 2.240 | 1319 MB (peak stage) | Full 6-stage offline run in 67.24s -> `clip1_clean_30s_khmer.mp4` |
| 2026-11-26 | audio_io | clip2_movie_30s | 0.009 | 0 MB (CPU) | 2-ch source detected; extracted 16k + 48k WAVs in 0.28s |
| 2026-11-26 | separation | clip2_movie_30s | 1.884 | 549 MB | Demucs `htdemucs` (includes first-run download), 30.00s -> 48 kHz stems |
| 2026-11-26 | asr | clip2_movie_30s | 0.463 | not measured (ct2 float16) | Ran on `vocals_16k.wav`: 7 clean segments, VAD skipped 12.32s music/SFX |
| 2026-11-26 | mixer | clip2_movie_30s | 0.024 | 0 MB (CPU) | Sidechain-style envelope ducking (-8.0 dB), normalized to -1.0 dB in 0.73s |
| 2026-11-26 | run_offline_dub | clip2_movie_30s | 1.729 | 1346 MB (peak stage) | Full 7-stage stereo movie dub in 51.86s -> `clip2_movie_30s_khmer.mp4` |
| 2026-11-26 | diarization | clip3_dialogue_60s | 0.157 | 328 MB | WavLM X-vector (`float16`) + F0 pitch: 7 segs -> 3 speakers (1 male 124 Hz, 2 female 205/232 Hz) in 9.45s |
| 2026-11-26 | tts | clip3_dialogue_60s | 1.393 | 0 MB (cloud) | Routed `SPEAKER_00` (`PisethNeural`) + `SPEAKER_01` (`SreymomNeural`), 7/7 in 74.33s |
| 2026-11-26 | run_offline_dub | clip3_dialogue_60s | 2.114 | 1376 MB (peak stage) | Full 8-stage multi-speaker dub in 126.87s -> `clip3_dialogue_60s_khmer.mp4` |
| 2026-11-27 | translate | clip3_dialogue_60s | 2.230 | 2723 MB | `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` (4-bit CUDA) w/ 3-line context + glossary + syllable budget, 7 segs in 118.94s |
| 2026-11-27 | run_offline_dub | clip3_dialogue_60s | 3.726 | 2723 MB (peak stage) | Full 8-stage offline dub w/ Qwen3-4B + glossary + multi-voice TTS in 223.56s -> `clip3_dialogue_60s_khmer.mp4` |
| 2026-11-27 | asr | clip3_dialogue_60s | 0.612 | not measured (ct2 float16) | Tuned Silero VAD (`0.25`, `400ms` silence) + `1.0s` word-gap split: `7` -> `12` synced segments |
| 2026-11-27 | run_offline_dub | clip3_dialogue_60s | 3.905 | 2726 MB (peak stage) | Re-dubbed `clip3` with 12 synced turns (`89.15s` LLM, `44.18s` TTS) in `234.28s` -> `clip3_dialogue_60s_khmer.mp4` |
| 2026-11-27 | tts (voxpocket clone) | clip3_dialogue_60s | 1.094 | 2714 MB | Local `VoxPocket-TTS-Khmer` (`bfloat16`, `.venv_clone`) cloning actor `vocals.wav` slices, 12/12 in `65.64s` -> `clip3_dialogue_60s_voxpocket_clone.mp4` |
| 2026-11-27 | tts (voxpocket design) | clip3_dialogue_60s | 1.548 | 2925 MB | Local `VoxPocket-TTS-Khmer` (`bfloat16`, `.venv_clone`) voice-design prompts, 12/12 in `92.86s` (`seg 0`/`2` EOS runaway trimmed) -> `clip3_dialogue_60s_voxpocket_design.mp4` |
| 2026-11-29 | profile_rtf (core pipeline) | clip2_movie_30s | 2.934 | 2675 MB | Streaming core (`88.03s`, full `89.18s` / `RTF=2.973`); bottlenecks `translate` (`RTF=0.932`, `2675 MB`) & `tts` (`RTF=1.269`); all others `<= 0.318x` |
| 2026-11-29 | profile_rtf (core pipeline) | clip3_dialogue_60s | 2.261 | 2711 MB | Streaming core (`135.65s`, full `137.86s` / `RTF=2.298`); bottlenecks `translate` (`RTF=0.917`, `2711 MB`) & `tts` (`RTF=1.138`); all others `<= 0.094x` |
| 2026-11-29 | ring_buffer (CPU Silero VAD) | clip3_dialogue_60s | 0.002 | CPU | 120x500ms frames -> 13 chunks (`117.00 ms` VAD total, `0.062 ms/window`, `0.975 ms/frame`); `vocals_16k` `RTF=0.002` (`13` chunks) |
| 2026-11-29 | worker (VAD+ASR+NLLB stream) | clip3_dialogue_60s | 0.109 | < 4 GB (Whisper+NLLB) | `6.53s` stream for `60.00s` audio (`16` clauses; VAD `150ms`, ASR `3057ms`, MT `3286ms`) -> `output/clip3_dialogue_60s/streaming_clauses.json` |
| 2026-11-29 | worker (VAD+ASR+NLLB stream) | clip2_movie_30s | 0.114 | < 4 GB (Whisper+NLLB) | `3.43s` stream for `30.00s` audio (`8` clauses; VAD `67ms`, ASR `1400ms`, MT `1766ms`) -> `output/clip2_movie_30s/streaming_clauses.json` |
| 2026-11-29 | stream_deadline (1x live edge-tts) | clip2_movie_30s | 1.052 | < 4 GB (Whisper+NLLB) | `30.00s` 1x live stream (`drift=0.000 ms`, `avg_delay=3.870s`, `3/8` dubbed, `5` subtitle fallbacks) -> `streaming_dub_48k.wav` |
| 2026-11-29 | stream_exit (10-min async GPU) | clip3_dialogue_60s x10 | 0.138 | < 4 GB (Whisper+NLLB) | `600.00s` continuous stream in `82.97s` (`drift=0.000 ms`, `avg_delay=3.067s`, `154/171` dubbed, `17` fallbacks) -> `benchmark_10m_events.json` |
| 2026-11-30 | server_ws (live Demucs + edge-tts) | Video_Project_1 | 0.125 (delay ratio) | < 4 GB | `POST /api/separate` + `WS /ws/dub?buffer_delay=6.0`: `9/10` dubbed, `avg_delay=1.920s`, `drift=0.000 ms` (`15.367s` exact) |

---

## Log
<!-- Newest first. One line per finished step: date — what was done — how it was verified. -->
- 2026-12-01 — `ISSUE-007` Fix (`ISSUES.md`, `streaming/static/index.html`, `streaming/worker.py`, `streaming/server.py`, `tests/test_streaming_worker.py`) — fixed Chrome `startSyncedPlayback()` `audioOrigin` race (`ws.onmessage` made synchronous with `audioClockLocked` + `sessionId`), added `Cache-Control: no-store` on `GET /`, and added `trim_tts_silence()` (`20 ms` pad) + `max_attempts=3` inside `_synthesize_edge_48k`; verified `pytest -q` (`61 passed in 26.18s`) and live WebSocket dubbing on `Video_Project_1` (`10/10` dubbed, `0` fallbacks, `avg_delay=1.382s`, `drift=0.0 ms`).
- 2026-11-30 — Issue History & `ISSUE-006` Fix (`ISSUES.md`, `AGENTS.md`, `streaming/server.py`, `streaming/static/index.html`, `pipeline/config.py`, `tests/test_server.py`) — fixed WebSocket `_window_blocked` early-window clipping (`w_end + max_chunk_sec + 0.5s` lookahead), added snappy live chunker (`1.0–2.2s`, `concurrency=6`), defaulted `buffer_delay=6.0s` + Demucs checkbox checked, and added `POST /api/separate/{clip_name}`; verified `pytest -q` (`60 passed in 25.81s`) and live GPU + `edge-tts` run on `Video_Project_1` (`1/9` -> `9/10` dubbed, `avg_delay=1.92s`, `drift=0.0 ms`).
- 2026-11-30 — Phase 5 Upload Feature (`streaming/server.py`, `streaming/static/index.html`, `pipeline/config.py`, `tests/test_server.py`, pinned `python-multipart==0.0.32` in `requirements.txt`) — added `POST /api/upload` (saving safely into `output/uploads/`, extracting 16k/48k audio, optional VRAM-safe Demucs separation) + fixed `ExtractedAudio` unpacking in `_prepare_clip_assets`; verified `.venv\Scripts\python -m pytest -q` (`59 passed in 44.94s`) and real MP4 upload (`clip1_clean_30s.mp4` -> `200 OK`, `duration_sec: 30.01`).
- 2026-11-29 — Phase 5 Step 1 (`streaming/server.py`, `streaming/static/index.html`, `tests/test_server.py`, added `fastapi==0.162.5`, `uvicorn==0.54.0`, `websockets==16.1.1`, `httpx==0.29.0` to `requirements.txt`, plus shared `render_window_48k`/`fit_event_audio_48k` in `streaming/worker.py` & server settings in `pipeline/config.py`) — verified `.venv\Scripts\python -m pytest -q` (`58 passed in 20.11s`) and started live server (`http://127.0.0.1:8000`, `GPU models ready`). Automated browser test blocked (`Chrome DevToolsActivePort` not enabled); pending owner or Chrome Play verification for Phase 5 Exit.
- 2026-11-29 — Phase 4 Step 4 & Phase 4 Exit: added async 3-tier `DeadlineController`, `render_mixed_timeline` (48 kHz ducking + 60 ms original-audio crossfade on deadline miss), `AsyncStreamingDubPipeline`, and `benchmark_stream_async` in `streaming/worker.py`, plus `STREAM_BUFFER_DELAY_SEC = 4.5` & deadline settings in `pipeline/config.py` and 3 new unit/10-min tests in `tests/test_streaming_worker.py`; verified `.venv\Scripts\python -m pytest -q` (`56 passed in 16.44s`), `1x` live `edge-tts` stream on `clip2_movie_30s` (`drift=0.000 ms`, `avg_delay=3.870s`, `3/8` dubbed + `5` subtitle fallbacks), and `600.00s` continuous async GPU stream (`RTF=0.138`, `drift=0.000 ms`, `avg_delay=3.067s`, `154/171` dubbed). Phase 4 complete; advancing to Phase 5 (skipping Phase 6 per owner instruction).
- 2026-11-29 — Phase 4 Step 3: implemented `streaming/worker.py` (`LocalAgreementASR`, `ClauseSegmenter`, `StreamingTranslator`, `StreamingWorker`) and `tests/test_streaming_worker.py` plus streaming ASR/MT/clause settings in `pipeline/config.py`; verified `.venv\Scripts\python -m pytest -q` (`53 passed in 21.21s`) and GPU streaming runs on `clip3_dialogue_60s` (`RTF=0.109`, `6.53s`) and `clip2_movie_30s` (`RTF=0.114`, `3.43s`).
- 2026-11-29 — Phase 4 Step 2: built `streaming/__init__.py`, `streaming/ring_buffer.py` (`RingBuffer`, stateful CPU `StreamingSileroVAD`, pause/clause `StreamingVADChunker`), and `tests/test_ring_buffer.py` plus streaming constants in `pipeline/config.py`; verified `.venv\Scripts\python -m pytest -q` (`49 passed in 16.22s`) and CLI streaming on `clip1`, `clip2`, and `clip3` (`~0.06 ms/window`, `< 1 ms/frame`).
- 2026-11-29 — Phase 4 Step 1: added `benchmarks/profile_rtf.py`, `tests/test_profile_rtf.py`, and `RTF_BOTTLENECK_THRESHOLD = 0.50` in `pipeline/config.py`; fixed `1802.9 MB` `translate` VRAM leak in `pipeline/translate.py`; verified `.venv\Scripts\python -m pytest -q` (`43 passed in 16.31s`) and GPU profiling on `clip2_movie_30s.mp4` + `clip3_dialogue_60s.mp4` (`output/profile_rtf.{md,json}`). Scope target: Phases 4–5 only (skipping Phase 6 per owner instruction).
- 2026-11-28 — Phase 3 Exit logged per owner review (local voice cloning/TTS benchmarked; keeping current local setup for now and deferring further voice polish). Advancing to Phase 4.
- 2026-11-27 — Phase 3 Benchmark (`benchmarks/benchmark_voice_cloning.py`, `tests/test_benchmark_voice_cloning.py`, isolated `.venv_clone` w/ `voxcpm==2.0.3`, added `.venv_clone/` to `.gitignore`) — ran `muyleanging/VoxPocket-TTS-Khmer` locally on 4 GB GPU (`torch.set_default_dtype(torch.bfloat16)` init + `soundfile` loader bypasses Windows `float32` commit crash & `torchcodec`); verified `pytest -q` (`40 passed`) and both modes on `clip3` (`clone`: `65.64s`, `RTF=1.094`, `2713.6 MB` VRAM; `design`: `92.86s`, `RTF=1.548`, `2924.7 MB` VRAM; `sarunvisoth/khmer-tts-demo` weights private). Pending owner listening review (`clone` vs `design` vs `edge-tts`).
- 2026-11-27 — ASR timing & VAD fix (`pipeline/asr.py`, `pipeline/config.py`, `tests/test_asr.py`, added `"space"` in `data/glossaries/clip3_dialogue_60s.json`) — lowered Silero VAD threshold (`0.25`) + `min_silence_duration_ms=400` + split Whisper segments on `>=1.0s` word gaps; verified with `pytest -q` (37 passed) and `clip3_dialogue_60s.mp4` (`7` -> `12` turns, recovers `26.4–30.8s` and splits `31.7–34.8s` vs `41.8–47.8s`, `234.28s`, `RTF=3.905`).
- 2026-11-27 — Phase 3 Steps 3–4 (context-window 4-bit LLM translation + syllable budget + glossary in `pipeline/translate.py`, `pipeline/config.py`, `pipeline/tts.py`, `data/glossaries/clip3_dialogue_60s.json`, `run_offline_dub.py`, pinned `accelerate==1.15.0` & `bitsandbytes==0.50.2`; kept `--backend nllb` fallback after testing 1B `Sailor2-1B-Chat` hallucinations) — verified with `pytest -q` (36 passed) and `python run_offline_dub.py data/samples/clip3_dialogue_60s.mp4` (223.56s, RTF=3.726, peak 2723 MB VRAM, zero Latin warnings). Pending owner Khmer review.
- 2026-11-26 — Phase 3 Step 2 (per-speaker voice routing in `pipeline/tts.py`, `pipeline/config.py`, wired `diarize_segments` in `run_offline_dub.py`, `tests/test_tts.py`, `tests/test_run_offline_dub.py`) — verified with `pytest -q` (33 passed), live two-female offset test (`-5%/-8Hz` vs `+5%/+8Hz`), and `python run_offline_dub.py data/samples/clip3_dialogue_60s.mp4` (`126.87s`, `RTF=2.114`, male `PisethNeural` + female `SreymomNeural`, 60.00s H.264/48 kHz AAC MP4).
- 2026-11-26 — Phase 3 Step 1 (`pipeline/diarization.py`, `tests/test_diarization.py`) — WavLM X-vector + F0 pitch/gender; verified with `pytest -q` (31 passed) and `clip3_dialogue_60s` (`7` segs -> `3` speakers: `SPEAKER_00` male 124 Hz, `SPEAKER_01`/`02` female 205/232 Hz, 9.45s, RTF=0.157, peak 328 MB VRAM).
- 2026-11-26 — Phase 2 Exit confirmed by owner (clear Khmer voice over ducked background music/SFX, English actor removed). Advancing to Phase 3.
- 2026-11-26 — Phase 2 Step 4 (envelope ducking in `pipeline/mixer.py`, `tests/test_mixer.py`, wired `bg_wav` in `run_offline_dub.py`, added `។` retry fallback in `pipeline/tts.py`) — verified with `pytest -q` (28 passed) and `python run_offline_dub.py data/samples/clip2_movie_30s.mp4` (51.86s, RTF=1.729, 30.00s H.264/48 kHz AAC MP4). Pending owner listening review for Phase 2 Exit.
- 2026-11-26 — Phase 2 Step 3 (ASR on `vocals.wav` wired in `run_offline_dub.py` + `tests/test_run_offline_dub.py`) — verified with `pytest -q` (27 passed) and `pipeline.asr` on `clip2_movie_30s/vocals_16k.wav` (7 tight segments, 13.88s, RTF=0.463).
- 2026-11-26 — Phase 2 Step 2 (`pipeline/separation.py`, `tests/test_separation.py`, pinned `demucs==4.1.0`) — verified with `pytest -q` (25 passed) and `python -m pipeline.separation output/clip2_movie_30s/audio_48k.wav` (48 kHz `vocals.wav` + `no_vocals.wav`, peak 549 MB VRAM, RTF=1.884 with initial download).
- 2026-11-26 — Phase 2 Step 1 (5.1 center-channel shortcut + `to_asr_wav` in `pipeline/audio_io.py`, `tests/test_audio_io.py`) — verified with `pytest -q` (23 passed, including FFT frequency check on synthetic 5.1) and `clip2_movie_30s.mp4` (`2-ch`, RTF=0.009).
- 2026-11-26 — Phase 1 Step 7 (`run_offline_dub.py`, `tests/test_run_offline_dub.py`) — verified with `pytest -q` (20 passed) and `python run_offline_dub.py data/samples/clip1_clean_30s.mp4` (67.24s, RTF=2.240, playable 30.01s H.264/48 kHz AAC MP4). Pending owner listening review for Phase 1 Exit.
- 2026-11-26 — Phase 1 Step 6 (`pipeline/mixer.py`, `tests/test_mixer.py`) — verified with `pytest -q` (18 passed) and `python -m pipeline.mixer output/clip1_clean_30s/segments.json --out output/clip1_clean_30s/mixed_48k.wav` (30.00s 48 kHz stereo, max -1.0 dB, 0.23s, RTF=0.008).
- 2026-11-26 — Phase 1 Step 5 (`pipeline/tts.py`, `tests/test_tts.py`, pinned `aiohttp==3.14.5`) — fixed Windows IPv4/SelectorEventLoop + retry; verified with `pytest -q` (16 passed) and `python -m pipeline.tts output/clip1_clean_30s/segments.json` (5/5 48 kHz WAVs, 26.13s, RTF=0.964).
- 2026-11-26 — Phase 1 Step 4 (`pipeline/translate.py`, `tests/test_translate.py`, pinned `transformers==5.20.2`, `sentencepiece==0.2.3`) — verified with `pytest -q` (12 passed) and `python -m pipeline.translate output/clip1_clean_30s/segments.json` (5 segments, 25.24s cached, RTF=0.931, peak 1319 MB VRAM).
- 2026-11-25 — Phase 1 Step 3 (`pipeline/asr.py`, `tests/test_asr.py`) — verified with `pytest -q` (9 passed) and `python -m pipeline.asr output/clip1_clean_30s/audio_16k.wav --out output/clip1_clean_30s/segments.json` (5 segments, 9.12s, RTF=0.304).
- 2026-11-25 — Phase 1 Step 2 (`pipeline/audio_io.py`, `tests/test_audio_io.py`) — verified with `pytest -q` (6 passed) and `python -m pipeline.audio_io data/samples/clip1_clean_30s.mp4` (`audio_16k.wav` + `audio_48k.wav` probed at 16 kHz/48 kHz PCM, RTF=0.010).
- 2026-11-25 — Phase 1 Step 1 (`pipeline/config.py`, `pyproject.toml`, `tests/test_config.py`; pinned `pytest==8.4.2`) — verified with `pytest -q` (3 passed) and `python -m pipeline.config`.
- 2026-11-25 — Phase 0 clips created & verified: `clip1_clean_30s.mp4` (NASA ISS), `clip2_movie_30s.mp4` & `clip3_dialogue_60s.mp4` (Tears of Steel CC-BY) — verified with `ffprobe` (48 kHz AAC/H.264) and `faster-whisper` small on CUDA. Phase 0 complete.
- 2026-11-25 — Phase 0 toolchain setup: installed FFmpeg 9.1, created Python 3.10 `.venv`, installed `torch==2.14.1+cu126` + Phase 0 packages in `requirements.txt`, created `.gitignore`, ran `git init` — verified `ffmpeg`, `ffprobe`, `torch.cuda.is_available() == True`, and `git status`.
- 2026-11-25 — Agent rules created (AGENTS.md, CLAUDE.md, PROGRESS.md, skills). No code yet.
