# Implementation Plan: Real-Time AI Movie Dubbing (English $\to$ Khmer)

This document is the step-by-step engineering plan to build the project from **zero to a working real-time dubbing prototype**, calibrated specifically to your current machine and moving from simple offline experiments to live streaming.

---

## 0. Hardware & Environment Baseline (Verified on This Machine)

Before choosing models or writing pipeline code, this plan accounts for your actual workstation specs:
* **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**, Driver 592.00 / CUDA 13.1 capable)
* **RAM & CPU:** 16 GB System RAM, 16 logical CPU threads
* **Current Gaps to Fix in Phase 0:**
  * PyTorch is currently CPU-only (`torch+cpu`).
  * `ffmpeg` is not installed in system `PATH`.
  * No isolated `.venv` exists yet for the project.

### Why 4 GB VRAM Shapes the Plan
* **Phases 1–3 (Offline Batch Mode)** run **100% locally on your RTX 3050** by executing steps sequentially (extract $\to$ separate $\to$ transcribe $\to$ translate $\to$ synthesize $\to$ mix) and freeing VRAM between stages.
* **Phases 4–5 (Real-Time Streaming)** require keeping ASR + Translation + TTS + Separation loaded *simultaneously* (~12–24 GB VRAM). During Phase 4, you will build and test the streaming architecture locally with lightweight components, then deploy heavy GPU workers to a cloud GPU (e.g., Nvidia L4 / RTX 4090) while running the client player locally.

---

## Target Directory Structure

Create modules incrementally as you reach each phase (do not build empty folders upfront):

```text
Movie-Translation-realtime/
├── data/
│   └── samples/                 # 3 standardized test clips (clean, movie stereo, multi-speaker)
├── output/                      # Generated intermediate WAVs, segments.json, dubbed MP4s
├── pipeline/
│   ├── audio_io.py              # FFmpeg wrappers: extract audio, 5.1 center check, muxing
│   ├── separation.py            # Demucs / MDX-Net vocal vs M&E stem separation
│   ├── asr.py                   # faster-whisper transcription + word timestamps
│   ├── diarization.py           # Speaker turn clustering + gender/character mapping
│   ├── translate.py             # Context-aware colloquial English -> Khmer translation
│   ├── tts.py                   # Khmer TTS (edge-tts baseline -> F5-TTS/MMS-TTS)
│   └── mixer.py                 # Time-stretching (atempo/WSOLA) + sidechain ducking
├── streaming/
│   ├── ring_buffer.py           # Audio chunk sliding window & sync clock
│   ├── worker.py                # Async VAD-gated streaming pipeline + deadline fallback
│   └── server.py                # FastAPI + WebSocket server for synced browser player
├── benchmarks/
│   └── profile_rtf.py           # Real-Time Factor & latency profiler
├── run_offline_dub.py           # CLI entry point for Phases 1–3
└── IMPLEMENTATION_PLAN.md       # This file
```

---

## Phase 0: Toolchain & Test Dataset Setup (Day 1)

**Goal:** Prepare a reproducible environment and 3 fixed test videos so you can measure every improvement objectively.

### Tasks
1. **Install `ffmpeg`:** Install FFmpeg on Windows (e.g., via `winget install Gyan.FFmpeg`) and verify `ffmpeg -version` and `ffprobe -version` work in PowerShell.
2. **Create a Python Virtual Environment:** Set up `.venv` inside `d:\Movie-Translation-realtime` using Python 3.10 so packages stay isolated from global user packages.
3. **Install CUDA-enabled Core Libraries:**
   * PyTorch with CUDA support (so your RTX 3050 runs AI inference instead of CPU).
   * `faster-whisper` (uses CTranslate2, fits `small`/`medium` models comfortably in 4 GB VRAM).
   * `edge-tts` (fast, zero-VRAM Khmer neural voices `km-KH-PisethNeural` and `km-KH-SreymomNeural` for early baselines).
   * `soundfile`, `numpy`, `scipy`.
4. **Create 3 Standardized Test Clips (`data/samples/`):**
   * `clip1_clean_30s.mp4`: 30 seconds, 1 clear English speaker, no background music (e.g., documentary/talk).
   * `clip2_movie_30s.mp4`: 30 seconds, English movie clip with background music and sound effects.
   * `clip3_dialogue_60s.mp4`: 60 seconds, 2+ speakers (male & female) talking back and forth.

### Exit Criteria
* `ffmpeg -version` succeeds.
* `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.
* All 3 test clips play cleanly and exist in `data/samples/`.

---

## Phase 1: "Hello Khmer" Offline POC (Week 1)

**Goal:** Build the simplest working end-to-end pipeline on `clip1_clean_30s.mp4`. Ignore background music, multiple voices, and streaming for now.

### Data Flow
```text
clip1_clean_30s.mp4
  │
  ├─► [audio_io.py]   Extract 16 kHz mono WAV
  ├─► [asr.py]        faster-whisper (small, float16) -> JSON segments with start/end timestamps
  ├─► [translate.py]  Translate English segments -> colloquial Khmer
  ├─► [tts.py]        Synthesize each Khmer line via edge-tts
  ├─► [mixer.py]      Speed-match each clip (atempo) to fit [start, end] & assemble timeline
  └─► [audio_io.py]   Replace video audio track -> output/clip1_khmer.mp4
```

### Key Engineering Detail: The Intermediate `segments.json` Contract
Save every run's intermediate data to disk so you can inspect errors in any single stage without re-running everything:
```json
[
  {
    "id": 0,
    "start": 1.24,
    "end": 3.80,
    "speaker": "SPEAKER_00",
    "text_en": "I don't think you understand what you're dealing with.",
    "text_km": "ខ្ញុំមិនគិតថាអ្នកយល់ពីអ្វីដែលអ្នកកំពុងប្រឈមមុខនោះទេ។",
    "tts_audio_path": "output/tmp/seg_000.wav",
    "tts_duration": 3.10,
    "speed_ratio": 1.21
  }
]
```

### Tasks
1. Write `pipeline/audio_io.py`: Extract 16 kHz mono WAV for ASR and 48 kHz WAV for mixing.
2. Write `pipeline/asr.py`: Run `faster-whisper` (`small`, `vad_filter=True`) to generate timestamped English segments.
3. Write `pipeline/translate.py`: Start with a reliable LLM or translation API (or local `NLLB-200-distilled-600M` if testing fully offline) with explicit instructions for spoken, concise Khmer.
4. Write `pipeline/tts.py`: Generate per-segment audio using `edge-tts` (`km-KH-PisethNeural`).
5. Write `pipeline/mixer.py`:
   * Measure `tts_duration` vs. `slot_duration = end - start`.
   * If `tts_duration > slot_duration`, speed up slightly via FFmpeg `atempo` (clamped to `1.0 <= ratio <= 1.30` so speech never sounds cartoonish).
   * Place each segment at its exact `start` millisecond on a silent 48 kHz canvas.
6. Mux the new audio track back onto `clip1_clean_30s.mp4`.

### Exit Criteria
* Running `python run_offline_dub.py data/samples/clip1_clean_30s.mp4` produces a playable MP4 where Khmer speech aligns cleanly with the video timeline.

---

## Phase 2: Movie Audio Preservation (Music & SFX) (Week 2)

**Goal:** Make `clip2_movie_30s.mp4` sound like a real movie dub by keeping explosions, ambience, and orchestral music intact.

### Tasks
1. **Channel-Aware Extraction (`audio_io.py`):**
   * Use `ffprobe` to check channel count (`channels`).
   * **5.1 Surround Shortcut:** If `channels == 6`, extract the **Center (`FC`)** channel as the dry dialogue candidate for ASR, and mix `FL + FR + LFE + BL + BR` into the background Music & Effects (`bg_me.wav`) track.
2. **Neural Vocal Separation Fallback (`separation.py`):**
   * For standard Stereo (2.0) videos, run `demucs` (`htdemucs`, `--two-stems=vocals`) or `audio-separator` (MDX-Net ONNX, lower VRAM) to split audio into `vocals.wav` and `no_vocals.wav`.
   * Ensure Demucs model is explicitly unloaded (`del model; torch.cuda.empty_cache()`) after separation so the 4 GB GPU stays free for Whisper.
3. **ASR on Clean Vocals:** Feed `vocals.wav` (not raw mixed movie audio) to `faster-whisper` to sharply reduce misheard lyrics/background noise hallucinations.
4. **Sidechain Ducking (`mixer.py`):**
   * Instead of hard-cutting background music, use FFmpeg `sidechaincompress` (or envelope ducking) so `no_vocals.wav` drops by **-6 dB to -10 dB** only during active Khmer dialogue, then swells back naturally during pauses.

### Exit Criteria
* `clip2_movie_30s.mp4` outputs with clear Khmer dialogue while the original movie soundtrack and sound effects play smoothly underneath.

---

## Phase 3: Multi-Speaker Voices & Natural Khmer Dialogue (Weeks 3–4)

**Goal:** Give different characters distinct voices and fix stiff, overly formal machine translation on `clip3_dialogue_60s.mp4`.

### Tasks
1. **Speaker Diarization (`diarization.py`):**
   * Add speaker turn detection using `pyannote/speaker-diarization-3.1` (or WhisperX diarization) on `vocals.wav` to assign `SPEAKER_00`, `SPEAKER_01`, etc., to each segment in `segments.json`.
   * Estimate speaker pitch ($F_0$ median via `librosa`/`scipy` or `torchaudio`) per speaker ID to auto-classify male vs. female / deeper vs. brighter voices.
2. **Multi-Voice Routing & Cloning Evaluation (`tts.py`):**
   * **Fast Multi-Voice Baseline:** Map Male speakers to `km-KH-PisethNeural` and Female speakers to `km-KH-SreymomNeural`, applying slight pitch/rate offsets (`+5%`, `-5%`) if 2+ characters share the same gender.
   * **Zero-Shot Voice Cloning Upgrade (Benchmark):** Test open-source Khmer cloning models (`sarunvisoth/khmer-tts-demo` F5-TTS or `muyleanging/VoxPocket-TTS-Khmer`) using a 3–5 second slice of `vocals.wav` per `SPEAKER_ID` as the reference voice prompt. *(Note: On 4 GB VRAM, test this in FP16/chunked offline mode or via a temporary cloud GPU notebook to measure quality and VRAM consumption).*
3. **Context-Window Movie Translation (`translate.py`):**
   * Pass a rolling window of the **previous 3 lines + current speaker ID** to the translator so it resolves pronouns (`he`/`she`/`they`) and social registers (`បង/អូន`, `អញ/ហែង`, `លោក/អ្នក`).
   * Add a **Syllable-Budget Hint** in the prompt based on `slot_duration` (e.g., *"Target max ~10–12 spoken syllables for a 2.2s slot"*) to minimize aggressive speed-stretching in the mixer.
   * Normalize numbers, symbols, and English proper nouns (e.g., character names) before sending text to Khmer TTS.

### Exit Criteria
* `clip3_dialogue_60s.mp4` accurately alternates between distinct male/female Khmer voices across scene cuts, using natural spoken Khmer phrasing.

---

## Phase 4: Latency Profiling & Streaming Conversion (Weeks 5–6)

**Goal:** Measure exact speed bottlenecks and convert the batch pipeline into a chunk-based streaming engine targeting **2–5 seconds end-to-end latency**.

### Tasks
1. **Build the RTF & Latency Profiler (`benchmarks/profile_rtf.py`):**
   * Measure and log execution time per stage divided by clip duration:
     $$\text{RTF} = \frac{\text{Processing Time (s)}}{\text{Audio Duration (s)}}$$
   * Record separate numbers for: Separation RTF, Diarization RTF, ASR RTF, MT latency (ms), TTS RTF, and Mixing latency (ms).
   * Identify which steps run $> 0.5\times$ real time on your RTX 3050 vs. what needs a cloud GPU (Nvidia L4 / RTX 4090).
2. **Streaming Ingestion & VAD Gating (`streaming/ring_buffer.py`):**
   * Read incoming audio in 500ms PCM frames into a ring buffer.
   * Run **Silero VAD** on CPU (<1ms per frame) to detect speech onset and pauses (`min_silence_duration_ms=350`). Flush complete or semi-complete speech chunks (1.5s–3.5s) as soon as a pause/clause boundary occurs rather than waiting 30 seconds.
3. **Streaming ASR + Clause Translation (`streaming/worker.py`):**
   * Replace batch Whisper with **Whisper-Streaming** (sliding window with Local Agreement) or a streaming ASR endpoint so finalized words emit immediately.
   * Trigger simultaneous translation on clause boundaries (commas, pauses, or Wait-$k$ policy).
4. **Acoustic Deadline & Fallback Controller (`streaming/worker.py`):**
   * Assign every audio chunk a hard playback deadline (`chunk_timestamp + buffer_delay`, e.g., `+4.0s`).
   * **Graceful Degradation:**
     * If voice-cloned TTS won't finish before the deadline $\to$ fall back to fast `edge-tts` / lightweight VITS.
     * If even fast TTS misses the deadline $\to$ crossfade smoothly back to original audio and push a live **Khmer subtitle** overlay instead of freezing playback.

### Exit Criteria
* Pipeline processes a continuous 10-minute audio stream asynchronously with an average output delay $\le 4.5\text{s}$ and zero cumulative audio drift.

---

## Phase 5: Real-Time Player & Delivery Prototype (Weeks 7–8)

**Goal:** Build the user-facing prototype where you press Play and experience real-time dubbed playback.

### Pick ONE Initial Product Surface
* **Recommended Prototype: Local Synced Web Player (`streaming/server.py` + Minimal Web UI)**
  * **Why first?** Zero Widevine DRM conflicts, works seamlessly with any MP4/YouTube-downloaded test film or non-DRM stream, and lets you control exact video delay in milliseconds.
  * **How synchronization works:**
    1. Frontend HTML5 `<video>` loads the movie and **mutes** its native audio element (or routes original audio through Web Audio API).
    2. Backend streams audio chunks ahead of the playhead ($t + 4.0\text{s}$), processes them through the streaming pipeline, and pushes mixed Khmer PCM/Opus audio chunks + subtitles back over a **WebSocket**.
    3. Frontend holds video playback for **4.0 seconds** during initial buffer pre-roll, then plays video at $t$ synchronized to incoming dubbed audio chunks at $t$.
* *(Future Extensions after Prototype Works)*:
  * **B2B Live Broadcast Relay:** FFmpeg RTMP/HLS ingest $\to$ 4s delay buffer $\to$ HLS output for live sports/esports.
  * **Browser Extension:** `captureStream()` / `AudioWorklet` interception for open web HTML5 `<video>` players (non-DRM sites like YouTube).

### Exit Criteria
* A user opens the web player, clicks Play, waits ~4 seconds for the initial buffer to fill, and watches an English video with live-generated Khmer dubbing, preserved background music, and fallback subtitles.

---

## Phase 6: Quantitative Quality & Cost Verification (Ongoing)

Before considering any deployment or business pilot, run an automated check on 10 diverse test clips (action, drama, tech tutorial, sports):
1. **Transcription Accuracy:** Word Error Rate ($\text{WER} < 10\%$) on clean dialogue.
2. **Translation Quality:** Native Khmer speaker review (1–5 scale for naturalness & correct pronoun registers).
3. **Sync Error:** Average $|\Delta t| \le 350\text{ms}$ between original dialogue window and dubbed audio.
4. **System Reliability:** Fallback rate ($< 5\%$ dropped segments) over a 60-minute continuous video test.
5. **Cloud Cost Calculation:** Measured GPU hours per stream hour on target deployment hardware (e.g., Nvidia L4) vs. expected pricing model.
