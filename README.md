# Real-Time AI Movie & Video Dubbing (English $\to$ Khmer)

> An engineering blueprint, feasibility study, and pre-implementation guide for building an AI-powered real-time movie/video dubbing system with low latency (2–5s), speaker timbre preservation, and background audio separation for the Khmer language.

---

## 📌 Project Overview

This repository explores the technical architecture, feasibility analysis, linguistic challenges, and commercial business model of translating and dubbing foreign video dialogue (English) into colloquial, expressive **Khmer** speech in real time.

```
Movie Playback (English Audio)
              │
              ▼
    Audio Source Separation
   (Dialogue vs Music/SFX)
              │
              ├──────────────────────────────────┐
              ▼ (Dry Voice)                      ▼ (Background Track)
      Streaming ASR (Whisper)                    │
              │                                  │
              ▼ (English Text)                   │
    Simultaneous Translation                     │
    (Colloquial Khmer + Register)                │
              │                                  │
              ▼ (Khmer Text)                     │
   Voice-Cloned Streaming TTS                    │
   (Khmer Acoustic Model + Timbre)               │
              │                                  │
              ▼ (Khmer Speech)                   │
              └───────────────┬──────────────────┘
                              ▼
                     Audio Mixer & Ducking
                              │
                              ▼
           Synchronized Khmer Dubbed Stream
                 (~2–4 Second Buffer)
```

---

## 📚 Master Documentation

For the complete technical feasibility breakdown, mathematical latency budgeting, 7-level learning curriculum, unit economics, and 4-week study plan, read:

👉 **[AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md](file:///d:/Movie-Translation-realtime/AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md)**

---

## 🧭 Key Sections in the Blueprint

1. **Executive Summary & Problem Statement** — Why traditional dubbing is slow/expensive and what gap this solves.
2. **Competitive Landscape** — Analysis of ElevenLabs, Deepdub, Meta SeamlessStreaming, and the low-resource Khmer white space.
3. **The 7-Level Learning Curriculum** — Structured guide covering Audio DSP, ASR, Simultaneous MT, Voice-Cloning TTS, Diarization, Audio Separation, and Real-Time Systems.
4. **Latency Budget & RTF Formula** — Detailed breakdown of how to fit the pipeline within a 2–5 second playback delay.
5. **The Khmer Low-Resource Deep Dive** — Handling unspaced text tokenization, pronoun/register shifts (`បង/អូន/អញ/ហែង`), G2P, and syllable duration expansion.
6. **Cascaded vs. End-to-End S2ST** — Why a cascaded pipeline is the only viable architecture for Khmer today.
7. **Build vs. Use Matrix** — What to build from scratch vs. what pre-trained foundations to leverage.
8. **Quantitative Evaluation Metrics** — Automated benchmarks for WER, COMET/BLEU, MOS, speaker similarity, and temporal delta.
9. **GPU Sizing & Unit Economics** — Cloud GPU costs per stream hour, why B2C consumer streaming is unprofitable, and why B2B live broadcast relay (sports/esports) is the winning business model.
10. **Legal & DRM Guardrails** — Managing movie copyright, Widevine DRM restrictions, and actor publicity rights.
11. **Proof of Concept (POC) Roadmap** — Progressive path from a 30-second offline script to a 5-minute batch MVP to a real-time stream.
12. **4-Week Pre-Coding Study Schedule** — Exact milestones to benchmark models and validate feasibility before writing production code.

---

## 🏗️ Target Project Structure

```text
Movie-Translation-realtime/
├── AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md  # Comprehensive technical & business guide
├── README.md                            # Quickstart & project index
├── benchmarks/                          # Latency, WER, and RTF test scripts
│   ├── test_asr_latency.py
│   ├── test_khmer_mt_quality.py
│   └── test_tts_rtf.py
├── data/
│   ├── samples/                         # 30-second test audio/video clips
│   └── glossaries/                      # Movie domain English-Khmer glossaries
├── pipeline/
│   ├── audio_separation/                # Demucs / MDX-Net stem extraction
│   ├── vad_diarization/                 # Silero VAD + PyAnnote clustering
│   ├── asr/                             # Streaming Whisper engine
│   ├── translation/                     # LLM / NMT simultaneous translator
│   ├── tts/                             # Khmer voice cloning synthesizer
│   └── mixer/                           # DSP ducking, WSOLA time-stretcher
├── streaming/
│   ├── buffer_manager.py                # Ring buffer & playback deadline monitor
│   └── webrtc_gateway.py                # Low-latency streaming transport
└── poc_offline_runner.py                # POC 0 offline 30-second pipeline runner
```
