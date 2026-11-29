# AI-Powered Real-Time Movie Dubbing (English $\to$ Khmer)
## Comprehensive Technical Feasibility Study, Engineering Curriculum & Project Blueprint

---

## Table of Contents
1. [Executive Summary & Problem Definition](#1-executive-summary--problem-definition)
2. [Market & Competitor Intelligence](#2-market--competitor-intelligence)
3. [The 7-Level Technical Learning Curriculum](#3-the-7-level-technical-learning-curriculum)
4. [Latency Budgeting & Real-Time Factor (RTF) Analysis](#4-latency-budgeting--real-time-factor-rtf-analysis)
5. [Khmer Low-Resource Linguistic & Acoustic Deep Dive](#5-khmer-low-resource-linguistic--acoustic-deep-dive)
6. [Target Architecture: Cascaded vs. End-to-End S2ST](#6-target-architecture-cascaded-vs-end-to-end-s2st)
7. [Component Strategy: Build vs. Use Matrix](#7-component-strategy-build-vs-use-matrix)
8. [Evaluation Framework & Benchmarking Metrics](#8-evaluation-framework--benchmarking-metrics)
9. [GPU Infrastructure & Unit Economics Model](#9-gpu-infrastructure--unit-economics-model)
10. [Legal, Copyright, DRM & Ethical Guardrails](#10-legal-copyright-drm--ethical-guardrails)
11. [Step-by-Step Proof of Concept (POC) & MVP Progression](#11-step-by-step-proof-of-concept-poc--mvp-progression)
12. [Actionable 4-Week Pre-Coding Study Schedule](#12-actionable-4-week-pre-coding-study-schedule)

---

## 1. Executive Summary & Problem Definition

### 1.1 The Core Problem
Cambodian audiences consume immense volumes of international video content (Hollywood movies, Thai dramas, Chinese series, Japanese anime, and Western educational/technical videos). However:
- **Literacy and Subtitle Fatigue:** Reading fast-paced subtitles is mentally exhausting and excludes non-fluent readers, children, and elderly demographics.
- **Traditional Dubbing Costs & Time:** Professional studio dubbing in Cambodia costs \$30–\$80 per finished minute and takes weeks of voice-actor scheduling, studio time, mixing, and licensing.
- **Unaddressed Long-Tail Video:** Millions of hours of live streams, sports, YouTube tutorials, documentaries, and niche films are never dubbed.

### 1.2 The Proposed Solution
An AI-driven pipeline that intercepts foreign audio in real time, isolates speech from ambient music and sound effects, transcribes, translates into culturally appropriate colloquial Khmer, synthesizes natural Khmer speech retaining the original character's vocal timbre and emotional delivery, and re-mixes it over the original soundtrack with an imperceptible or manageable playback delay (2–5 seconds).

```
[ Movie / Video Playback ]
           │ (Foreign Audio Stream)
           ▼
[ Streaming Audio Separation ] ───► [ Isolated Music & Sound Effects ]
           │                                      │
           ▼ (Dry Speech)                         │
[ VAD & Speaker Diarization ]                     │
           │                                      │
           ▼ (Speaker Vectors + Chunks)            │
[ Streaming ASR (Speech-to-Text) ]                │
           │                                      │
           ▼ (Text Stream)                        │
[ Simultaneous MT (Contextual Khmer) ]            │
           │                                      │
           ▼ (Khmer Text + Style Tags)            │
[ Streaming Khmer Multi-Speaker TTS ]             │
           │                                      │
           ▼ (Synthesized Khmer Voice)            │
[ Audio Ducking & Re-Mixing Engine ] ◄────────────┘
           │
           ▼
[ Synchronized Khmer Dubbed Stream ] (Delay: ~2–4 seconds)
```

### 1.3 Target Users & Customer Archetypes
```
Target Users
    ├── Cambodian Movie & Series Viewers (Home entertainment, streaming)
    ├── Live Esports & Sports Audiences (Premier League, Mobile Legends, UFC)
    ├── Self-Taught Students & Professionals (English tech/educational YouTube videos)
    ├── Local OTT & TV Networks (Sabay, Soyo, local broadcasters wanting catalog scale)
    └── Content Creators & Multi-Channel Networks (Creators wanting regional SEA reach)
```

---

## 2. Market & Competitor Intelligence

Before writing code, analyze what exists, what they charge, and what white space remains open.

| Solution / Project | Primary Function | Real-Time? | Khmer Supported? | Architecture | Critical Limitation for Real-Time Movie Dubbing |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **ElevenLabs Dubbing** | Studio video localization | ❌ (Batch: 5–15 min) | ⚠️ Partial (low quality) | Proprietary Cloud API | Purely offline; high cost per minute (\$0.30–\$0.50/min); voice cloning for Khmer is robotic. |
| **Deepdub.ai** | Hollywood movie dubbing | ❌ (Batch: Days) | ❌ No | Enterprise B2B Studio | Requires human audio engineers in the loop; strictly high-budget enterprise. |
| **Meta SeamlessM4T / SeamlessStreaming** | Direct Speech-to-Speech (S2ST) | ✅ Yes (Research) | ❌ Very poor/None | Open-Source Neural Model | Untrained on Khmer voice data; acoustic hallucinations; no M&E audio separation. |
| **HeyGen / Rask.ai** | Video translation & lip-sync | ❌ (Batch: 10–20 min) | ⚠️ Basic | Cloud SaaS | Optimized for single-speaker talking heads; destroys background audio; expensive. |
| **Zoom / Teams Live Translation** | Video call translation | ✅ Yes (<2 sec) | ❌ No | Cloud Microservices | Robotic monotone TTS; no voice cloning; single-speaker focus; no ambient audio handling. |
| **YouTube Auto-Dubbing (Aloud)** | Multilingual video audio tracks | ❌ (Pre-rendered) | ⚠️ Experimental | Internal Google Pipeline | Only available to select top creators; pre-rendered only; limited emotional range. |

### The Market White Space
1. **The Low-Resource Regional Moat:** Global giants prioritize Spanish, French, German, Japanese, and Hindi. Khmer is neglected. Building high-quality Khmer voice embeddings, colloquial translation dictionaries, and natural TTS creates an unassailable regional defensibility.
2. **Ambient Sound Preservation in Streaming:** Existing live translation tools strip out background noise completely. A system that preserves the explosions, orchestral score, and subtle room acoustics while replacing only the voice represents a dramatic leap in immersion.

---

## 3. The 7-Level Technical Learning Curriculum

To design this system without guessing, master the following core disciplines in sequential order:

```
Level 7: Real-Time & Streaming Systems (WebSockets, WebRTC, Buffers, Async)
   ▲
Level 6: Audio Source Separation (Demucs, MDX-Net, Spleeter, Surround DSP)
   ▲
Level 5: Speaker Diarization & Tracking (PyAnnote, ECAPA-TDNN, d-vectors)
   ▲
Level 4: Text-to-Speech & Voice Cloning (VITS, StyleTTS2, F5-TTS, Vocoders)
   ▲
Level 3: Contextual Machine Translation (Simultaneous MT, Wait-k, Register)
   ▲
Level 2: Automatic Speech Recognition (Whisper Streaming, Conformer, VAD)
   ▲
Level 1: Audio Signal Processing Fundamentals (Sampling, Channels, DSP)
```

### Level 1 — Audio Signal Processing Fundamentals
- **Sampling Rates ($f_s$):** Understand why 16 kHz is standard for ASR models (Whisper, Conformer), 24 kHz/44.1 kHz is standard for studio TTS vocoders, and 48 kHz is mandatory for movie audio tracks. Learn polyphase resampling.
- **Audio Formats & Encodings:** Pulse Code Modulation (PCM 16-bit linear), IEEE floating-point PCM, lossy containers (AAC, Opus, MP3).
- **Spectrograms & Acoustics:** Short-Time Fourier Transform (STFT), Mel-scale filterbanks, frequency vs. time trade-offs, hop length, and window size ($N_{\text{FFT}}$).
- **Multi-Channel Topologies:** Stereo downmixing vs. 5.1/7.1 Surround. *(Crucial trick: In 5.1 AC3 audio, dialogue is almost completely isolated on Channel 3: Center, while Music & Effects live on Front/Surround channels).*
- **Essential Tooling:** FFmpeg CLI, `librosa`, `soundfile`, `pydub`, `torchaudio`.

### Level 2 — Speech Recognition & Voice Activity Detection (ASR & VAD)
- **Voice Activity Detection (VAD):** Why running heavy ASR on silent or music-only scenes wastes GPU cycles. Study Silero VAD (sub-millisecond frame classification).
- **Streaming ASR Architectures:**
  - *Transducer / RNN-T models:* Causal convolutional encoders emitting tokens with strict lookahead windows.
  - *Chunk-based Attention:* Whisper with overlapping sliding windows and Local Agreement algorithms (e.g., Whisper-Streaming).
- **Timestamp Alignment:** Word-level timestamps via cross-attention weights or CTC forced alignment.

### Level 3 — Translation (Contextual & Simultaneous MT)
- **Literal vs. Idiomatic Localization:** Why word-for-word translation fails in film. Translating *"Break a leg"* or *"What's good, man?"* into Khmer requires colloquial semantic transfer, not mechanical lookup.
- **Simultaneous MT Strategies:**
  - *Wait-$k$ Policy:* The model reads $k$ source tokens, then begins generating target tokens concurrently.
  - *Clause/Punctuation Boundary Segmentation:* Translating complete thought-units rather than full paragraphs.
- **LLM Prompt Engineering for Subtitling/Dubbing:** Conditioning LLMs (Llama-3, Qwen-2.5, Gemma-2) with character personas, social registers, and syllable length caps.

### Level 4 — Text-to-Speech (TTS) & Voice Cloning
- **Acoustic Models vs. Neural Vocoders:**
  - Acoustic models convert text/phonemes into Mel-spectrograms (FastSpeech2, VITS, StyleTTS2).
  - Vocoders convert Mel-spectrograms into audible PCM waveforms (HiFi-GAN, BigVGAN).
- **Zero-Shot Voice Cloning:** Extracting a continuous speaker embedding (d-vector or ECAPA-TDNN) from 3 seconds of reference audio and injecting it into the acoustic model conditioning layers.
- **Prosody & Emotion Modeling:** Pitch ($F_0$), energy contours, and speaking duration control.
- **Phonemization & Grapheme-to-Phoneme (G2P):** Converting written script into International Phonetic Alphabet (IPA) representations.

### Level 5 — Speaker Diarization & Identity Tracking
- **The "Who Spoke When" Problem:** Segmenting continuous audio into speaker turns.
- **Online vs. Offline Diarization:** Offline diarization clusters over the full audio file. Streaming diarization requires online sliding-window clustering (e.g., PyAnnote streaming or causal spectral clustering).
- **Character Memory Store:** Keeping an in-memory session cache of character embeddings so that Tony Stark keeps Voice Profile A and Captain America keeps Voice Profile B throughout a 2-hour movie.

### Level 6 — Audio Separation & Mixing
- **Source Separation Models:** Open-source architectures: Demucs (Hybrid Transformer HTDemucs), MDX-Net, Spleeter.
- **Stem Isolation:** Isolating 2 stems (Vocals vs. Instrumental/M&E) or 4 stems (Vocals, Drums, Bass, Other).
- **Dynamic Range Control & Ducking:** Sidechain compression in software (FFmpeg `sidechaincompress` or WebAudio DynamicsCompressorNode) to dip music volume by 6–10 dB whenever synthesized Khmer dialogue is active.

### Level 7 — Real-Time Systems, Concurrency & Networking
- **Streaming Transport Protocols:** WebSockets (duplex JSON/Binary) vs. WebRTC (ultra-low latency RTP audio streaming) vs. chunked HTTP/Server-Sent Events (SSE).
- **Backpressure & Queue Management:** Asynchronous queue design (Python `asyncio`, Celery, Redis Streams). What happens when TTS processing runs 200ms slower than real time?
- **Real-Time Factor (RTF):**
  $$\text{RTF} = \frac{\text{Processing Time (seconds)}}{\text{Duration of Audio (seconds)}}$$
  If $\text{RTF} \ge 1.0$, the pipeline falls behind and experiences audio dropouts. For real-time streaming, target $\text{RTF} \le 0.35$ per component.

---

## 4. Latency Budgeting & Real-Time Factor (RTF) Analysis

To deliver Khmer dubbing with a **3.5-second total delay**, every stage must operate under a strict execution budget:

```
Incoming Audio Chunk (800ms)
       │
       ▼
[ Separation & VAD ] ─────── Budget: 150ms  (RTF: ~0.18)
       │
       ▼
[ Streaming ASR ] ────────── Budget: 400ms  (RTF: ~0.50)
       │
       ▼
[ Streaming MT ] ─────────── Budget: 300ms  (Time-to-first-token: ~150ms)
       │
       ▼
[ Voice-Cloned TTS ] ─────── Budget: 600ms  (RTF: ~0.75 on first chunk)
       │
       ▼
[ Mixing & DSP ] ─────────── Budget: 50ms   (Native C++/FFmpeg)
       │
       ▼
[ Network Transport ] ────── Budget: 200ms  (WebRTC / WebSocket round-trip)
─────────────────────────────────────────────────────────────────────────
Cumulative Pipeline Latency : ~1,700ms (1.7 seconds)
Safety Playback Buffer      : ~1,800ms (1.8 seconds)
─────────────────────────────────────────────────────────────────────────
TOTAL PERCEIVED DELAY       : ~3,500ms (3.5 seconds)
```

```
PIPELINE EXECUTION TIMELINE (Gantt representation)

0.0s        0.8s        1.6s        2.4s        3.2s        4.0s
├── Ingest ─┤
            ├── Sep/VAD ┤
                        ├── ASR ────┤
                                    ├── MT ─────┤
                                                ├── TTS ────┤
                                                            ├── Mix & Playback ──► User Hears Audio (~3.5s)
```

---

## 5. Khmer Low-Resource Linguistic & Acoustic Deep Dive

Khmer represents a unique set of Natural Language Processing and speech synthesis challenges that break off-the-shelf Western AI tools:

```
                       KHMER LINGUISTIC PIPELINE
                                   │
       ┌───────────────────────────┴───────────────────────────┐
       ▼                                                       ▼
[ No Inter-Word Spacing ]                             [ Social Registers ]
"ខ្ញុំមិនគិតថាអ្នកយល់ទេ"                                       Relationship-dependent:
Must be segmented into:                               - Formal / Polite: ខ្ញុំ / លោក
[ខ្ញុំ] [មិន] [គិត] [ថា] [អ្នក] [យល់] [ទេ]                      - Intimate / Family: បង / អូន
Via CRF / Neural Segmenter                            - Vulgar / Action: អញ / ហែង
       │                                                       │
       └───────────────────────────┬───────────────────────────┘
                                   │
                                   ▼
                   [ Complex Script & G2P Rules ]
                   - Consonant clusters (ជើងអក្សរ)
                   - Series 1 (អ៊) vs Series 2 (អ) vowels
                   - Inherent vowels & diacritics
                                   │
                                   ▼
                   [ Syllable Expansion & Cadence ]
                   - English: "Watch out!" (2 syllables, ~0.6s)
                   - Khmer: "ប្រយ័ត្នខ្លួន!" (3 syllables, ~1.1s)
                   - Requires duration compression (DSP / TTS rate)
```

### 5.1 Word Segmentation (`ការកាត់ពាក្យ`)
Standard LLM Byte-Pair Encoding (BPE) tokenizers (like raw OpenAI tiktoken or Llama tokenizers) break unsegmented Khmer text into isolated Unicode byte fragments. This leads to:
- $3\times$ higher token counts.
- High inference latency.
- High hallucination rates.

**Solution:** Pre-tokenize Khmer text with a specialized segmenter (e.g., `KhmerNLP`, `sefr_cut`, or a custom fine-tuned RoBERTa model) before feeding it into translation and phonemization modules.

### 5.2 Social Hierarchy & Pronoun Shifts
In English, characters say *"I"* and *"you"*. In Khmer movie dubbing, literal translation (`ខ្ញុំ` and `អ្នក`) sounds unnatural and destroys character dynamics.
- An action hero addressing an enemy must use aggressive pronouns (`អញ` / `ហែង`).
- A husband speaking to his wife uses relational terms (`បង` / `អូន`).
- A citizen speaking to royalty uses royal register (`ព្រះករុណា`).

**Solution:** In the MT system prompt, maintain a running **Character Relationship Matrix**:
```json
{
  "source_speaker": "Tony Stark",
  "target_listener": "Peter Parker",
  "social_dynamic": "Mentor to Mentee / Elder to Youth",
  "recommended_pronouns": {
    "speaker": "ពូ / យើង",
    "listener": "ឯង / ក្មួយ"
  }
}
```

### 5.3 Syllable Expansion & Speech-Rate Clamping
Khmer translations are frequently 20%–35% longer in syllable count than concise English phrases. If an actor speaks for 1.5 seconds, the Khmer translation might take 2.2 seconds to speak naturally.
- **Lexical Compression:** The translation model must be instructed: *"Translate concisely to match target duration. Prefer short colloquial Khmer words over lengthy formal phrasing."*
- **Acoustic Clamping:** If the duration is still 15% too long, use a WSOLA (Waveform Similarity Overlap-Add) time-stretching algorithm to accelerate the audio without creating a high-pitched "chipmunk" artifact.

---

## 6. Target Architecture: Cascaded vs. End-to-End S2ST

```
========================================================================================
APPROACH A: CASCADED MICROSERVICES (RECOMMENDED FOR PRODUCTION TODAY)
========================================================================================
[Audio In] ──► [Audio Separation] ──► [VAD/Diarization] ──► [Streaming ASR]
                                                                  │
[Audio Out] ◄── [Audio Mixer] ◄── [Khmer TTS + Cloning] ◄── [Simultaneous MT]

• Pros: Completely modular; debuggable; custom glossaries/pronouns; uses available models.
• Cons: Latency stacks across 4 independent stages; error propagation (bad ASR = bad MT).

========================================================================================
APPROACH B: DIRECT END-TO-END SPEECH-TO-SPEECH (THEORETICAL TARGET)
========================================================================================
[Audio In] ──► [Source Separation] ──► [Unified S2ST Neural Network] ──► [Audio Mixer] ──► [Audio Out]

• Pros: Lower latency; native emotion & timbre preservation; no intermediate text bottleneck.
• Cons: Black box; requires millions of hours of paired En-Km speech audio (does not exist);
        cannot force character names or custom translation glossaries.
========================================================================================
```

**Architectural Decision:** **Adopt Approach A (Cascaded Pipeline)**. Approach B is currently impossible for Khmer due to the lack of massive paired voice datasets.

---

## 7. Component Strategy: Build vs. Use Matrix

Avoid the temptation to build every component from scratch. The primary engineering value lies in **orchestration, latency optimization, and Khmer-specific tuning**.

| Subsystem | Build from Scratch? | Recommended Pre-Trained Foundation | What You Must Build / Customize |
| :--- | :---: | :--- | :--- |
| **Video Demux / Stream Ingest** | ❌ NO | FFmpeg, PyAV, WebCodecs | Client-side chunker, ring buffer, WebRTC gateway. |
| **Audio Separation** | ❌ NO | HTDemucs, MDX-Net-v3, OpenUnmix | ONNX export, TensorRT FP16 optimization, center-channel surround pass-through. |
| **Voice Activity Detection** | ❌ NO | Silero VAD v5 | Dynamic silence chunking and boundary state machine. |
| **Speaker Diarization** | ❌ NO | PyAnnote 3.1, NeMo Titanet | Online streaming sliding-window clustering + Character Cache. |
| **Speech-to-Text (ASR)** | ❌ NO | Whisper-large-v3-turbo, Conformer-CTC | Whisper-Streaming local agreement algorithm, domain fine-tuning. |
| **English $\to$ Khmer MT** | ⚠️ HYBRID | Llama-3-8B-Instruct, Qwen-2.5-7B, NLLB-200 | LoRA fine-tuning on movie subtitle pairs; pronoun context engine; Wait-$k$ streaming policy. |
| **Khmer TTS Engine** | ⚠️ HYBRID | StyleTTS2, VITS, F5-TTS | Train/adapt Khmer phonemizer, build multi-speaker zero-shot latent adapter. |
| **Audio Re-Mixer** | ✅ YES | WebAudio API (client) / FFmpeg C++ (server) | Sidechain ducking engine, crossfade failsafe, WSOLA time-stretcher. |
| **Orchestration Gateway** | ✅ YES | FastAPI, Redis Streams, WebSockets/WebRTC | Priority queue, time-budget deadline monitor, fallback controller. |

---

## 8. Evaluation Framework & Benchmarking Metrics

Replace subjective impressions (*"It sounds pretty good"*) with an automated, reproducible scorecard:

| Dimension | Primary Metric | Target Production Threshold | Benchmark Tool / Methodology |
| :--- | :--- | :--- | :--- |
| **Transcription Accuracy** | Word Error Rate (WER) | $< 10\%$ on clear dialogue | JiWER evaluated on Hollywood test set (e.g., LibriSpeech + noisy movie clips). |
| **Translation Quality** | COMET / BLEU / chrF++ | $\text{COMET} > 0.82$, $\text{BLEU} > 28$ | Unbabel/COMET model evaluated against verified human Khmer translations. |
| **Vocal Naturalness** | Mean Opinion Score (MOS) | $\text{MOS} \ge 4.0 / 5.0$ | Blind listening tests with native Khmer speakers evaluating cadence and prosody. |
| **Speaker Similarity** | Cosine Distance of Embeddings | Similarity $\ge 0.78$ | Compare original English audio embedding vs. Khmer audio embedding via ECAPA-TDNN. |
| **Temporal Alignment** | $|\Delta t| = |t_{\text{orig}} - t_{\text{dub}}|$ | $|\Delta t| \le 350\text{ms}$ | Timestamp delta comparison between VAD endpoints of source and dubbed speech. |
| **System Latency** | End-to-End Latency | $\le 3,500\text{ms}$ | Wall-clock time from audio chunk ingestion to output buffer emission. |
| **Compute Efficiency** | Real-Time Factor (RTF) | Cumulative $\text{RTF} \le 0.45$ | Component profiling using Nvidia Nsight / PyTorch Profiler. |

---

## 9. GPU Infrastructure & Unit Economics Model

### 9.1 Sizing Hardware per Stream
Running real-time separation, ASR, MT, and voice-cloned TTS concurrently on a single unoptimized pipeline consumes roughly 14–18 GB VRAM.
Using **FP16 / INT8 quantization, TensorRT engines, and shared memory execution**, a modern enterprise GPU can multiplex several streams:

| GPU Model | VRAM | Approximate Cloud Cost | Max Concurrent Real-Time Dubbing Streams | Cost per Active User-Hour |
| :--- | :---: | :---: | :---: | :---: |
| **Nvidia RTX 4090** (Dedicated host) | 24 GB | \$0.45 / hr | 3 – 4 streams | **\$0.11 – \$0.15** |
| **Nvidia L4** (GCP / AWS) | 24 GB | \$0.85 / hr | 3 – 4 streams | **\$0.21 – \$0.28** |
| **Nvidia A100 (80GB SXM)** | 80 GB | \$2.20 / hr | 10 – 12 streams | **\$0.18 – \$0.22** |

### 9.2 The Unit Economics Reality Check

```
SCENARIO A: B2C CONSUMER SUBSCRIPTION (Cambodia)
• Market acceptable price point : $5.00 / month
• Average consumption           : 40 hours of video / month
• Infrastructure cost (Cloud)   : 40 hrs × $0.20/hr = $8.00 / month
• GROSS MARGIN                  : -$3.00 / user / month (UNSUSTAINABLE LOSS)

SCENARIO B: B2B LIVE ESPORTS / EVENT BROADCAST RELAY
• Event duration                : 4 hours
• Viewership                    : 50,000 concurrent Cambodian viewers
• Infrastructure required       : 1 central server running 1 stream to CDN = $10.00 total GPU cost
• Sponsorship / Broadcast fee   : $1,500 – $5,000 per tournament
• GROSS MARGIN                  : > 98% (HIGHLY PROFITABLE)
```

> **Core Insight:** Real-time dubbing of a one-to-many live broadcast (e.g., esports or sports commentary) scales infinitely on a single GPU stream, whereas dubbing one-to-one consumer video (Netflix in a browser) creates linear GPU cost scaling that outpaces consumer pricing.

---

## 10. Legal, Copyright, DRM & Ethical Guardrails

1. **Digital Rights Management (DRM):**
   Commercial streaming services (Netflix, Disney+, Amazon Prime) protect their video and audio streams using Widevine L1/L3 or FairPlay DRM. Intercepting raw decrypted audio buffers inside a browser or desktop application violates the DMCA anti-circumvention provisions and breaks platform Terms of Service.
   *Strategy:* Build for non-DRM content, open web video (YouTube, educational portals), user-uploaded video, or negotiate direct B2B platform integration licenses.
2. **Actor Voice & Publicity Rights:**
   Cloning Hollywood actors' voices (e.g., Scarlett Johansson, Tom Cruise) without permission exposes companies to right-of-publicity lawsuits.
   *Strategy:* Use **"Timbre Harmonization"** rather than exact likeness cloning. Generate stylized archetypal voices (e.g., "Deep Heroic Male", "Bright Female Lead") that match the actor's acoustic pitch, energy, and gender without replicating exact biometric identity.
3. **Commercial Movie Copyright:**
   Re-distributing copyrighted foreign movies with an AI dub without a distribution license is illegal copyright infringement in most jurisdictions.

---

## 11. Step-by-Step Proof of Concept (POC) & MVP Progression

Do not build a real-time streaming platform on day one. De-risk the project across 5 progressive milestones:

```
[ POC 0 ] ──► [ MVP 1 ] ──► [ MVP 2 ] ──► [ MVP 3 ] ──► [ MVP 4 ]
 30-sec        5-minute      Multi-Speaker  Background   Near-Real-Time
 Offline       Batch Video   Voice Cloned   M&E Mixing   Stream (2-5s)
 Script        File          Studio         Surround     WebRTC Relay
```

### POC 0: The 30-Second Offline Baseline (Week 4)
- **Input:** A clean 30-second WAV file of clear dialogue from an English film.
- **Process:** Batch Whisper ASR $\to$ LLM Translation $\to$ Base Khmer TTS $\to$ Export audio.
- **Success Criteria:** Understandable Khmer; correct pronunciation; no crashes.

### MVP 1: The 5-Minute Batch Movie Scene (Month 2)
- **Input:** A 5-minute MP4 video clip containing background music and action.
- **Process:** Run Demucs separation $\to$ Whisper with word timestamps $\to$ Khmer colloquial translation $\to$ Khmer TTS $\to$ FFmpeg audio replacement.
- **Success Criteria:** Video plays back smoothly with Khmer dialogue replacing the English track while original music and explosions remain audible.

### MVP 2: Character Voice Identity & Diarization (Month 3)
- **Input:** A scene with dialogue between a male and a female character.
- **Process:** Diarize speakers $\to$ Extract separate speaker embeddings $\to$ Route lines to gender- and age-matched Khmer voice clones.
- **Success Criteria:** Character voices remain consistent across speaker switches without unnatural abruptness.

### MVP 3: Latency & Duration Clamping (Month 4)
- **Process:** Introduce syllable-budgeted translation and WSOLA time-stretching.
- **Success Criteria:** Khmer speech start and end times match original character mouth movements within a $\pm 350\text{ms}$ window.

### MVP 4: Near-Real-Time Streaming Engine (Month 6)
- **Process:** Replace batch modules with streaming chunked workers, Redis queues, and a WebRTC playback buffer.
- **Success Criteria:** Live input stream dubbed and played back with stable $\le 4.0\text{s}$ latency over a continuous 30-minute test.

---

## 12. Actionable 4-Week Pre-Coding Study Schedule

Before writing production application code, execute this structured research and bench-testing plan:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    4-WEEK PRE-IMPLEMENTATION PLAN                       │
├──────────────┬──────────────────────────────────────────────────────────┤
│ WEEK 1       │ • Map the problem, target user persona, and business model│
│ Foundations  │ • Deep study of audio signal processing (FFmpeg, PCM)    │
│ & Problem    │ • Survey existing open-source tools (Whisper, Demucs)    │
│              │ • Audit copyright, DRM, and platform licensing terms     │
├──────────────┼──────────────────────────────────────────────────────────┤
│ WEEK 2       │ • Benchmark open-source ASR models on movie dialogue     │
│ Component    │ • Evaluate simultaneous MT (Wait-k vs sentence chunks)   │
│ Benchmarking │ • Test existing state-of-the-art voice cloning repos     │
│              │ • Profile Demucs separation latency on available GPU     │
├──────────────┼──────────────────────────────────────────────────────────┤
│ WEEK 3       │ • Audit available Khmer NLP datasets and tokenizers      │
│ Khmer Deep   │ • Benchmark English → Khmer translation on LLMs          │
│ Dive         │ • Evaluate all existing Khmer TTS engines and checkpoints│
│              │ • Document Khmer G2P rules, registers, and honorifics    │
├──────────────┼──────────────────────────────────────────────────────────┤
│ WEEK 4       │ • Assemble POC 0: 30-second offline batch pipeline       │
│ POC 0 &      │ • Measure component-by-component RTF and latency        │
│ Decision     │ • Calculate real GPU cost per streaming hour             │
│              │ • GO / NO-GO Decision for streaming architecture         │
└──────────────┴──────────────────────────────────────────────────────────┘
```

### Key Deliverable by End of Week 4:
A fully documented benchmark notebook measuring:
1. Whisper transcription WER on movie audio.
2. Translation BLEU/COMET score on English-Khmer movie dialogue.
3. Khmer TTS Mean Opinion Score (MOS) and real-time generation speed.
4. Total execution time for a 30-second audio clip.
5. Exact financial model: Cost per hour of video processed.

---

## 13. Recommended Repository Structure for Implementation

When ready to begin development, structure the codebase into isolated, bench-testable modules:

```text
Movie-Translation-realtime/
├── AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md  # This master blueprint
├── README.md                            # Quickstart & setup instructions
├── benchmarks/                          # Latency, WER, and RTF test harnesses
│   ├── test_asr_latency.py
│   ├── test_khmer_mt_quality.py
│   └── test_tts_rtf.py
├── data/
│   ├── samples/                         # 30-second test video & audio clips
│   └── glossaries/                      # Movie domain English-Khmer dictionaries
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
