# Issue & Root-Cause History — Real-Time English → Khmer Dubbing

Agents: read this alongside [PROGRESS.md](PROGRESS.md) when touching audio streaming, TTS, VRAM cleanup, or the web player so known failure modes are not re-introduced.

---

## ISSUE-001 — Windows `edge-tts` timeouts, SSL hangs & Khmer `។` rejections
- **Affected:** `pipeline/tts.py`, `streaming/worker.py`
- **Symptoms:**
  - Sequential or async `edge-tts` calls timed out on Windows IPv6 AAAA routes or stalled on `ProactorEventLoop`.
  - `km-KH-PisethNeural` (and intermittently `SreymomNeural`) raised `NoAudioReceived` when Khmer text ended with Khmer khan punctuation (`។` / `៖`) or arrived in rapid bursts with no retry.
- **Root Cause:** Default `edge_tts` `ClientSession` uses default OS DNS/event-loop behavior, and Bing Speech intermittently rejects trailing Khmer `។` or un-paced bursts.
- **Fix:**
  1. Pass a fresh `aiohttp.TCPConnector(family=socket.AF_INET)` per `Communicate` call and close it in `finally:`.
  2. Set `asyncio.WindowsSelectorEventLoopPolicy()` before `asyncio.run` / Uvicorn `loop="asyncio"` on `win32`.
  3. Strip `[\u17D4-\u17D6។]+` up front in streaming `_synthesize_edge_48k` (and on retry in `pipeline/tts.py`), keeping a short `max_attempts=2` retry inside deadline budget.

---

## ISSUE-002 — Windows Hugging Face Hub stalls & `1802.9 MB` `bitsandbytes` VRAM leak
- **Affected:** `pipeline/translate.py`, `benchmarks/profile_rtf.py`
- **Symptoms:**
  - Hugging Face Hub Xet / safetensors background PR threads could hang model loads on Windows.
  - After `_translate_with_llm` finished, the *next* pipeline stage (`separation` on `clip3`) spiked from `551 MB` to `2339 MB` PyTorch VRAM (`1802.9 MB` leaked).
- **Root Cause:** Passing `model` into `_free_vram(model)` and calling `del model` inside the helper only deleted the helper parameter; caller local variables `model` and `tokenizer` kept GPU tensors pinned via `accelerate`/`bitsandbytes` hooks until the caller returned.
- **Fix:** Set `HF_HUB_DISABLE_XET=1` and `DISABLE_SAFETENSORS_CONVERSION=1` before HF imports, and explicitly clear `model = None; tokenizer = None` in the caller's `finally:` block **before** calling `_free_vram()`.

---

## ISSUE-003 — Soft dialogue under SFX dropped by Silero VAD (`0.50` default)
- **Affected:** `pipeline/asr.py`, `pipeline/config.py`
- **Symptoms:** Quieter turns under music/SFX (`26.4–30.8s` in `clip3_dialogue_60s.mp4`) were skipped or merged across camera cuts into long multi-sentence blocks (`7` segments instead of `12`).
- **Fix:** Tuned `ASR_VAD_THRESHOLD = 0.25`, `ASR_VAD_MIN_SPEECH_MS = 100`, `ASR_VAD_MIN_SILENCE_MS = 400`, and added `_split_segment_on_gaps` (`ASR_WORD_GAP_SPLIT_SEC = 1.0`).

---

## ISSUE-004 — Wait-$k$ mid-phrase splits & cold NLLB first-clause latency
- **Affected:** `streaming/worker.py`, `pipeline/config.py`
- **Symptoms:**
  - `Wait-k = 8` chopped prepositional phrases mid-clause (e.g., `"awesome in | space."` -> broken Khmer fragment).
  - First translated clause in a live stream took `~563 ms` vs `~90–220 ms` once CUDA seq2seq kernels warmed.
- **Fix:** Bumped `STREAM_WAIT_K_WORDS = 10` (avoiding dangling prepositions/articles `_DANGLING_WORDS` at split boundaries) and ran a warm dummy translation (`_translate_nllb_clause("Hello.")`) inside `StreamingTranslator._load_backend()`.

---

## ISSUE-005 — WebSocket consumer pool deadlock & `ExtractedAudio` unpacking error
- **Affected:** `streaming/server.py`
- **Symptoms:**
  - `/ws/dub/{clip}` could hang cleanly after all audio windows were sent (`await asyncio.gather(*tasks)` never returning).
  - Playing or processing a clip with no pre-extracted WAVs threw `TypeError: cannot unpack non-iterable ExtractedAudio`.
- **Root Cause:**
  1. `_producer` queued `None` sentinels using `controller._sem._value` *while consumers were actively holding semaphore slots*, sending fewer sentinels than running consumer tasks.
  2. `pipeline.audio_io.extract_audio()` returns an `ExtractedAudio` dataclass, not a `(wav_16k, wav_48k)` tuple.
- **Fix:** Capture `n_consumers` once before task launch and access `extracted.wav_16k` / `extracted.wav_48k`.

---

## ISSUE-006 — Partial/missing Khmer voice & persistent original English on uploaded videos
- **Affected:** `streaming/server.py`, `streaming/static/index.html`, `pipeline/config.py`
- **Observed on:** `Video_Project_1.mp4` (`15.37s`, fast dialogue, 9 clauses).
- **Symptoms:** Only `1/9` lines played Khmer (`diag_events.json` showed `8/9` subtitle fallbacks), lines sounded missing/clipped at the start, and original English speech kept playing underneath.
- **Root Causes:**
  1. **Window lookahead bug (`_window_blocked`):** Server only waited until `ingested_sec >= w_end + 0.35s` before pushing each `1.0s` PCM window to Chrome. Sentences starting inside `[w_start, w_end)` had not yet flushed from `StreamingVADChunker` (`max_chunk_sec` later), so Chrome received empty/original windows before the Khmer TTS existed.
  2. **Deadline starvation (`3.5s` VAD hold vs `4.5s` buffer):** Rapid banter stayed buffered up to `3.5s` before Whisper/NLLB ran (`+0.6–1.2s`), leaving `0.0s` before `clause.start + 4.5s` for `edge-tts` (`0.8–2.6s` remote network latency).
  3. **No default Demucs separation on upload:** `"Separate music & vocals"` defaulted to unchecked, leaving `no_vocals.wav` missing so `audio_48k.wav` (English + music combined) played as the background track.
- **Fixes:**
  1. `_window_blocked` in `streaming/server.py` now waits for `w_end + max_chunk_sec + 0.5s` (lookahead coverage) plus any overlapping `in_flight` TTS tasks before emitting each `1.0s` PCM window.
  2. Live WebSocket worker uses snappier chunking (`min_chunk_sec=1.0`, `max_chunk_sec=2.2`, `min_silence_ms=280`, `short_pause_ms=420`, `concurrency=6`), raising `Video_Project_1` from `1/9` -> `8/10` dubbed at `6.0s` buffer.
  3. Defaulted Web Player pre-roll buffer to `6.0s` (`STREAM_WEB_BUFFER_DELAY_SEC = 6.0`, slider `3.5–8.0s`), enabled **"Separate music & vocals (Demucs)"** by default on upload, and added `POST /api/separate/{clip_name}` (**Separate M&E** button) for existing uploads while unloading `ModelPool` cleanly so Demucs stays within `4 GB` VRAM.

---

## ISSUE-007 — Chrome Web Audio `audioOrigin` race & `edge-tts` lead/trail silence
- **Affected:** `streaming/static/index.html`, `streaming/worker.py`, `streaming/server.py`
- **Symptoms:** Even when backend rendered 10/10 dubbed clauses in `debug_ws_mix.wav`, Chrome playback still skipped windows after the first `6.0s` (`seq >= 6`) or clipped short dialogue lines (`0.3s–0.6s`).
- **Root Causes:**
  1. `startSyncedPlayback()` set `playStarted = true` **before** `await video.play()`, leaving `audioOrigin = 0` (or stale) while remaining `seq >= 6` chunks raced in over localhost WebSocket and called `src.start(0 + startSec)` in the past. Also `ws.onmessage` was `async`, allowing metadata + binary frames to interleave around `await`.
  2. `edge-tts` MP3 streams included ~`230–255 ms` of leading silence and ~`800–1100 ms` of trailing silence, consuming tight dialogue slots before actual speech even began.
  3. `GET /` lacked `Cache-Control: no-store`, letting the browser reuse stale `index.html`.
- **Fixes:**
  1. Made `ws.onmessage` synchronous with a `sessionId` guard and gated `scheduleBuffer` on `audioClockLocked` (set **after** `await video.play()` assigns `audioOrigin`), plus safe offset scheduling (`src.start(now, offset)`) if a chunk arrives slightly late.
  2. Added `trim_tts_silence()` (`20 ms` safety pad) inside `_synthesize_edge_48k` and bumped `max_attempts=3`.
  3. Added `Cache-Control: no-store` to `GET /`.
