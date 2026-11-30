# Agent Rules — Real-Time English → Khmer Movie Dubbing

These rules apply to every AI coding agent working in this repository (Claude Code, Codex, Cursor, Copilot, Gemini, …).
Read this whole file before writing any code. If a rule blocks you, stop and ask the owner instead of working around it.

---

## 1. Start of every session

1. Read [PROGRESS.md](PROGRESS.md) to see which phase and step we are on, and skim [ISSUES.md](ISSUES.md) (and [HANDOFF.md](HANDOFF.md) when starting from a prior agent) so past root causes are not repeated.
2. Read that phase in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), including its **Exit Criteria**.
3. Work on **one step at a time**. Do not start a later phase until the current phase's exit criteria pass.
4. When you finish a step, update PROGRESS.md (tick the box + one line in the log).

**Source of truth:** `IMPLEMENTATION_PLAN.md` decides the folder layout and the order of work.
The folder tree in `README.md` is older; ignore it when it disagrees.
`AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md` is background reading (why decisions were made), not a task list.

## 2. The owner is learning

- The owner is learning AI audio engineering while building this. After each step, explain in **short, simple English** what you built, why, and how to run it.
- Prefer clear, boring code over clever code. Add a short comment where the *audio/ML reason* is not obvious (e.g. why 16 kHz, why we free VRAM).
- Never claim something works unless you ran it. If you could not run it, say so plainly.

## 3. Environment (Windows 11 laptop)

| Item | Value |
|---|---|
| OS / shell | Windows 11, PowerShell (Git Bash also available) |
| Python | **3.10** inside `.venv` (3.13 is also installed — do not use it for this project) |
| GPU | NVIDIA RTX 3050 Laptop, **4 GB VRAM**, CUDA-capable |
| RAM / CPU | 16 GB, 16 threads |

- Create the venv with `py -3.10 -m venv .venv`. Always run Python as `.venv\Scripts\python` (or activate first).
- **Never** `pip install` into the global Python. Every dependency goes in `requirements.txt` with a pinned version.
- PyTorch must be the CUDA build. Check: `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` → `True`.
- `ffmpeg` / `ffprobe` must be on PATH. Call them with `subprocess.run([...], check=True)` using a **list of args**, never `shell=True`.
- Use `pathlib.Path` and relative paths from the repo root. No hard-coded `C:\` or `D:\` paths in code.

## 4. 4 GB VRAM rules (most common way to break this project)

- Load **one** GPU model at a time in offline mode (Phases 1–3). After a stage finishes:
  `del model; gc.collect(); torch.cuda.empty_cache()`.
- Defaults: faster-whisper `small` with `compute_type="float16"` (fallback `int8_float16`). Ask before using `medium`/`large`.
- Use FP16 or INT8 wherever the library supports it.
- If you hit CUDA out-of-memory: reduce model size / batch size / chunk length. Do **not** silently fall back to CPU without telling the owner.
- Real-time streaming with all models loaded together (Phase 4+) needs a cloud GPU. Do not try to fit that on this laptop.

## 5. Architecture rules

- **Cascaded pipeline**, one module per stage, as listed in IMPLEMENTATION_PLAN.md:
  `audio_io → separation → asr → diarization → translate → tts → mixer`.
- Each stage is a function that reads files/data and writes files/data. Stages must not import each other's internals; they talk only through `segments.json` and audio files.
- Only `run_offline_dub.py` (and later `streaming/worker.py`) chains stages together.
- All outputs for a clip go to `output/<clip_name>/` (e.g. `output/clip1_clean_30s/segments.json`, `.../tts/seg_000.wav`, `.../clip1_clean_30s_khmer.mp4`). Re-running a stage overwrites only its own files.
- Create folders/files **only when the current step needs them**. No empty placeholder modules.
- To add or change a stage, follow the `pipeline-stage` skill (`.claude/skills/pipeline-stage/SKILL.md`).

### The `segments.json` contract

This is the interface between stages. Fields (add new ones only by updating this table and IMPLEMENTATION_PLAN.md):

| Field | Type | Written by |
|---|---|---|
| `id` | int | asr |
| `start`, `end` | float seconds (from original video timeline) | asr |
| `speaker` | str, e.g. `SPEAKER_00` (default `SPEAKER_00` before Phase 3) | diarization |
| `text_en` | str | asr |
| `text_km` | str | translate |
| `tts_audio_path` | str, relative path | tts |
| `tts_duration` | float seconds | tts |
| `speed_ratio` | float, clamped 1.00–1.30 | mixer |

Always write JSON with `encoding="utf-8"` and `ensure_ascii=False` so Khmer stays readable.

## 6. Audio conventions

- ASR / VAD / diarization input: **16 kHz mono** WAV.
- Separation, mixing, final output: **48 kHz**, stereo for the final mix.
- In memory: `float32` in range [-1.0, 1.0]. On disk: WAV (PCM 16-bit or float32). Never write lossy formats between stages.
- Mixer: speed up with `atempo` only between **1.00 and 1.30×**. If still too long, the fix belongs in translation (shorter Khmer), not more speed.
- A dubbed segment must never overlap the next segment's `start`. Trim with a short fade (10–30 ms) instead of overlapping.
- Ducking: background drops **−6 to −10 dB** during Khmer speech and recovers in pauses. Never hard-cut music.
- Avoid clipping: peak-normalize the final mix to about −1 dBFS.

## 7. Khmer language rules

Before touching `translate.py`, `tts.py`, or any Khmer text, read the `khmer-dubbing-text` skill (`.claude/skills/khmer-dubbing-text/SKILL.md`). Short version:
- Spoken, colloquial, **short** Khmer — not formal written Khmer.
- Choose pronouns by relationship (`បង/អូន`, `អញ/ហែង`, `លោក/ខ្ញុំ`), not literal `ខ្ញុំ/អ្នក` everywhere.
- Normalize numbers, symbols, and English names before TTS.
- Never guess that Khmer output is correct. Ask the owner (a Khmer speaker) to review samples.

## 8. Code style

- Python 3.10, type hints on public functions, small functions, `pathlib`, f-strings.
- Pipeline modules use `logging`; only CLI entry points use `print`.
- Every stage module can run alone: `if __name__ == "__main__":` with `argparse`, so the owner can test one stage.
- Settings (model names, sample rates, speed clamp, duck dB) live in one place: `pipeline/config.py`. No magic numbers scattered in modules.
- Errors: fail loudly with a clear message (which file, which stage). Don't swallow exceptions with a bare `except:`.

## 9. Testing & verification

- Every step ends with a command the owner can run, plus its real output.
- Put automated tests in `tests/` (pytest). Use short synthetic audio (sine waves, silence) so tests run in seconds without a GPU.
- Use the 3 fixed clips in `data/samples/` for real runs. Never change these clips; they are the benchmark.
- For audio results, tell the owner exactly which file to listen to and what to listen for (sync, volume, cut-off words).
- Record speed numbers (RTF = processing seconds / audio seconds) in PROGRESS.md when a stage first works.

## 10. Ask before you…

- Install a new heavy dependency (PyTorch add-ons, pyannote, demucs, F5-TTS…) or anything that needs a C++ build.
- Download a model larger than ~1 GB, or anything needing a Hugging Face token.
- Use a paid API (CAMB.AI, OpenAI, Anthropic, Google…). The key must come from an environment variable.
- Change the `segments.json` contract, the folder layout, or the phase order.
- Delete or overwrite anything in `data/` or anything you did not create.

## 11. Never

- Commit or print API keys / tokens. Secrets only via environment variables; `.env` stays out of git.
- Bypass DRM or capture audio from Netflix/Disney+/Prime or other protected players.
- Download copyrighted full movies. Test clips must be short and from sources the owner is allowed to use.
- Clone a real, identifiable actor's voice as a product feature. Use archetype voices that match pitch/gender instead (see Blueprint §10).
- Mark a phase done without running its exit criteria.
