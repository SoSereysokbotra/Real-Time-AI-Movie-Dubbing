---
name: pipeline-stage
description: Template and checklist for writing or changing a dubbing pipeline module (audio_io, separation, asr, diarization, translate, tts, mixer, streaming workers). Use whenever creating or editing files in pipeline/ or streaming/.
---

# Writing a pipeline stage

## Checklist
- [ ] One file per stage in `pipeline/` (names from IMPLEMENTATION_PLAN.md).
- [ ] One main public function with type hints, taking paths/data in and returning paths/data out.
- [ ] Reads/writes only through `segments.json` + audio files in `output/<clip_name>/`. Never imports another stage's internals.
- [ ] Constants (model name, sample rate, clamps, dB) come from `pipeline/config.py`.
- [ ] GPU model is loaded inside the function and freed at the end (4 GB VRAM).
- [ ] Runnable alone via `python -m pipeline.<stage> ...` with argparse.
- [ ] Uses `logging`, logs the stage's duration and RTF.
- [ ] Has a fast pytest in `tests/test_<stage>.py` using synthetic audio or a tiny fixture (no GPU needed when possible).
- [ ] Ran it on the real sample clip and looked at the output.

## Template

```python
"""ASR stage: English speech (16 kHz mono WAV) -> timestamped segments.

Why: Whisper models expect 16 kHz mono input; word timestamps let the mixer
place Khmer audio at the right time.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

from pipeline import config

log = logging.getLogger(__name__)


def transcribe(wav_16k: Path, out_json: Path) -> list[dict]:
    """Transcribe wav_16k and write segments.json. Returns the segments."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[asr] input audio not found: {wav_16k}")

    from faster_whisper import WhisperModel  # heavy import kept local

    t0 = time.perf_counter()
    model = WhisperModel(config.WHISPER_MODEL, device="cuda", compute_type=config.WHISPER_COMPUTE)
    try:
        raw_segments, info = model.transcribe(str(wav_16k), vad_filter=True, word_timestamps=True)
        segments = [
            {"id": i, "start": round(s.start, 3), "end": round(s.end, 3),
             "speaker": "SPEAKER_00", "text_en": s.text.strip()}
            for i, s in enumerate(raw_segments)
        ]
    finally:
        # Free VRAM so the next stage has the full 4 GB.
        del model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    log.info("[asr] %d segments, %.1fs, RTF=%.2f", len(segments), elapsed, elapsed / info.duration)
    return segments


def main() -> None:
    p = argparse.ArgumentParser(description="Run the ASR stage alone.")
    p.add_argument("wav", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    transcribe(args.wav, args.out)


if __name__ == "__main__":
    main()
```

## Stage-specific must-dos

| Stage | Must do |
|---|---|
| `audio_io` | ffmpeg via `subprocess.run([...], check=True, capture_output=True)`; on failure show ffmpeg's stderr. Check channels with ffprobe (6 ch → use FC for dialogue). |
| `separation` | Output `vocals.wav` + `no_vocals.wav` at 48 kHz. Free the Demucs model after. |
| `asr` | Input must be 16 kHz mono. `vad_filter=True`. Keep original timeline times. |
| `diarization` | Only fill `speaker`; never change `start/end/text`. |
| `translate` | Follow `khmer-dubbing-text` skill. Never leave `text_km` empty silently — log and mark the segment. |
| `tts` | Async edge-tts: one event loop, not one per segment. Write `tts_duration` measured from the actual file. |
| `mixer` | `speed_ratio` clamp 1.00–1.30; no overlap with next `start`; duck background −6…−10 dB; peak ≈ −1 dBFS. |
| `streaming/*` | Every chunk has a deadline; on miss → fallback voice → then original audio + Khmer subtitle. Never block playback. |

## Changing an existing stage
- Keep the `segments.json` fields compatible. A new field needs the table in `AGENTS.md` and `IMPLEMENTATION_PLAN.md` updated (ask the owner first).
- Re-run that stage **and every stage after it** on the sample clip to check nothing downstream broke.
