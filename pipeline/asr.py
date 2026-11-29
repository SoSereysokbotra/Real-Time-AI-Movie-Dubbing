"""ASR stage: English speech (16 kHz mono WAV) -> timestamped segments.json.

Why 16 kHz mono + VAD: Whisper was trained on 16 kHz mono audio; feeding
48 kHz slows pitch/speed down 3x. Enabling Silero VAD skips long silences so
Whisper does not hallucinate text over empty frames.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from pipeline import config

log = logging.getLogger(__name__)


def _validate_wav_16k_mono(wav_16k: Path) -> float:
    """Ensure wav_16k exists and is 16 kHz mono; return duration in seconds."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[asr] input audio not found: {wav_16k}")

    info = sf.info(wav_16k)
    if info.samplerate != config.ASR_SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"[asr] expected {config.ASR_SAMPLE_RATE} Hz mono WAV for '{wav_16k}', "
            f"got {info.samplerate} Hz, {info.channels} ch"
        )
    return float(info.duration)


def _free_vram(model: Any) -> None:
    """Release the GPU model so the next pipeline stage has the full 4 GB VRAM."""
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_whisper_model():
    """Load faster-whisper on CUDA, falling back from float16 to int8_float16 if needed."""
    try:
        # On Windows, importing torch registers torch\lib (cublas64_12.dll) for ctranslate2.
        import torch  # noqa: F401
    except ImportError:
        pass

    from faster_whisper import WhisperModel

    try:
        return WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE,
        )
    except RuntimeError as exc:
        log.warning(
            "[asr] %s failed (%s); retrying with %s on %s",
            config.WHISPER_COMPUTE,
            exc,
            config.WHISPER_COMPUTE_FALLBACK,
            config.WHISPER_DEVICE,
        )
        return WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_FALLBACK,
        )


def _split_segment_on_gaps(seg: Any, gap_threshold: float) -> list[tuple[float, float, str]]:
    """Split a Whisper segment at internal silence gaps >= gap_threshold using word timestamps."""
    words = getattr(seg, "words", None)
    if not words:
        text = str(getattr(seg, "text", "")).strip()
        return [(float(seg.start), float(seg.end), text)] if text else []

    chunks: list[list[Any]] = []
    current: list[Any] = []
    for w in words:
        if current and (float(w.start) - float(current[-1].end)) >= gap_threshold:
            chunks.append(current)
            current = [w]
        else:
            current.append(w)
    if current:
        chunks.append(current)

    splits: list[tuple[float, float, str]] = []
    for chunk in chunks:
        text = "".join(str(getattr(w, "word", "")) for w in chunk).strip()
        if not text:
            continue
        start = float(chunk[0].start)
        end = max(float(chunk[-1].end), start + 0.05)
        splits.append((start, end, text))
    return splits


def transcribe(
    wav_16k: Path,
    out_json: Path,
    language: str = "en",
) -> list[dict[str, Any]]:
    """Transcribe a 16 kHz mono WAV into segments.json and return the segments."""
    duration = _validate_wav_16k_mono(wav_16k)

    t0 = time.perf_counter()
    model = _load_whisper_model()
    segments: list[dict[str, Any]] = []
    try:
        raw_segments, info = model.transcribe(
            str(wav_16k),
            language=language,
            vad_filter=True,
            vad_parameters={
                "threshold": config.ASR_VAD_THRESHOLD,
                "min_speech_duration_ms": config.ASR_VAD_MIN_SPEECH_MS,
                "min_silence_duration_ms": config.ASR_VAD_MIN_SILENCE_MS,
                "speech_pad_ms": config.ASR_VAD_SPEECH_PAD_MS,
            },
            word_timestamps=True,
        )
        idx = 0
        for seg in raw_segments:
            for seg_start, seg_end, text in _split_segment_on_gaps(seg, config.ASR_WORD_GAP_SPLIT_SEC):
                segments.append(
                    {
                        "id": idx,
                        "start": round(seg_start, 3),
                        "end": round(seg_end, 3),
                        "speaker": config.DEFAULT_SPEAKER,
                        "text_en": text,
                    }
                )
                idx += 1
        audio_duration = float(getattr(info, "duration", duration) or duration)
    finally:
        _free_vram(model)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    log.info(
        "[asr] %d segments from %s (%.2fs audio) in %.2fs, RTF=%.3f",
        len(segments),
        wav_16k.name,
        audio_duration,
        elapsed,
        rtf,
    )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe 16 kHz mono WAV to segments.json.")
    parser.add_argument("wav", type=Path, help="Input 16 kHz mono WAV file")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output segments.json path (default: <wav_dir>/segments.json)",
    )
    parser.add_argument("--language", default="en", help="Source language code (default: en)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_json = args.out or (args.wav.parent / "segments.json")
    segments = transcribe(args.wav, out_json, language=args.language)
    print(f"Wrote {len(segments)} segments to: {out_json}")


if __name__ == "__main__":
    main()
