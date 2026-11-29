"""Mixer stage: time-fit Khmer TTS clips and assemble a 48 kHz stereo timeline.

Why clamp atempo at 1.30x: speeding speech beyond 1.30x makes voices sound
chipmunk-like. If a segment still runs past the next speaker's start, we trim
with a short fade rather than overlapping two voices.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from pipeline import config

log = logging.getLogger(__name__)


def _resolve_audio_path(raw_path: str, json_dir: Path) -> Path:
    """Resolve tts_audio_path whether stored relative to segments.json or repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    in_json_dir = json_dir / candidate
    if in_json_dir.exists():
        return in_json_dir
    return config.REPO_ROOT / candidate


def _apply_atempo(src_wav: Path, dst_wav: Path, speed_ratio: float) -> None:
    """Time-stretch src_wav via FFmpeg atempo without changing vocal pitch."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_wav),
        "-filter:a",
        f"atempo={speed_ratio:.4f}",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(config.MIX_SAMPLE_RATE),
        "-ac",
        "1",
        str(dst_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"[mixer] ffmpeg atempo failed for '{src_wav}': {stderr}") from exc


def _load_mono_48k_float32(wav_path: Path) -> np.ndarray:
    """Read a WAV as 1D float32 array in [-1.0, 1.0], ensuring 48 kHz mono."""
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != config.MIX_SAMPLE_RATE:
        raise ValueError(
            f"[mixer] expected {config.MIX_SAMPLE_RATE} Hz WAV for '{wav_path}', got {sr} Hz"
        )
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return np.clip(mono.astype(np.float32), -1.0, 1.0)


def _load_stereo_48k_float32(wav_path: Path, target_samples: int) -> np.ndarray:
    """Read a WAV as 2D stereo float32 array trimmed or zero-padded to target_samples."""
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != config.MIX_SAMPLE_RATE:
        raise ValueError(
            f"[mixer] expected {config.MIX_SAMPLE_RATE} Hz WAV for '{wav_path}', got {sr} Hz"
        )
    if data.shape[1] == 1:
        stereo = np.column_stack((data[:, 0], data[:, 0]))
    else:
        stereo = data[:, : config.MIX_CHANNELS]

    out = np.zeros((target_samples, config.MIX_CHANNELS), dtype=np.float32)
    copy_len = min(len(stereo), target_samples)
    out[:copy_len] = np.clip(stereo[:copy_len], -1.0, 1.0)
    return out


def _duck_background(
    bg_stereo: np.ndarray,
    speech_stereo: np.ndarray,
    sample_rate: int,
    duck_db: float,
) -> np.ndarray:
    """Attenuate background M&E by duck_db during Khmer speech with smooth attack/release."""
    speech_abs = np.max(np.abs(speech_stereo), axis=1)
    # Hold ducking across ~250ms intra-sentence gaps so background music doesn't pump.
    hold_samples = max(int(round(sample_rate * 0.25)), 1)
    held_env = maximum_filter1d(speech_abs, size=hold_samples)
    active = held_env > 0.01

    duck_gain = 10.0 ** (duck_db / 20.0)
    target_gain = np.where(active, duck_gain, 1.0).astype(np.float32)

    # Smooth ~200ms ramps prevent sudden jumps when speech starts or stops.
    ramp_samples = max(int(round(sample_rate * 0.20)), 1)
    smooth_gain = uniform_filter1d(target_gain, size=ramp_samples, mode="nearest")
    return (bg_stereo * smooth_gain[:, None]).astype(np.float32)


def _apply_fade(samples: np.ndarray, sample_rate: int, fade_ms: int, fade_out_only: bool = False) -> np.ndarray:
    """Apply a short linear ramp so trimmed or placed clips never click."""
    if len(samples) == 0:
        return samples
    out = samples.copy()
    fade_samples = min(int(round(sample_rate * fade_ms / 1000.0)), len(out) // 2)
    if fade_samples <= 0:
        return out
    if not fade_out_only:
        out[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    return out


def _peak_normalize(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    """Peak-normalize stereo audio to target_dbfs (e.g. -1 dBFS) to avoid clipping."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    target_linear = 10.0 ** (target_dbfs / 20.0)
    scaled = audio * (target_linear / peak)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def mix_segments(
    segments_json: Path,
    out_wav: Path,
    total_duration: float | None = None,
    out_json: Path | None = None,
    bg_wav: Path | None = None,
) -> Path:
    """Speed-fit TTS segments, duck optional background M&E, and normalize to -1 dBFS."""
    if not segments_json.exists():
        raise FileNotFoundError(f"[mixer] segments file not found: {segments_json}")
    if bg_wav is not None and not bg_wav.exists():
        raise FileNotFoundError(f"[mixer] background audio not found: {bg_wav}")

    segments: list[dict[str, Any]] = json.loads(segments_json.read_text(encoding="utf-8"))
    if not isinstance(segments, list):
        raise ValueError(f"[mixer] expected a JSON list in '{segments_json}'")

    t0 = time.perf_counter()
    target_json = out_json if out_json is not None else segments_json
    sr = config.MIX_SAMPLE_RATE

    # Infer total duration from parameter, audio_48k.wav if present, or last segment end.
    resolved_total = total_duration
    if resolved_total is None:
        ref_48k = segments_json.parent / "audio_48k.wav"
        if ref_48k.exists():
            resolved_total = float(sf.info(ref_48k).duration)
        else:
            resolved_total = max((float(seg.get("end", 0.0)) for seg in segments), default=0.0)

    total_samples = max(int(round(resolved_total * sr)), 1)
    canvas = np.zeros((total_samples, config.MIX_CHANNELS), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, seg in enumerate(segments):
            raw_audio_path = str(seg.get("tts_audio_path", "")).strip()
            if not raw_audio_path:
                seg["speed_ratio"] = config.MIN_SPEED_RATIO
                continue

            src_wav = _resolve_audio_path(raw_audio_path, segments_json.parent)
            if not src_wav.exists():
                raise FileNotFoundError(f"[mixer] TTS audio not found for segment {idx}: {src_wav}")

            start = max(float(seg.get("start", 0.0)), 0.0)
            end = max(float(seg.get("end", start)), start)
            is_last = idx == len(segments) - 1

            if not is_last:
                next_start = max(float(segments[idx + 1].get("start", end)), start)
                hard_limit = max(next_start - start, 0.0)
                slot_duration = max(end - start, 0.01)
            else:
                hard_limit = max(resolved_total - start, 0.0)
                # Let the final line use trailing clip room instead of chopping off at Whisper's early end.
                slot_duration = max(hard_limit, end - start, 0.01)

            tts_duration = float(seg.get("tts_duration") or sf.info(src_wav).duration)
            if tts_duration > slot_duration and slot_duration > 0:
                raw_ratio = tts_duration / slot_duration
                speed_ratio = min(max(raw_ratio, config.MIN_SPEED_RATIO), config.MAX_SPEED_RATIO)
            else:
                speed_ratio = config.MIN_SPEED_RATIO

            seg["speed_ratio"] = round(speed_ratio, 3)

            if speed_ratio > 1.005:
                stretched_wav = tmp_dir / f"stretched_{idx:03d}.wav"
                _apply_atempo(src_wav, stretched_wav, speed_ratio)
                samples = _load_mono_48k_float32(stretched_wav)
            else:
                samples = _load_mono_48k_float32(src_wav)

            max_samples = int(round(hard_limit * sr))
            if max_samples <= 0:
                log.warning("[mixer] seg %d has zero available time before next segment; skipping", idx)
                continue

            if len(samples) > max_samples:
                over_sec = (len(samples) - max_samples) / sr
                log.warning(
                    "[mixer] seg %d still %.2fs longer than gap at %.2fx; trimming with %dms fade",
                    idx,
                    over_sec,
                    speed_ratio,
                    config.FADE_MS,
                )
                samples = _apply_fade(samples[:max_samples], sr, config.FADE_MS, fade_out_only=False)
            else:
                # Tiny 5ms boundary fade avoids clicks when placing adjacent segments.
                samples = _apply_fade(samples, sr, min(5, config.FADE_MS), fade_out_only=False)

            start_sample = int(round(start * sr))
            if start_sample >= total_samples:
                continue
            place_len = min(len(samples), total_samples - start_sample)
            stereo_chunk = np.column_stack((samples[:place_len], samples[:place_len]))
            canvas[start_sample : start_sample + place_len] += stereo_chunk

    if bg_wav is not None:
        bg_audio = _load_stereo_48k_float32(bg_wav, total_samples)
        ducked_bg = _duck_background(bg_audio, canvas, sr, config.DUCK_DB)
        canvas = canvas + ducked_bg

    canvas = _peak_normalize(canvas, config.TARGET_PEAK_DBFS)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, canvas, sr, subtype="PCM_16")

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    rtf = elapsed / resolved_total if resolved_total > 0 else 0.0
    log.info(
        "[mixer] mixed %d segments (%.2fs @ %d Hz) in %.2fs, RTF=%.3f -> %s",
        len(segments),
        resolved_total,
        sr,
        elapsed,
        rtf,
        out_wav,
    )
    return out_wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-fit and mix Khmer TTS segments to 48 kHz WAV.")
    parser.add_argument("segments", type=Path, help="Input segments.json path")
    parser.add_argument("--out", type=Path, default=None, help="Output 48 kHz stereo WAV path")
    parser.add_argument("--total-duration", type=float, default=None, help="Total timeline duration (seconds)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output segments.json path")
    parser.add_argument("--bg", type=Path, default=None, help="Optional 48 kHz background M&E WAV (no_vocals.wav)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_wav = args.out or (args.segments.parent / "mixed_48k.wav")
    mixed = mix_segments(
        args.segments,
        out_wav=out_wav,
        total_duration=args.total_duration,
        out_json=args.out_json,
        bg_wav=args.bg,
    )
    print(f"Mixed 48 kHz stereo WAV written to: {mixed}")


if __name__ == "__main__":
    main()
