"""Fast pytest checks for pipeline.mixer speed clamping, no-overlap trimming, and normalization."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline import config, mixer


def _make_sine_wav(path: Path, duration: float, amplitude: float = 0.5) -> Path:
    sr = config.MIX_SAMPLE_RATE
    t = np.linspace(0.0, duration, int(round(sr * duration)), endpoint=False, dtype=np.float32)
    samples = amplitude * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, sr, subtype="PCM_16")
    return path


def test_missing_segments_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[mixer\]"):
        mixer.mix_segments(tmp_path / "missing.json", tmp_path / "out.wav")


def test_speed_clamp_trimming_no_overlap_and_peak_dbfs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Seg 0: 2.0s audio in a 1.0s slot -> should clamp at 1.30x (still ~1.54s) and trim at 1.0s!
    # Seg 1: 0.4s audio in a [1.0s, 3.0s] slot -> should keep 1.00x.
    seg0_wav = _make_sine_wav(tmp_path / "tts" / "seg_000.wav", duration=2.0, amplitude=0.5)
    seg1_wav = _make_sine_wav(tmp_path / "tts" / "seg_001.wav", duration=0.4, amplitude=0.5)

    segments_path = tmp_path / "segments.json"
    segments = [
        {
            "id": 0,
            "start": 0.0,
            "end": 1.0,
            "speaker": "SPEAKER_00",
            "text_en": "Long line.",
            "text_km": "វែងណាស់។",
            "tts_audio_path": "tts/seg_000.wav",
            "tts_duration": float(sf.info(seg0_wav).duration),
        },
        {
            "id": 1,
            "start": 1.0,
            "end": 3.0,
            "speaker": "SPEAKER_00",
            "text_en": "Short.",
            "text_km": "ខ្លី។",
            "tts_audio_path": "tts/seg_001.wav",
            "tts_duration": float(sf.info(seg1_wav).duration),
        },
    ]
    segments_path.write_text(json.dumps(segments, ensure_ascii=False), encoding="utf-8")

    out_wav = tmp_path / "mixed_48k.wav"
    with caplog.at_level(logging.WARNING):
        result = mixer.mix_segments(segments_path, out_wav, total_duration=3.0)

    assert result.exists()
    assert "trimming" in caplog.text

    updated = json.loads(segments_path.read_text(encoding="utf-8"))
    assert updated[0]["speed_ratio"] == config.MAX_SPEED_RATIO  # Clamped at 1.30x, never > 1.30
    assert updated[1]["speed_ratio"] == config.MIN_SPEED_RATIO  # Fits -> 1.00x

    info = sf.info(out_wav)
    assert info.samplerate == config.MIX_SAMPLE_RATE
    assert info.channels == config.MIX_CHANNELS
    assert info.subtype == "PCM_16"
    assert abs(info.duration - 3.0) < 0.01

    audio, _ = sf.read(out_wav, dtype="float32")
    expected_peak = 10.0 ** (config.TARGET_PEAK_DBFS / 20.0)
    assert abs(float(np.max(np.abs(audio))) - expected_peak) < 0.01
    # After seg 1 finishes (~1.4s), the rest of the 3.0s timeline must remain silent.
    assert float(np.max(np.abs(audio[int(1.6 * config.MIX_SAMPLE_RATE) :]))) < 1e-4


def _tone_magnitude_at(samples: np.ndarray, sr: int, target_hz: float) -> float:
    """Measure FFT magnitude at target_hz so speech and background tones can be checked independently."""
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    return float(spectrum[idx])


def test_background_ducking_drops_during_speech_and_recovers_in_pause(tmp_path: Path) -> None:
    sr = config.MIX_SAMPLE_RATE
    # Background M&E: continuous 220 Hz tone across 3.0s.
    t_bg = np.linspace(0.0, 3.0, int(sr * 3.0), endpoint=False, dtype=np.float32)
    bg_stereo = np.column_stack((0.4 * np.sin(2.0 * np.pi * 220.0 * t_bg), 0.4 * np.sin(2.0 * np.pi * 220.0 * t_bg)))
    bg_wav = tmp_path / "no_vocals.wav"
    sf.write(bg_wav, bg_stereo, sr, subtype="PCM_16")

    # Speech segment: 440 Hz tone from 0.5s to 1.5s.
    speech_wav = _make_sine_wav(tmp_path / "tts" / "seg_000.wav", duration=1.0, amplitude=0.5)
    segments_path = tmp_path / "segments.json"
    segments_path.write_text(
        json.dumps(
            [
                {
                    "id": 0,
                    "start": 0.5,
                    "end": 1.5,
                    "speaker": "SPEAKER_00",
                    "text_en": "Look out!",
                    "text_km": "ប្រយ័ត្ន!",
                    "tts_audio_path": "tts/seg_000.wav",
                    "tts_duration": 1.0,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_wav = tmp_path / "mixed_48k.wav"
    mixer.mix_segments(segments_path, out_wav, total_duration=3.0, bg_wav=bg_wav)
    mixed, _ = sf.read(out_wav, dtype="float32")
    mono = mixed[:, 0]

    # Compare 220 Hz background level during speech (0.8s..1.2s) vs during pause (2.2s..2.6s).
    bg_during_speech = _tone_magnitude_at(mono[int(0.8 * sr) : int(1.2 * sr)], sr, 220.0)
    bg_during_pause = _tone_magnitude_at(mono[int(2.2 * sr) : int(2.6 * sr)], sr, 220.0)

    ratio_db = 20.0 * np.log10(bg_during_speech / bg_during_pause)
    # Expect close to config.DUCK_DB (-8.0 dB), and background remains clearly audible in pauses.
    assert -9.5 <= ratio_db <= -6.5
    assert bg_during_pause > 0.0

