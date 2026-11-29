"""Fast pytest checks for pipeline.audio_io using tiny synthetic media."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline.audio_io import extract_audio, mux_audio_into_video, probe_audio, to_asr_wav


def _make_synthetic_mp4(path: Path, duration: float = 1.5) -> Path:
    """Create a tiny 48 kHz stereo MP4 with a 440 Hz sine wave (no GPU needed)."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x120:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-ac",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return path


def _make_synthetic_51_mkv(
    path: Path,
    center_freq: float | None,
    music_freq: float = 880.0,
    duration: float = 1.0,
) -> Path:
    """Create a tiny 6-channel 5.1 MKV: center_freq on c2 (FC), music_freq on c0/c1 (FL/FR)."""
    sr = 48_000
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    channels = np.zeros((len(t), 6), dtype=np.float32)
    music = 0.4 * np.sin(2.0 * np.pi * music_freq * t)
    channels[:, 0] = music
    channels[:, 1] = music
    if center_freq is not None:
        channels[:, 2] = 0.5 * np.sin(2.0 * np.pi * center_freq * t)

    wav_51 = path.with_suffix(".wav")
    sf.write(wav_51, channels, sr, subtype="PCM_16")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x120:d={duration}",
            "-i",
            str(wav_51),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "ac3",
            "-ac",
            "6",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wav_51.unlink(missing_ok=True)
    return path


def _dominant_freq(wav_path: Path) -> float:
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    spectrum = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    return float(freqs[int(np.argmax(spectrum))])


def test_extract_audio_rates_and_channels(tmp_path: Path) -> None:
    video = _make_synthetic_mp4(tmp_path / "sample.mp4", duration=1.5)
    out_dir = tmp_path / "out"

    extracted = extract_audio(video, out_dir=out_dir)

    assert extracted.wav_16k.exists()
    assert extracted.wav_48k.exists()
    assert extracted.vocals_wav is None
    assert extracted.no_vocals_wav is None

    info_16k = sf.info(extracted.wav_16k)
    info_48k = sf.info(extracted.wav_48k)

    assert info_16k.samplerate == 16_000
    assert info_16k.channels == 1
    assert info_16k.subtype == "PCM_16"

    assert info_48k.samplerate == 48_000
    assert info_48k.channels == 2
    assert info_48k.subtype == "PCM_16"

    assert 1.4 <= extracted.info.duration <= 1.6


def test_51_surround_center_channel_shortcut(tmp_path: Path) -> None:
    mkv_51 = _make_synthetic_51_mkv(tmp_path / "surround.mkv", center_freq=440.0, music_freq=880.0)
    extracted = extract_audio(mkv_51, out_dir=tmp_path / "out_51")

    assert extracted.info.channels == 6
    assert extracted.vocals_wav is not None and extracted.vocals_wav.exists()
    assert extracted.no_vocals_wav is not None and extracted.no_vocals_wav.exists()

    assert abs(_dominant_freq(extracted.vocals_wav) - 440.0) < 5.0
    assert abs(_dominant_freq(extracted.wav_16k) - 440.0) < 5.0
    assert abs(_dominant_freq(extracted.no_vocals_wav) - 880.0) < 5.0

    info_bg = sf.info(extracted.no_vocals_wav)
    assert info_bg.samplerate == 48_000
    assert info_bg.channels == 2


def test_51_silent_center_falls_back_gracefully(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mkv_51 = _make_synthetic_51_mkv(tmp_path / "silent_fc.mkv", center_freq=None, music_freq=880.0)
    with caplog.at_level(logging.WARNING):
        extracted = extract_audio(mkv_51, out_dir=tmp_path / "out_silent_fc")

    assert extracted.info.channels == 6
    assert extracted.vocals_wav is None
    assert extracted.no_vocals_wav is None
    assert "Center channel (c2) is silent" in caplog.text


def test_to_asr_wav_converts_48k_to_16k_mono(tmp_path: Path) -> None:
    src = tmp_path / "vocals.wav"
    sf.write(src, np.zeros((48_000, 2), dtype=np.float32), 48_000, subtype="PCM_16")
    dst = to_asr_wav(src, tmp_path / "vocals_16k.wav")
    info = sf.info(dst)
    assert info.samplerate == 16_000
    assert info.channels == 1


def test_mux_audio_into_video_replaces_audio(tmp_path: Path) -> None:
    video = _make_synthetic_mp4(tmp_path / "orig.mp4", duration=1.5)
    extracted = extract_audio(video, out_dir=tmp_path / "work")
    out_mp4 = tmp_path / "dubbed.mp4"

    result = mux_audio_into_video(video, extracted.wav_48k, out_mp4)

    assert result.exists()
    probed = probe_audio(result)
    assert probed.sample_rate == 48_000
    assert probed.channels == 2
    assert probed.codec_name == "aac"
    assert 1.4 <= probed.duration <= 1.6


def test_missing_input_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="audio_io"):
        extract_audio(tmp_path / "does_not_exist.mp4")
