"""Fast pytest checks for pipeline.asr using synthetic WAVs and a mocked WhisperModel."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from pipeline import asr, config


def _write_wav(path: Path, sample_rate: int, channels: int, duration: float = 1.0) -> Path:
    samples = int(sample_rate * duration)
    data = np.zeros((samples, channels), dtype=np.float32) if channels > 1 else np.zeros(samples, dtype=np.float32)
    sf.write(path, data, sample_rate, subtype="PCM_16")
    return path


def test_missing_wav_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[asr\]"):
        asr.transcribe(tmp_path / "missing.wav", tmp_path / "segments.json")


def test_wrong_sample_rate_or_channels_rejected(tmp_path: Path) -> None:
    wav_48k = _write_wav(tmp_path / "bad_48k.wav", 48_000, 1)
    with pytest.raises(ValueError, match="16000 Hz mono"):
        asr.transcribe(wav_48k, tmp_path / "segments.json")

    wav_stereo = _write_wav(tmp_path / "bad_stereo.wav", 16_000, 2)
    with pytest.raises(ValueError, match="16000 Hz mono"):
        asr.transcribe(wav_stereo, tmp_path / "segments.json")


def test_transcribe_writes_contract_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav_16k = _write_wav(tmp_path / "audio_16k.wav", config.ASR_SAMPLE_RATE, 1, duration=2.0)
    out_json = tmp_path / "segments.json"
    calls: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_name: str, device: str, compute_type: str) -> None:
            calls["init"] = (model_name, device, compute_type)

        def transcribe(self, audio_path: str, **kwargs: object):
            calls["transcribe_kwargs"] = kwargs
            raw = [
                SimpleNamespace(start=0.1234, end=1.4567, text="  Hello world. "),
                SimpleNamespace(start=1.5000, end=1.7000, text="   "),
                SimpleNamespace(start=1.8000, end=2.5000, text="Let's go!"),
            ]
            info = SimpleNamespace(duration=2.0, language="en")
            return iter(raw), info

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=FakeWhisperModel),
    )

    segments = asr.transcribe(wav_16k, out_json)

    assert calls["init"] == (config.WHISPER_MODEL, config.WHISPER_DEVICE, config.WHISPER_COMPUTE)
    assert calls["transcribe_kwargs"]["vad_filter"] is True
    assert calls["transcribe_kwargs"]["vad_parameters"] == {
        "threshold": config.ASR_VAD_THRESHOLD,
        "min_speech_duration_ms": config.ASR_VAD_MIN_SPEECH_MS,
        "min_silence_duration_ms": config.ASR_VAD_MIN_SILENCE_MS,
        "speech_pad_ms": config.ASR_VAD_SPEECH_PAD_MS,
    }
    assert calls["transcribe_kwargs"]["word_timestamps"] is True
    assert len(segments) == 2
    assert segments[0] == {
        "id": 0,
        "start": 0.123,
        "end": 1.457,
        "speaker": config.DEFAULT_SPEAKER,
        "text_en": "Hello world.",
    }
    assert segments[1]["id"] == 1
    assert segments[1]["text_en"] == "Let's go!"

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == segments


def test_transcribe_splits_segments_on_word_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav_16k = _write_wav(tmp_path / "audio_16k.wav", config.ASR_SAMPLE_RATE, 1, duration=5.0)
    out_json = tmp_path / "segments.json"

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, audio_path: str, **kwargs: object):
            raw = [
                SimpleNamespace(
                    start=1.0,
                    end=4.5,
                    text=" Why? I was young.",
                    words=[
                        SimpleNamespace(start=1.0, end=1.4, word=" Why?"),
                        SimpleNamespace(start=3.6, end=3.8, word=" I"),
                        SimpleNamespace(start=3.8, end=4.0, word=" was"),
                        SimpleNamespace(start=4.0, end=4.5, word=" young."),
                    ],
                )
            ]
            return iter(raw), SimpleNamespace(duration=5.0)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel))

    segments = asr.transcribe(wav_16k, out_json)

    assert len(segments) == 2
    assert segments[0]["start"] == 1.0
    assert segments[0]["end"] == 1.4
    assert segments[0]["text_en"] == "Why?"
    assert segments[1]["start"] == 3.6
    assert segments[1]["end"] == 4.5
    assert segments[1]["text_en"] == "I was young."
