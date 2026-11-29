"""Fast pytest checks for pipeline.diarization pitch estimation, clustering, and contract."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from pipeline import config, diarization


def _make_harmonic_tone(freq_hz: float, duration: float, sr: int = config.ASR_SAMPLE_RATE) -> np.ndarray:
    """Create a voiced-like harmonic wave so autocorrelation F0 matches real speech pitch."""
    t = np.linspace(0.0, duration, int(round(sr * duration)), endpoint=False, dtype=np.float32)
    wave = (
        0.5 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        + 0.2 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
    )
    return (0.4 * wave).astype(np.float32)


def test_missing_or_invalid_inputs_fail_loudly(tmp_path: Path) -> None:
    seg_path = tmp_path / "segments.json"
    seg_path.write_text("[]", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=r"\[diarization\]"):
        diarization.diarize_segments(tmp_path / "missing.wav", seg_path)

    bad_wav = tmp_path / "bad_48k.wav"
    sf.write(bad_wav, np.zeros(48_000, dtype=np.float32), 48_000, subtype="PCM_16")
    with pytest.raises(ValueError, match="16000 Hz mono"):
        diarization.diarize_segments(bad_wav, seg_path)


def test_estimate_pitch_hz_distinguishes_male_and_female_tones() -> None:
    male_wave = _make_harmonic_tone(120.0, duration=1.0)
    female_wave = _make_harmonic_tone(220.0, duration=1.0)

    male_f0 = diarization.estimate_pitch_hz(male_wave)
    female_f0 = diarization.estimate_pitch_hz(female_wave)

    assert male_f0 is not None and 115.0 <= male_f0 <= 125.0
    assert female_f0 is not None and 212.0 <= female_f0 <= 228.0


def test_diarize_segments_clusters_speakers_and_preserves_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = config.ASR_SAMPLE_RATE
    # Build 3.2s audio: [0.0-1.5] 120 Hz male, [1.5-3.0] 220 Hz female, [3.0-3.2] short 120 Hz male.
    audio = np.concatenate(
        [
            _make_harmonic_tone(120.0, 1.5, sr),
            _make_harmonic_tone(220.0, 1.5, sr),
            _make_harmonic_tone(120.0, 0.2, sr),
        ]
    )
    wav_path = tmp_path / "vocals_16k.wav"
    sf.write(wav_path, audio, sr, subtype="PCM_16")

    segments_path = tmp_path / "segments.json"
    initial = [
        {"id": 0, "start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text_en": "Look Celia."},
        {"id": 1, "start": 1.5, "end": 3.0, "speaker": "SPEAKER_00", "text_en": "You're a jerk!"},
        {"id": 2, "start": 3.0, "end": 3.2, "speaker": "SPEAKER_00", "text_en": "Okay."},
    ]
    segments_path.write_text(json.dumps(initial), encoding="utf-8")

    class FakeExtractor:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            return cls()

        def __call__(self, chunk: np.ndarray, sampling_rate: int, return_tensors: str = "pt", padding: bool = True):
            assert len(chunk) >= int(0.5 * sampling_rate)
            f0 = diarization.estimate_pitch_hz(chunk, sr) or 120.0
            tag = 1 if f0 >= 165.0 else 0
            return {"input_values": torch.full((1, 8), float(tag), dtype=torch.float32)}

    class FakeParam:
        dtype = torch.float32

    class FakeWavLM:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            return cls()

        def parameters(self):
            return iter([FakeParam()])

        def to(self, device: str):
            return self

        def eval(self):
            return self

        def __call__(self, input_values: torch.Tensor):
            tag = int(round(float(input_values[0, 0].item())))
            vec = torch.tensor([[1.0, 0.0, 0.0, 0.0]] if tag == 0 else [[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
            return SimpleNamespace(embeddings=vec)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024 * 380)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoFeatureExtractor=FakeExtractor, WavLMForXVector=FakeWavLM),
    )

    out = diarization.diarize_segments(wav_path, segments_path)

    assert [s["speaker"] for s in out] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    # Contract check: start, end, text_en untouched.
    assert out[1]["start"] == 1.5
    assert out[1]["end"] == 3.0
    assert out[1]["text_en"] == "You're a jerk!"

    speakers_file = tmp_path / "speakers.json"
    assert speakers_file.exists()
    meta = json.loads(speakers_file.read_text(encoding="utf-8"))
    assert meta["SPEAKER_00"]["gender"] == "male"
    assert meta["SPEAKER_01"]["gender"] == "female"
