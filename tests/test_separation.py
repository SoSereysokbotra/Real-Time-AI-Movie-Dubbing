"""Fast pytest checks for pipeline.separation using a mocked Demucs Separator."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from pipeline import config, separation


def test_missing_input_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[separation\]"):
        separation.separate_audio(tmp_path / "missing.wav")


def test_separate_audio_writes_48k_stems_and_frees_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_wav = tmp_path / "audio_48k.wav"
    sr = config.MIX_SAMPLE_RATE
    samples = np.zeros((sr, 2), dtype=np.float32)  # 1.0s stereo
    sf.write(src_wav, samples, sr, subtype="PCM_16")

    calls = {"empty_cache": 0}

    class FakeSeparator:
        def __init__(self, model: str, device: str, shifts: int, split: bool, progress: bool) -> None:
            assert model == config.SEPARATION_MODEL
            assert split is True
            self.samplerate = 44_100

        def separate_tensor(self, wav_tensor: torch.Tensor, sr: int):
            assert sr == config.MIX_SAMPLE_RATE
            n = 44_100
            return wav_tensor, {
                "vocals": torch.full((2, n), 0.25, dtype=torch.float32),
                "drums": torch.full((2, n), 0.10, dtype=torch.float32),
                "bass": torch.full((2, n), 0.10, dtype=torch.float32),
                "other": torch.full((2, n), 0.20, dtype=torch.float32),
            }

    def fake_convert_audio(wav: torch.Tensor, from_sr: int, to_sr: int, to_channels: int) -> torch.Tensor:
        assert from_sr == 44_100
        assert to_sr == config.MIX_SAMPLE_RATE
        assert to_channels == config.MIX_CHANNELS
        # Return matching 1.0s at 48 kHz while preserving channel amplitude for assertion.
        val = float(wav[0, 0].item())
        return torch.full((to_channels, to_sr), val, dtype=torch.float32)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024 * 900)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1))

    monkeypatch.setitem(sys.modules, "demucs.api", SimpleNamespace(Separator=FakeSeparator))
    monkeypatch.setitem(sys.modules, "demucs.audio", SimpleNamespace(convert_audio=fake_convert_audio))

    stems = separation.separate_audio(src_wav, out_dir=tmp_path / "out")

    assert calls["empty_cache"] >= 1
    assert stems.vocals_wav.exists()
    assert stems.no_vocals_wav.exists()

    v_info = sf.info(stems.vocals_wav)
    nv_info = sf.info(stems.no_vocals_wav)
    assert v_info.samplerate == config.MIX_SAMPLE_RATE
    assert v_info.channels == config.MIX_CHANNELS
    assert nv_info.samplerate == config.MIX_SAMPLE_RATE
    assert nv_info.channels == config.MIX_CHANNELS

    v_audio, _ = sf.read(stems.vocals_wav, dtype="float32")
    nv_audio, _ = sf.read(stems.no_vocals_wav, dtype="float32")
    assert abs(float(v_audio[0, 0]) - 0.25) < 0.01
    assert abs(float(nv_audio[0, 0]) - 0.40) < 0.01  # drums 0.10 + bass 0.10 + other 0.20
