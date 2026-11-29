"""Fast pytest checks for Phase 3 VoxPocket voice cloning benchmark helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmarks import benchmark_voice_cloning as bench
from pipeline import config


def test_select_reference_clips_falls_back_on_short_segments(tmp_path: Path) -> None:
    sr = config.MIX_SAMPLE_RATE
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, np.zeros((sr * 10, 2), dtype=np.float32), sr, subtype="PCM_16")

    segments = [
        {"id": 0, "start": 0.5, "end": 5.5, "speaker": "SPEAKER_00", "text_en": "Long male line."},
        {"id": 1, "start": 6.0, "end": 6.6, "speaker": "SPEAKER_01", "text_en": "Tiny male."},
        {"id": 2, "start": 7.0, "end": 9.8, "speaker": "SPEAKER_02", "text_en": "Long female line."},
    ]
    speakers = {
        "SPEAKER_00": {"gender": "male"},
        "SPEAKER_01": {"gender": "male"},
        "SPEAKER_02": {"gender": "female"},
    }

    refs = bench.select_reference_clips(segments, speakers, vocals, tmp_path / "refs")

    assert refs["SPEAKER_00"].prompt_text == "Long male line."
    assert refs["SPEAKER_00"].duration == pytest.approx(5.0, abs=0.05)
    # Short 0.6s speaker borrows the clean 5.0s same-gender reference slice.
    assert refs["SPEAKER_01"].wav_path == refs["SPEAKER_00"].wav_path
    assert refs["SPEAKER_02"].prompt_text == "Long female line."


def test_run_benchmark_clone_mode_produces_48k_dub_and_keeps_original_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_dir = tmp_path / "output" / "clip3_dialogue_60s"
    clip_dir.mkdir(parents=True)
    sr = config.MIX_SAMPLE_RATE
    sf.write(clip_dir / "vocals.wav", np.zeros((sr * 4, 2), dtype=np.float32), sr, subtype="PCM_16")
    sf.write(clip_dir / "no_vocals.wav", np.zeros((sr * 4, 2), dtype=np.float32), sr, subtype="PCM_16")

    orig_segments = [
        {"id": 0, "start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text_en": "Hi", "text_km": "សួស្តី"},
    ]
    (clip_dir / "segments.json").write_text(json.dumps(orig_segments, ensure_ascii=False), encoding="utf-8")
    (clip_dir / "speakers.json").write_text(json.dumps({"SPEAKER_00": {"gender": "male"}}), encoding="utf-8")
    video = tmp_path / "clip3_dialogue_60s.mp4"
    video.write_bytes(b"fake")

    sample_wav = tmp_path / "sample_44k.wav"
    sf.write(sample_wav, 0.1 * np.ones(44100, dtype=np.float32), 44100, subtype="PCM_16")
    sample_bytes = sample_wav.read_bytes()

    class FakeResp:
        def __init__(self, json_data=None, content: bytes = b"") -> None:
            self._json = json_data
            self.content = content

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._json

    class FakeStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            yield "event: complete"
            yield 'data: [{"path": "/tmp/audio.wav", "url": "https://fake.hf.space/audio.wav"}]'

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url: str, **kwargs):
            if url.endswith("/upload"):
                return FakeResp(["/tmp/uploaded.wav"])
            return FakeResp({"event_id": "evt1"})

        def stream(self, method: str, url: str):
            return FakeStream()

        def get(self, url: str):
            return FakeResp(content=sample_bytes)

    monkeypatch.setattr(bench.httpx2, "Client", FakeClient)
    monkeypatch.setattr(bench, "mix_segments", lambda seg_json, out_wav, **kw: out_wav.write_bytes(b"mix") and out_wav)
    mux_calls: list[Path] = []
    monkeypatch.setattr(bench, "mux_audio_into_video", lambda v, m, out_mp4: mux_calls.append(out_mp4) or out_mp4)

    stats = bench.run_benchmark(clip_dir, video, mode="clone", runtime="space")
    assert stats["segments"] == 1
    assert mux_calls == [clip_dir / "clip3_dialogue_60s_voxpocket_clone.mp4"]
    out_48k = clip_dir / "cloning_benchmark" / "clone" / "tts" / "seg_000.wav"
    assert sf.info(out_48k).samplerate == config.MIX_SAMPLE_RATE
    # Original clip segments.json was never overwritten by the benchmark.
    assert "tts_audio_path" not in json.loads((clip_dir / "segments.json").read_text(encoding="utf-8"))[0]


def test_run_benchmark_local_runtime_uses_loaded_model_and_frees_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_dir = tmp_path / "output" / "clip3_dialogue_60s"
    clip_dir.mkdir(parents=True)
    sr = config.MIX_SAMPLE_RATE
    sf.write(clip_dir / "vocals.wav", np.zeros((sr * 4, 2), dtype=np.float32), sr, subtype="PCM_16")
    (clip_dir / "segments.json").write_text(
        json.dumps([{"id": 0, "start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text_en": "Hi", "text_km": "សួស្តី"}], ensure_ascii=False),
        encoding="utf-8",
    )
    (clip_dir / "speakers.json").write_text(json.dumps({"SPEAKER_00": {"gender": "female"}}), encoding="utf-8")
    video = tmp_path / "clip3_dialogue_60s.mp4"
    video.write_bytes(b"fake")

    seen_texts: list[str] = []

    class FakeVoxCPM:
        tts_model = type("TtsModel", (), {"sample_rate": 44100})()

        def generate(self, text: str, **kwargs):
            seen_texts.append(text)
            return 0.1 * np.ones(44100, dtype=np.float32)

    freed = {"ok": False}
    monkeypatch.setattr(bench, "_load_local_voxpocket", lambda: FakeVoxCPM())
    monkeypatch.setattr(bench, "_free_local_voxpocket", lambda m: freed.update(ok=True) or 3200.0)
    monkeypatch.setattr(bench, "mix_segments", lambda seg_json, out_wav, **kw: out_wav.write_bytes(b"mix") and out_wav)
    monkeypatch.setattr(bench, "mux_audio_into_video", lambda v, m, out_mp4: out_mp4)

    stats = bench.run_benchmark(clip_dir, video, mode="design", runtime="local")
    assert freed["ok"] is True
    assert stats["peak_vram_mb"] == 3200.0
    assert seen_texts == [f"({bench.DESIGN_FEMALE_DESC})សួស្តី"]
    out_48k = clip_dir / "cloning_benchmark" / "design" / "tts" / "seg_000.wav"
    assert sf.info(out_48k).samplerate == config.MIX_SAMPLE_RATE
