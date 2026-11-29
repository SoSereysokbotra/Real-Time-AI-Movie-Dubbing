"""Fast pytest checks for Phase 4 RTF & latency profiler."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import profile_rtf
from pipeline import config


def test_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[profile_rtf\]"):
        profile_rtf.profile_clip(tmp_path / "missing.mp4")


def test_classify_bottleneck_flags_above_threshold() -> None:
    assert profile_rtf.classify_bottleneck("mixer", 0.05).startswith("OK")
    assert "cloud GPU" in profile_rtf.classify_bottleneck("translate", 1.80)
    assert "network/API" in profile_rtf.classify_bottleneck("tts", 0.90)
    assert "streaming ASR" in profile_rtf.classify_bottleneck("asr", 0.65)


def test_profile_clips_records_all_metrics_and_writes_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "clip2_movie_30s.mp4"
    video.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "out"

    ticks = iter([0.0, 0.2, 0.2, 1.2, 1.2, 1.8, 1.8, 2.1, 2.1, 5.1, 5.1, 11.1, 11.1, 11.3, 11.3, 11.6])
    monkeypatch.setattr(profile_rtf.time, "perf_counter", lambda: next(ticks))

    vram_peaks = iter([550.0, 320.0, 2700.0])
    monkeypatch.setattr(
        profile_rtf,
        "_cuda_reset_and_read",
        lambda reset: (0.0, 0.0) if reset else (next(vram_peaks), 0.0),
    )

    monkeypatch.setattr(
        profile_rtf,
        "extract_audio",
        lambda v, out_dir: SimpleNamespace(
            wav_16k=out_dir / "audio_16k.wav",
            wav_48k=out_dir / "audio_48k.wav",
            vocals_wav=None,
            no_vocals_wav=None,
            info=SimpleNamespace(duration=10.0, channels=2),
        ),
    )
    monkeypatch.setattr(
        profile_rtf,
        "separate_audio",
        lambda w, out_dir: SimpleNamespace(vocals_wav=out_dir / "vocals.wav", no_vocals_wav=out_dir / "no_vocals.wav"),
    )
    monkeypatch.setattr(profile_rtf, "to_asr_wav", lambda s, d: d)
    monkeypatch.setattr(
        profile_rtf,
        "transcribe",
        lambda w, j: [{"id": 0, "start": 0.0, "end": 4.0}, {"id": 1, "start": 5.0, "end": 8.0}],
    )
    monkeypatch.setattr(profile_rtf, "diarize_segments", lambda w, j: [{"speaker": "SPEAKER_00"}, {"speaker": "SPEAKER_01"}])
    monkeypatch.setattr(profile_rtf, "translate_segments", lambda j, backend: [{"text_km": "ក"}, {"text_km": "ខ"}])
    monkeypatch.setattr(profile_rtf, "synthesize_segments", lambda j, tts_dir: [{"tts_duration": 1.0}, {"tts_duration": 1.0}])
    monkeypatch.setattr(profile_rtf, "mix_segments", lambda j, out_wav, total_duration, bg_wav: out_wav)
    monkeypatch.setattr(profile_rtf, "mux_audio_into_video", lambda v, m, out_mp4: out_mp4)

    orig_clip_output_dir = config.clip_output_dir
    monkeypatch.setattr(profile_rtf.config, "clip_output_dir", lambda v: out_dir / v.stem)
    assert callable(orig_clip_output_dir)

    out_json = tmp_path / "profile_rtf.json"
    out_md = tmp_path / "profile_rtf.md"
    payload = profile_rtf.profile_clips([video], out_json=out_json, out_md=out_md, translation_backend="llm")

    rep = payload["clips"][0]
    assert rep["audio_duration_s"] == 10.0
    assert rep["segment_count"] == 2
    assert rep["peak_torch_vram_mb"] == 2700.0
    assert rep["sum_concurrent_torch_vram_mb"] == pytest.approx(550.0 + 320.0 + 2700.0, abs=0.1)
    assert rep["bottlenecks"] == ["tts"]  # tts RTF=0.60 > 0.50 on 10s mock
    assert [s["stage"] for s in rep["stages"]] == [
        "audio_io",
        "separation",
        "asr",
        "diarization",
        "translate",
        "tts",
        "mixer",
        "mux",
    ]
    translate_stage = next(s for s in rep["stages"] if s["stage"] == "translate")
    assert translate_stage["elapsed_s"] == pytest.approx(3.0, abs=0.01)
    assert translate_stage["latency_ms"] == pytest.approx(3000.0, abs=1.0)
    assert translate_stage["ms_per_item"] == pytest.approx(1500.0, abs=1.0)
    assert translate_stage["rtf"] == pytest.approx(0.3, abs=0.01)

    assert json.loads(out_json.read_text(encoding="utf-8"))["clips"][0]["clip"] == "clip2_movie_30s.mp4"
    md_text = out_md.read_text(encoding="utf-8")
    assert "| translate |" in md_text
    assert "Streaming core" in md_text
