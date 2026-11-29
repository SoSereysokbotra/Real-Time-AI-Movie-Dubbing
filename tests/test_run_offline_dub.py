"""Fast pytest checks for run_offline_dub orchestration order and path contract."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import run_offline_dub


def test_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[run_offline_dub\]"):
        run_offline_dub.dub_video(tmp_path / "missing.mp4")


def _install_fake_stages(
    monkeypatch: pytest.MonkeyPatch,
    out_dir: Path,
    video: Path,
    order: list[str],
    has_51: bool = False,
) -> None:
    def fake_extract(v: Path, out_dir: Path | None = None):
        order.append("audio_io")
        assert v == video
        return SimpleNamespace(
            wav_16k=out_dir / "audio_16k.wav",
            wav_48k=out_dir / "audio_48k.wav",
            vocals_wav=(out_dir / "vocals.wav") if has_51 else None,
            no_vocals_wav=(out_dir / "no_vocals.wav") if has_51 else None,
            info=SimpleNamespace(duration=12.5),
        )

    def fake_separate(wav_48k: Path, out_dir: Path | None = None):
        order.append("separation")
        assert wav_48k == out_dir / "audio_48k.wav"
        return SimpleNamespace(
            vocals_wav=out_dir / "vocals.wav",
            no_vocals_wav=out_dir / "no_vocals.wav",
        )

    def fake_to_asr_wav(src: Path, dst: Path) -> Path:
        order.append("to_asr_wav")
        assert src == out_dir / "vocals.wav"
        assert dst == out_dir / "vocals_16k.wav"
        return dst

    def fake_asr(wav_16k: Path, seg_json: Path):
        order.append(f"asr:{wav_16k.name}")
        assert seg_json == out_dir / "segments.json"
        return [{"id": 0, "start": 0.0, "end": 2.0, "text_en": "Hi"}]

    def fake_diarize(wav_16k: Path, seg_json: Path):
        order.append(f"diarization:{wav_16k.name}")
        assert seg_json == out_dir / "segments.json"
        return [{"id": 0, "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text_en": "Hi"}]

    def fake_translate(seg_json: Path):
        order.append("translate")
        assert seg_json == out_dir / "segments.json"
        return [{"id": 0, "text_km": "សួស្តី"}]

    def fake_tts(seg_json: Path, tts_dir: Path | None = None, voice: str | None = None):
        order.append("tts")
        assert tts_dir == out_dir / "tts"
        return [{"id": 0, "tts_audio_path": "tts/seg_000.wav"}]

    def fake_mix(
        seg_json: Path,
        out_wav: Path,
        total_duration: float | None = None,
        bg_wav: Path | None = None,
    ):
        order.append(f"mixer:{bg_wav.name if bg_wav else 'none'}")
        assert out_wav == out_dir / "mixed_48k.wav"
        assert total_duration == 12.5
        return out_wav

    def fake_mux(v: Path, mixed: Path, out_mp4: Path) -> Path:
        order.append("mux")
        assert out_mp4 == out_dir / "demo_clip_khmer.mp4"
        return out_mp4

    monkeypatch.setattr(run_offline_dub, "extract_audio", fake_extract)
    monkeypatch.setattr(run_offline_dub, "separate_audio", fake_separate)
    monkeypatch.setattr(run_offline_dub, "to_asr_wav", fake_to_asr_wav)
    monkeypatch.setattr(run_offline_dub, "transcribe", fake_asr)
    monkeypatch.setattr(run_offline_dub, "diarize_segments", fake_diarize)
    monkeypatch.setattr(run_offline_dub, "translate_segments", fake_translate)
    monkeypatch.setattr(run_offline_dub, "synthesize_segments", fake_tts)
    monkeypatch.setattr(run_offline_dub, "mix_segments", fake_mix)
    monkeypatch.setattr(run_offline_dub, "mux_audio_into_video", fake_mux)


def test_dub_video_chains_separation_and_vocals_asr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "demo_clip.mp4"
    video.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "out" / "demo_clip"
    order: list[str] = []
    _install_fake_stages(monkeypatch, out_dir, video, order, has_51=False)

    result = run_offline_dub.dub_video(video, out_dir=out_dir)

    assert order == [
        "audio_io",
        "separation",
        "to_asr_wav",
        "asr:vocals_16k.wav",
        "diarization:vocals_16k.wav",
        "translate",
        "tts",
        "mixer:no_vocals.wav",
        "mux",
    ]
    assert result == out_dir / "demo_clip_khmer.mp4"


def test_dub_video_skips_demucs_on_51_shortcut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "demo_clip.mp4"
    video.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "out" / "demo_clip"
    order: list[str] = []
    _install_fake_stages(monkeypatch, out_dir, video, order, has_51=True)

    run_offline_dub.dub_video(video, out_dir=out_dir)

    assert order == [
        "audio_io",
        "asr:audio_16k.wav",
        "diarization:audio_16k.wav",
        "translate",
        "tts",
        "mixer:no_vocals.wav",
        "mux",
    ]


def test_dub_video_no_separate_skips_demucs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "demo_clip.mp4"
    video.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "out" / "demo_clip"
    order: list[str] = []
    _install_fake_stages(monkeypatch, out_dir, video, order, has_51=False)

    run_offline_dub.dub_video(video, out_dir=out_dir, separate=False)

    assert order == [
        "audio_io",
        "asr:audio_16k.wav",
        "diarization:audio_16k.wav",
        "translate",
        "tts",
        "mixer:none",
        "mux",
    ]


def test_dub_video_no_diarize_skips_diarization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "demo_clip.mp4"
    video.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "out" / "demo_clip"
    order: list[str] = []
    _install_fake_stages(monkeypatch, out_dir, video, order, has_51=False)

    run_offline_dub.dub_video(video, out_dir=out_dir, diarize=False)

    assert order == [
        "audio_io",
        "separation",
        "to_asr_wav",
        "asr:vocals_16k.wav",
        "translate",
        "tts",
        "mixer:no_vocals.wav",
        "mux",
    ]
