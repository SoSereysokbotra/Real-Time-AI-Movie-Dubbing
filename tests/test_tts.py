"""Fast pytest checks for pipeline.tts normalization and 48 kHz WAV synthesis."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import soundfile as sf

from pipeline import config, tts


def test_normalize_for_tts_expands_numbers_symbols_and_strips_notes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert tts.normalize_for_tts("0") == "សូន្យ"
    assert tts.normalize_for_tts("25") == "ម្ភៃប្រាំ"
    assert tts.normalize_for_tts("២០២៦") == "ពីរពាន់ម្ភៃប្រាំមួយ"
    assert tts.normalize_for_tts("50%") == "ហាសិបភាគរយ"
    assert tts.normalize_for_tts("$10 & 3.5") == "ដប់ដុល្លារ និង បីចុចប្រាំ"
    assert tts.normalize_for_tts("[music] សួស្តី (laugh) 🎵") == "សួស្តី"

    with caplog.at_level(logging.WARNING):
        res = tts.normalize_for_tts("សួស្តី Tony")
    assert "Tony" in res
    assert "unknown Latin words" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        replaced = tts.normalize_for_tts("មើលទៅCelia និង Tony", glossary={"Celia": "សេលៀ"})
    assert replaced == "មើលទៅសេលៀ និង Tony"
    assert "['Tony']" in caplog.text
    assert "Celia" not in caplog.text


def test_missing_segments_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[tts\]"):
        tts.synthesize_segments(tmp_path / "missing.json")


def test_synthesize_segments_writes_48k_wavs_and_preserves_text_km(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments_path = tmp_path / "segments.json"
    initial = [
        {"id": 0, "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text_en": "25%", "text_km": "25% [music]"},
        {"id": 1, "start": 2.0, "end": 3.0, "speaker": "SPEAKER_00", "text_en": "", "text_km": "[UNTRANSLATED]"},
    ]
    segments_path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

    seen_texts: list[str] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str = "", **kwargs) -> None:
            seen_texts.append(text)
            self.voice = voice

        async def save(self, out_mp3: str) -> None:
            # Generate a tiny real 0.6s MP3 using ffmpeg so decoding + duration check run for real.
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=24000:duration=0.6",
                    "-c:a",
                    "libmp3lame",
                    out_mp3,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=FakeCommunicate))

    out = tts.synthesize_segments(segments_path)

    # Normalized text went to TTS, while original text_km in segments.json stayed untouched.
    assert seen_texts == ["ម្ភៃប្រាំភាគរយ"]
    assert out[0]["text_km"] == "25% [music]"
    assert out[0]["tts_audio_path"] == "tts/seg_000.wav"
    assert 0.55 <= out[0]["tts_duration"] <= 0.70

    wav_file = tmp_path / out[0]["tts_audio_path"]
    assert wav_file.exists()
    info = sf.info(wav_file)
    assert info.samplerate == config.MIX_SAMPLE_RATE
    assert info.channels == 1
    assert info.subtype == "PCM_16"

    # Untranslated segment skipped safely.
    assert out[1]["tts_audio_path"] == ""
    assert out[1]["tts_duration"] == 0.0


def test_synthesize_retries_transient_no_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments_path = tmp_path / "segments.json"
    segments_path.write_text(
        json.dumps([{"id": 0, "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text_en": "Hi", "text_km": "សួស្តី។"}], ensure_ascii=False),
        encoding="utf-8",
    )

    class FakeNoAudio(Exception):
        pass

    attempts = {"count": 0}
    seen_retry_texts: list[str] = []

    class FlakyCommunicate:
        def __init__(self, text: str, voice: str = "", **kwargs) -> None:
            seen_retry_texts.append(text)

        async def save(self, out_mp3: str) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise FakeNoAudio("transient empty turn")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=24000:duration=0.4",
                    "-c:a",
                    "libmp3lame",
                    out_mp3,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    monkeypatch.setitem(
        sys.modules,
        "edge_tts",
        SimpleNamespace(Communicate=FlakyCommunicate, exceptions=SimpleNamespace(NoAudioReceived=FakeNoAudio)),
    )

    out = tts.synthesize_segments(segments_path)
    assert attempts["count"] == 2
    assert seen_retry_texts == ["សួស្តី។", "សួស្តី"]
    assert (tmp_path / out[0]["tts_audio_path"]).exists()


def test_synthesize_routes_distinct_voices_and_offsets_per_speaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments_path = tmp_path / "segments.json"
    segments_path.write_text(
        json.dumps(
            [
                {"id": 0, "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text_en": "Hi", "text_km": "សួស្តី"},
                {"id": 1, "start": 2.0, "end": 4.0, "speaker": "SPEAKER_01", "text_en": "Hey", "text_km": "អេ"},
                {"id": 2, "start": 4.0, "end": 6.0, "speaker": "SPEAKER_02", "text_en": "Why", "text_km": "ហេតុអ្វី"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "speakers.json").write_text(
        json.dumps(
            {
                "SPEAKER_00": {"gender": "male", "median_f0_hz": 124.0, "segment_count": 1},
                "SPEAKER_01": {"gender": "female", "median_f0_hz": 205.0, "segment_count": 1},
                "SPEAKER_02": {"gender": "female", "median_f0_hz": 232.0, "segment_count": 1},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded_calls: list[tuple[str, str, str]] = []

    class CaptureCommunicate:
        def __init__(self, text: str, voice: str = "", rate: str = "+0%", pitch: str = "+0Hz", **kwargs) -> None:
            recorded_calls.append((voice, rate, pitch))

        async def save(self, out_mp3: str) -> None:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=24000:duration=0.3",
                    "-c:a",
                    "libmp3lame",
                    out_mp3,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=CaptureCommunicate))

    tts.synthesize_segments(segments_path)

    assert recorded_calls == [
        (config.TTS_VOICE_MALE, "+0%", "+0Hz"),
        (config.TTS_VOICE_FEMALE, "-5%", "-8Hz"),
        (config.TTS_VOICE_FEMALE, "+5%", "+8Hz"),
    ]

    recorded_calls.clear()
    tts.synthesize_segments(segments_path, voice="km-KH-CustomTestNeural")
    assert recorded_calls == [
        ("km-KH-CustomTestNeural", "+0%", "+0Hz"),
        ("km-KH-CustomTestNeural", "+0%", "+0Hz"),
        ("km-KH-CustomTestNeural", "+0%", "+0Hz"),
    ]
