"""Fast pytest checks for Phase 5 FastAPI + WebSocket local synced web player."""
from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from pipeline import config
from pipeline.separation import SeparatedStems
from streaming import server as server_mod
from streaming.ring_buffer import StreamingSileroVAD, StreamingVADChunker
from streaming.server import create_app
from streaming.worker import StreamingWorker, WordToken

WIN = config.STREAM_VAD_WINDOW_SAMPLES


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


@pytest.fixture()
def server_fixture(tmp_path: Path):
    samples_dir = tmp_path / "samples"
    output_dir = tmp_path / "output"
    samples_dir.mkdir()
    clip = samples_dir / "clip_test_4s.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    # Pre-create matching 4.0s 16 kHz mono and 48 kHz stereo WAVs so extract_audio isn't needed.
    clip_out = output_dir / "clip_test_4s"
    _write_pcm16_wav(clip_out / "audio_16k.wav", np.zeros(4 * 16_000, dtype=np.float32), 16_000, 1)
    _write_pcm16_wav(clip_out / "audio_48k.wav", np.zeros((4 * 48_000, 2), dtype=np.float32), 48_000, 2)

    def worker_factory(glossary_terms: dict[str, str], _rels: dict[str, str]) -> StreamingWorker:
        seen = 0

        def prob_fn(windows: np.ndarray) -> np.ndarray:
            nonlocal seen
            probs = []
            for _ in range(windows.shape[0]):
                t = seen / config.ASR_SAMPLE_RATE
                probs.append(0.95 if 0.5 <= t < 2.2 else 0.01)
                seen += WIN
            return np.array(probs, dtype=np.float32)

        chunker = StreamingVADChunker(vad=StreamingSileroVAD(prob_fn=prob_fn))
        return StreamingWorker(
            glossary_terms=glossary_terms,
            chunker=chunker,
            transcribe_fn=lambda _a, b0, _p: [
                WordToken(round(b0 + 0.1, 3), round(b0 + 0.5, 3), "Hello"),
                WordToken(round(b0 + 0.6, 3), round(b0 + 1.0, 3), "world!"),
            ],
            translate_fn=lambda _c, _h: "សួស្តីពិភពលោក!",
        )

    app = create_app(
        preload_models=False,
        samples_dir=samples_dir,
        output_dir=output_dir,
        worker_factory=worker_factory,
    )
    return app


def test_http_routes_clips_health_and_security(server_fixture) -> None:
    with TestClient(server_fixture) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Angkoro" in r_idx.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["sample_rate"] == config.MIX_SAMPLE_RATE

        r_clips = client.get("/api/clips")
        assert r_clips.status_code == 200
        assert len(r_clips.json()) == 1
        assert r_clips.json()[0]["name"] == "clip_test_4s"
        assert r_clips.json()[0]["duration_sec"] == 4.0

        assert client.get("/api/video/clip_test_4s").status_code == 200
        assert client.get("/api/video/does_not_exist").status_code == 404
        assert client.get("/api/video/..%2Fsecret").status_code == 404


def test_websocket_streams_ready_subtitles_and_exact_48k_audio(server_fixture) -> None:
    with TestClient(server_fixture) as client:
        with client.websocket_connect("/ws/dub/clip_test_4s?buffer_delay=3.5&tts=synthetic") as ws:
            events: list[dict] = []
            pcm_bytes = 0
            while True:
                msg = ws.receive()
                if msg["type"] == "websocket.close":
                    break
                if msg.get("text") is not None:
                    import json

                    payload = json.loads(msg["text"])
                    events.append(payload)
                    if payload["type"] in ("done", "error"):
                        break
                elif msg.get("bytes") is not None:
                    pcm_bytes += len(msg["bytes"])

    types = [e["type"] for e in events]
    assert types[0] == "init"
    assert "ready" in types
    assert "subtitle" in types
    assert "done" in types

    subs = [e for e in events if e["type"] == "subtitle"]
    assert subs[0]["text_km"] == "សួស្តីពិភពលោក!"

    done = [e for e in events if e["type"] == "done"][-1]
    assert done["drift_ms"] == 0.0
    assert done["clauses_total"] == 1
    assert done["dubbed_count"] == 1
    # 4.0s * 48000 samples/s * 2 channels * 2 bytes/sample = 768,000 bytes exact (zero drift).
    assert pcm_bytes == 4 * 48_000 * 2 * 2


def test_upload_video_extracts_audio_dedupes_and_handles_separation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples_dir = tmp_path / "samples"
    output_dir = tmp_path / "output"
    samples_dir.mkdir()
    (samples_dir / "clip_test_4s.mp4").write_bytes(b"ftypmp42")

    def fake_extract(video_path: Path, out_dir: Path | None = None):
        target = out_dir or (output_dir / video_path.stem)
        w16 = target / "audio_16k.wav"
        w48 = target / "audio_48k.wav"
        _write_pcm16_wav(w16, np.zeros(2 * 16_000, dtype=np.float32), 16_000, 1)
        _write_pcm16_wav(w48, np.zeros((2 * 48_000, 2), dtype=np.float32), 48_000, 2)
        return SimpleNamespace(
            wav_16k=w16,
            wav_48k=w48,
            info=SimpleNamespace(duration=2.0, sample_rate=48_000, channels=2, codec_name="aac"),
            vocals_wav=None,
            no_vocals_wav=None,
        )

    def fake_separate(wav_48k: Path, out_dir: Path | None = None) -> SeparatedStems:
        target = out_dir or wav_48k.parent
        voc = target / "vocals.wav"
        no_voc = target / "no_vocals.wav"
        _write_pcm16_wav(voc, np.zeros((2 * 48_000, 2), dtype=np.float32), 48_000, 2)
        _write_pcm16_wav(no_voc, np.zeros((2 * 48_000, 2), dtype=np.float32), 48_000, 2)
        return SeparatedStems(vocals_wav=voc, no_vocals_wav=no_voc)

    def fake_to_asr(src_audio: Path, dst_16k: Path) -> Path:
        _write_pcm16_wav(dst_16k, np.zeros(2 * 16_000, dtype=np.float32), 16_000, 1)
        return dst_16k

    monkeypatch.setattr(server_mod, "extract_audio", fake_extract)
    monkeypatch.setattr(server_mod, "separate_audio", fake_separate)
    monkeypatch.setattr(server_mod, "to_asr_wav", fake_to_asr)

    app = create_app(preload_models=False, samples_dir=samples_dir, output_dir=output_dir)
    with TestClient(app) as client:
        # 1. Invalid extension & empty file rejected cleanly.
        bad_ext = client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert bad_ext.status_code == 400
        bad_empty = client.post("/api/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
        assert bad_empty.status_code == 400

        # 2. First upload saves under uploads/ (never samples_dir) and returns clip metadata.
        r1 = client.post(
            "/api/upload",
            files={"file": ("my movie clip!.mp4", b"fake-mp4-data", "video/mp4")},
            data={"separate": "false"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["name"] == "my_movie_clip"
        assert d1["source"] == "uploaded"
        assert d1["duration_sec"] == 2.0
        assert d1["has_bg"] is False
        assert (output_dir / "uploads" / "my_movie_clip.mp4").exists()
        assert not (samples_dir / "my_movie_clip.mp4").exists()

        # 3. Uploading same filename again increments suffix and optional separation creates stems.
        r2 = client.post(
            "/api/upload",
            files={"file": ("my_movie_clip.mp4", b"fake-mp4-data-2", "video/mp4")},
            data={"separate": "true"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["name"] == "my_movie_clip_2"
        assert d2["has_vocals"] is True
        assert d2["has_bg"] is True

        # 4. Both uploaded clips appear in /api/clips and stream over /api/video/{name}.
        clips = client.get("/api/clips").json()
        names = [c["name"] for c in clips]
        assert "clip_test_4s" in names
        assert "my_movie_clip" in names
        assert "my_movie_clip_2" in names
        assert client.get("/api/video/my_movie_clip").status_code == 200

        # 5. Separating an already-uploaded clip populates M&E stems without re-upload.
        sep_res = client.post("/api/separate/my_movie_clip")
        assert sep_res.status_code == 200
        assert sep_res.json()["has_bg"] is True
        assert sep_res.json()["has_vocals"] is True
        assert client.post("/api/separate/missing_clip").status_code == 404


def test_websocket_waits_for_chunk_lookahead_so_window_zero_has_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for ISSUE-006: window [0..1s] waits for late-flushed VAD chunks."""
    import json
    from streaming import worker as worker_mod

    samples_dir = tmp_path / "samples"
    output_dir = tmp_path / "output"
    samples_dir.mkdir()
    (samples_dir / "clip_late_4s.mp4").write_bytes(b"ftypmp42")
    clip_out = output_dir / "clip_late_4s"
    _write_pcm16_wav(clip_out / "audio_16k.wav", np.zeros(4 * 16_000, dtype=np.float32), 16_000, 1)
    _write_pcm16_wav(clip_out / "audio_48k.wav", np.zeros((4 * 48_000, 2), dtype=np.float32), 48_000, 2)

    # Return a clear 440 Hz tone from mocked edge-tts so we verify non-zero Khmer audio in seq=0.
    t_tone = np.arange(48_000, dtype=np.float32) / 48_000
    dub_tone = (0.4 * np.sin(2 * np.pi * 440.0 * t_tone)).astype(np.float32)

    async def fake_edge_48k(*_args, **_kwargs) -> np.ndarray:
        return dub_tone

    monkeypatch.setattr(worker_mod, "_synthesize_edge_48k", fake_edge_48k)

    def worker_factory(glossary_terms: dict[str, str], _rels: dict[str, str]) -> StreamingWorker:
        seen = 0

        # Long 2.0s speech chunk [0.1..2.1s] doesn't pause & flush until t ~ 2.4s (> window 0's 1.35s).
        def prob_fn(windows: np.ndarray) -> np.ndarray:
            nonlocal seen
            probs = []
            for _ in range(windows.shape[0]):
                t = seen / config.ASR_SAMPLE_RATE
                probs.append(0.95 if 0.1 <= t < 2.1 else 0.01)
                seen += WIN
            return np.array(probs, dtype=np.float32)

        chunker = StreamingVADChunker(
            min_chunk_sec=1.0, max_chunk_sec=2.2, min_silence_ms=280, short_pause_ms=420,
            vad=StreamingSileroVAD(prob_fn=prob_fn),
        )
        return StreamingWorker(
            glossary_terms=glossary_terms,
            chunker=chunker,
            transcribe_fn=lambda _a, b0, _p: [
                WordToken(round(b0 + 0.1, 3), round(b0 + 0.9, 3), "Hello!"),
            ],
            translate_fn=lambda _c, _h: "សួស្តី!",
        )

    app = create_app(
        preload_models=False,
        samples_dir=samples_dir,
        output_dir=output_dir,
        worker_factory=worker_factory,
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/dub/clip_late_4s?buffer_delay=4.0&tts=edge") as ws:
            pending_meta = None
            chunks_by_seq: dict[int, np.ndarray] = {}
            while True:
                msg = ws.receive()
                if msg["type"] == "websocket.close":
                    break
                if msg.get("text") is not None:
                    payload = json.loads(msg["text"])
                    if payload["type"] == "audio_chunk":
                        pending_meta = payload
                    elif payload["type"] in ("done", "error"):
                        break
                elif msg.get("bytes") is not None and pending_meta is not None:
                    arr = np.frombuffer(msg["bytes"], dtype="<i2").astype(np.float32) / 32768.0
                    chunks_by_seq[pending_meta["seq"]] = arr
                    pending_meta = None

    # Window 0 [0.0..1.0s] MUST contain the synthesized 440 Hz tone starting around 0.1s, never silence.
    assert 0 in chunks_by_seq
    peak_w0 = float(np.max(np.abs(chunks_by_seq[0])))
    assert peak_w0 > 0.15
