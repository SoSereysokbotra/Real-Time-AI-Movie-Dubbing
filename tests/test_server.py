"""Fast pytest checks for Phase 5 FastAPI + WebSocket local synced web player."""
from __future__ import annotations

import wave
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from pipeline import config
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
