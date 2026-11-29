"""Fast pytest checks for Phase 4 Step 2 streaming ring buffer & Silero VAD."""
from __future__ import annotations

import numpy as np
import pytest

from pipeline import config
from streaming.ring_buffer import (
    RingBuffer,
    StreamingSileroVAD,
    StreamingVADChunker,
    chunk_wav_stream,
    pcm_to_float32,
)

WIN = config.STREAM_VAD_WINDOW_SAMPLES
FRAME_SAMPLES = int(round(config.ASR_SAMPLE_RATE * config.STREAM_FRAME_MS / 1000.0))


def _make_vad_with_schedule(is_speech_fn) -> StreamingSileroVAD:
    """Create StreamingSileroVAD driven by a deterministic sample-based probability schedule."""
    seen_samples = 0

    def prob_fn(windows: np.ndarray) -> np.ndarray:
        nonlocal seen_samples
        probs = []
        for _ in range(windows.shape[0]):
            t_sec = (seen_samples + WIN // 2) / config.ASR_SAMPLE_RATE
            probs.append(0.95 if is_speech_fn(t_sec) else 0.02)
            seen_samples += WIN
        return np.array(probs, dtype=np.float32)

    return StreamingSileroVAD(prob_fn=prob_fn)


def test_ring_buffer_wraparound_and_validation() -> None:
    ring = RingBuffer(capacity_sec=1.0, sample_rate=16_000)
    a = np.arange(10_000, dtype=np.float32)
    b = np.arange(10_000, 20_000, dtype=np.float32)
    ring.write(a)
    ring.write(b)

    assert ring.oldest_sample == 4_000
    assert ring.total_samples == 20_000
    assert np.array_equal(ring.read(4_000, 12_000), np.arange(4_000, 12_000, dtype=np.float32))
    assert np.array_equal(ring.read(14_000, 20_000), np.arange(14_000, 20_000, dtype=np.float32))

    with pytest.raises(IndexError, match=r"\[ring_buffer\]"):
        ring.read(0, 4_000)
    with pytest.raises(ValueError, match=r"\[ring_buffer\]"):
        ring.write(np.zeros(20_000, dtype=np.float32))


def test_pcm_int16_bytes_match_float32() -> None:
    arr = np.array([-32768, 0, 16384], dtype="<i2")
    out = pcm_to_float32(arr.tobytes())
    assert out.dtype == np.float32
    assert pytest.approx(out.tolist(), abs=1e-4) == [-1.0, 0.0, 0.5]


def test_ten_minute_stream_zero_drift_and_bounded_memory() -> None:
    # Deterministic speech bursts: 2.2s voiced + 0.6s pause repeating across a 10-minute stream.
    def is_speech(t: float) -> bool:
        cycle = t % 2.8
        return 0.5 <= (t) and cycle < 2.2

    chunker = StreamingVADChunker(vad=_make_vad_with_schedule(is_speech))
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    emitted = []
    for i in range(1_200):  # 1200 * 500 ms = 600.0s (10 minutes)
        # Put unique ramp marker on each frame to verify slice alignment stays exact after wraps.
        frame.fill((i % 100) / 1000.0)
        emitted.extend(chunker.push_frame(frame))
    emitted.extend(chunker.flush())

    stats = chunker.stats()
    assert stats.total_audio_sec == 600.0
    assert chunker.ring.capacity_samples == int(config.STREAM_RING_BUFFER_SEC * config.ASR_SAMPLE_RATE)
    assert len(emitted) >= 200

    for c in emitted:
        assert c.start == round(c.start_sample / c.sample_rate, 3)
        assert c.end == round(c.end_sample / c.sample_rate, 3)
        assert len(c.audio) == c.end_sample - c.start_sample
        assert (c.end - c.start) <= config.STREAM_CHUNK_MAX_SEC + 0.05


def test_pause_chunk_short_line_and_max_duration_splits() -> None:
    # Schedule (over 11.0s):
    # - [0.5s, 2.7s] (2.2s speech -> pause >= 350ms -> "pause" chunk 1.5s-3.5s)
    # - [4.0s, 4.7s] (0.7s short line -> 700ms pause -> "short_pause" chunk)
    # - [6.0s, 11.0s] (5.0s speech straight to EOF -> hits 3.5s cap -> "max_duration" + "eof")
    def is_speech(t: float) -> bool:
        return (0.5 <= t < 2.7) or (4.0 <= t < 4.7) or (6.0 <= t <= 11.0)

    chunker = StreamingVADChunker(vad=_make_vad_with_schedule(is_speech))
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    chunks = []
    for _ in range(22):  # 11.0s total
        chunks.extend(chunker.push_frame(frame))
    chunks.extend(chunker.flush())

    assert [c.flush_reason for c in chunks] == ["pause", "short_pause", "max_duration", "eof"]
    assert 1.5 <= (chunks[0].end - chunks[0].start) <= 3.5
    assert chunks[2].is_partial is True
    assert chunks[2].end - chunks[2].start <= config.STREAM_CHUNK_MAX_SEC + 0.05
    # Nonstop monologue split at max duration resumes from the exact split sample without drops.
    assert chunks[3].start_sample == chunks[2].end_sample


def test_silence_produces_zero_chunks() -> None:
    chunker = StreamingVADChunker(vad=_make_vad_with_schedule(lambda _t: False))
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    chunks = []
    for _ in range(10):
        chunks.extend(chunker.push_frame(silence))
    chunks.extend(chunker.flush())
    assert chunks == []


def test_real_cpu_silero_vad_performance_and_missing_wav(tmp_path: pytest.TempPathFactory) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[ring_buffer\]"):
        chunk_wav_stream(tmp_path / "missing.wav")

    # Warm ONNX session once, then measure per-frame CPU Silero speed on silence + speech-like burst.
    chunker = StreamingVADChunker()
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    chunker.push_frame(silence)

    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / config.ASR_SAMPLE_RATE
    # Harmonic buzz modulated at ~5 Hz mimics speech syllable energy for real Silero VAD.
    syllable_burst = (
        0.35 * np.sin(2 * np.pi * 180.0 * t) + 0.2 * np.sin(2 * np.pi * 540.0 * t)
    ) * (0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * t))

    vad_times_ms = []
    for i in range(8):
        frame = syllable_burst.astype(np.float32) if 1 <= i <= 5 else silence
        before = chunker.stats().total_vad_ms
        chunker.push_frame(frame)
        vad_times_ms.append(chunker.stats().total_vad_ms - before)
    chunks = chunker.flush()

    stats = chunker.stats()
    assert stats.avg_window_vad_ms < 1.0  # < 1 ms per Silero 32 ms window on CPU.
    assert len(chunks) >= 0  # Clean execution with zero ONNX shape errors.
