"""Streaming PCM ingestion ring buffer and CPU Silero VAD chunker.

Reads 16 kHz mono audio in short frames (default 500 ms), keeps a bounded
circular audio buffer indexed by integer sample offsets (zero cumulative drift),
and flushes 1.5s-3.5s speech chunks as soon as a pause/clause boundary occurs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
import wave
from typing import Callable, Iterator

import numpy as np

from pipeline import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechChunk:
    """One VAD-gated speech segment ready for streaming ASR + translation."""

    chunk_id: int
    start: float
    end: float
    start_sample: int
    end_sample: int
    sample_rate: int
    audio: np.ndarray
    flush_reason: str
    is_partial: bool


@dataclass(frozen=True)
class StreamStats:
    """Cumulative throughput and CPU VAD timing counters for a stream."""

    sample_rate: int
    total_samples: int
    total_audio_sec: float
    frames_ingested: int
    vad_windows_evaluated: int
    chunks_emitted: int
    total_vad_ms: float
    avg_frame_vad_ms: float
    avg_window_vad_ms: float


def pcm_to_float32(frame: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    """Convert raw PCM16 bytes or numeric array into 1D contiguous float32 in [-1.0, 1.0]."""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        raw = bytes(frame)
        if len(raw) % 2 != 0:
            raise ValueError(f"[ring_buffer] PCM16 byte length must be even, got {len(raw)}")
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return np.ascontiguousarray(arr)

    arr = np.asarray(frame)
    if arr.ndim != 1:
        raise ValueError(f"[ring_buffer] expected 1D mono frame, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        scale = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
        out = arr.astype(np.float32) / scale
    else:
        out = np.asarray(arr, dtype=np.float32)
    if out.size and not np.all(np.isfinite(out)):
        raise ValueError("[ring_buffer] input audio contains NaN or Inf")
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0))


class RingBuffer:
    """Fixed-capacity circular buffer indexed by monotonic integer sample offsets."""

    def __init__(
        self,
        capacity_sec: float = config.STREAM_RING_BUFFER_SEC,
        sample_rate: int = config.ASR_SAMPLE_RATE,
    ) -> None:
        if capacity_sec <= 0 or sample_rate <= 0:
            raise ValueError(
                f"[ring_buffer] capacity_sec ({capacity_sec}) and sample_rate ({sample_rate}) must be > 0"
            )
        self.sample_rate = int(sample_rate)
        self.capacity_samples = int(round(capacity_sec * self.sample_rate))
        self._buf = np.zeros(self.capacity_samples, dtype=np.float32)
        self.total_samples = 0

    @property
    def oldest_sample(self) -> int:
        """Earliest monotonic sample index still retained in the ring."""
        return max(0, self.total_samples - self.capacity_samples)

    def write(self, samples: np.ndarray) -> tuple[int, int]:
        """Append mono float32 samples and return (start_sample, end_sample)."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"[ring_buffer] write expects 1D audio, got shape {arr.shape}")
        n = int(arr.size)
        if n == 0:
            return self.total_samples, self.total_samples
        if n > self.capacity_samples:
            raise ValueError(
                f"[ring_buffer] write of {n} samples exceeds ring capacity {self.capacity_samples}"
            )

        start = self.total_samples
        pos = start % self.capacity_samples
        first = min(n, self.capacity_samples - pos)
        self._buf[pos : pos + first] = arr[:first]
        if first < n:
            self._buf[: n - first] = arr[first:]
        self.total_samples = start + n
        return start, self.total_samples

    def read(self, start_sample: int, end_sample: int) -> np.ndarray:
        """Return contiguous float32 slice for monotonic range [start_sample, end_sample)."""
        if start_sample < 0 or end_sample < start_sample:
            raise IndexError(
                f"[ring_buffer] invalid sample range [{start_sample}, {end_sample})"
            )
        if start_sample < self.oldest_sample or end_sample > self.total_samples:
            raise IndexError(
                f"[ring_buffer] range [{start_sample}, {end_sample}) outside retained window "
                f"[{self.oldest_sample}, {self.total_samples})"
            )
        n = end_sample - start_sample
        if n == 0:
            return np.empty(0, dtype=np.float32)

        pos = start_sample % self.capacity_samples
        first = min(n, self.capacity_samples - pos)
        out = np.empty(n, dtype=np.float32)
        out[:first] = self._buf[pos : pos + first]
        if first < n:
            out[first:] = self._buf[: n - first]
        return out


class StreamingSileroVAD:
    """Stateful CPU Silero v5 VAD maintaining RNN hidden state and 64-sample context across frames."""

    def __init__(
        self,
        window_samples: int = config.STREAM_VAD_WINDOW_SAMPLES,
        context_samples: int = config.STREAM_VAD_CONTEXT_SAMPLES,
        prob_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.window_samples = int(window_samples)
        self.context_samples = int(context_samples)
        self._prob_fn = prob_fn
        self._model = None
        if self._prob_fn is None:
            from faster_whisper.vad import get_vad_model

            self._model = get_vad_model()

        # Silero v5 LSTM state + trailing 64 samples from the previous 512-sample window.
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._prev_context = np.zeros(self.context_samples, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self.processed_samples = 0

    def reset(self) -> None:
        """Reset LSTM state, context lookback, and pending fractional samples."""
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._prev_context.fill(0.0)
        self._pending = np.empty(0, dtype=np.float32)
        self.processed_samples = 0

    def _score_windows(self, windows: np.ndarray) -> np.ndarray:
        """Run one batched ONNX pass across N consecutive 512-sample windows on CPU."""
        if self._prob_fn is not None:
            probs = np.asarray(self._prob_fn(windows), dtype=np.float32)
            return np.atleast_1d(probs).reshape(-1)

        n_win = windows.shape[0]
        # Each 512-sample window needs the final 64 samples from the preceding window as context.
        contexts = np.empty((n_win, self.context_samples), dtype=np.float32)
        contexts[0] = self._prev_context
        if n_win > 1:
            contexts[1:] = windows[:-1, -self.context_samples :]
        self._prev_context = windows[-1, -self.context_samples :].copy()

        batch = np.concatenate([contexts, windows], axis=1)
        probs, self._h, self._c = self._model.session.run(
            None, {"input": batch, "h": self._h, "c": self._c}
        )
        return np.atleast_1d(np.asarray(probs, dtype=np.float32)).reshape(-1)

    def process(self, samples: np.ndarray) -> tuple[list[tuple[int, int, float]], float]:
        """Evaluate complete 512-sample windows and return ([(start, end, prob), ...], vad_ms)."""
        if samples.size == 0:
            return [], 0.0

        combined = (
            np.concatenate([self._pending, samples]) if self._pending.size else samples
        )
        n_win = combined.size // self.window_samples
        if n_win == 0:
            self._pending = np.ascontiguousarray(combined, dtype=np.float32)
            return [], 0.0

        used = n_win * self.window_samples
        windows = np.ascontiguousarray(
            combined[:used].reshape(n_win, self.window_samples), dtype=np.float32
        )
        self._pending = np.ascontiguousarray(combined[used:], dtype=np.float32)

        t0 = time.perf_counter()
        probs = self._score_windows(windows)
        vad_ms = (time.perf_counter() - t0) * 1000.0

        if probs.shape[0] != n_win:
            raise RuntimeError(
                f"[ring_buffer] VAD returned {probs.shape[0]} probabilities for {n_win} windows"
            )

        out: list[tuple[int, int, float]] = []
        base = self.processed_samples
        for i in range(n_win):
            w_start = base + i * self.window_samples
            w_end = w_start + self.window_samples
            out.append((w_start, w_end, float(probs[i])))
        self.processed_samples = base + used
        return out, vad_ms

    def flush(self) -> tuple[list[tuple[int, int, float]], float]:
        """Pad any final < 512 leftover samples with zeros so EOF evaluates cleanly."""
        if self._pending.size == 0:
            return [], 0.0
        true_len = self._pending.size
        pad = np.zeros(self.window_samples - true_len, dtype=np.float32)
        base = self.processed_samples
        window = np.concatenate([self._pending, pad]).reshape(1, self.window_samples)
        self._pending = np.empty(0, dtype=np.float32)

        t0 = time.perf_counter()
        probs = self._score_windows(window)
        vad_ms = (time.perf_counter() - t0) * 1000.0
        self.processed_samples = base + true_len
        return [(base, base + true_len, float(probs[0]))], vad_ms


class StreamingVADChunker:
    """Ingests 500 ms PCM frames into a ring buffer and flushes 1.5s-3.5s speech chunks."""

    def __init__(
        self,
        sample_rate: int = config.ASR_SAMPLE_RATE,
        ring_buffer_sec: float = config.STREAM_RING_BUFFER_SEC,
        threshold: float = config.STREAM_VAD_THRESHOLD,
        min_silence_ms: int = config.STREAM_VAD_MIN_SILENCE_MS,
        short_pause_ms: int = config.STREAM_VAD_SHORT_PAUSE_MS,
        min_speech_ms: int = config.STREAM_VAD_MIN_SPEECH_MS,
        speech_pad_ms: int = config.STREAM_VAD_SPEECH_PAD_MS,
        min_chunk_sec: float = config.STREAM_CHUNK_MIN_SEC,
        max_chunk_sec: float = config.STREAM_CHUNK_MAX_SEC,
        vad: StreamingSileroVAD | None = None,
    ) -> None:
        if sample_rate != config.ASR_SAMPLE_RATE:
            raise ValueError(
                f"[ring_buffer] Silero VAD requires {config.ASR_SAMPLE_RATE} Hz mono, got {sample_rate} Hz"
            )
        if ring_buffer_sec < max_chunk_sec:
            raise ValueError(
                f"[ring_buffer] ring_buffer_sec ({ring_buffer_sec}) must be >= max_chunk_sec ({max_chunk_sec})"
            )
        if not (0.0 < min_chunk_sec <= max_chunk_sec):
            raise ValueError(
                f"[ring_buffer] invalid chunk bounds [{min_chunk_sec}, {max_chunk_sec}]"
            )

        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.neg_threshold = max(self.threshold - config.STREAM_VAD_NEG_OFFSET, 0.01)
        self.min_silence_samples = int(round(self.sample_rate * min_silence_ms / 1000.0))
        self.short_pause_samples = int(round(self.sample_rate * short_pause_ms / 1000.0))
        self.min_speech_samples = int(round(self.sample_rate * min_speech_ms / 1000.0))
        self.speech_pad_samples = int(round(self.sample_rate * speech_pad_ms / 1000.0))
        self.min_chunk_samples = int(round(self.sample_rate * min_chunk_sec))
        self.max_chunk_samples = int(round(self.sample_rate * max_chunk_sec))

        self.ring = RingBuffer(capacity_sec=ring_buffer_sec, sample_rate=self.sample_rate)
        self.vad = vad if vad is not None else StreamingSileroVAD()

        self._chunk_id = 0
        self._frames_ingested = 0
        self._vad_windows = 0
        self._total_vad_ms = 0.0

        self._triggered = False
        self._speech_start = 0
        self._silence_start: int | None = None
        self._best_pause_sample: int | None = None
        self._best_pause_prob = 1.0
        self._last_emitted_sample = 0

    def _emit_chunk(self, start_sample: int, end_sample: int, reason: str, is_partial: bool) -> SpeechChunk:
        """Slice buffered PCM [start_sample, end_sample) and advance chunk counter."""
        start = max(self.ring.oldest_sample, start_sample)
        end = min(self.ring.total_samples, end_sample)
        audio = self.ring.read(start, end)
        chunk = SpeechChunk(
            chunk_id=self._chunk_id,
            start=round(start / self.sample_rate, 3),
            end=round(end / self.sample_rate, 3),
            start_sample=start,
            end_sample=end,
            sample_rate=self.sample_rate,
            audio=audio,
            flush_reason=reason,
            is_partial=is_partial,
        )
        self._chunk_id += 1
        self._last_emitted_sample = end
        return chunk

    def _reset_speech_state(self) -> None:
        self._triggered = False
        self._silence_start = None
        self._best_pause_sample = None
        self._best_pause_prob = 1.0

    def _advance_window(self, w_start: int, w_end: int, prob: float) -> list[SpeechChunk]:
        """Update speech onset/pause state for one 32 ms VAD window and emit ready chunks."""
        if not self._triggered:
            if prob >= self.threshold:
                self._triggered = True
                self._speech_start = max(
                    self._last_emitted_sample, w_start - self.speech_pad_samples
                )
                self._silence_start = None
                self._best_pause_sample = None
                self._best_pause_prob = 1.0
            return []

        if prob >= self.threshold:
            self._silence_start = None
        elif prob < self.neg_threshold and self._silence_start is None:
            self._silence_start = w_start

        span = w_end - self._speech_start
        if span >= self.min_chunk_samples and prob < self.threshold and prob < self._best_pause_prob:
            self._best_pause_prob = prob
            self._best_pause_sample = w_end

        emitted: list[SpeechChunk] = []

        if self._silence_start is not None:
            voiced_len = self._silence_start - self._speech_start
            silence_len = w_end - self._silence_start
            tail = min(self.speech_pad_samples, silence_len)
            flush_end = min(w_end, self._silence_start + tail)

            # Flush complete speech (1.5s+) on a 350 ms pause.
            if silence_len >= self.min_silence_samples and (flush_end - self._speech_start) >= self.min_chunk_samples:
                emitted.append(self._emit_chunk(self._speech_start, flush_end, "pause", is_partial=False))
                self._reset_speech_state()
                return emitted

            # Flush isolated short lines (< 1.5s) after a longer pause so playback never stalls.
            if silence_len >= self.short_pause_samples:
                if voiced_len >= self.min_speech_samples:
                    emitted.append(
                        self._emit_chunk(self._speech_start, flush_end, "short_pause", is_partial=False)
                    )
                self._reset_speech_state()
                return emitted

        # Force-split continuous rapid speech once it hits the 3.5s ceiling.
        if span >= self.max_chunk_samples:
            if (
                self._silence_start is not None
                and (self._silence_start - self._speech_start) >= self.min_chunk_samples
            ):
                split_end = min(w_end, self._silence_start + min(self.speech_pad_samples, w_end - self._silence_start))
            elif (
                self._best_pause_sample is not None
                and (self._best_pause_sample - self._speech_start) >= self.min_chunk_samples
            ):
                split_end = self._best_pause_sample
            else:
                split_end = min(w_end, self._speech_start + self.max_chunk_samples)

            emitted.append(self._emit_chunk(self._speech_start, split_end, "max_duration", is_partial=True))
            if prob < self.neg_threshold and self._silence_start is not None and split_end >= self._silence_start:
                self._reset_speech_state()
            else:
                self._speech_start = split_end
                self._silence_start = self._silence_start if (self._silence_start and self._silence_start > split_end) else None
                self._best_pause_sample = None
                self._best_pause_prob = 1.0

        return emitted

    def push_frame(self, frame: np.ndarray | bytes | bytearray | memoryview) -> list[SpeechChunk]:
        """Ingest one incoming PCM frame (e.g., 500 ms) and return any flushed chunks."""
        pcm = pcm_to_float32(frame)
        self._frames_ingested += 1
        if pcm.size == 0:
            return []

        self.ring.write(pcm)
        windows, vad_ms = self.vad.process(pcm)
        self._vad_windows += len(windows)
        self._total_vad_ms += vad_ms

        chunks: list[SpeechChunk] = []
        for w_start, w_end, prob in windows:
            chunks.extend(self._advance_window(w_start, w_end, prob))
        return chunks

    def flush(self) -> list[SpeechChunk]:
        """Drain remaining buffered VAD samples at EOF and emit trailing voiced speech."""
        windows, vad_ms = self.vad.flush()
        self._vad_windows += len(windows)
        self._total_vad_ms += vad_ms

        chunks: list[SpeechChunk] = []
        for w_start, w_end, prob in windows:
            chunks.extend(self._advance_window(w_start, w_end, prob))

        if self._triggered:
            voiced_end = (
                min(self.ring.total_samples, self._silence_start + self.speech_pad_samples)
                if self._silence_start is not None
                else self.ring.total_samples
            )
            voiced_len = (self._silence_start or voiced_end) - self._speech_start
            if voiced_len >= self.min_speech_samples and voiced_end > self._speech_start:
                chunks.append(self._emit_chunk(self._speech_start, voiced_end, "eof", is_partial=False))
            self._reset_speech_state()

        return chunks

    def stats(self) -> StreamStats:
        """Return cumulative stream duration and CPU VAD timing metrics."""
        n_frames = max(self._frames_ingested, 1)
        n_wins = max(self._vad_windows, 1)
        return StreamStats(
            sample_rate=self.sample_rate,
            total_samples=self.ring.total_samples,
            total_audio_sec=round(self.ring.total_samples / self.sample_rate, 3),
            frames_ingested=self._frames_ingested,
            vad_windows_evaluated=self._vad_windows,
            chunks_emitted=self._chunk_id,
            total_vad_ms=round(self._total_vad_ms, 3),
            avg_frame_vad_ms=round(self._total_vad_ms / n_frames, 3),
            avg_window_vad_ms=round(self._total_vad_ms / n_wins, 4),
        )


def iter_wav_frames(
    wav_16k: Path,
    frame_ms: int = config.STREAM_FRAME_MS,
) -> Iterator[np.ndarray]:
    """Yield fixed-length 16 kHz mono float32 PCM frames from a WAV file."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[ring_buffer] input WAV not found: {wav_16k}")

    with wave.open(str(wav_16k), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        if sr != config.ASR_SAMPLE_RATE or ch != 1 or sw != 2:
            raise ValueError(
                f"[ring_buffer] expected 16 kHz mono 16-bit WAV, got {sr} Hz, {ch} ch, {sw*8}-bit"
            )
        frame_samples = int(round(sr * frame_ms / 1000.0))
        while True:
            raw = wf.readframes(frame_samples)
            if not raw:
                break
            yield pcm_to_float32(raw)


def _write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write 1D float32 [-1.0, 1.0] mono audio as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def chunk_wav_stream(
    wav_16k: Path,
    out_dir: Path | None = None,
    frame_ms: int = config.STREAM_FRAME_MS,
    threshold: float = config.STREAM_VAD_THRESHOLD,
) -> tuple[list[SpeechChunk], StreamStats]:
    """Stream a 16 kHz mono WAV frame-by-frame through StreamingVADChunker."""
    chunker = StreamingVADChunker(threshold=threshold)
    chunks: list[SpeechChunk] = []
    for frame in iter_wav_frames(wav_16k, frame_ms=frame_ms):
        chunks.extend(chunker.push_frame(frame))
    chunks.extend(chunker.flush())
    stats = chunker.stats()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: list[dict] = []
        for chunk in chunks:
            wav_name = f"chunk_{chunk.chunk_id:03d}.wav"
            _write_wav_pcm16(out_dir / wav_name, chunk.audio, chunk.sample_rate)
            meta.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "start": chunk.start,
                    "end": chunk.end,
                    "duration": round(chunk.end - chunk.start, 3),
                    "start_sample": chunk.start_sample,
                    "end_sample": chunk.end_sample,
                    "flush_reason": chunk.flush_reason,
                    "is_partial": chunk.is_partial,
                    "audio_path": wav_name,
                }
            )
        (out_dir / "vad_chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    rtf = (stats.total_vad_ms / 1000.0) / max(stats.total_audio_sec, 1e-6)
    log.info(
        "[ring_buffer] %s: %.2fs (%d frames) -> %d chunks, VAD %.2f ms total (%.3f ms/window, RTF=%.5f)",
        wav_16k.name,
        stats.total_audio_sec,
        stats.frames_ingested,
        stats.chunks_emitted,
        stats.total_vad_ms,
        stats.avg_window_vad_ms,
        rtf,
    )
    return chunks, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream 16 kHz mono WAV through Silero VAD ring buffer.")
    parser.add_argument("wav_16k", type=Path, help="Input 16 kHz mono 16-bit WAV.")
    parser.add_argument("--out", type=Path, default=None, help="Optional directory to dump chunk WAVs + vad_chunks.json.")
    parser.add_argument("--frame-ms", type=int, default=config.STREAM_FRAME_MS)
    parser.add_argument("--threshold", type=float, default=config.STREAM_VAD_THRESHOLD)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    chunks, stats = chunk_wav_stream(
        args.wav_16k, out_dir=args.out, frame_ms=args.frame_ms, threshold=args.threshold
    )
    print(
        f"Streamed {stats.total_audio_sec:.2f}s in {stats.frames_ingested}x{args.frame_ms}ms frames -> "
        f"{len(chunks)} chunks | avg VAD {stats.avg_window_vad_ms:.3f} ms/window "
        f"({stats.avg_frame_vad_ms:.3f} ms/frame)"
    )
    for c in chunks:
        print(
            f"  chunk {c.chunk_id:02d}: [{c.start:6.3f}s -> {c.end:6.3f}s] "
            f"({c.end - c.start:.2f}s) reason={c.flush_reason} partial={c.is_partial}"
        )


if __name__ == "__main__":
    main()
