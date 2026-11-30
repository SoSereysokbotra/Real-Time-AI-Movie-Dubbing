"""Fast pytest checks for Phase 4 Step 3 streaming ASR + clause translation worker."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import config
from pipeline.translate import UNTRANSLATED_MARKER
from streaming.ring_buffer import SpeechChunk, StreamingSileroVAD, StreamingVADChunker
from streaming.worker import (
    AsyncStreamingDubPipeline,
    ClauseSegmenter,
    DeadlineController,
    LocalAgreementASR,
    PlaybackEvent,
    StreamingTranslator,
    StreamingWorker,
    TranscriptClause,
    TranslatedClause,
    WordToken,
    process_wav_stream,
    render_mixed_timeline,
    trim_tts_silence,
)

WIN = config.STREAM_VAD_WINDOW_SAMPLES
FRAME_SAMPLES = int(round(config.ASR_SAMPLE_RATE * config.STREAM_FRAME_MS / 1000.0))


def _make_chunk(
    chunk_id: int,
    start_sec: float,
    end_sec: float,
    is_partial: bool,
    reason: str = "pause",
) -> SpeechChunk:
    sr = config.ASR_SAMPLE_RATE
    s0 = int(round(start_sec * sr))
    s1 = int(round(end_sec * sr))
    return SpeechChunk(
        chunk_id=chunk_id,
        start=start_sec,
        end=end_sec,
        start_sample=s0,
        end_sample=s1,
        sample_rate=sr,
        audio=np.zeros(s1 - s0, dtype=np.float32),
        flush_reason=reason,
        is_partial=is_partial,
    )


def test_local_agreement_stabilizes_prefix_and_prevents_seam_repeats() -> None:
    # Call 1 (stabilize lookback on chunk 0): ["We", "need", "to", "fi"]
    # Call 2 (full chunk 0, partial=True):   ["We", "need", "to", "finish"]
    # -> commits LCP ["We", "need", "to"]; holds "finish" until chunk 1 confirms it.
    # Call 3 (chunk 1, partial=False): simulates minor boundary echo of "to" + rest.
    hypotheses = iter(
        [
            [
                WordToken(0.10, 0.30, "We"),
                WordToken(0.32, 0.60, "need"),
                WordToken(0.62, 0.80, "to"),
                WordToken(0.82, 1.30, "fi"),
            ],
            [
                WordToken(0.10, 0.30, "We"),
                WordToken(0.32, 0.60, "need"),
                WordToken(0.62, 0.80, "to"),
                WordToken(0.82, 1.45, "finish"),
            ],
            [
                WordToken(0.80, 0.86, "to"),
                WordToken(0.88, 1.45, "finish"),
                WordToken(1.50, 2.10, "now."),
            ],
        ]
    )

    asr = LocalAgreementASR(lambda _a, _b, _p: next(hypotheses))
    c0, _ = asr.ingest_chunk(_make_chunk(0, 0.0, 2.5, is_partial=True, reason="max_duration"))
    assert [w.text for w in c0] == ["We", "need", "to"]

    c1, _ = asr.ingest_chunk(_make_chunk(1, 2.5, 4.0, is_partial=False, reason="pause"))
    assert [w.text for w in c1] == ["finish", "now."]


def test_clause_segmenter_punctuation_pause_and_wait_k() -> None:
    seg = ClauseSegmenter(min_clause_words=3, wait_k_words=8, max_clause_sec=3.0)

    # 1. Single-word sentence punctuation flushes immediately.
    c1 = seg.push_words([WordToken(0.2, 0.7, "Stop!")], chunk_paused=False)
    assert [(c.text_en, c.trigger) for c in c1] == [("Stop!", "punctuation")]

    # 2. Comma before min_clause_words does NOT split too aggressively; waits until pause/3+ words.
    c2 = seg.push_words(
        [WordToken(1.0, 1.2, "Wait,"), WordToken(1.25, 1.5, "look"), WordToken(1.55, 1.9, "here,")],
        chunk_paused=False,
    )
    assert [(c.text_en, c.trigger) for c in c2] == [("Wait, look here,", "punctuation")]

    # 3. Unpunctuated 8-word stream prefers splitting before conjunction "and" via wait_k.
    stream_words = [
        WordToken(2.0 + i * 0.25, 2.2 + i * 0.25, w)
        for i, w in enumerate(["I", "went", "home", "early", "yesterday", "and", "slept", "well"])
    ]
    c3 = seg.push_words(stream_words, chunk_paused=True)
    assert [(c.text_en, c.trigger) for c in c3] == [
        ("I went home early yesterday", "wait_k"),
        ("and slept well", "pause"),
    ]

    # 4. Wait-k avoids dangling trailing prepositions like "in" right at the cut.
    seg_no_conj = ClauseSegmenter(min_clause_words=3, wait_k_words=6, max_clause_sec=5.0)
    preposition_words = [
        WordToken(5.0 + i * 0.2, 5.15 + i * 0.2, w)
        for i, w in enumerate(["She", "wants", "to", "live", "happily", "in", "space."])
    ]
    c4 = seg_no_conj.push_words(preposition_words, chunk_paused=True)
    assert [(c.text_en, c.trigger) for c in c4] == [
        ("She wants to live happily", "wait_k"),
        ("in space.", "punctuation"),
    ]


def test_streaming_translator_applies_glossary_nfc_and_untranslated_marker() -> None:
    tr = StreamingTranslator(
        glossary_terms={"Celia": "សេលៀ"},
        translate_fn=lambda clause, _hist: "Celia សួស្ដី " if "Celia" in clause.text_en else "",
    )

    ok = tr.translate_clause(TranscriptClause(0, 0.0, 1.5, "Celia hello!", "punctuation"))
    assert ok.text_km == "សេលៀសួស្ដី"

    empty = tr.translate_clause(TranscriptClause(1, 2.0, 3.0, "Fallback check", "pause"))
    assert empty.text_km == UNTRANSLATED_MARKER


def test_streaming_worker_frame_loop_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[worker\]"):
        process_wav_stream(tmp_path / "missing.wav")

    # 3.0s speech chunk + pause across a 4.0s stream using mocked VAD/ASR/MT (no GPU needed).
    seen = 0

    def prob_fn(windows: np.ndarray) -> np.ndarray:
        nonlocal seen
        probs = []
        for _ in range(windows.shape[0]):
            t = seen / config.ASR_SAMPLE_RATE
            probs.append(0.95 if 0.2 <= t < 2.2 else 0.01)
            seen += WIN
        return np.array(probs, dtype=np.float32)

    chunker = StreamingVADChunker(vad=StreamingSileroVAD(prob_fn=prob_fn))
    worker = StreamingWorker(
        glossary_terms={"Thom": "ថម"},
        chunker=chunker,
        transcribe_fn=lambda _a, b0, _p: [
            WordToken(round(b0 + 0.1, 3), round(b0 + 0.4, 3), "Thom,"),
            WordToken(round(b0 + 0.5, 3), round(b0 + 0.9, 3), "run"),
            WordToken(round(b0 + 1.0, 3), round(b0 + 1.4, 3), "away!"),
        ],
        translate_fn=lambda c, _h: "Thom រត់ទៅ!",
    )

    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    emitted = []
    with worker:
        for _ in range(8):
            emitted.extend(worker.process_frame(frame))
        emitted.extend(worker.flush())

    assert len(emitted) == 1
    assert emitted[0].text_en == "Thom, run away!"
    assert emitted[0].text_km == "ថមរត់ទៅ!"
    seg_dict = emitted[0].to_segment_dict()
    assert set(["id", "start", "end", "speaker", "text_en", "text_km"]).issubset(seg_dict.keys())
    # Ensure round-trip UTF-8 JSON validity.
    encoded = json.dumps([seg_dict], ensure_ascii=False)
    assert "ថមរត់ទៅ!" in encoded


def test_deadline_controller_falls_back_primary_to_fast_and_then_subtitle() -> None:
    sr = config.MIX_SAMPLE_RATE
    tone = np.full(sr // 2, 0.25, dtype=np.float32)

    async def _run() -> tuple[PlaybackEvent, PlaybackEvent]:
        async def slow_primary(_s: str, _c: TranslatedClause) -> np.ndarray:
            await asyncio.sleep(5.0)  # Will exceed remaining reserve/timeout and be cancelled.
            return tone

        async def ok_fast(_s: str, _c: TranslatedClause) -> np.ndarray:
            await asyncio.sleep(0.01)
            return tone

        async def slow_fast(_s: str, _c: TranslatedClause) -> np.ndarray:
            await asyncio.sleep(5.0)
            return tone

        # Case 1: Primary exceeds short budget -> fast fallback succeeds within +4.0s deadline.
        c1 = DeadlineController(
            buffer_delay_sec=4.0,
            primary_reserve_sec=0.5,
            primary_tts_fn=slow_primary,
            fast_tts_fn=ok_fast,
        )
        ev1 = await c1.resolve_clause(
            TranslatedClause(0, 1.0, 2.0, "Hello", "សួស្តី", "pause", "SPEAKER_00", 100.0, 100.0),
            clock_fn=lambda: 4.3,  # remaining = 5.0 - 4.3 = 0.7s -> primary gets 0.2s, fails -> fast runs!
        )

        # Case 2: Fast TTS also stalls past deadline -> original audio + subtitle event returned cleanly.
        c2 = DeadlineController(buffer_delay_sec=4.0, fast_tts_fn=slow_fast)
        ev2 = await c2.resolve_clause(
            TranslatedClause(1, 2.0, 3.0, "Missed", "ខកខាន", "pause", "SPEAKER_00", 100.0, 100.0),
            clock_fn=lambda: 5.9,  # 0.10s left before deadline 6.0 -> fast times out -> Tier 3 fallback!
        )
        return ev1, ev2

    ev1, ev2 = asyncio.run(_run())
    assert ev1.tts_tier == "fast_fallback"
    assert ev1.subtitle_only is False
    assert ev1.audio_48k is not None

    assert ev2.tts_tier == "original_subtitle"
    assert ev2.subtitle_only is True
    assert ev2.text_km == "ខកខាន"
    assert ev2.audio_48k is None


def test_render_mixed_timeline_ducks_dubs_and_crossfades_original_on_fallback() -> None:
    sr = config.MIX_SAMPLE_RATE
    total_sec = 5.0
    n = int(total_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    bg = np.column_stack((0.20 * np.sin(2 * np.pi * 220 * t), 0.20 * np.sin(2 * np.pi * 220 * t)))
    orig = np.column_stack((0.50 * np.sin(2 * np.pi * 440 * t), 0.50 * np.sin(2 * np.pi * 440 * t)))
    dub_clip = 0.30 * np.ones(sr, dtype=np.float32)

    events = [
        PlaybackEvent(0, 0.5, 1.5, 4.5, 2.5, 2.0, 50.0, "fast", False, "One", "មួយ", 1.0, 1.0, dub_clip),
        PlaybackEvent(1, 2.5, 3.5, 6.5, 6.5, 4.0, 200.0, "original_subtitle", True, "Two", "ពីរ", 0.0, 1.0, None),
    ]
    mixed, finalized = render_mixed_timeline(
        events, total_duration_sec=total_sec, bg_48k=bg, original_48k=orig, apply_atempo=False
    )
    assert len(mixed) == n
    assert mixed.shape == (n, 2)
    assert len(finalized) == 2
    # During fallback window [2.7..3.3s], original audio is preserved much louder than ducked bg.
    fallback_rms = float(np.sqrt(np.mean(mixed[int(2.7 * sr) : int(3.3 * sr)] ** 2)))
    quiet_bg_rms = float(np.sqrt(np.mean(mixed[int(1.8 * sr) : int(2.2 * sr)] ** 2)))
    assert fallback_rms > quiet_bg_rms * 1.5


def test_async_ten_minute_stream_meets_delay_and_zero_drift() -> None:
    # Simulate 10 continuous minutes (1200 x 500ms frames = 600.0s) with periodic 2s speech + 1s pauses.
    def prob_fn(windows: np.ndarray) -> np.ndarray:
        # Advance deterministic timeline from caller counter enclosed on prob_fn.
        probs = []
        for _ in range(windows.shape[0]):
            t_sec = prob_fn.sample_idx / config.ASR_SAMPLE_RATE
            probs.append(0.95 if (t_sec % 3.0) < 2.0 else 0.01)
            prob_fn.sample_idx += WIN
        return np.array(probs, dtype=np.float32)

    prob_fn.sample_idx = 0

    chunker = StreamingVADChunker(vad=StreamingSileroVAD(prob_fn=prob_fn))
    worker = StreamingWorker(
        chunker=chunker,
        transcribe_fn=lambda _a, b0, _p: [
            WordToken(round(b0 + 0.1, 3), round(b0 + 0.6, 3), "Keep"),
            WordToken(round(b0 + 0.7, 3), round(b0 + 1.4, 3), "going."),
        ],
        translate_fn=lambda _c, _h: "បន្តទៅមុខ។",
    )

    async def fast_synth(_spoken: str, clause: TranslatedClause) -> np.ndarray:
        return np.zeros(int(0.5 * config.MIX_SAMPLE_RATE), dtype=np.float32)

    controller = DeadlineController(buffer_delay_sec=4.0, fast_tts_fn=fast_synth)
    pipe = AsyncStreamingDubPipeline(worker, controller, realtime_pacing=False)

    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    frames = [frame for _ in range(1_200)]  # 10.0 minutes

    summary, rendered = asyncio.run(pipe.run_frames(frames, render_audio=True, apply_atempo=False))
    assert summary.audio_duration_sec == 600.0
    assert summary.rendered_duration_sec == 600.0
    assert summary.drift_ms == 0.0
    assert summary.clauses_total >= 190
    assert summary.avg_delay_sec <= config.STREAM_MAX_AVG_DELAY_SEC
    assert rendered is not None and len(rendered) == 600 * config.MIX_SAMPLE_RATE


def test_trim_tts_silence_removes_dead_lead_and_tail_with_pad() -> None:
    sr = config.MIX_SAMPLE_RATE
    lead = np.zeros(int(0.25 * sr), dtype=np.float32)
    voice = 0.25 * np.ones(int(0.50 * sr), dtype=np.float32)
    tail = np.zeros(int(1.00 * sr), dtype=np.float32)
    trimmed = trim_tts_silence(np.concatenate([lead, voice, tail]), sample_rate=sr, pad_ms=20)
    # 0.50s voice + 0.04s total pad = 0.54s (far shorter than 1.75s input).
    assert abs(len(trimmed) / sr - 0.54) < 0.01
