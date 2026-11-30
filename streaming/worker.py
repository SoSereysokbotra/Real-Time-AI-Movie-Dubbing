"""Streaming ASR (Local Agreement) and clause-level Khmer translation worker.

Reads 500 ms PCM frames via StreamingVADChunker, runs sliding-window Whisper
ASR with Local Agreement so confirmed English words emit immediately, groups
words at clause boundaries (punctuation, pauses, Wait-k), and translates each
clause to spoken/normalized Khmer within the 4 GB VRAM budget.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, replace
import gc
import json
import logging
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import time
from typing import Any, Awaitable, Callable, Iterable, Sequence

import numpy as np
import soundfile as sf

from pipeline import config
from pipeline.mixer import _apply_atempo, _apply_fade, _duck_background, _peak_normalize
from pipeline.translate import (
    UNTRANSLATED_MARKER,
    estimate_khmer_syllables,
    normalize_khmer_text,
)
from pipeline.tts import _decode_to_48k_wav, normalize_for_tts
from streaming.ring_buffer import SpeechChunk, StreamingVADChunker, iter_wav_frames

log = logging.getLogger(__name__)

_TOKEN_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)
_SENTENCE_END_PUNCT = (".", "!", "?")
_CLAUSE_PUNCT = (",", ";", ":", "—")
_CONJUNCTIONS = {"and", "but", "so", "because", "then", "or", "while", "if", "when", "that"}
_DANGLING_WORDS = {"a", "an", "the", "in", "on", "at", "to", "for", "of", "by", "with", "from", "my", "your", "our", "is", "are"}


@dataclass(frozen=True)
class WordToken:
    """One timestamped Whisper word inside the absolute stream timeline."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptClause:
    """One finalized English clause ready for immediate Khmer translation."""

    clause_id: int
    start: float
    end: float
    text_en: str
    trigger: str
    is_final: bool = True


@dataclass(frozen=True)
class TranslatedClause:
    """Translated Khmer clause produced by StreamingWorker with timing telemetry."""

    clause_id: int
    start: float
    end: float
    text_en: str
    text_km: str
    trigger: str
    speaker: str
    asr_ms: float
    mt_ms: float

    def to_segment_dict(self) -> dict[str, Any]:
        """Serialize in the segments.json-compatible base schema."""
        return {
            "id": self.clause_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "text_en": self.text_en,
            "text_km": self.text_km,
        }


def _norm_word(word: str) -> str:
    """Strip punctuation and lowercase for stable prefix comparison across Whisper passes."""
    return _TOKEN_NORM_RE.sub("", word).lower()


def _join_words(words: Sequence[WordToken]) -> str:
    """Join word tokens while normalizing spacing before punctuation."""
    joined = " ".join(w.text.strip() for w in words if w.text.strip())
    return re.sub(r"\s+([,.;:!?])", r"\1", joined).strip()


def _free_gpu_refs() -> None:
    """Release CUDA allocations cleanly when streaming worker closes."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class _WhisperChunkTranscriber:
    """Thin stateful wrapper around faster-whisper small for sliding audio windows."""

    def __init__(self, prompt_bias: str = "") -> None:
        self._base_prompt = prompt_bias.strip()
        self._model = self._load_model()
        # Warm CUDA kernels once with tiny silence so first real speech chunk isn't penalized.
        _ = list(
            self._model.transcribe(
                np.zeros(config.ASR_SAMPLE_RATE, dtype=np.float32),
                language="en",
                vad_filter=False,
                word_timestamps=False,
            )[0]
        )

    @staticmethod
    def _load_model():
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        from faster_whisper import WhisperModel

        try:
            return WhisperModel(
                config.WHISPER_MODEL,
                device=config.WHISPER_DEVICE,
                compute_type=config.WHISPER_COMPUTE,
            )
        except RuntimeError as exc:
            log.warning(
                "[worker] %s Whisper failed (%s); retrying with %s",
                config.WHISPER_COMPUTE,
                exc,
                config.WHISPER_COMPUTE_FALLBACK,
            )
            return WhisperModel(
                config.WHISPER_MODEL,
                device=config.WHISPER_DEVICE,
                compute_type=config.WHISPER_COMPUTE_FALLBACK,
            )

    def __call__(self, audio: np.ndarray, buffer_start_sec: float, prompt_tail: str) -> list[WordToken]:
        prompt_parts = [p for p in (self._base_prompt, prompt_tail.strip()) if p]
        initial_prompt = " ".join(prompt_parts)[-200:] if prompt_parts else None
        raw_segs, _ = self._model.transcribe(
            audio,
            language="en",
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        tokens: list[WordToken] = []
        for seg in raw_segs:
            words = getattr(seg, "words", None)
            if words:
                for w in words:
                    text = str(getattr(w, "word", "")).strip()
                    if not text:
                        continue
                    start = round(buffer_start_sec + float(w.start), 3)
                    end = round(max(buffer_start_sec + float(w.end), start + 0.02), 3)
                    tokens.append(WordToken(start=start, end=end, text=text))
            else:
                text = str(getattr(seg, "text", "")).strip()
                if text:
                    start = round(buffer_start_sec + float(seg.start), 3)
                    end = round(max(buffer_start_sec + float(seg.end), start + 0.05), 3)
                    tokens.append(WordToken(start=start, end=end, text=text))
        return tokens

    def set_prompt_bias(self, prompt_bias: str) -> None:
        """Update Whisper prompt hint (e.g. character glossary terms) between clips."""
        self._base_prompt = prompt_bias.strip()

    def close(self) -> None:
        self._model = None


class LocalAgreementASR:
    """Sliding-window Whisper wrapper using Local Agreement-2 prefix stabilization."""

    def __init__(
        self,
        transcribe_fn: Callable[[np.ndarray, float, str], list[WordToken]],
        sample_rate: int = config.ASR_SAMPLE_RATE,
        stabilize_lookback_sec: float = config.STREAM_ASR_STABILIZE_LOOKBACK_SEC,
        max_window_sec: float = config.STREAM_ASR_MAX_WINDOW_SEC,
    ) -> None:
        self._transcribe_fn = transcribe_fn
        self.sample_rate = int(sample_rate)
        self.stabilize_lookback_samples = int(round(self.sample_rate * stabilize_lookback_sec))
        self.max_window_samples = int(round(self.sample_rate * max_window_sec))

        self._audio = np.empty(0, dtype=np.float32)
        self._buffer_start_sample = 0
        self._prev_words: list[WordToken] = []
        self._committed_tail: list[str] = []
        self._last_committed_end = 0.0

    def _longest_common_prefix(
        self, prev_words: Sequence[WordToken], curr_words: Sequence[WordToken]
    ) -> list[WordToken]:
        """Return newest tokens up to the longest matching prefix between two hypotheses."""
        lcp_len = 0
        for pw, cw in zip(prev_words, curr_words):
            p_norm = _norm_word(pw.text)
            c_norm = _norm_word(cw.text)
            if not p_norm or p_norm != c_norm:
                break
            lcp_len += 1
        return list(curr_words[:lcp_len])

    def _append_chunk_audio(self, chunk: SpeechChunk) -> None:
        """Append chunk audio cleanly, resetting buffer base if jumping across silence."""
        if self._audio.size == 0:
            self._buffer_start_sample = chunk.start_sample
            self._audio = chunk.audio.copy()
        else:
            expected_sample = self._buffer_start_sample + self._audio.size
            if chunk.start_sample > expected_sample:
                # Silence gap between VAD chunks: start a fresh audio slice at this chunk.
                self._buffer_start_sample = chunk.start_sample
                self._audio = chunk.audio.copy()
                self._prev_words = []
            elif chunk.start_sample == expected_sample:
                self._audio = np.concatenate([self._audio, chunk.audio])
            else:
                overlap = expected_sample - chunk.start_sample
                new_part = chunk.audio[overlap:] if overlap < chunk.audio.size else np.empty(0, dtype=np.float32)
                if new_part.size:
                    self._audio = np.concatenate([self._audio, new_part])

        if self._audio.size > self.max_window_samples:
            drop = self._audio.size - self.max_window_samples
            self._audio = self._audio[drop:]
            self._buffer_start_sample += drop
            cutoff_sec = self._buffer_start_sample / self.sample_rate
            self._prev_words = [w for w in self._prev_words if w.start >= cutoff_sec]

    def _trim_committed_audio(self, up_to_sec: float) -> None:
        """Advance unconfirmed audio buffer past the last safely committed word boundary."""
        target_sample = int(round(up_to_sec * self.sample_rate))
        if target_sample <= self._buffer_start_sample:
            return
        advance = min(self._audio.size, target_sample - self._buffer_start_sample)
        if advance > 0:
            self._audio = self._audio[advance:]
            self._buffer_start_sample += advance

    def ingest_chunk(self, chunk: SpeechChunk) -> tuple[list[WordToken], float]:
        """Transcribe chunk and return (newly_committed_words, asr_ms)."""
        if chunk.audio.size == 0:
            return [], 0.0

        self._append_chunk_audio(chunk)
        buf_start_sec = round(self._buffer_start_sample / self.sample_rate, 3)
        prompt_tail = " ".join(self._committed_tail[-16:])

        t0 = time.perf_counter()
        # On a first long partial chunk, run a lookback pass so Local Agreement commits before +4s.
        if (
            chunk.is_partial
            and not self._prev_words
            and self._audio.size > (self.stabilize_lookback_samples + int(self.sample_rate * 1.0))
        ):
            trimmed = self._audio[: -self.stabilize_lookback_samples]
            self._prev_words = self._transcribe_fn(trimmed, buf_start_sec, prompt_tail)

        curr_words = self._transcribe_fn(self._audio, buf_start_sec, prompt_tail)
        asr_ms = (time.perf_counter() - t0) * 1000.0

        # Guard timestamps monotonically against already committed words & seam echoes.
        last_norm = _norm_word(self._committed_tail[-1]) if self._committed_tail else ""
        filtered: list[WordToken] = []
        for idx, w in enumerate(curr_words):
            if w.end <= self._last_committed_end:
                continue
            if idx == 0 and last_norm and _norm_word(w.text) == last_norm and w.start <= self._last_committed_end + 0.08:
                continue
            filtered.append(w)
        curr_words = filtered

        if not chunk.is_partial:
            committed = curr_words
            self._audio = np.empty(0, dtype=np.float32)
            self._prev_words = []
        else:
            committed = self._longest_common_prefix(self._prev_words, curr_words)
            remainder = curr_words[len(committed) :]
            if committed:
                cut_sec = committed[-1].end
                self._trim_committed_audio(cut_sec)
                self._prev_words = [w for w in remainder if w.end > cut_sec]
            else:
                self._prev_words = list(curr_words)

        if committed:
            self._last_committed_end = max(self._last_committed_end, committed[-1].end)
            self._committed_tail.extend(w.text for w in committed)
            self._committed_tail = self._committed_tail[-24:]

        return committed, asr_ms


class ClauseSegmenter:
    """Batches finalized ASR words into clauses on punctuation, pauses, or Wait-k limits."""

    def __init__(
        self,
        min_clause_words: int = config.STREAM_MIN_CLAUSE_WORDS,
        wait_k_words: int = config.STREAM_WAIT_K_WORDS,
        max_clause_sec: float = config.STREAM_MAX_CLAUSE_SEC,
    ) -> None:
        self.min_clause_words = int(min_clause_words)
        self.wait_k_words = int(wait_k_words)
        self.max_clause_sec = float(max_clause_sec)
        self._pending: list[WordToken] = []
        self._next_clause_id = 0

    def _pop_clause(self, count: int, trigger: str) -> TranscriptClause:
        slice_words = self._pending[:count]
        self._pending = self._pending[count:]
        clause = TranscriptClause(
            clause_id=self._next_clause_id,
            start=round(slice_words[0].start, 3),
            end=round(max(slice_words[-1].end, slice_words[0].start + 0.05), 3),
            text_en=_join_words(slice_words),
            trigger=trigger,
            is_final=True,
        )
        self._next_clause_id += 1
        return clause

    def _pick_wait_k_split(self) -> int:
        """Prefer splitting before a conjunction, avoiding trailing articles/prepositions."""
        n = len(self._pending)
        search_start = max(self.min_clause_words, n - 4)
        for idx in range(n - 1, search_start - 1, -1):
            if _norm_word(self._pending[idx].text) in _CONJUNCTIONS and idx >= self.min_clause_words:
                return idx
        k = min(n, self.wait_k_words)
        while k > self.min_clause_words and _norm_word(self._pending[k - 1].text) in _DANGLING_WORDS:
            k -= 1
        return k

    def push_words(
        self,
        words: Sequence[WordToken],
        chunk_paused: bool = False,
    ) -> list[TranscriptClause]:
        """Consume newly committed words and emit clauses ready for immediate translation."""
        emitted: list[TranscriptClause] = []
        for word in words:
            if not word.text.strip():
                continue
            self._pending.append(word)
            tail = word.text.strip()
            if tail.endswith(_SENTENCE_END_PUNCT):
                emitted.append(self._pop_clause(len(self._pending), "punctuation"))
            elif tail.endswith(_CLAUSE_PUNCT) and len(self._pending) >= self.min_clause_words:
                emitted.append(self._pop_clause(len(self._pending), "punctuation"))
            else:
                span = self._pending[-1].end - self._pending[0].start
                if len(self._pending) >= self.wait_k_words or (
                    len(self._pending) >= self.min_clause_words and span >= self.max_clause_sec
                ):
                    split_count = self._pick_wait_k_split()
                    emitted.append(self._pop_clause(split_count, "wait_k"))

        if chunk_paused and self._pending:
            emitted.append(self._pop_clause(len(self._pending), "pause"))

        return emitted

    def flush(self) -> list[TranscriptClause]:
        """Flush any trailing words remaining at stream EOF."""
        if not self._pending:
            return []
        return [self._pop_clause(len(self._pending), "eof")]


def _apply_glossary_to_khmer(text_km: str, text_en: str, glossary_terms: dict[str, str]) -> str:
    """Replace leftover English glossary terms in Khmer NLLB output with target Khmer spellings."""
    if not text_km or not glossary_terms:
        return text_km
    updated = text_km
    for src, tgt in sorted(glossary_terms.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(src)}\b", text_en, re.IGNORECASE):
            updated = re.sub(rf"\b{re.escape(src)}\b", tgt, updated, flags=re.IGNORECASE)
    return normalize_khmer_text(updated)


class StreamingTranslator:
    """Clause-by-clause Khmer translator designed to stay within 4 GB VRAM."""

    def __init__(
        self,
        backend: str = config.STREAM_MT_BACKEND,
        glossary_terms: dict[str, str] | None = None,
        glossary_rels: dict[str, str] | None = None,
        translate_fn: Callable[[TranscriptClause, list[tuple[str, str]]], str] | None = None,
    ) -> None:
        self.backend = backend.lower()
        if self.backend not in ("nllb", "llm") and translate_fn is None:
            raise ValueError(f"[worker] unsupported streaming MT backend: {backend}")
        self.glossary_terms = glossary_terms or {}
        self.glossary_rels = glossary_rels or {}
        self._translate_fn = translate_fn
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._tgt_token_id: int | None = None
        self._history: list[tuple[str, str]] = []

        if self._translate_fn is None:
            self._load_backend()

    def _load_backend(self) -> None:
        if self.backend == "nllb":
            from pipeline.translate import _load_nllb_model

            self._model, self._tokenizer, self._device = _load_nllb_model()
            self._tgt_token_id = self._tokenizer.convert_tokens_to_ids(config.TRANSLATION_TGT_LANG)
            if self._tgt_token_id is None:
                raise ValueError(
                    f"[worker] NLLB target token '{config.TRANSLATION_TGT_LANG}' missing"
                )
            # Warm CUDA seq2seq kernels once so clause 0 isn't delayed during live streaming.
            _ = self._translate_nllb_clause("Hello.")
        else:
            from pipeline.translate import _load_llm_model

            self._model, self._tokenizer, self._device = _load_llm_model()

    def translate_clause(self, clause: TranscriptClause, speaker: str = config.DEFAULT_SPEAKER) -> TranslatedClause:
        """Translate one finalized English clause to colloquial/normalized Khmer."""
        text_en = clause.text_en.strip()
        if not text_en:
            log.warning("[worker] clause %d empty; marking untranslated", clause.clause_id)
            return TranslatedClause(
                clause_id=clause.clause_id,
                start=clause.start,
                end=clause.end,
                text_en="",
                text_km=UNTRANSLATED_MARKER,
                trigger=clause.trigger,
                speaker=speaker,
                asr_ms=0.0,
                mt_ms=0.0,
            )

        t0 = time.perf_counter()
        if self._translate_fn is not None:
            raw_km = self._translate_fn(clause, list(self._history))
        elif self.backend == "nllb":
            raw_km = self._translate_nllb_clause(text_en)
        else:
            raw_km = self._translate_llm_clause(clause, speaker)
        mt_ms = (time.perf_counter() - t0) * 1000.0

        text_km = _apply_glossary_to_khmer(normalize_khmer_text(raw_km), text_en, self.glossary_terms)
        if not text_km:
            log.warning("[worker] empty Khmer output for clause %d (%r)", clause.clause_id, text_en)
            text_km = UNTRANSLATED_MARKER
        else:
            self._history.append((text_en, text_km))
            self._history = self._history[-config.TRANSLATION_CONTEXT_LINES :]

        return TranslatedClause(
            clause_id=clause.clause_id,
            start=clause.start,
            end=clause.end,
            text_en=text_en,
            text_km=text_km,
            trigger=clause.trigger,
            speaker=speaker,
            asr_ms=0.0,
            mt_ms=round(mt_ms, 2),
        )

    def _translate_nllb_clause(self, text_en: str) -> str:
        import torch

        encoded = self._tokenizer(text_en, return_tensors="pt", truncation=True).to(self._device)
        with torch.inference_mode():
            out = self._model.generate(
                **encoded,
                forced_bos_token_id=self._tgt_token_id,
                max_new_tokens=config.STREAM_MT_MAX_NEW_TOKENS,
                num_beams=config.STREAM_MT_NUM_BEAMS,
            )
        return self._tokenizer.batch_decode(out, skip_special_tokens=True)[0]

    def _translate_llm_clause(self, clause: TranscriptClause, speaker: str) -> str:
        from pipeline.translate import _build_llm_messages, _generate_llm_reply

        slot = max(clause.end - clause.start, 0.5)
        max_syl = max(3, int(round(slot * config.SYLLABLES_PER_SEC)))
        max_tok = min(config.TRANSLATION_MAX_NEW_TOKENS, max(96, max_syl * 4))
        history_tuples = [(speaker, "unknown", en, km) for en, km in self._history]
        messages = _build_llm_messages(
            seg={"id": clause.clause_id, "speaker": speaker, "text_en": clause.text_en},
            speaker_gender="unknown",
            history=history_tuples,
            glossary_terms=self.glossary_terms,
            glossary_rels=self.glossary_rels,
            slot_duration=slot,
            max_syllables=max_syl,
        )
        reply = _generate_llm_reply(self._model, self._tokenizer, self._device, messages, max_tok)
        if reply and estimate_khmer_syllables(reply) > max_syl * config.TRANSLATION_SYLLABLE_RETRY_RATIO:
            log.debug("[worker] clause %d longer than %d syllable hint (%s)", clause.clause_id, max_syl, reply)
        return reply

    def reset_context(
        self,
        glossary_terms: dict[str, str] | None = None,
        glossary_rels: dict[str, str] | None = None,
    ) -> None:
        """Reset conversation history and glossary between streaming playback sessions."""
        self.glossary_terms = glossary_terms or {}
        self.glossary_rels = glossary_rels or {}
        self._history.clear()

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        _free_gpu_refs()


class StreamingWorker:
    """End-to-end Phase 4 streaming ASR + clause translation worker."""

    def __init__(
        self,
        mt_backend: str = config.STREAM_MT_BACKEND,
        glossary_terms: dict[str, str] | None = None,
        glossary_rels: dict[str, str] | None = None,
        vad_threshold: float = config.STREAM_VAD_THRESHOLD,
        chunker: StreamingVADChunker | None = None,
        transcribe_fn: Callable[[np.ndarray, float, str], list[WordToken]] | None = None,
        translate_fn: Callable[[TranscriptClause, list[tuple[str, str]]], str] | None = None,
        translator: StreamingTranslator | None = None,
        default_speaker: str = config.DEFAULT_SPEAKER,
    ) -> None:
        self.default_speaker = default_speaker
        self.chunker = chunker if chunker is not None else StreamingVADChunker(threshold=vad_threshold)

        self._owned_whisper: _WhisperChunkTranscriber | None = None
        if transcribe_fn is None:
            terms = list((glossary_terms or {}).keys())
            prompt_bias = ", ".join(terms[:12]) + "." if terms else ""
            self._owned_whisper = _WhisperChunkTranscriber(prompt_bias=prompt_bias)
            active_transcribe = self._owned_whisper
        else:
            active_transcribe = transcribe_fn

        self.asr = LocalAgreementASR(active_transcribe)
        self.segmenter = ClauseSegmenter()
        self._owns_translator = translator is None
        if translator is not None:
            self.translator = translator
        else:
            self.translator = StreamingTranslator(
                backend=mt_backend,
                glossary_terms=glossary_terms,
                glossary_rels=glossary_rels,
                translate_fn=translate_fn,
            )
        self.clauses: list[TranslatedClause] = []

    def __enter__(self) -> "StreamingWorker":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _translate_ready(
        self, ready_clauses: Sequence[TranscriptClause], asr_ms: float
    ) -> list[TranslatedClause]:
        out: list[TranslatedClause] = []
        n = max(len(ready_clauses), 1)
        per_clause_asr = round(asr_ms / n, 2)
        for clause in ready_clauses:
            translated = self.translator.translate_clause(clause, speaker=self.default_speaker)
            enriched = TranslatedClause(
                clause_id=translated.clause_id,
                start=translated.start,
                end=translated.end,
                text_en=translated.text_en,
                text_km=translated.text_km,
                trigger=translated.trigger,
                speaker=translated.speaker,
                asr_ms=per_clause_asr,
                mt_ms=translated.mt_ms,
            )
            self.clauses.append(enriched)
            out.append(enriched)
        return out

    def process_chunk(self, chunk: SpeechChunk) -> list[TranslatedClause]:
        """Run streaming ASR + clause segmentation + Khmer MT on one VAD speech chunk."""
        words, asr_ms = self.asr.ingest_chunk(chunk)
        ready = self.segmenter.push_words(words, chunk_paused=(not chunk.is_partial))
        return self._translate_ready(ready, asr_ms)

    def process_frame(self, frame: np.ndarray | bytes | bytearray | memoryview) -> list[TranslatedClause]:
        """Ingest one 500 ms PCM frame and return any newly translated Khmer clauses."""
        chunks = self.chunker.push_frame(frame)
        results: list[TranslatedClause] = []
        for chunk in chunks:
            results.extend(self.process_chunk(chunk))
        return results

    def flush(self) -> list[TranslatedClause]:
        """Drain VAD + ASR + ClauseSegmenter at stream EOF and translate remaining speech."""
        results: list[TranslatedClause] = []
        for chunk in self.chunker.flush():
            results.extend(self.process_chunk(chunk))
        eof_clauses = self.segmenter.flush()
        results.extend(self._translate_ready(eof_clauses, 0.0))
        return results

    def close(self) -> None:
        """Release owned Whisper and MT GPU models cleanly."""
        if self._owned_whisper is not None:
            self._owned_whisper.close()
            self._owned_whisper = None
        if self._owns_translator:
            self.translator.close()


def process_wav_stream(
    wav_16k: Path,
    out_json: Path | None = None,
    mt_backend: str = config.STREAM_MT_BACKEND,
    glossary_path: Path | None = None,
    frame_ms: int = config.STREAM_FRAME_MS,
    threshold: float = config.STREAM_VAD_THRESHOLD,
) -> list[TranslatedClause]:
    """Stream a 16 kHz mono WAV through VAD + streaming ASR + clause Khmer translation."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[worker] input WAV not found: {wav_16k}")

    glossary_terms, glossary_rels = config.load_glossary(
        glossary_path, clip_name=wav_16k.parent.name
    )

    t0 = time.perf_counter()
    with StreamingWorker(
        mt_backend=mt_backend,
        glossary_terms=glossary_terms,
        glossary_rels=glossary_rels,
        vad_threshold=threshold,
    ) as worker:
        # Exclude one-time model load from streaming processing time so RTF reflects stream speed.
        t_stream = time.perf_counter()
        results: list[TranslatedClause] = []
        for frame in iter_wav_frames(wav_16k, frame_ms=frame_ms):
            results.extend(worker.process_frame(frame))
        results.extend(worker.flush())
        stream_sec = time.perf_counter() - t_stream
        stats = worker.chunker.stats()

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.to_segment_dict() for c in results]
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    total_sec = time.perf_counter() - t0
    dur = max(stats.total_audio_sec, 1e-6)
    asr_sum_ms = sum(c.asr_ms for c in results)
    mt_sum_ms = sum(c.mt_ms for c in results)
    log.info(
        "[worker:%s] %.2fs audio -> %d clauses | stream=%.2fs (RTF=%.3f) | total=%.2fs | "
        "VAD=%.0fms ASR=%.0fms MT=%.0fms",
        mt_backend,
        stats.total_audio_sec,
        len(results),
        stream_sec,
        stream_sec / dur,
        total_sec,
        stats.total_vad_ms,
        asr_sum_ms,
        mt_sum_ms,
    )
    return results


@dataclass(frozen=True)
class PlaybackEvent:
    """One deadline-resolved dubbing/subtitle event on the 48 kHz playback timeline."""

    clause_id: int
    start: float
    end: float
    deadline_sec: float
    ready_sec: float
    delay_sec: float
    tts_ms: float
    tts_tier: str
    subtitle_only: bool
    text_en: str
    text_km: str
    tts_duration: float
    speed_ratio: float
    audio_48k: np.ndarray | None = None

    def to_subtitle_dict(self) -> dict[str, Any]:
        """Serialize timeline metadata + Khmer subtitle payload (excluding raw PCM)."""
        return {
            "id": self.clause_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "deadline_sec": round(self.deadline_sec, 3),
            "ready_sec": round(self.ready_sec, 3),
            "delay_sec": round(self.delay_sec, 3),
            "tts_ms": round(self.tts_ms, 2),
            "tts_tier": self.tts_tier,
            "subtitle_only": self.subtitle_only,
            "speed_ratio": round(self.speed_ratio, 3),
            "tts_duration": round(self.tts_duration, 3),
            "text_en": self.text_en,
            "text_km": self.text_km,
        }


@dataclass(frozen=True)
class StreamRunSummary:
    """Metrics summarizing an async streaming run + 48 kHz drift check."""

    audio_duration_sec: float
    rendered_duration_sec: float
    drift_ms: float
    buffer_delay_sec: float
    clauses_total: int
    dubbed_count: int
    fast_fallback_count: int
    subtitle_fallback_count: int
    avg_delay_sec: float
    max_delay_sec: float
    wall_sec: float
    rtf: float
    events: list[PlaybackEvent]


def trim_tts_silence(
    audio: np.ndarray,
    sample_rate: int = config.MIX_SAMPLE_RATE,
    threshold: float = 0.008,
    pad_ms: int = 20,
) -> np.ndarray:
    """Trim dead leading/trailing MP3 silence from edge-tts while keeping a short safety pad."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    active = np.flatnonzero(np.abs(arr) > threshold)
    if active.size == 0:
        return arr
    pad = int(round(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) - pad)
    end = min(len(arr), int(active[-1]) + 1 + pad)
    return np.ascontiguousarray(arr[start:end], dtype=np.float32)


async def _synthesize_edge_48k(
    spoken_text: str,
    voice: str = config.TTS_DEFAULT_VOICE,
    rate: str = config.TTS_DEFAULT_RATE,
    pitch: str = config.TTS_DEFAULT_PITCH,
    max_attempts: int = 3,
) -> np.ndarray:
    """Synthesize Khmer speech via edge-tts and decode to trimmed 48 kHz mono float32 PCM."""
    import aiohttp
    import edge_tts

    no_audio_cls = getattr(getattr(edge_tts, "exceptions", None), "NoAudioReceived", None)
    # Strip Khmer khan pauses up front so Piseth/Sreymom avoid NoAudioReceived throttling.
    clean_text = re.sub(r"[\u17D4-\u17D6។]+", " ", spoken_text).strip() or spoken_text

    for attempt in range(1, max_attempts + 1):
        connector = aiohttp.TCPConnector(family=socket.AF_INET)
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
                tmp_dir = Path(tmp_str)
                tmp_mp3 = tmp_dir / "tts.mp3"
                tmp_wav = tmp_dir / "tts_48k.wav"
                communicate = edge_tts.Communicate(
                    clean_text,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    connector=connector,
                    connect_timeout=10,
                )
                await communicate.save(str(tmp_mp3))
                await asyncio.to_thread(_decode_to_48k_wav, tmp_mp3, tmp_wav)
                audio, sr = sf.read(tmp_wav, dtype="float32", always_2d=True)
                if sr != config.MIX_SAMPLE_RATE:
                    raise RuntimeError(f"[deadline] decoded TTS sample rate {sr} != {config.MIX_SAMPLE_RATE}")
                mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
                return trim_tts_silence(np.clip(mono.astype(np.float32), -1.0, 1.0), sample_rate=sr)
        except Exception as exc:
            is_retryable = isinstance(exc, aiohttp.ClientError) or (
                isinstance(no_audio_cls, type) and isinstance(exc, no_audio_cls)
            )
            if not is_retryable or attempt >= max_attempts:
                raise
            await asyncio.sleep(0.15 * attempt)
        finally:
            if not connector.closed:
                try:
                    await connector.close()
                except Exception:
                    pass

    raise RuntimeError("[deadline] edge-tts retry exhausted")


class DeadlineController:
    """Enforces per-clause +4.0s playback deadlines with 3-tier graceful fallback."""

    def __init__(
        self,
        buffer_delay_sec: float = config.STREAM_BUFFER_DELAY_SEC,
        primary_reserve_sec: float = config.STREAM_PRIMARY_TTS_RESERVE_SEC,
        concurrency: int = config.STREAM_TTS_CONCURRENCY,
        voice: str = config.TTS_DEFAULT_VOICE,
        glossary_terms: dict[str, str] | None = None,
        primary_tts_fn: Callable[[str, TranslatedClause], Awaitable[np.ndarray]] | None = None,
        fast_tts_fn: Callable[[str, TranslatedClause], Awaitable[np.ndarray]] | None = None,
    ) -> None:
        if buffer_delay_sec <= 0:
            raise ValueError(f"[deadline] buffer_delay_sec must be > 0, got {buffer_delay_sec}")
        self.buffer_delay_sec = float(buffer_delay_sec)
        self.primary_reserve_sec = float(primary_reserve_sec)
        self.voice = voice
        self.glossary_terms = glossary_terms or {}
        self.primary_tts_fn = primary_tts_fn
        self.fast_tts_fn = fast_tts_fn or self._default_fast_tts
        self._sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _default_fast_tts(self, spoken_text: str, _clause: TranslatedClause) -> np.ndarray:
        return await _synthesize_edge_48k(spoken_text, voice=self.voice)

    def _fit_speed_ratio(self, audio_len: int, clause: TranslatedClause) -> float:
        slot = max(clause.end - clause.start, 0.01)
        tts_sec = audio_len / config.MIX_SAMPLE_RATE
        if tts_sec <= slot:
            return config.MIN_SPEED_RATIO
        return round(
            min(max(tts_sec / slot, config.MIN_SPEED_RATIO), config.MAX_SPEED_RATIO),
            3,
        )

    async def resolve_clause(
        self,
        clause: TranslatedClause,
        clock_fn: Callable[[], float],
    ) -> PlaybackEvent:
        """Synthesize clause within deadline or gracefully fall back to fast TTS / original + subtitle."""
        deadline_sec = clause.start + self.buffer_delay_sec
        spoken = (
            ""
            if clause.text_km == UNTRANSLATED_MARKER
            else normalize_for_tts(clause.text_km, glossary=self.glossary_terms)
        )
        if not spoken:
            now = min(max(clock_fn(), clause.end), deadline_sec)
            return PlaybackEvent(
                clause_id=clause.clause_id,
                start=clause.start,
                end=clause.end,
                deadline_sec=deadline_sec,
                ready_sec=now,
                delay_sec=max(0.0, now - clause.start),
                tts_ms=0.0,
                tts_tier="original_subtitle",
                subtitle_only=True,
                text_en=clause.text_en,
                text_km=clause.text_km,
                tts_duration=0.0,
                speed_ratio=config.MIN_SPEED_RATIO,
                audio_48k=None,
            )

        t0 = time.perf_counter()
        primary_attempted = False
        audio: np.ndarray | None = None
        tier = "original_subtitle"

        # Tier 1: Optional higher-cost TTS (e.g. voice cloning) if safe margin remains.
        if self.primary_tts_fn is not None:
            primary_attempted = True
            rem_primary = deadline_sec - clock_fn() - self.primary_reserve_sec
            if rem_primary > 0.05:
                try:
                    async with self._sem:
                        candidate = await asyncio.wait_for(
                            self.primary_tts_fn(spoken, clause), timeout=rem_primary
                        )
                    if candidate is not None and len(candidate) > 0 and clock_fn() <= deadline_sec + 1e-3:
                        audio = candidate
                        tier = "primary"
                except (asyncio.TimeoutError, Exception) as exc:
                    log.warning(
                        "[deadline] clause %d primary TTS failed/timed out (%s); falling back to fast TTS",
                        clause.clause_id,
                        type(exc).__name__,
                    )
            else:
                log.info(
                    "[deadline] clause %d skipped primary TTS (remaining %.2fs); using fast fallback",
                    clause.clause_id,
                    max(0.0, deadline_sec - clock_fn()),
                )

        # Tier 2: Fast edge-tts fallback within remaining deadline window.
        if audio is None:
            rem_fast = deadline_sec - clock_fn()
            if rem_fast > 0.05:
                try:
                    async def _run_fast() -> np.ndarray:
                        async with self._sem:
                            return await self.fast_tts_fn(spoken, clause)

                    candidate = await asyncio.wait_for(_run_fast(), timeout=rem_fast)
                    if candidate is not None and len(candidate) > 0 and clock_fn() <= deadline_sec + 1e-3:
                        audio = candidate
                        tier = "fast_fallback" if primary_attempted else "fast"
                except (asyncio.TimeoutError, Exception) as exc:
                    log.warning(
                        "[deadline] clause %d fast TTS missed deadline (%s); falling back to original + subtitle",
                        clause.clause_id,
                        type(exc).__name__,
                    )

        tts_ms = (time.perf_counter() - t0) * 1000.0

        # Tier 3: Deadline expired -> play unducked original audio + Khmer subtitle cleanly.
        if audio is None:
            ready = deadline_sec
            return PlaybackEvent(
                clause_id=clause.clause_id,
                start=clause.start,
                end=clause.end,
                deadline_sec=deadline_sec,
                ready_sec=ready,
                delay_sec=max(0.0, ready - clause.start),
                tts_ms=round(tts_ms, 2),
                tts_tier="original_subtitle",
                subtitle_only=True,
                text_en=clause.text_en,
                text_km=clause.text_km,
                tts_duration=0.0,
                speed_ratio=config.MIN_SPEED_RATIO,
                audio_48k=None,
            )

        ready = max(clock_fn(), clause.end)
        ratio = self._fit_speed_ratio(len(audio), clause)
        return PlaybackEvent(
            clause_id=clause.clause_id,
            start=clause.start,
            end=clause.end,
            deadline_sec=deadline_sec,
            ready_sec=ready,
            delay_sec=max(0.0, ready - clause.start),
            tts_ms=round(tts_ms, 2),
            tts_tier=tier,
            subtitle_only=False,
            text_en=clause.text_en,
            text_km=clause.text_km,
            tts_duration=round(len(audio) / config.MIX_SAMPLE_RATE, 3),
            speed_ratio=ratio,
            audio_48k=np.asarray(audio, dtype=np.float32),
        )


def fit_event_audio_48k(
    ev: PlaybackEvent,
    hard_limit_sec: float,
    apply_atempo: bool = True,
) -> PlaybackEvent:
    """Apply clamped FFmpeg atempo once per clause so window rendering stays pure NumPy."""
    if ev.subtitle_only or ev.audio_48k is None or len(ev.audio_48k) == 0:
        return ev

    sr = config.MIX_SAMPLE_RATE
    max_samples = int(round(max(hard_limit_sec, 0.0) * sr))
    if max_samples <= 0:
        return replace(ev, subtitle_only=True, tts_tier="original_subtitle", audio_48k=None)

    samples = np.asarray(ev.audio_48k, dtype=np.float32)
    if apply_atempo and ev.speed_ratio > 1.005:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
            tmp_dir = Path(tmp_str)
            src_wav = tmp_dir / f"raw_{ev.clause_id:04d}.wav"
            dst_wav = tmp_dir / f"fit_{ev.clause_id:04d}.wav"
            sf.write(src_wav, samples, sr, subtype="PCM_16")
            _apply_atempo(src_wav, dst_wav, ev.speed_ratio)
            stretched, _ = sf.read(dst_wav, dtype="float32", always_2d=True)
            samples = stretched[:, 0]

    if len(samples) > max_samples:
        samples = _apply_fade(samples[:max_samples], sr, config.FADE_MS)
    else:
        samples = _apply_fade(samples, sr, min(5, config.FADE_MS))

    return replace(
        ev,
        tts_duration=round(len(samples) / sr, 3),
        speed_ratio=config.MIN_SPEED_RATIO,
        audio_48k=np.ascontiguousarray(samples, dtype=np.float32),
    )


def _to_stereo_slice(
    arr: np.ndarray | None,
    slice_start_sample: int,
    slice_len: int,
) -> np.ndarray:
    """Slice [slice_start_sample, slice_start_sample + slice_len) cleanly as stereo float32."""
    out = np.zeros((slice_len, config.MIX_CHANNELS), dtype=np.float32)
    if arr is None or len(arr) == 0 or slice_start_sample >= len(arr):
        return out
    src_end = min(len(arr), slice_start_sample + slice_len)
    copy_len = src_end - slice_start_sample
    if copy_len <= 0:
        return out
    part = arr[slice_start_sample:src_end]
    if part.ndim == 1:
        out[:copy_len, 0] = part
        out[:copy_len, 1] = part
    else:
        out[:copy_len] = part[:, : config.MIX_CHANNELS]
    return np.clip(out, -1.0, 1.0)


def _mix_slice_48k(
    events: Sequence[PlaybackEvent],
    slice_start_sec: float,
    slice_end_sec: float,
    total_duration_sec: float,
    bg_48k: np.ndarray | None = None,
    original_48k: np.ndarray | None = None,
    apply_atempo: bool = True,
    pad_sec: float = 0.0,
    peak_normalize: bool = True,
) -> tuple[np.ndarray, list[PlaybackEvent]]:
    """Shared 48 kHz renderer handling atempo fit, -8 dB ducking, and 60 ms fallback crossfade."""
    from scipy.ndimage import uniform_filter1d

    sr = config.MIX_SAMPLE_RATE
    req_start_s = max(0, int(round(slice_start_sec * sr)))
    req_end_s = max(req_start_s + 1, int(round(slice_end_sec * sr)))
    pad_s = int(round(max(pad_sec, 0.0) * sr))
    max_total_s = max(req_end_s, int(round(total_duration_sec * sr)))

    win_start_s = max(0, req_start_s - pad_s)
    win_end_s = min(max_total_s, req_end_s + pad_s)
    win_len = max(1, win_end_s - win_start_s)

    ordered = sorted(events, key=lambda e: (e.start, e.clause_id))
    dub_speech = np.zeros((win_len, config.MIX_CHANNELS), dtype=np.float32)
    fallback_mask = np.zeros(win_len, dtype=bool)
    finalized: list[PlaybackEvent] = []

    for idx, ev in enumerate(ordered):
        ev_start_s = max(int(round(ev.start * sr)), 0)
        ev_end_s = min(max_total_s, max(ev_start_s, int(round(ev.end * sr))))

        if ev.subtitle_only or ev.audio_48k is None or len(ev.audio_48k) == 0:
            ov_start = max(ev_start_s, win_start_s)
            ov_end = min(ev_end_s, win_end_s)
            if ov_end > ov_start:
                fallback_mask[ov_start - win_start_s : ov_end - win_start_s] = True
            finalized.append(ev)
            continue

        is_last = idx == len(ordered) - 1
        hard_limit = (
            max(total_duration_sec - ev.start, 0.0)
            if is_last
            else max(max(ordered[idx + 1].start, ev.start) - ev.start, 0.0)
        )
        fitted = fit_event_audio_48k(ev, hard_limit, apply_atempo=apply_atempo)
        finalized.append(fitted)

        if fitted.subtitle_only or fitted.audio_48k is None or len(fitted.audio_48k) == 0:
            ov_start = max(ev_start_s, win_start_s)
            ov_end = min(ev_end_s, win_end_s)
            if ov_end > ov_start:
                fallback_mask[ov_start - win_start_s : ov_end - win_start_s] = True
            continue

        clip_end_s = min(max_total_s, ev_start_s + len(fitted.audio_48k))
        ov_start = max(ev_start_s, win_start_s)
        ov_end = min(clip_end_s, win_end_s)
        if ov_end > ov_start:
            src_slice = fitted.audio_48k[ov_start - ev_start_s : ov_end - ev_start_s]
            dst_off = ov_start - win_start_s
            dub_speech[dst_off : dst_off + len(src_slice)] += np.column_stack(
                (src_slice, src_slice)
            )

    bg_track = _to_stereo_slice(bg_48k if bg_48k is not None else original_48k, win_start_s, win_len)
    orig_track = _to_stereo_slice(original_48k if original_48k is not None else bg_48k, win_start_s, win_len)
    ducked_bg = _duck_background(bg_track, dub_speech, sr, config.DUCK_DB)
    dub_mix = dub_speech + ducked_bg

    if np.any(fallback_mask):
        fade_samples = max(int(round(sr * config.STREAM_CROSSFADE_MS / 1000.0)), 1)
        weight = uniform_filter1d(fallback_mask.astype(np.float32), size=fade_samples, mode="nearest")
        combined = (1.0 - weight)[:, None] * dub_mix + weight[:, None] * orig_track
    else:
        combined = dub_mix

    core_start = req_start_s - win_start_s
    core_end = req_end_s - win_start_s
    core = combined[core_start:core_end]
    if peak_normalize:
        return _peak_normalize(core, config.TARGET_PEAK_DBFS), finalized
    # Constant -1 dBFS ceiling scaling keeps gain consistent across progressive windows.
    headroom = 10.0 ** (config.TARGET_PEAK_DBFS / 20.0)
    return np.clip(core * headroom, -1.0, 1.0).astype(np.float32), finalized


def render_mixed_timeline(
    events: Sequence[PlaybackEvent],
    total_duration_sec: float,
    bg_48k: np.ndarray | None = None,
    original_48k: np.ndarray | None = None,
    apply_atempo: bool = True,
) -> tuple[np.ndarray, list[PlaybackEvent]]:
    """Render 48 kHz stereo timeline with clamped atempo, ducking, and smooth fallback crossfades."""
    return _mix_slice_48k(
        events=events,
        slice_start_sec=0.0,
        slice_end_sec=total_duration_sec,
        total_duration_sec=total_duration_sec,
        bg_48k=bg_48k,
        original_48k=original_48k,
        apply_atempo=apply_atempo,
        pad_sec=0.0,
        peak_normalize=True,
    )


def render_window_48k(
    events: Sequence[PlaybackEvent],
    window_start_sec: float,
    window_end_sec: float,
    total_duration_sec: float,
    bg_48k: np.ndarray | None = None,
    original_48k: np.ndarray | None = None,
) -> np.ndarray:
    """Render one progressive 48 kHz stereo window using padded ducking/crossfade context."""
    audio, _ = _mix_slice_48k(
        events=events,
        slice_start_sec=window_start_sec,
        slice_end_sec=window_end_sec,
        total_duration_sec=total_duration_sec,
        bg_48k=bg_48k,
        original_48k=original_48k,
        apply_atempo=False,  # Pre-fitted once per resolved event.
        pad_sec=0.25,
        peak_normalize=False,
    )
    return audio


class AsyncStreamingDubPipeline:
    """Async producer/consumer driving VAD+ASR+MT into concurrent deadline TTS."""

    def __init__(
        self,
        worker: StreamingWorker,
        deadline: DeadlineController,
        realtime_pacing: bool = False,
    ) -> None:
        self.worker = worker
        self.deadline = deadline
        self.realtime_pacing = realtime_pacing

    async def run_frames(
        self,
        frames: Iterable[np.ndarray | bytes | bytearray | memoryview],
        frame_ms: int = config.STREAM_FRAME_MS,
        bg_48k: np.ndarray | None = None,
        original_48k: np.ndarray | None = None,
        render_audio: bool = True,
        apply_atempo: bool = True,
    ) -> tuple[StreamRunSummary, np.ndarray | None]:
        """Process stream frames asynchronously and return drift-checked metrics + optional 48 kHz mix."""
        loop = asyncio.get_running_loop()
        t_start = loop.time()
        clause_queue: asyncio.Queue[tuple[TranslatedClause, float] | None] = asyncio.Queue()
        events_lock = asyncio.Lock()
        events: list[PlaybackEvent] = []
        virtual_stream_sec = 0.0

        def _clock_for(arrival_sec: float, submit_wall: float) -> Callable[[], float]:
            if self.realtime_pacing:
                return lambda: loop.time() - t_start
            return lambda: arrival_sec + (loop.time() - submit_wall)

        async def _tts_consumer() -> None:
            while True:
                item = await clause_queue.get()
                if item is None:
                    clause_queue.task_done()
                    break
                clause, ready_mt_sec = item
                submit_wall = loop.time()
                clock_fn = _clock_for(ready_mt_sec, submit_wall)
                ev = await self.deadline.resolve_clause(clause, clock_fn=clock_fn)
                async with events_lock:
                    events.append(ev)
                clause_queue.task_done()

        n_consumers = max(1, self.deadline._sem._value)
        consumers = [asyncio.create_task(_tts_consumer()) for _ in range(n_consumers)]

        # Producer ingests frames; offloads synchronous GPU ASR+MT without starving TTS coroutines.
        t_ingest0 = time.perf_counter()
        sr_in = self.worker.chunker.sample_rate
        for frame in frames:
            if self.realtime_pacing:
                n_samples = len(frame) // 2 if isinstance(frame, (bytes, bytearray, memoryview)) else len(frame)
                target_wall = t_start + (self.worker.chunker.ring.total_samples + n_samples) / sr_in
                sleep_sec = target_wall - loop.time()
                if sleep_sec > 0:
                    await asyncio.sleep(sleep_sec)
            t_frame0 = time.perf_counter()
            clauses = await asyncio.to_thread(self.worker.process_frame, frame)
            frame_proc_sec = time.perf_counter() - t_frame0
            virtual_stream_sec = self.worker.chunker.ring.total_samples / sr_in
            for c in clauses:
                arrival = (
                    (loop.time() - t_start)
                    if self.realtime_pacing
                    else max(c.end, virtual_stream_sec) + frame_proc_sec
                )
                await clause_queue.put((c, arrival))

        t_flush0 = time.perf_counter()
        eof_clauses = await asyncio.to_thread(self.worker.flush)
        flush_proc_sec = time.perf_counter() - t_flush0
        total_audio_sec = self.worker.chunker.ring.total_samples / self.worker.chunker.sample_rate
        for c in eof_clauses:
            arrival = (
                (loop.time() - t_start)
                if self.realtime_pacing
                else max(c.end, total_audio_sec) + flush_proc_sec
            )
            await clause_queue.put((c, arrival))

        for _ in consumers:
            await clause_queue.put(None)
        await asyncio.gather(*consumers)
        wall_sec = time.perf_counter() - t_ingest0

        ordered = sorted(events, key=lambda e: (e.start, e.clause_id))
        rendered_audio: np.ndarray | None = None
        if render_audio:
            rendered_audio, ordered = render_mixed_timeline(
                ordered,
                total_duration_sec=total_audio_sec,
                bg_48k=bg_48k,
                original_48k=original_48k,
                apply_atempo=apply_atempo,
            )
            rendered_samples = len(rendered_audio)
        else:
            rendered_samples = int(round(total_audio_sec * config.MIX_SAMPLE_RATE))

        rendered_sec = rendered_samples / config.MIX_SAMPLE_RATE
        drift_ms = round((rendered_sec - total_audio_sec) * 1000.0, 3)
        delays = [e.delay_sec for e in ordered]
        avg_delay = round(sum(delays) / len(delays), 3) if delays else 0.0
        max_delay = round(max(delays), 3) if delays else 0.0

        dubbed = sum(1 for e in ordered if not e.subtitle_only)
        fast_fb = sum(1 for e in ordered if e.tts_tier == "fast_fallback")
        sub_fb = sum(1 for e in ordered if e.subtitle_only)

        summary = StreamRunSummary(
            audio_duration_sec=round(total_audio_sec, 3),
            rendered_duration_sec=round(rendered_sec, 3),
            drift_ms=drift_ms,
            buffer_delay_sec=self.deadline.buffer_delay_sec,
            clauses_total=len(ordered),
            dubbed_count=dubbed,
            fast_fallback_count=fast_fb,
            subtitle_fallback_count=sub_fb,
            avg_delay_sec=avg_delay,
            max_delay_sec=max_delay,
            wall_sec=round(wall_sec, 3),
            rtf=round(wall_sec / max(total_audio_sec, 1e-6), 4),
            events=ordered,
        )
        return summary, rendered_audio


async def benchmark_stream_async(
    wav_16k: Path,
    target_minutes: float | None = None,
    mt_backend: str = config.STREAM_MT_BACKEND,
    tts_mode: str = "edge",
    buffer_delay_sec: float = config.STREAM_BUFFER_DELAY_SEC,
    glossary_path: Path | None = None,
    bg_wav: Path | None = None,
    orig_48k_wav: Path | None = None,
    out_wav: Path | None = None,
    out_subtitles: Path | None = None,
    realtime_pacing: bool = False,
) -> StreamRunSummary:
    """Run full async Phase 4 stream (optionally looped to target_minutes) and save optional outputs."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[worker] input WAV not found: {wav_16k}")

    glossary_terms, glossary_rels = config.load_glossary(glossary_path, clip_name=wav_16k.parent.name)
    base_frames = list(iter_wav_frames(wav_16k, frame_ms=config.STREAM_FRAME_MS))
    if not base_frames:
        raise ValueError(f"[worker] empty WAV file: {wav_16k}")

    if target_minutes is not None and target_minutes > 0:
        total_target_samples = int(round(target_minutes * 60.0 * config.ASR_SAMPLE_RATE))
        frames: list[np.ndarray] = []
        acc = 0
        idx = 0
        while acc < total_target_samples:
            fr = base_frames[idx % len(base_frames)]
            need = total_target_samples - acc
            chunk = fr[:need] if need < len(fr) else fr
            frames.append(chunk)
            acc += len(chunk)
            idx += 1
    else:
        frames = base_frames

    async def _synthetic_tts(_spoken: str, clause: TranslatedClause) -> np.ndarray:
        # Simulate realistic fast network TTS latency (~220 ms) + synthetic 48 kHz tone.
        await asyncio.sleep(0.22)
        n = max(int(round(max(clause.end - clause.start, 0.4) * config.MIX_SAMPLE_RATE)), 4800)
        return np.zeros(n, dtype=np.float32)

    fast_fn = None if tts_mode == "edge" else _synthetic_tts

    bg_audio = sf.read(bg_wav, dtype="float32", always_2d=True)[0] if bg_wav is not None else None
    orig_audio = sf.read(orig_48k_wav, dtype="float32", always_2d=True)[0] if orig_48k_wav is not None else None

    with StreamingWorker(
        mt_backend=mt_backend,
        glossary_terms=glossary_terms,
        glossary_rels=glossary_rels,
    ) as worker:
        controller = DeadlineController(
            buffer_delay_sec=buffer_delay_sec,
            glossary_terms=glossary_terms,
            fast_tts_fn=fast_fn,
        )
        pipe = AsyncStreamingDubPipeline(worker, controller, realtime_pacing=realtime_pacing)
        summary, rendered = await pipe.run_frames(
            frames,
            bg_48k=bg_audio,
            original_48k=orig_audio,
            render_audio=(out_wav is not None or tts_mode == "edge"),
            apply_atempo=(out_wav is not None),
        )

    if out_wav is not None and rendered is not None:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_wav, rendered, config.MIX_SAMPLE_RATE, subtype="PCM_16")
    if out_subtitles is not None:
        out_subtitles.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "audio_duration_sec": summary.audio_duration_sec,
            "rendered_duration_sec": summary.rendered_duration_sec,
            "drift_ms": summary.drift_ms,
            "avg_delay_sec": summary.avg_delay_sec,
            "max_delay_sec": summary.max_delay_sec,
            "clauses_total": summary.clauses_total,
            "dubbed_count": summary.dubbed_count,
            "subtitle_fallback_count": summary.subtitle_fallback_count,
            "rtf": summary.rtf,
            "events": [e.to_subtitle_dict() for e in summary.events],
        }
        out_subtitles.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info(
        "[stream_exit] %.2fs audio | rendered=%.3fs (drift=%.3f ms) | avg_delay=%.3fs (max=%.3fs) | "
        "%d/%d dubbed, %d subtitle fallbacks | wall=%.2fs (RTF=%.3f)",
        summary.audio_duration_sec,
        summary.rendered_duration_sec,
        summary.drift_ms,
        summary.avg_delay_sec,
        summary.max_delay_sec,
        summary.dubbed_count,
        summary.clauses_total,
        summary.subtitle_fallback_count,
        summary.wall_sec,
        summary.rtf,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 streaming ASR + translation + deadline TTS.")
    parser.add_argument("wav_16k", type=Path, help="Input 16 kHz mono 16-bit WAV.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output segments JSON path (MT-only mode).")
    parser.add_argument("--mt-backend", choices=["nllb", "llm"], default=config.STREAM_MT_BACKEND)
    parser.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON path.")
    parser.add_argument("--frame-ms", type=int, default=config.STREAM_FRAME_MS)
    parser.add_argument("--threshold", type=float, default=config.STREAM_VAD_THRESHOLD)
    parser.add_argument("--tts", choices=["none", "edge", "synthetic"], default="none", help="Run full async deadline TTS + mixer.")
    parser.add_argument("--buffer-delay", type=float, default=config.STREAM_BUFFER_DELAY_SEC)
    parser.add_argument("--bg", type=Path, default=None, help="Optional 48 kHz background WAV (no_vocals.wav).")
    parser.add_argument("--orig-48k", type=Path, default=None, help="Optional 48 kHz original audio WAV for fallback crossfade.")
    parser.add_argument("--out-wav", type=Path, default=None, help="Optional output dubbed 48 kHz stereo WAV.")
    parser.add_argument("--out-subtitles", type=Path, default=None, help="Optional output deadline events JSON.")
    parser.add_argument("--benchmark-minutes", type=float, default=None, help="Loop input WAV to benchmark N minutes continuously.")
    parser.add_argument("--realtime", action="store_true", help="Pace 500 ms frame ingest at 1x live playback speed.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.tts != "none":
        if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        summary = asyncio.run(
            benchmark_stream_async(
                args.wav_16k,
                target_minutes=args.benchmark_minutes,
                mt_backend=args.mt_backend,
                tts_mode=args.tts,
                buffer_delay_sec=args.buffer_delay,
                glossary_path=args.glossary,
                bg_wav=args.bg,
                orig_48k_wav=args.orig_48k,
                out_wav=args.out_wav,
                out_subtitles=args.out_subtitles,
                realtime_pacing=args.realtime,
            )
        )
        print(
            f"Stream {summary.audio_duration_sec:.2f}s -> rendered {summary.rendered_duration_sec:.3f}s "
            f"(drift={summary.drift_ms:.3f} ms) | avg delay={summary.avg_delay_sec:.3f}s "
            f"(max={summary.max_delay_sec:.3f}s) | dubbed={summary.dubbed_count}/{summary.clauses_total} "
            f"| subtitle_fallbacks={summary.subtitle_fallback_count} | RTF={summary.rtf:.3f}"
        )
        return

    clauses = process_wav_stream(
        args.wav_16k,
        out_json=args.out,
        mt_backend=args.mt_backend,
        glossary_path=args.glossary,
        frame_ms=args.frame_ms,
        threshold=args.threshold,
    )
    print(f"Emitted {len(clauses)} translated clauses:")
    for c in clauses:
        print(
            f"  [{c.clause_id:02d}] {c.start:6.2f}s->{c.end:6.2f}s ({c.trigger:11s} "
            f"asr={c.asr_ms:5.0f}ms mt={c.mt_ms:5.0f}ms) | {c.text_en} -> {c.text_km}"
        )


if __name__ == "__main__":
    main()
