"""Speaker diarization stage: label who spoke each segment and estimate pitch/gender.

Why WavLM X-vectors + pitch F0: WavLM extracts a voice fingerprint (embedding)
for each speech segment so we can cluster turns into SPEAKER_00, SPEAKER_01, ...
without needing a gated Hugging Face token. Median fundamental frequency (F0)
lets us map each speaker ID to an appropriate male or female Khmer TTS voice.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from pipeline import config

log = logging.getLogger(__name__)


def _validate_inputs(wav_16k: Path, segments_json: Path) -> tuple[np.ndarray, int]:
    """Ensure wav_16k is 16 kHz mono and segments_json exists; return audio + sr."""
    if not wav_16k.exists():
        raise FileNotFoundError(f"[diarization] input audio not found: {wav_16k}")
    if not segments_json.exists():
        raise FileNotFoundError(f"[diarization] segments file not found: {segments_json}")

    info = sf.info(wav_16k)
    if info.samplerate != config.ASR_SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"[diarization] expected {config.ASR_SAMPLE_RATE} Hz mono WAV for '{wav_16k}', "
            f"got {info.samplerate} Hz, {info.channels} ch"
        )
    samples, sr = sf.read(wav_16k, dtype="float32")
    return samples.astype(np.float32), int(sr)


def _free_vram(model: Any, feature_extractor: Any) -> None:
    """Release WavLM model so translation gets the full 4 GB GPU."""
    del model, feature_extractor
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_diarization_model():
    """Load WavLM X-vector speaker encoder (cached first, fp16 on CUDA)."""
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    use_cuda = config.DIARIZATION_DEVICE == "cuda" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if config.DIARIZATION_DEVICE == "cuda" and not use_cuda:
        raise RuntimeError(
            "[diarization] CUDA requested in config, but torch.cuda.is_available() is False"
        )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        extractor = AutoFeatureExtractor.from_pretrained(config.DIARIZATION_MODEL, local_files_only=True)
        model = WavLMForXVector.from_pretrained(
            config.DIARIZATION_MODEL,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            local_files_only=True,
        )
    except OSError:
        extractor = AutoFeatureExtractor.from_pretrained(config.DIARIZATION_MODEL)
        model = WavLMForXVector.from_pretrained(
            config.DIARIZATION_MODEL,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )

    model = model.to(device)
    model.eval()
    return model, extractor, device


def estimate_pitch_hz(samples: np.ndarray, sample_rate: int = config.ASR_SAMPLE_RATE) -> float | None:
    """Estimate median fundamental frequency (F0) across voiced frames via autocorrelation."""
    if len(samples) < int(0.04 * sample_rate):
        return None

    frame_len = int(0.04 * sample_rate)  # 40ms window captures ~3 cycles even at 70 Hz.
    hop_len = int(0.015 * sample_rate)
    min_lag = max(int(sample_rate / config.PITCH_MAX_HZ), 1)
    max_lag = min(int(sample_rate / config.PITCH_MIN_HZ), frame_len - 1)
    if max_lag <= min_lag:
        return None

    pitches: list[float] = []
    window = np.hanning(frame_len).astype(np.float32)

    for start in range(0, len(samples) - frame_len + 1, hop_len):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.015:
            continue

        centered = (frame - np.mean(frame)) * window
        autocorr = np.correlate(centered, centered, mode="full")[frame_len - 1 :]
        if autocorr[0] <= 1e-8:
            continue

        norm_corr = autocorr / autocorr[0]
        search = norm_corr[min_lag : max_lag + 1]
        best_idx = int(np.argmax(search))
        peak_val = float(search[best_idx])
        if peak_val >= 0.45:
            lag = min_lag + best_idx
            pitches.append(float(sample_rate) / lag)

    if not pitches:
        return None
    return float(np.median(pitches))


def _pad_for_encoder(chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    """Repeat very short dialogue slices (e.g. 'No.') to 0.5s so WavLM avoids silence bias."""
    min_samples = int(0.5 * sample_rate)
    if len(chunk) >= min_samples:
        return chunk
    if len(chunk) == 0:
        return np.zeros(min_samples, dtype=np.float32)
    repeats = (min_samples + len(chunk) - 1) // len(chunk)
    return np.tile(chunk, repeats)[:min_samples]


def _cluster_embeddings(embeddings: np.ndarray) -> list[str]:
    """Cluster L2-normalized speaker embeddings into ordered SPEAKER_00, SPEAKER_01, ... IDs."""
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return ["SPEAKER_00"]

    dists = pdist(embeddings, metric="cosine")
    dists = np.nan_to_num(dists, nan=0.0, posinf=1.0, neginf=0.0)
    dists = np.clip(dists, 0.0, 2.0)

    tree = linkage(dists, method="average")
    raw_labels = fcluster(tree, t=config.DIARIZATION_COSINE_THRESHOLD, criterion="distance")

    remap: dict[int, str] = {}
    ordered: list[str] = []
    for raw in raw_labels:
        raw_int = int(raw)
        if raw_int not in remap:
            remap[raw_int] = f"SPEAKER_{len(remap):02d}"
        ordered.append(remap[raw_int])
    return ordered


def diarize_segments(
    wav_16k: Path,
    segments_json: Path,
    out_json: Path | None = None,
    speakers_json: Path | None = None,
) -> list[dict[str, Any]]:
    """Fill segment 'speaker' labels in segments.json and write pitch/gender metadata to speakers.json."""
    samples, sr = _validate_inputs(wav_16k, segments_json)
    segments: list[dict[str, Any]] = json.loads(segments_json.read_text(encoding="utf-8"))
    if not isinstance(segments, list):
        raise ValueError(f"[diarization] expected a JSON list in '{segments_json}'")

    target_json = out_json if out_json is not None else segments_json
    target_speakers = speakers_json if speakers_json is not None else (target_json.parent / "speakers.json")

    if not segments:
        target_json.parent.mkdir(parents=True, exist_ok=True)
        target_json.write_text("[]", encoding="utf-8")
        target_speakers.write_text("{}", encoding="utf-8")
        log.warning("[diarization] no segments found in %s", segments_json)
        return segments

    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    model, extractor, device = _load_diarization_model()
    peak_vram_mb = 0.0
    embeddings_list: list[np.ndarray] = []
    segment_slices: list[np.ndarray] = []

    try:
        model_dtype = next(model.parameters()).dtype
        for seg in segments:
            s_idx = max(int(round(float(seg.get("start", 0.0)) * sr)), 0)
            e_idx = min(int(round(float(seg.get("end", 0.0)) * sr)), len(samples))
            raw_slice = samples[s_idx:e_idx] if e_idx > s_idx else np.zeros(int(0.2 * sr), dtype=np.float32)
            segment_slices.append(raw_slice)

            chunk = _pad_for_encoder(raw_slice, sr)
            inputs = extractor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
            inputs = {
                k: v.to(device=device, dtype=model_dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                emb = model(**inputs).embeddings
                emb = F.normalize(emb.float(), dim=-1)
            embeddings_list.append(emb.squeeze(0).cpu().numpy())

        if device == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    finally:
        _free_vram(model, extractor)

    emb_matrix = np.vstack(embeddings_list)
    speaker_labels = _cluster_embeddings(emb_matrix)

    speaker_audio: dict[str, list[np.ndarray]] = {}
    speaker_counts: dict[str, int] = {}
    for seg, label, audio_slice in zip(segments, speaker_labels, segment_slices):
        # Contract: diarization only updates 'speaker'; never touch start/end/text.
        seg["speaker"] = label
        speaker_audio.setdefault(label, []).append(audio_slice)
        speaker_counts[label] = speaker_counts.get(label, 0) + 1

    speakers_meta: dict[str, dict[str, Any]] = {}
    for label, chunks in sorted(speaker_audio.items()):
        combined = np.concatenate(chunks)
        median_f0 = estimate_pitch_hz(combined, sample_rate=sr)
        if median_f0 is not None and median_f0 >= config.PITCH_FEMALE_THRESHOLD_HZ:
            gender = "female"
        else:
            gender = "male"
        speakers_meta[label] = {
            "gender": gender,
            "median_f0_hz": round(median_f0, 1) if median_f0 is not None else None,
            "segment_count": speaker_counts[label],
        }

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    target_speakers.write_text(
        json.dumps(speakers_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    audio_duration = len(samples) / sr if sr > 0 else 0.0
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    log.info(
        "[diarization] %d segments -> %d speaker(s) in %.2fs (RTF=%.3f, peak_vram=%.0f MB): %s",
        len(segments),
        len(speakers_meta),
        elapsed,
        rtf,
        peak_vram_mb,
        speakers_meta,
    )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Diarize speakers and estimate pitch/gender.")
    parser.add_argument("wav", type=Path, help="Input 16 kHz mono vocal WAV")
    parser.add_argument("segments", type=Path, help="Input segments.json path")
    parser.add_argument("--out", type=Path, default=None, help="Optional output segments.json path")
    parser.add_argument("--speakers-out", type=Path, default=None, help="Optional speakers.json path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    segments = diarize_segments(
        args.wav,
        args.segments,
        out_json=args.out,
        speakers_json=args.speakers_out,
    )
    target = args.out or args.segments
    print(f"Updated speaker labels for {len(segments)} segments in: {target}")


if __name__ == "__main__":
    main()
