"""Phase 4 RTF & latency profiler across every stage of the dubbing pipeline.

Measures per-stage processing time, latency (ms), Real-Time Factor
(RTF = processing_s / audio_s), and CUDA peak VRAM on real sample clips, then
flags bottlenecks > 0.5x real time to guide Phase 4 streaming & cloud GPU sizing.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pipeline import config
from pipeline.asr import transcribe
from pipeline.audio_io import extract_audio, mux_audio_into_video, to_asr_wav
from pipeline.diarization import diarize_segments
from pipeline.mixer import mix_segments
from pipeline.separation import separate_audio
from pipeline.translate import translate_segments
from pipeline.tts import synthesize_segments

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageMetric:
    """Timing, latency, RTF, VRAM, and bottleneck verdict for one stage."""

    stage: str
    elapsed_s: float
    latency_ms: float
    ms_per_item: float
    item_count: int
    rtf: float
    peak_vram_mb: float
    vram_note: str
    verdict: str


def classify_bottleneck(
    stage_name: str,
    rtf: float,
    threshold: float = config.RTF_BOTTLENECK_THRESHOLD,
) -> str:
    """Classify whether a stage meets real-time streaming headroom (<= threshold)."""
    if rtf <= threshold:
        return f"OK (<= {threshold:.2f}x)"
    if stage_name == "tts":
        return f"BOTTLENECK (> {threshold:.2f}x): network/API bound -> concurrent requests or fast streaming TTS"
    if stage_name == "asr":
        return f"BOTTLENECK (> {threshold:.2f}x): GPU/VAD bound -> smaller chunk/streaming ASR or cloud GPU (L4/4090)"
    return f"BOTTLENECK (> {threshold:.2f}x): GPU heavy -> needs cloud GPU (Nvidia L4 / RTX 4090)"


def _cuda_reset_and_read(reset: bool) -> tuple[float, float]:
    """Reset or read PyTorch CUDA peak and currently allocated VRAM in MB."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0.0
        if reset:
            torch.cuda.reset_peak_memory_stats()
            return 0.0, torch.cuda.memory_allocated() / (1024 ** 2)
        return (
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            torch.cuda.memory_allocated() / (1024 ** 2),
        )
    except ImportError:
        return 0.0, 0.0


def _measure_stage(
    stage_name: str,
    fn: Callable[[], Any],
    audio_duration: float,
    item_count_fn: Callable[[Any], int] | None = None,
    vram_note: str = "CPU",
    track_cuda_peak: bool = False,
) -> tuple[Any, StageMetric]:
    """Run one stage callable, timing execution and capturing PyTorch peak VRAM."""
    if track_cuda_peak:
        _cuda_reset_and_read(reset=True)

    t0 = time.perf_counter()
    result = fn()
    elapsed_s = time.perf_counter() - t0

    peak_vram_mb = 0.0
    if track_cuda_peak:
        peak_vram_mb, leftover_mb = _cuda_reset_and_read(reset=False)
        if leftover_mb > 32.0:
            log.warning("[profile_rtf] %s left %.1f MB VRAM allocated after stage exit", stage_name, leftover_mb)

    items = max(item_count_fn(result), 1) if item_count_fn is not None else 1
    latency_ms = elapsed_s * 1000.0
    rtf = elapsed_s / audio_duration if audio_duration > 0 else 0.0
    metric = StageMetric(
        stage=stage_name,
        elapsed_s=round(elapsed_s, 3),
        latency_ms=round(latency_ms, 1),
        ms_per_item=round(latency_ms / items, 1),
        item_count=items,
        rtf=round(rtf, 3),
        peak_vram_mb=round(peak_vram_mb, 1),
        vram_note=vram_note,
        verdict=classify_bottleneck(stage_name, rtf),
    )
    return result, metric


def profile_clip(
    video_path: Path,
    out_dir: Path | None = None,
    translation_backend: str | None = None,
    separate: bool = True,
    diarize: bool = True,
) -> dict[str, Any]:
    """Run and time all stages on one video clip, returning a structured profile dict."""
    if not video_path.exists():
        raise FileNotFoundError(f"[profile_rtf] input video not found: {video_path}")

    clip_dir = out_dir if out_dir is not None else (config.clip_output_dir(video_path) / "profile")
    clip_dir.mkdir(parents=True, exist_ok=True)
    segments_json = clip_dir / "segments.json"
    tts_dir = clip_dir / "tts"
    mixed_wav = clip_dir / "mixed_48k.wav"
    final_mp4 = clip_dir / f"{video_path.stem}_profiled.mp4"
    active_backend = translation_backend or config.TRANSLATION_BACKEND

    metrics: list[StageMetric] = []

    # Step 1: extract audio first so we have exact clip duration for RTF denominators.
    t0 = time.perf_counter()
    extracted = extract_audio(video_path, out_dir=clip_dir)
    audio_io_s = time.perf_counter() - t0
    audio_duration = float(extracted.info.duration)
    if audio_duration <= 0:
        raise ValueError(f"[profile_rtf] invalid non-positive duration ({audio_duration}s) for '{video_path}'")

    audio_io_rtf = audio_io_s / audio_duration
    metrics.append(
        StageMetric(
            stage="audio_io",
            elapsed_s=round(audio_io_s, 3),
            latency_ms=round(audio_io_s * 1000.0, 1),
            ms_per_item=round(audio_io_s * 1000.0, 1),
            item_count=1,
            rtf=round(audio_io_rtf, 3),
            peak_vram_mb=0.0,
            vram_note="CPU (ffmpeg)",
            verdict=classify_bottleneck("audio_io", audio_io_rtf),
        )
    )

    bg_wav: Path | None = None
    if extracted.vocals_wav is not None:
        asr_input_wav = extracted.wav_16k
        bg_wav = extracted.no_vocals_wav
        metrics.append(
            StageMetric(
                stage="separation",
                elapsed_s=0.0,
                latency_ms=0.0,
                ms_per_item=0.0,
                item_count=1,
                rtf=0.0,
                peak_vram_mb=0.0,
                vram_note="5.1 center shortcut",
                verdict=classify_bottleneck("separation", 0.0),
            )
        )
    elif separate:
        def _run_sep() -> Path:
            stems = separate_audio(extracted.wav_48k, out_dir=clip_dir)
            nonlocal bg_wav
            bg_wav = stems.no_vocals_wav
            return to_asr_wav(stems.vocals_wav, clip_dir / "vocals_16k.wav")

        asr_input_wav, sep_metric = _measure_stage(
            "separation",
            _run_sep,
            audio_duration,
            vram_note="PyTorch CUDA (htdemucs)",
            track_cuda_peak=True,
        )
        metrics.append(sep_metric)
    else:
        asr_input_wav = extracted.wav_16k

    segments, asr_metric = _measure_stage(
        "asr",
        lambda: transcribe(asr_input_wav, segments_json),
        audio_duration,
        item_count_fn=lambda segs: len(segs),
        vram_note="CTranslate2 CUDA (external)",
        track_cuda_peak=False,
    )
    metrics.append(asr_metric)
    if not segments:
        raise RuntimeError(f"[profile_rtf] ASR produced 0 speech segments for '{video_path}'")

    if diarize:
        _, diar_metric = _measure_stage(
            "diarization",
            lambda: diarize_segments(asr_input_wav, segments_json),
            audio_duration,
            item_count_fn=lambda segs: len(segs),
            vram_note="PyTorch CUDA (WavLM)",
            track_cuda_peak=True,
        )
        metrics.append(diar_metric)

    _, mt_metric = _measure_stage(
        "translate",
        lambda: translate_segments(segments_json, backend=active_backend),
        audio_duration,
        item_count_fn=lambda segs: len(segs),
        vram_note=f"PyTorch CUDA ({active_backend})",
        track_cuda_peak=True,
    )
    metrics.append(mt_metric)

    _, tts_metric = _measure_stage(
        "tts",
        lambda: synthesize_segments(segments_json, tts_dir=tts_dir),
        audio_duration,
        item_count_fn=lambda segs: len(segs),
        vram_note="Cloud API (edge-tts)",
        track_cuda_peak=False,
    )
    metrics.append(tts_metric)

    _, mix_metric = _measure_stage(
        "mixer",
        lambda: mix_segments(segments_json, out_wav=mixed_wav, total_duration=audio_duration, bg_wav=bg_wav),
        audio_duration,
        item_count_fn=lambda _: len(segments),
        vram_note="CPU (numpy/ffmpeg)",
        track_cuda_peak=False,
    )
    metrics.append(mix_metric)

    _, mux_metric = _measure_stage(
        "mux",
        lambda: mux_audio_into_video(video_path, mixed_wav, final_mp4),
        audio_duration,
        vram_note="CPU (ffmpeg copy+aac)",
        track_cuda_peak=False,
    )
    metrics.append(mux_metric)

    total_elapsed_s = sum(m.elapsed_s for m in metrics)
    streaming_stages = [m for m in metrics if m.stage not in ("audio_io", "mux")]
    streaming_elapsed_s = sum(m.elapsed_s for m in streaming_stages)
    bottlenecks = [m.stage for m in metrics if m.rtf > config.RTF_BOTTLENECK_THRESHOLD]

    return {
        "clip": video_path.name,
        "video_path": str(video_path),
        "audio_duration_s": round(audio_duration, 2),
        "channels": extracted.info.channels,
        "segment_count": len(segments),
        "translation_backend": active_backend,
        "total_elapsed_s": round(total_elapsed_s, 2),
        "total_rtf": round(total_elapsed_s / audio_duration, 3),
        "streaming_core_elapsed_s": round(streaming_elapsed_s, 2),
        "streaming_core_rtf": round(streaming_elapsed_s / audio_duration, 3),
        "peak_torch_vram_mb": round(max((m.peak_vram_mb for m in metrics), default=0.0), 1),
        "sum_concurrent_torch_vram_mb": round(sum(m.peak_vram_mb for m in streaming_stages), 1),
        "bottlenecks": bottlenecks,
        "stages": [asdict(m) for m in metrics],
    }


def format_markdown_report(clip_reports: list[dict[str, Any]]) -> str:
    """Format multi-clip RTF, latency, VRAM, and cloud-GPU bottleneck analysis as Markdown."""
    lines = [
        "# Phase 4 RTF & Latency Profile",
        "",
        f"Threshold: stages with **RTF > {config.RTF_BOTTLENECK_THRESHOLD:.2f}** exceed streaming comfort on RTX 3050 (4 GB VRAM).",
        "",
    ]
    for rep in clip_reports:
        lines.extend(
            [
                f"## {rep['clip']} ({rep['audio_duration_s']:.2f}s, {rep['segment_count']} segments, backend=`{rep['translation_backend']}`)",
                "",
                "| Stage | Time (s) | Latency (ms) | ms / seg | RTF | Peak VRAM | Verdict |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for st in rep["stages"]:
            vram_str = f"{st['peak_vram_mb']:.0f} MB" if st["peak_vram_mb"] > 0 else st["vram_note"]
            lines.append(
                f"| {st['stage']} | {st['elapsed_s']:.2f} | {st['latency_ms']:.0f} | "
                f"{st['ms_per_item']:.0f} | {st['rtf']:.3f} | {vram_str} | {st['verdict']} |"
            )
        lines.extend(
            [
                "",
                f"- **Streaming core (`separation -> mixer`):** `{rep['streaming_core_elapsed_s']:.2f}s` (`RTF={rep['streaming_core_rtf']:.3f}`)",
                f"- **Full offline (`audio_io -> mux`):** `{rep['total_elapsed_s']:.2f}s` (`RTF={rep['total_rtf']:.3f}`)",
                f"- **Peak single-stage PyTorch VRAM:** `{rep['peak_torch_vram_mb']:.0f} MB` "
                f"(naive concurrent sum without ASR/CTranslate2: `{rep['sum_concurrent_torch_vram_mb']:.0f} MB`)",
                f"- **Bottlenecks (> {config.RTF_BOTTLENECK_THRESHOLD:.2f}x):** {', '.join(rep['bottlenecks']) or 'none'}",
                "",
            ]
        )
    return "\n".join(lines)


def profile_clips(
    clips: list[Path],
    out_json: Path = config.OUTPUT_DIR / "profile_rtf.json",
    out_md: Path = config.OUTPUT_DIR / "profile_rtf.md",
    translation_backend: str | None = None,
    separate: bool = True,
    diarize: bool = True,
) -> dict[str, Any]:
    """Profile all requested clips and write JSON + Markdown reports."""
    reports = [
        profile_clip(
            clip,
            translation_backend=translation_backend,
            separate=separate,
            diarize=diarize,
        )
        for clip in clips
    ]
    markdown = format_markdown_report(reports)
    payload = {"threshold_rtf": config.RTF_BOTTLENECK_THRESHOLD, "clips": reports}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown, encoding="utf-8")
    log.info("[profile_rtf] wrote reports: %s, %s", out_json, out_md)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile RTF, latency (ms), and VRAM across pipeline stages.")
    parser.add_argument(
        "clips",
        nargs="*",
        type=Path,
        default=[
            config.SAMPLES_DIR / "clip2_movie_30s.mp4",
            config.SAMPLES_DIR / "clip3_dialogue_60s.mp4",
        ],
        help="Video clips to profile (default: clip2_movie_30s.mp4 and clip3_dialogue_60s.mp4)",
    )
    parser.add_argument("--out-json", type=Path, default=config.OUTPUT_DIR / "profile_rtf.json")
    parser.add_argument("--out-md", type=Path, default=config.OUTPUT_DIR / "profile_rtf.md")
    parser.add_argument("--translation-backend", choices=["llm", "nllb"], default=None)
    parser.add_argument("--no-separate", action="store_true")
    parser.add_argument("--no-diarize", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    payload = profile_clips(
        args.clips,
        out_json=args.out_json,
        out_md=args.out_md,
        translation_backend=args.translation_backend,
        separate=not args.no_separate,
        diarize=not args.no_diarize,
    )
    print(format_markdown_report(payload["clips"]))
    print(f"Saved JSON report: {args.out_json}")
    print(f"Saved Markdown   : {args.out_md}")


if __name__ == "__main__":
    main()
