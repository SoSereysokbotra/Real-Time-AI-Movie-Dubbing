"""Phase 3 benchmark: zero-shot Khmer voice cloning & voice design via VoxPocket-TTS-Khmer.

Evaluates muyleanging/VoxPocket-TTS-Khmer (via the public ZeroGPU Space API so we
measure real 44.1 kHz voice quality without polluting .venv or exhausting 4 GB VRAM)
against edge-tts on clip3_dialogue_60s.mp4.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import soundfile as sf

from pipeline import config
from pipeline.audio_io import mux_audio_into_video
from pipeline.mixer import mix_segments
from pipeline.tts import normalize_for_tts

log = logging.getLogger(__name__)

VOXPOCKET_REPO_ID = "muyleanging/VoxPocket-TTS-Khmer"
VOXPOCKET_SPACE_URL = "https://muyleanging-voxpocket-tts-demo.hf.space"
DESIGN_MALE_DESC = "A young man, clear and bright voice, speaking a little fast, excited and energetic"
DESIGN_FEMALE_DESC = "A young woman, clear and bright voice, cheerful tone"
MIN_REF_SECONDS = 2.0
MAX_REF_SECONDS = 8.0


@dataclass(frozen=True)
class ReferenceClip:
    """Reference audio slice + English transcript used for zero-shot voice cloning."""

    speaker_key: str
    wav_path: Path
    prompt_text: str
    duration: float


def select_reference_clips(
    segments: list[dict[str, Any]],
    speakers_meta: dict[str, dict[str, Any]],
    vocals_wav: Path,
    ref_dir: Path,
) -> dict[str, ReferenceClip]:
    """Extract one clean reference WAV slice from vocals.wav for each speaker/gender."""
    if not vocals_wav.exists():
        raise FileNotFoundError(f"[benchmark_cloning] vocals WAV not found: {vocals_wav}")

    samples, sr = sf.read(vocals_wav, dtype="float32")
    ref_dir.mkdir(parents=True, exist_ok=True)

    # Pick longest clean segment per speaker first, and longest >= MIN_REF_SECONDS per gender.
    best_by_speaker: dict[str, dict[str, Any]] = {}
    best_by_gender: dict[str, dict[str, Any]] = {}
    for seg in segments:
        text_en = str(seg.get("text_en", "")).strip()
        if not text_en:
            continue
        dur = max(float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)), 0.0)
        spk = str(seg.get("speaker", config.DEFAULT_SPEAKER))
        gender = str(speakers_meta.get(spk, {}).get("gender", "male"))

        prev_spk = best_by_speaker.get(spk)
        if prev_spk is None or dur > (float(prev_spk["end"]) - float(prev_spk["start"])):
            best_by_speaker[spk] = seg

        prev_gen = best_by_gender.get(gender)
        if prev_gen is None or dur > (float(prev_gen["end"]) - float(prev_gen["start"])):
            best_by_gender[gender] = seg

    def _write_slice(key: str, seg: dict[str, Any]) -> ReferenceClip:
        start = max(float(seg["start"]), 0.0)
        end = min(float(seg["end"]), start + MAX_REF_SECONDS, len(samples) / sr)
        slice_audio = samples[int(round(start * sr)) : int(round(end * sr))]
        out_path = ref_dir / f"ref_{key}.wav"
        sf.write(out_path, slice_audio, sr, subtype="PCM_16")
        return ReferenceClip(
            speaker_key=key,
            wav_path=out_path,
            prompt_text=str(seg["text_en"]).strip(),
            duration=len(slice_audio) / sr,
        )

    gender_clips: dict[str, ReferenceClip] = {
        gender: _write_slice(gender, seg) for gender, seg in best_by_gender.items()
    }

    refs: dict[str, ReferenceClip] = {}
    for spk, seg in best_by_speaker.items():
        dur = max(float(seg["end"]) - float(seg["start"]), 0.0)
        gender = str(speakers_meta.get(spk, {}).get("gender", "male"))
        if gender in gender_clips and (dur < MIN_REF_SECONDS or seg is best_by_gender.get(gender)):
            # Share the primary same-gender clip for short utterances or identical slices (1 upload).
            refs[spk] = gender_clips[gender]
        else:
            refs[spk] = _write_slice(spk, seg)
    return refs


def _decode_to_48k_mono(src_audio: Path, dst_wav: Path) -> float:
    """Convert VoxPocket 44.1 kHz audio to pipeline-standard 48 kHz mono PCM WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(config.MIX_SAMPLE_RATE),
        "-ac",
        "1",
        str(dst_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"[benchmark_cloning] ffmpeg decode failed: {exc.stderr}") from exc
    return float(sf.info(dst_wav).duration)


def _call_gradio_tts(
    client: httpx2.Client,
    space_url: str,
    endpoint: str,
    data: list[Any],
    out_raw_wav: Path,
) -> None:
    """Submit a Gradio v5 /gradio_api/call/<endpoint> job, read SSE result, and save WAV."""
    res = client.post(f"{space_url}/gradio_api/call/{endpoint}", json={"data": data})
    res.raise_for_status()
    event_id = res.json()["event_id"]

    audio_url: str | None = None
    last_error: str | None = None
    event_name = ""
    with client.stream("GET", f"{space_url}/gradio_api/call/{endpoint}/{event_id}") as ev:
        for line in ev.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                raw_data = line[5:].strip()
                if event_name == "error":
                    last_error = raw_data
                elif event_name == "complete":
                    parsed = json.loads(raw_data)
                    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                        audio_url = parsed[0].get("url") or (
                            f"{space_url}/gradio_api/file={parsed[0]['path']}"
                            if parsed[0].get("path")
                            else None
                        )

    if last_error is not None or not audio_url:
        raise RuntimeError(
            f"[benchmark_cloning] Space /{endpoint} failed (event={event_name}, error={last_error})"
        )

    dl = client.get(audio_url)
    dl.raise_for_status()
    out_raw_wav.parent.mkdir(parents=True, exist_ok=True)
    out_raw_wav.write_bytes(dl.content)


def _load_local_voxpocket():
    """Download root VoxPocket-TTS-Khmer weights only (3.4 GB) and load VoxCPM on CUDA."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    import torchaudio
    from huggingface_hub import snapshot_download
    from voxcpm.core import VoxCPM

    # torchaudio 2.11+ defaults to torchcodec which fails without shared FFmpeg DLLs on Windows.
    def _soundfile_load(uri: Any, *args: Any, **kwargs: Any):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)

    torchaudio.load = _soundfile_load

    if not torch.cuda.is_available():
        raise RuntimeError("[benchmark_cloning] CUDA is required for local VoxPocket benchmark")

    torch.cuda.reset_peak_memory_stats()
    try:
        local_dir = snapshot_download(
            VOXPOCKET_REPO_ID,
            ignore_patterns=["checkpoints/*", "images/*"],
            local_files_only=True,
        )
    except OSError:
        local_dir = snapshot_download(
            VOXPOCKET_REPO_ID,
            ignore_patterns=["checkpoints/*", "images/*"],
        )

    # Temporarily default to bfloat16 during __init__ so 0.89B weights do not spike Windows RAM in float32.
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return VoxCPM(
            voxcpm_model_path=local_dir,
            zipenhancer_model_path=None,
            enable_denoiser=False,
            optimize=False,
            device="cuda",
        )
    finally:
        torch.set_default_dtype(prev_dtype)


def _free_local_voxpocket(model: Any) -> float:
    """Record peak VRAM in MB and release VoxCPM cleanly from GPU memory."""
    import torch

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return peak_mb


def _synthesize_segment_local(
    model: Any,
    spoken: str,
    mode: str,
    gender: str,
    ref: ReferenceClip | None,
    raw_wav: Path,
) -> None:
    """Synthesize one segment via local VoxCPM at 44.1 kHz."""
    if mode == "clone":
        assert ref is not None
        wav = model.generate(
            text=spoken,
            prompt_wav_path=str(ref.wav_path),
            prompt_text=ref.prompt_text,
            cfg_value=2.0,
            inference_timesteps=10,
            normalize=False,
            denoise=False,
        )
    elif mode == "design":
        desc = DESIGN_FEMALE_DESC if gender == "female" else DESIGN_MALE_DESC
        wav = model.generate(
            text=f"({desc}){spoken}",
            cfg_value=2.0,
            inference_timesteps=10,
            normalize=False,
            denoise=False,
        )
    else:
        raise ValueError(f"[benchmark_cloning] unsupported mode '{mode}' (expected 'clone' or 'design')")

    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 44100))
    raw_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(raw_wav, wav, sr, subtype="PCM_16")


def run_benchmark(
    clip_dir: Path,
    video_path: Path,
    mode: str = "clone",
    runtime: str = "local",
    space_url: str = VOXPOCKET_SPACE_URL,
) -> dict[str, Any]:
    """Generate dubbed clip3 MP4 via VoxPocket-TTS-Khmer ('clone' or 'design') and return stats."""
    if mode not in ("clone", "design"):
        raise ValueError(f"[benchmark_cloning] unsupported mode '{mode}' (expected 'clone' or 'design')")
    if runtime not in ("local", "space"):
        raise ValueError(f"[benchmark_cloning] unsupported runtime '{runtime}' (expected 'local' or 'space')")

    segments_json = clip_dir / "segments.json"
    speakers_json = clip_dir / "speakers.json"
    vocals_wav = clip_dir / "vocals.wav"
    no_vocals_wav = clip_dir / "no_vocals.wav"

    segments: list[dict[str, Any]] = json.loads(segments_json.read_text(encoding="utf-8"))
    speakers_meta: dict[str, dict[str, Any]] = (
        json.loads(speakers_json.read_text(encoding="utf-8")) if speakers_json.exists() else {}
    )
    glossary_terms, _ = config.load_glossary(clip_name=clip_dir.name)

    bench_dir = clip_dir / "cloning_benchmark" / mode
    tts_dir = bench_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    bench_segments_json = bench_dir / f"segments_{mode}.json"
    mixed_wav = bench_dir / f"mixed_{mode}_48k.wav"
    out_mp4 = clip_dir / f"{video_path.stem}_voxpocket_{mode}.mp4"

    refs = select_reference_clips(segments, speakers_meta, vocals_wav, bench_dir / "refs") if mode == "clone" else {}

    t0 = time.perf_counter()
    synthesized_count = 0
    peak_vram_mb = 0.0
    repo_root = config.REPO_ROOT.resolve()
    bench_resolved = bench_dir.resolve()

    if runtime == "local":
        model = _load_local_voxpocket()
        try:
            for idx, seg in enumerate(segments):
                seg_id = int(seg.get("id", idx))
                raw_km = str(seg.get("text_km", "")).strip()
                spoken = normalize_for_tts(raw_km, glossary=glossary_terms) if raw_km else ""
                if not spoken:
                    seg["tts_audio_path"] = ""
                    seg["tts_duration"] = 0.0
                    continue

                spk = str(seg.get("speaker", config.DEFAULT_SPEAKER))
                gender = str(speakers_meta.get(spk, {}).get("gender", "male"))
                raw_wav = tts_dir / f"seg_{seg_id:03d}_raw.wav"
                out_wav = tts_dir / f"seg_{seg_id:03d}.wav"
                _synthesize_segment_local(model, spoken, mode, gender, refs.get(spk), raw_wav)
                dur = _decode_to_48k_mono(raw_wav, out_wav)
                raw_wav.unlink(missing_ok=True)
                resolved_wav = out_wav.resolve()
                seg["tts_audio_path"] = (
                    resolved_wav.relative_to(repo_root).as_posix()
                    if resolved_wav.is_relative_to(repo_root)
                    else resolved_wav.relative_to(bench_resolved).as_posix()
                )
                seg["tts_duration"] = round(dur, 3)
                synthesized_count += 1
        finally:
            peak_vram_mb = _free_local_voxpocket(model)
    else:
        with httpx2.Client(timeout=120, follow_redirects=True) as client:
            uploaded_paths: dict[Path, str] = {}
            if mode == "clone":
                for ref in refs.values():
                    if ref.wav_path in uploaded_paths:
                        continue
                    with open(ref.wav_path, "rb") as f:
                        up = client.post(
                            f"{space_url}/gradio_api/upload",
                            files={"files": (ref.wav_path.name, f, "audio/wav")},
                        )
                    up.raise_for_status()
                    uploaded_paths[ref.wav_path] = up.json()[0]

            for idx, seg in enumerate(segments):
                seg_id = int(seg.get("id", idx))
                raw_km = str(seg.get("text_km", "")).strip()
                spoken = normalize_for_tts(raw_km, glossary=glossary_terms) if raw_km else ""
                if not spoken:
                    seg["tts_audio_path"] = ""
                    seg["tts_duration"] = 0.0
                    continue

                spk = str(seg.get("speaker", config.DEFAULT_SPEAKER))
                gender = str(speakers_meta.get(spk, {}).get("gender", "male"))
                raw_wav = tts_dir / f"seg_{seg_id:03d}_raw.wav"
                out_wav = tts_dir / f"seg_{seg_id:03d}.wav"

                if mode == "clone":
                    ref = refs[spk]
                    payload = [
                        spoken,
                        "None (plain)",
                        {"path": uploaded_paths[ref.wav_path], "meta": {"_type": "gradio.FileData"}},
                        ref.prompt_text,
                        2.0,
                        10,
                        0,
                    ]
                    _call_gradio_tts(client, space_url, "clone", payload, raw_wav)
                else:
                    desc = DESIGN_FEMALE_DESC if gender == "female" else DESIGN_MALE_DESC
                    _call_gradio_tts(client, space_url, "design", [spoken, desc, 2.0, 10, 0], raw_wav)

                dur = _decode_to_48k_mono(raw_wav, out_wav)
                raw_wav.unlink(missing_ok=True)
                resolved_wav = out_wav.resolve()
                seg["tts_audio_path"] = (
                    resolved_wav.relative_to(repo_root).as_posix()
                    if resolved_wav.is_relative_to(repo_root)
                    else resolved_wav.relative_to(bench_resolved).as_posix()
                )
                seg["tts_duration"] = round(dur, 3)
                synthesized_count += 1

    tts_elapsed = time.perf_counter() - t0
    bench_segments_json.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")

    total_dur = float(sf.info(vocals_wav).duration)
    mix_segments(
        bench_segments_json,
        out_wav=mixed_wav,
        total_duration=total_dur,
        bg_wav=no_vocals_wav if no_vocals_wav.exists() else None,
    )
    mux_audio_into_video(video_path, mixed_wav, out_mp4)

    rtf = tts_elapsed / total_dur if total_dur > 0 else 0.0
    stats = {
        "mode": mode,
        "runtime": runtime,
        "segments": synthesized_count,
        "tts_elapsed_s": round(tts_elapsed, 2),
        "tts_rtf": round(rtf, 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "out_mp4": str(out_mp4),
    }
    log.info("[benchmark_cloning] %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VoxPocket-TTS-Khmer on clip3.")
    parser.add_argument("--clip-dir", type=Path, default=Path("output/clip3_dialogue_60s"))
    parser.add_argument("--video", type=Path, default=Path("data/samples/clip3_dialogue_60s.mp4"))
    parser.add_argument("--mode", choices=["clone", "design", "both"], default="both")
    parser.add_argument("--runtime", choices=["local", "space"], default="local")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    modes = ["clone", "design"] if args.mode == "both" else [args.mode]
    for mode in modes:
        stats = run_benchmark(args.clip_dir, args.video, mode=mode, runtime=args.runtime)
        print(
            f"[{mode}:{args.runtime}] {stats['segments']} segments in {stats['tts_elapsed_s']}s "
            f"(RTF={stats['tts_rtf']}, peak_vram={stats['peak_vram_mb']} MB) -> {stats['out_mp4']}"
        )


if __name__ == "__main__":
    main()
