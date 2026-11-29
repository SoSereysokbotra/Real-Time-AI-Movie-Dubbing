"""End-to-end offline English-to-Khmer dubbing runner (Phases 1-3).

Chains the isolated pipeline stages via files on disk (audio WAVs +
segments.json) and loads only one GPU model per stage to stay within 4 GB VRAM.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from pipeline import config
from pipeline.asr import transcribe
from pipeline.audio_io import extract_audio, mux_audio_into_video, to_asr_wav
from pipeline.diarization import diarize_segments
from pipeline.mixer import mix_segments
from pipeline.separation import separate_audio
from pipeline.translate import translate_segments
from pipeline.tts import synthesize_segments


def dub_video(
    video_path: Path,
    out_dir: Path | None = None,
    out_mp4: Path | None = None,
    voice: str | None = None,
    separate: bool = True,
    diarize: bool = True,
    translation_backend: str | None = None,
    glossary_path: Path | None = None,
) -> Path:
    """Run the full offline dubbing pipeline on video_path and return the dubbed MP4 path."""
    if not video_path.exists():
        raise FileNotFoundError(f"[run_offline_dub] input video not found: {video_path}")

    t_total = time.perf_counter()
    clip_dir = out_dir if out_dir is not None else config.clip_output_dir(video_path)
    clip_dir.mkdir(parents=True, exist_ok=True)

    segments_json = clip_dir / "segments.json"
    tts_dir = clip_dir / "tts"
    mixed_wav = clip_dir / "mixed_48k.wav"
    final_mp4 = out_mp4 if out_mp4 is not None else (clip_dir / f"{video_path.stem}_khmer.mp4")

    print(f"Starting offline Khmer dub for: {video_path}")
    print(f"Output directory: {clip_dir}")

    print("[1/8] Extracting audio...")
    extracted = extract_audio(video_path, out_dir=clip_dir)

    print("[2/8] Preparing vocal track for ASR...")
    bg_wav: Path | None = None
    if extracted.vocals_wav is not None:
        print("      Using 5.1 Center channel shortcut (skipping Demucs).")
        asr_input_wav = extracted.wav_16k
        bg_wav = extracted.no_vocals_wav
    elif separate:
        stems = separate_audio(extracted.wav_48k, out_dir=clip_dir)
        asr_input_wav = to_asr_wav(stems.vocals_wav, clip_dir / "vocals_16k.wav")
        bg_wav = stems.no_vocals_wav
    else:
        asr_input_wav = extracted.wav_16k

    print("[3/8] Transcribing English speech (faster-whisper)...")
    segments = transcribe(asr_input_wav, segments_json)
    if not segments:
        raise RuntimeError(f"[run_offline_dub] ASR produced 0 speech segments for '{video_path}'")

    print("[4/8] Diarizing speakers & pitch (WavLM)...")
    if diarize:
        diarize_segments(asr_input_wav, segments_json)
    else:
        print("      Skipping speaker diarization (--no-diarize).")

    active_backend = translation_backend or config.TRANSLATION_BACKEND
    print(f"[5/8] Translating English -> Khmer ({active_backend})...")
    trans_kwargs: dict[str, object] = {}
    if translation_backend is not None:
        trans_kwargs["backend"] = translation_backend
    if glossary_path is not None:
        trans_kwargs["glossary_path"] = glossary_path
    translate_segments(segments_json, **trans_kwargs)

    print("[6/8] Synthesizing Khmer speech (edge-tts)...")
    tts_kwargs: dict[str, object] = {"tts_dir": tts_dir, "voice": voice}
    if glossary_path is not None:
        tts_kwargs["glossary_path"] = glossary_path
    synthesize_segments(segments_json, **tts_kwargs)

    print("[7/8] Time-fitting & mixing 48 kHz timeline...")
    mix_segments(
        segments_json,
        out_wav=mixed_wav,
        total_duration=extracted.info.duration,
        bg_wav=bg_wav,
    )

    print("[8/8] Muxing Khmer audio into MP4...")
    result = mux_audio_into_video(video_path, mixed_wav, final_mp4)

    elapsed = time.perf_counter() - t_total
    rtf = elapsed / extracted.info.duration if extracted.info.duration > 0 else 0.0
    print(f"Done in {elapsed:.2f}s (overall RTF={rtf:.3f}) -> {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full offline English -> Khmer video dubbing.")
    parser.add_argument("video", type=Path, help="Input video file (e.g. data/samples/clip2_movie_30s.mp4)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output clip folder (default: output/<clip>)")
    parser.add_argument("--out-mp4", type=Path, default=None, help="Final dubbed MP4 path")
    parser.add_argument("--voice", default=None, help="Optional edge-tts voice override")
    parser.add_argument(
        "--no-separate",
        action="store_true",
        help="Skip Demucs separation for clean single-speaker speech clips",
    )
    parser.add_argument(
        "--no-diarize",
        action="store_true",
        help="Skip speaker diarization and use the default single voice",
    )
    parser.add_argument(
        "--translation-backend",
        choices=["llm", "nllb"],
        default=None,
        help="Translation backend override (default from config.TRANSLATION_BACKEND)",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        default=None,
        help="Optional glossary JSON path (default: data/glossaries/<clip>.json if present)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dub_video(
        args.video,
        out_dir=args.out_dir,
        out_mp4=args.out_mp4,
        voice=args.voice,
        separate=not args.no_separate,
        diarize=not args.no_diarize,
        translation_backend=args.translation_backend,
        glossary_path=args.glossary,
    )


if __name__ == "__main__":
    main()
