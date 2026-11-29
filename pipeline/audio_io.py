"""Audio I/O stage: extract uncompressed WAVs from video and mux final audio back.

Why two WAV files: speech models (Whisper, VAD, diarization) expect 16 kHz mono
PCM, while cinema mixing and final AAC output stay at 48 kHz stereo to preserve
full bandwidth. We write uncompressed WAV between stages so repeated processing
never accumulates lossy compression artifacts.

Why the 5.1 shortcut: in 6-channel surround tracks, spoken dialogue is panned
almost exclusively to the Center channel (c2), while music and SFX live on the
front, LFE, and surround channels. Extracting c2 skips heavy neural separation.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioInfo:
    """Basic audio stream metadata probed from a media file."""

    duration: float
    sample_rate: int
    channels: int
    codec_name: str


@dataclass(frozen=True)
class ExtractedAudio:
    """Paths to the uncompressed intermediate WAV files for one clip."""

    wav_16k: Path
    wav_48k: Path
    info: AudioInfo
    vocals_wav: Path | None = None
    no_vocals_wav: Path | None = None


def _run_ffmpeg(cmd: list[str], stage_label: str, source_path: Path) -> subprocess.CompletedProcess[str]:
    """Run an ffmpeg/ffprobe command without shell=True, surfacing stderr loudly on error."""
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(
            f"[audio_io:{stage_label}] command failed for '{source_path}': {stderr}"
        ) from exc


def probe_audio(media_path: Path) -> AudioInfo:
    """Inspect the first audio stream and container duration using ffprobe."""
    if not media_path.exists():
        raise FileNotFoundError(f"[audio_io] media file not found: {media_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    res = _run_ffmpeg(cmd, "probe", media_path)
    data = json.loads(res.stdout)

    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"[audio_io] no audio stream found in '{media_path}'")

    stream = streams[0]
    duration_raw = (data.get("format") or {}).get("duration")
    if duration_raw is None:
        raise RuntimeError(f"[audio_io] could not read duration for '{media_path}'")

    return AudioInfo(
        duration=float(duration_raw),
        sample_rate=int(stream["sample_rate"]),
        channels=int(stream["channels"]),
        codec_name=str(stream.get("codec_name", "unknown")),
    )


def _extract_wav(
    media_path: Path,
    out_wav: Path,
    sample_rate: int,
    channels: int,
    audio_filter: str | None = None,
) -> Path:
    """Decode audio from media_path into a PCM 16-bit WAV at target rate and channels."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
    ]
    if audio_filter:
        cmd.extend(["-af", audio_filter])
    cmd.extend(
        [
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(out_wav),
        ]
    )
    _run_ffmpeg(cmd, f"extract_{sample_rate}hz", media_path)
    return out_wav


def to_asr_wav(src_audio: Path, dst_16k: Path) -> Path:
    """Downsample any audio file to 16 kHz mono PCM 16-bit WAV for ASR/VAD."""
    if not src_audio.exists():
        raise FileNotFoundError(f"[audio_io] source audio not found: {src_audio}")
    return _extract_wav(src_audio, dst_16k, config.ASR_SAMPLE_RATE, 1)


def _extract_51_surround_stems(media_path: Path, target_dir: Path) -> tuple[Path | None, Path | None]:
    """Use SMPTE 5.1 channel positions (c0..c5) so both 5.1 and 5.1(side) layouts work."""
    vocals_wav = target_dir / "vocals.wav"
    no_vocals_wav = target_dir / "no_vocals.wav"

    # c2 = Center (FC) dialogue; c0/c1 = FL/FR, c3 = LFE, c4/c5 = BL/BR or SL/SR.
    _extract_wav(media_path, vocals_wav, config.MIX_SAMPLE_RATE, 1, audio_filter="pan=mono|c0=c2")
    _extract_wav(
        media_path,
        no_vocals_wav,
        config.MIX_SAMPLE_RATE,
        config.MIX_CHANNELS,
        audio_filter="pan=stereo|c0=0.55*c0+0.30*c4+0.15*c3|c1=0.55*c1+0.30*c5+0.15*c3",
    )

    samples, _ = sf.read(vocals_wav, dtype="float32")
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-4:
        log.warning(
            "[audio_io] 5.1 Center channel (c2) is silent in '%s'; falling back to full mix for separation",
            media_path.name,
        )
        vocals_wav.unlink(missing_ok=True)
        no_vocals_wav.unlink(missing_ok=True)
        return None, None

    log.info("[audio_io] 5.1 surround shortcut extracted Center dialogue & M&E stems for %s", media_path.name)
    return vocals_wav, no_vocals_wav


def extract_audio(video_path: Path, out_dir: Path | None = None) -> ExtractedAudio:
    """Extract 16 kHz mono WAV (for ASR) and 48 kHz stereo WAV (plus 5.1 stems when 6 ch)."""
    if not video_path.exists():
        raise FileNotFoundError(f"[audio_io] input video not found: {video_path}")

    t0 = time.perf_counter()
    info = probe_audio(video_path)
    target_dir = out_dir if out_dir is not None else config.clip_output_dir(video_path)

    wav_48k = _extract_wav(
        video_path,
        target_dir / "audio_48k.wav",
        config.MIX_SAMPLE_RATE,
        config.MIX_CHANNELS,
    )

    vocals_wav: Path | None = None
    no_vocals_wav: Path | None = None
    if info.channels == 6:
        vocals_wav, no_vocals_wav = _extract_51_surround_stems(video_path, target_dir)

    if vocals_wav is not None:
        wav_16k = to_asr_wav(vocals_wav, target_dir / "audio_16k.wav")
    else:
        wav_16k = to_asr_wav(video_path, target_dir / "audio_16k.wav")

    elapsed = time.perf_counter() - t0
    rtf = elapsed / info.duration if info.duration > 0 else 0.0
    log.info(
        "[audio_io] extracted %d-ch audio from %s (%.2fs) in %.2fs, RTF=%.3f",
        info.channels,
        video_path.name,
        info.duration,
        elapsed,
        rtf,
    )
    return ExtractedAudio(
        wav_16k=wav_16k,
        wav_48k=wav_48k,
        info=info,
        vocals_wav=vocals_wav,
        no_vocals_wav=no_vocals_wav,
    )


def mux_audio_into_video(video_path: Path, audio_wav: Path, out_mp4: Path) -> Path:
    """Replace the video's audio track with audio_wav, copying video frames untouched."""
    if not video_path.exists():
        raise FileNotFoundError(f"[audio_io] input video not found: {video_path}")
    if not audio_wav.exists():
        raise FileNotFoundError(f"[audio_io] input audio not found: {audio_wav}")

    t0 = time.perf_counter()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-ar",
        str(config.MIX_SAMPLE_RATE),
        "-ac",
        str(config.MIX_CHANNELS),
        "-b:a",
        "192k",
        "-shortest",
        str(out_mp4),
    ]
    _run_ffmpeg(cmd, "mux", video_path)
    elapsed = time.perf_counter() - t0
    log.info("[audio_io] muxed %s -> %s in %.2fs", audio_wav.name, out_mp4, elapsed)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 16 kHz / 48 kHz WAVs or mux audio.")
    parser.add_argument("video", type=Path, help="Input video file (.mp4/.mkv/.mov)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument(
        "--mux",
        type=Path,
        default=None,
        help="Optional WAV file to mux back into a dubbed MP4",
    )
    parser.add_argument("--out-mp4", type=Path, default=None, help="Target MP4 path when using --mux")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.mux is not None:
        out_mp4 = args.out_mp4 or (config.clip_output_dir(args.video) / f"{args.video.stem}_muxed.mp4")
        result = mux_audio_into_video(args.video, args.mux, out_mp4)
        print(f"Muxed video written to: {result}")
    else:
        extracted = extract_audio(args.video, args.out_dir)
        print(f"16 kHz mono  : {extracted.wav_16k} ({extracted.info.channels} ch source)")
        print(f"48 kHz stereo: {extracted.wav_48k}")
        if extracted.vocals_wav is not None:
            print(f"5.1 vocals   : {extracted.vocals_wav}")
            print(f"5.1 bg (M&E) : {extracted.no_vocals_wav}")


if __name__ == "__main__":
    main()
