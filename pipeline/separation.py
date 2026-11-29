"""Audio separation stage: split stereo movie audio into vocals and background M&E.

Why Demucs + VRAM cleanup: stereo movies bake dialogue, music, and SFX
together. Separating vocals lets Whisper transcribe clean speech while keeping
the original music and sound effects intact for re-mixing. We free the Demucs
model right after so Whisper and translation have the full 4 GB GPU.
"""
from __future__ import annotations

import argparse
import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from pipeline import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeparatedStems:
    """Paths to the separated 48 kHz stereo stems."""

    vocals_wav: Path
    no_vocals_wav: Path


def _free_vram(separator: Any) -> None:
    """Release Demucs model from GPU memory."""
    del separator
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def separate_audio(wav_48k: Path, out_dir: Path | None = None) -> SeparatedStems:
    """Separate wav_48k into 48 kHz stereo vocals.wav and no_vocals.wav (M&E)."""
    if not wav_48k.exists():
        raise FileNotFoundError(f"[separation] input audio not found: {wav_48k}")

    import torch
    from demucs.api import Separator
    from demucs.audio import convert_audio

    use_cuda = config.SEPARATION_DEVICE == "cuda" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if config.SEPARATION_DEVICE == "cuda" and not use_cuda:
        raise RuntimeError("[separation] CUDA requested in config, but torch.cuda.is_available() is False")

    t0 = time.perf_counter()
    audio_np, sr = sf.read(wav_48k, dtype="float32", always_2d=True)
    duration = len(audio_np) / sr if sr > 0 else 0.0
    # Demucs expects [channels, samples] float32 tensor.
    wav_tensor = torch.from_numpy(audio_np.T.copy())

    target_dir = out_dir if out_dir is not None else wav_48k.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    vocals_wav = target_dir / "vocals.wav"
    no_vocals_wav = target_dir / "no_vocals.wav"

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    separator = Separator(
        model=config.SEPARATION_MODEL,
        device=device,
        shifts=config.SEPARATION_SHIFTS,
        split=True,
        progress=False,
    )
    peak_vram_mb = 0.0
    try:
        model_sr = int(separator.samplerate)
        with torch.inference_mode():
            _, stems = separator.separate_tensor(wav_tensor, sr=sr)

        if "vocals" not in stems:
            raise RuntimeError(f"[separation] model '{config.SEPARATION_MODEL}' returned no 'vocals' stem")

        vocals_tensor = stems["vocals"].detach().cpu()
        other_stems = [t.detach().cpu() for name, t in stems.items() if name != "vocals"]
        if not other_stems:
            no_vocals_tensor = torch.zeros_like(vocals_tensor)
        else:
            no_vocals_tensor = sum(other_stems[1:], other_stems[0].clone())

        if device == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    finally:
        _free_vram(separator)

    # Resample back from Demucs internal rate (44.1 kHz) to 48 kHz stereo PCM 16-bit WAV.
    vocals_48k = convert_audio(vocals_tensor, model_sr, config.MIX_SAMPLE_RATE, config.MIX_CHANNELS)
    no_vocals_48k = convert_audio(no_vocals_tensor, model_sr, config.MIX_SAMPLE_RATE, config.MIX_CHANNELS)

    sf.write(
        vocals_wav,
        np.clip(vocals_48k.numpy().T, -1.0, 1.0).astype(np.float32),
        config.MIX_SAMPLE_RATE,
        subtype="PCM_16",
    )
    sf.write(
        no_vocals_wav,
        np.clip(no_vocals_48k.numpy().T, -1.0, 1.0).astype(np.float32),
        config.MIX_SAMPLE_RATE,
        subtype="PCM_16",
    )

    elapsed = time.perf_counter() - t0
    rtf = elapsed / duration if duration > 0 else 0.0
    log.info(
        "[separation] %s (%.2fs) -> vocals & no_vocals in %.2fs (RTF=%.3f, peak_vram=%.0f MB)",
        wav_48k.name,
        duration,
        elapsed,
        rtf,
        peak_vram_mb,
    )
    return SeparatedStems(vocals_wav=vocals_wav, no_vocals_wav=no_vocals_wav)


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate stereo audio into vocals and background M&E.")
    parser.add_argument("wav", type=Path, help="Input 48 kHz WAV file")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: same as wav)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stems = separate_audio(args.wav, args.out_dir)
    print(f"Vocals   : {stems.vocals_wav}")
    print(f"No vocals: {stems.no_vocals_wav}")


if __name__ == "__main__":
    main()
