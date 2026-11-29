"""TTS stage: Khmer text_km in segments.json -> 48 kHz WAV clips per segment.

Why 48 kHz WAV on disk: edge-tts outputs 24 kHz MP3, so we decode right away to
uncompressed 48 kHz PCM 16-bit WAV matching the mixer sample rate and measure
the exact duration from disk. One asyncio event loop handles all segments.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import socket
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import soundfile as sf

from pipeline import config

log = logging.getLogger(__name__)

_KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_UNITS = ["សូន្យ", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_TENS = ["", "ដប់", "ម្ភៃ", "សាមសិប", "សែសិប", "ហាសិប", "ហុកសិប", "ចិតសិប", "ប៉ែតសិប", "កៅសិប"]
_STAGE_NOTE_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_EMOJI_RE = re.compile(r"[\U00010000-\U0010FFFF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_DOLLAR_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)")


def _int_to_khmer(n: int) -> str:
    """Convert a non-negative integer (< 1,000,000) into spoken Khmer words."""
    if n < 10:
        return _UNITS[n]
    if n < 20:
        return "ដប់" if n == 10 else f"ដប់{_UNITS[n - 10]}"
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]}{_UNITS[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = f"{_UNITS[hundreds]}រយ"
        return head if rem == 0 else f"{head}{_int_to_khmer(rem)}"
    if n < 10000:
        thousands, rem = divmod(n, 1000)
        head = f"{_UNITS[thousands]}ពាន់"
        return head if rem == 0 else f"{head}{_int_to_khmer(rem)}"
    if n < 1_000_000:
        ten_thousands, rem = divmod(n, 10000)
        head = f"{_int_to_khmer(ten_thousands)}ម៉ឺន"
        return head if rem == 0 else f"{head}{_int_to_khmer(rem)}"
    return "".join(_UNITS[int(ch)] for ch in str(n))


def _number_to_khmer(match: re.Match[str]) -> str:
    """Convert an integer or decimal token into spoken Khmer words."""
    raw = match.group(0)
    if "." not in raw:
        return _int_to_khmer(int(raw))
    whole_str, frac_str = raw.split(".", 1)
    whole_km = _int_to_khmer(int(whole_str))
    frac_km = "".join(_UNITS[int(ch)] for ch in frac_str)
    return f"{whole_km}ចុច{frac_km}"


def _apply_glossary(text: str, glossary: dict[str, str]) -> str:
    """Replace known English names/terms with Khmer spellings without partial-word matches."""
    if not glossary:
        return text
    lookup = {k.strip().lower(): v.strip() for k, v in glossary.items() if k.strip() and v.strip()}
    if not lookup:
        return text
    ordered = sorted(lookup.keys(), key=len, reverse=True)
    # Use ASCII-letter lookarounds so names glued directly to Khmer letters still match cleanly.
    pattern = re.compile(
        r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in ordered) + r")(?![A-Za-z])",
        flags=re.IGNORECASE,
    )
    return pattern.sub(lambda m: lookup[m.group(0).lower()], text)


def normalize_for_tts(text_km: str, glossary: dict[str, str] | None = None) -> str:
    """Clean and expand symbols/numbers/glossary terms right before TTS without mutating segments.json."""
    text = unicodedata.normalize("NFC", text_km).translate(_KHMER_DIGITS)
    text = _STAGE_NOTE_RE.sub(" ", text)
    text = _EMOJI_RE.sub("", text)
    # Move currency symbol after its amount ("$10" -> "10ដុល្លារ") before number expansion.
    text = _DOLLAR_RE.sub(r"\1ដុល្លារ", text)
    text = text.replace("$", "ដុល្លារ").replace("%", "ភាគរយ").replace("&", "និង")
    text = _NUMBER_RE.sub(_number_to_khmer, text)
    if glossary:
        text = _apply_glossary(text, glossary)
    text = re.sub(r"\s+", " ", text).strip()

    latin_tokens = _LATIN_WORD_RE.findall(text)
    if latin_tokens:
        log.warning("[tts] unknown Latin words left in Khmer text (add to glossary): %s", latin_tokens)
    return text


def _decode_to_48k_wav(src_audio: Path, dst_wav: Path) -> None:
    """Decode edge-tts MP3 stream to 48 kHz mono PCM 16-bit WAV via ffmpeg."""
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
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"[tts] ffmpeg failed decoding '{src_audio}': {stderr}") from exc


def _format_relative_path(path: Path, base_dir: Path) -> str:
    """Store relative POSIX path from repo root when possible, else from base_dir."""
    resolved = path.resolve()
    repo_root = config.REPO_ROOT.resolve()
    if resolved.is_relative_to(repo_root):
        return resolved.relative_to(repo_root).as_posix()
    return resolved.relative_to(base_dir.resolve()).as_posix()


def _load_speakers_meta(speakers_json: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional speakers.json pitch/gender metadata written by diarization."""
    if speakers_json is None or not speakers_json.exists():
        return {}
    data = json.loads(speakers_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"[tts] expected a JSON object in '{speakers_json}'")
    return data


def _base_voice_for_gender(gender: str | None) -> str:
    """Map a diarized gender label to a distinct Khmer neural TTS voice."""
    if gender == "female":
        return config.TTS_VOICE_FEMALE
    if gender == "male":
        return config.TTS_VOICE_MALE
    return config.TTS_DEFAULT_VOICE


def _speaker_offsets(count: int) -> list[tuple[str, str]]:
    """Return distinct (rate, pitch) pairs for speakers sharing one gender."""
    if count <= 1:
        return [(config.TTS_DEFAULT_RATE, config.TTS_DEFAULT_PITCH)]
    table = config.TTS_SAME_GENDER_OFFSETS
    if count == 2 and len(table) >= 3:
        # Spread two same-gender speakers to the lower and upper extremes.
        return [table[0], table[-1]]
    return [table[idx % len(table)] for idx in range(count)]


def resolve_speaker_voices(
    segments: list[dict[str, Any]],
    speakers_meta: dict[str, dict[str, Any]] | None = None,
    voice_override: str | None = None,
) -> dict[str, tuple[str, str, str]]:
    """Assign each speaker ID to (voice_name, rate, pitch) using pitch/gender metadata."""
    meta_by_speaker = speakers_meta or {}
    seen_speakers: list[str] = []
    for seg in segments:
        spk = str(seg.get("speaker", config.DEFAULT_SPEAKER))
        if spk not in seen_speakers:
            seen_speakers.append(spk)
    for spk in meta_by_speaker:
        if spk not in seen_speakers:
            seen_speakers.append(spk)

    if voice_override:
        return {
            spk: (voice_override, config.TTS_DEFAULT_RATE, config.TTS_DEFAULT_PITCH)
            for spk in seen_speakers
        }

    grouped: dict[str, list[str]] = {}
    for spk in seen_speakers:
        spk_meta = meta_by_speaker.get(spk, {})
        gender = spk_meta.get("gender") if isinstance(spk_meta, dict) else None
        base_voice = _base_voice_for_gender(gender)
        grouped.setdefault(base_voice, []).append(spk)

    voice_map: dict[str, tuple[str, str, str]] = {}
    for base_voice, group in grouped.items():
        # Order deeper voices lower and brighter voices higher so offsets match real pitch.
        group_sorted = sorted(
            group,
            key=lambda s: (
                not isinstance(meta_by_speaker.get(s), dict)
                or meta_by_speaker[s].get("median_f0_hz") is None,
                float(
                    meta_by_speaker[s].get("median_f0_hz") or 0.0
                    if isinstance(meta_by_speaker.get(s), dict)
                    else 0.0
                ),
                s,
            ),
        )
        for spk, (rate, pitch) in zip(group_sorted, _speaker_offsets(len(group_sorted))):
            voice_map[spk] = (base_voice, rate, pitch)
    return voice_map


async def _synthesize_one(
    sem: asyncio.Semaphore,
    seg_id: int,
    spoken_text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_wav: Path,
    max_attempts: int = 5,
) -> tuple[Path, float]:
    """Synthesize one segment via edge-tts, convert to 48 kHz WAV, and return duration."""
    import aiohttp
    import edge_tts

    no_audio_cls = getattr(getattr(edge_tts, "exceptions", None), "NoAudioReceived", None)
    retryable: tuple[type[BaseException], ...] = (aiohttp.ClientError, asyncio.TimeoutError)
    if isinstance(no_audio_cls, type) and issubclass(no_audio_cls, BaseException):
        retryable = retryable + (no_audio_cls,)

    tmp_mp3 = out_wav.with_suffix(".mp3")
    last_exc: BaseException | None = None
    attempt_text = spoken_text

    for attempt in range(1, max_attempts + 1):
        # Create a fresh IPv4 connector per call because edge-tts closes its ClientSession connector on exit,
        # and IPv6 AAAA routes to Bing Speech time out on Windows.
        connector = aiohttp.TCPConnector(family=socket.AF_INET)
        try:
            async with sem:
                communicate = edge_tts.Communicate(
                    attempt_text,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    connector=connector,
                    connect_timeout=20,
                )
                await communicate.save(str(tmp_mp3))
                # Brief polite pacing avoids Bing Speech anti-burst NoAudioReceived throttling.
                await asyncio.sleep(0.25)
            last_exc = None
            break
        except retryable as exc:
            last_exc = exc
            if not connector.closed:
                await connector.close()
            if isinstance(no_audio_cls, type) and isinstance(exc, no_audio_cls):
                # km-KH-PisethNeural intermittently rejects trailing Khmer khan (។) with NoAudioReceived.
                stripped = re.sub(r"[\u17D4-\u17D6។]+", " ", attempt_text).strip()
                if stripped and stripped != attempt_text:
                    log.info("[tts] seg_%03d stripping Khmer punctuation (។) for retry", seg_id)
                    attempt_text = stripped
            if attempt < max_attempts:
                delay = 1.0 * attempt
                log.warning(
                    "[tts] seg_%03d attempt %d/%d failed (%s); retrying in %.1fs",
                    seg_id,
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    delay,
                )
                await asyncio.sleep(delay)

    if last_exc is not None:
        tmp_mp3.unlink(missing_ok=True)
        raise RuntimeError(
            f"[tts] failed synthesizing segment {seg_id} after {max_attempts} attempts: {last_exc}"
        ) from last_exc

    try:
        _decode_to_48k_wav(tmp_mp3, out_wav)
    finally:
        tmp_mp3.unlink(missing_ok=True)

    duration = float(sf.info(out_wav).duration)
    log.debug("[tts] seg_%03d (%s %s %s) -> %s (%.3fs)", seg_id, voice, rate, pitch, out_wav.name, duration)
    return out_wav, duration


async def _synthesize_batch(
    jobs: list[tuple[int, str, str, str, str, Path]],
    max_concurrency: int = 1,
) -> dict[int, tuple[Path, float]]:
    """Run all TTS synthesis tasks within a single asyncio event loop."""
    sem = asyncio.Semaphore(max_concurrency)
    tasks = [
        _synthesize_one(sem, seg_id, text, voice, rate, pitch, out_wav)
        for seg_id, text, voice, rate, pitch, out_wav in jobs
    ]
    results = await asyncio.gather(*tasks)
    return {seg_id: res for (seg_id, _, _, _, _, _), res in zip(jobs, results)}


def synthesize_segments(
    segments_json: Path,
    tts_dir: Path | None = None,
    out_json: Path | None = None,
    voice: str | None = None,
    speakers_json: Path | None = None,
    glossary_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Synthesize Khmer WAV clips for each segment in segments.json using per-speaker voice routing."""
    if not segments_json.exists():
        raise FileNotFoundError(f"[tts] segments file not found: {segments_json}")

    segments: list[dict[str, Any]] = json.loads(segments_json.read_text(encoding="utf-8"))
    if not isinstance(segments, list):
        raise ValueError(f"[tts] expected a JSON list in '{segments_json}'")

    target_json = out_json if out_json is not None else segments_json
    target_tts_dir = tts_dir if tts_dir is not None else (segments_json.parent / "tts")
    target_tts_dir.mkdir(parents=True, exist_ok=True)

    glossary_terms, _ = config.load_glossary(glossary_path, clip_name=segments_json.parent.name)
    meta_path = speakers_json if speakers_json is not None else (segments_json.parent / "speakers.json")
    speakers_meta = _load_speakers_meta(meta_path)
    voice_map = resolve_speaker_voices(segments, speakers_meta=speakers_meta, voice_override=voice)
    if voice_map:
        log.info("[tts] voice routing: %s", voice_map)

    t0 = time.perf_counter()
    jobs: list[tuple[int, str, str, str, str, Path]] = []
    for idx, seg in enumerate(segments):
        seg_id = int(seg.get("id", idx))
        raw_km = str(seg.get("text_km", "")).strip()
        if not raw_km or raw_km == "[UNTRANSLATED]":
            log.warning("[tts] skipping segment %d (missing or untranslated text_km)", seg_id)
            seg["tts_audio_path"] = ""
            seg["tts_duration"] = 0.0
            continue

        spoken = normalize_for_tts(raw_km, glossary=glossary_terms)
        if not spoken:
            log.warning("[tts] skipping segment %d (text empty after normalization)", seg_id)
            seg["tts_audio_path"] = ""
            seg["tts_duration"] = 0.0
            continue

        spk = str(seg.get("speaker", config.DEFAULT_SPEAKER))
        seg_voice, seg_rate, seg_pitch = voice_map.get(
            spk,
            (voice or config.TTS_DEFAULT_VOICE, config.TTS_DEFAULT_RATE, config.TTS_DEFAULT_PITCH),
        )
        out_wav = target_tts_dir / f"seg_{seg_id:03d}.wav"
        jobs.append((idx, spoken, seg_voice, seg_rate, seg_pitch, out_wav))

    if jobs and sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # Windows ProactorEventLoop stalls on aiohttp SSL/WebSocket connections to edge-tts.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    synthesized = asyncio.run(_synthesize_batch(jobs)) if jobs else {}

    for idx, (wav_path, duration) in synthesized.items():
        segments[idx]["tts_audio_path"] = _format_relative_path(wav_path, target_json.parent)
        segments[idx]["tts_duration"] = round(duration, 3)

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    audio_duration = max((float(seg.get("end", 0.0)) for seg in segments), default=0.0)
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    log.info(
        "[tts] synthesized %d/%d segments in %.2fs (RTF=%.3f) -> %s",
        len(synthesized),
        len(segments),
        elapsed,
        rtf,
        target_tts_dir,
    )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Khmer 48 kHz WAVs from segments.json.")
    parser.add_argument("segments", type=Path, help="Input segments.json path")
    parser.add_argument("--tts-dir", type=Path, default=None, help="Output folder for seg_NNN.wav")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument("--voice", default=None, help="Override voice for all segments (ignores speakers.json)")
    parser.add_argument("--speakers", type=Path, default=None, help="Optional speakers.json path from diarization")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    segments = synthesize_segments(
        args.segments,
        tts_dir=args.tts_dir,
        out_json=args.out,
        voice=args.voice,
        speakers_json=args.speakers,
        glossary_path=args.glossary,
    )
    target = args.out or args.segments
    print(f"Updated {len(segments)} segments with TTS audio paths in: {target}")


if __name__ == "__main__":
    main()
