"""Central configuration for the English-to-Khmer dubbing pipeline.

All sample rates, model defaults, timing clamps, and audio mix targets live
here so individual stage modules stay free of scattered magic numbers.
"""
from __future__ import annotations

from pathlib import Path

# Repo-relative directories (avoid hard-coded drive letters).
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
GLOSSARIES_DIR = DATA_DIR / "glossaries"
OUTPUT_DIR = REPO_ROOT / "output"
UPLOADS_DIR = OUTPUT_DIR / "uploads"

# Audio sample rates & channel layout (AGENTS.md §6).
ASR_SAMPLE_RATE = 16_000   # Speech models (Whisper, VAD, diarization) expect 16 kHz mono.
MIX_SAMPLE_RATE = 48_000   # Cinema standard; separation, mixing, and MP4 output stay 48 kHz.
MIX_CHANNELS = 2           # Stereo final mix.

# ASR settings sized for a 4 GB VRAM GPU (AGENTS.md §4).
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE = "float16"
WHISPER_COMPUTE_FALLBACK = "int8_float16"
ASR_VAD_THRESHOLD = 0.25          # Lower than 0.50 default so loud/short dialogue under SFX isn't dropped.
ASR_VAD_MIN_SPEECH_MS = 100
ASR_VAD_MIN_SILENCE_MS = 400      # Split turns cleanly across camera cuts instead of merging across pauses.
ASR_VAD_SPEECH_PAD_MS = 200
ASR_WORD_GAP_SPLIT_SEC = 1.0      # Split returned Whisper segment when word timestamps pause >= 1.0s.
DEFAULT_SPEAKER = "SPEAKER_00"

# Audio separation settings (Demucs on 4 GB VRAM).
SEPARATION_MODEL = "htdemucs"
SEPARATION_DEVICE = "cuda"
SEPARATION_SHIFTS = 1

# Speaker diarization & pitch-based gender classification (4 GB VRAM).
DIARIZATION_MODEL = "microsoft/wavlm-base-plus-sv"
DIARIZATION_DEVICE = "cuda"
DIARIZATION_COSINE_THRESHOLD = 0.25  # Cosine distance threshold; > threshold -> different speaker.
PITCH_MIN_HZ = 70.0
PITCH_MAX_HZ = 350.0
PITCH_FEMALE_THRESHOLD_HZ = 165.0    # Median F0 >= 165 Hz -> female, < 165 Hz -> male.

# Khmer translation & TTS defaults.
TRANSLATION_BACKEND = "llm"  # "llm" (4-bit Qwen3 with context) or "nllb" (fast literal fallback).
TRANSLATION_LLM_MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
TRANSLATION_NLLB_MODEL = "facebook/nllb-200-distilled-600M"
TRANSLATION_MODEL = TRANSLATION_LLM_MODEL
TRANSLATION_SRC_LANG = "eng_Latn"
TRANSLATION_TGT_LANG = "khm_Khmr"
TRANSLATION_DEVICE = "cuda"
TRANSLATION_BATCH_SIZE = 8
TRANSLATION_MAX_NEW_TOKENS = 320
TRANSLATION_NUM_BEAMS = 4
TRANSLATION_CONTEXT_LINES = 3
TRANSLATION_SYLLABLE_RETRY_RATIO = 1.30  # Re-translate shorter once if estimate exceeds max_syllables * ratio.

SYLLABLES_PER_SEC = 5.0
TTS_VOICE_MALE = "km-KH-PisethNeural"
TTS_VOICE_FEMALE = "km-KH-SreymomNeural"
TTS_DEFAULT_VOICE = TTS_VOICE_MALE
TTS_DEFAULT_RATE = "+0%"
TTS_DEFAULT_PITCH = "+0Hz"
# Distinct (rate, pitch) offsets when 2+ characters share the same gender.
TTS_SAME_GENDER_OFFSETS: tuple[tuple[str, str], ...] = (
    ("-5%", "-8Hz"),
    ("+0%", "+0Hz"),
    ("+5%", "+8Hz"),
)

# Mixer timing & loudness constraints (AGENTS.md §6).
MIN_SPEED_RATIO = 1.00
MAX_SPEED_RATIO = 1.30
FADE_MS = 20               # Short fade at segment cuts prevents clicks without overlaps.
DUCK_DB = -8.0             # Attenuate background audio during Khmer speech (-6 to -10 dB).
TARGET_PEAK_DBFS = -1.0    # Leave ~1 dB headroom to avoid clipping on AAC encode.

# Phase 4 profiling threshold (IMPLEMENTATION_PLAN.md §4.1).
RTF_BOTTLENECK_THRESHOLD = 0.50

# Phase 4 streaming ingestion & Silero VAD gating (IMPLEMENTATION_PLAN.md §4.2).
STREAM_FRAME_MS = 500                 # Incoming PCM frame length in milliseconds.
STREAM_RING_BUFFER_SEC = 30.0         # Fixed circular audio buffer window (constant memory).
STREAM_VAD_WINDOW_SAMPLES = 512       # Silero v5 ONNX window size at 16 kHz (32 ms).
STREAM_VAD_CONTEXT_SAMPLES = 64       # Lookback context required by Silero v5 ONNX.
STREAM_VAD_THRESHOLD = 0.30           # Speech onset probability threshold (movie audio + noise).
STREAM_VAD_NEG_OFFSET = 0.15          # Hysteresis drop below threshold to detect pauses.
STREAM_VAD_MIN_SILENCE_MS = 350       # Pause length that flushes 1.5s-3.5s chunks.
STREAM_VAD_SHORT_PAUSE_MS = 500       # Longer pause flushes standalone short (< 1.5s) lines.
STREAM_VAD_MIN_SPEECH_MS = 250        # Discard micro-bursts shorter than 250 ms as noise.
STREAM_VAD_SPEECH_PAD_MS = 160        # Pre/post speech padding (multiple of 32 ms frames).
STREAM_CHUNK_MIN_SEC = 1.5            # Target minimum chunk before 350 ms pause flush.
STREAM_CHUNK_MAX_SEC = 3.5            # Hard cap so continuous speech still flushes <= 3.5s.

# Phase 4 streaming ASR + clause translation (IMPLEMENTATION_PLAN.md §4.3).
STREAM_ASR_STABILIZE_LOOKBACK_SEC = 0.5  # Hold final 0.5s on first long partial chunk for agreement.
STREAM_ASR_MAX_WINDOW_SEC = 10.0         # Maximum unconfirmed ASR audio window in memory.
STREAM_MIN_CLAUSE_WORDS = 3              # Minimum words before a comma flushes a clause.
STREAM_WAIT_K_WORDS = 10                 # Wait-k flush trigger during unpunctuated fast speech.
STREAM_MAX_CLAUSE_SEC = 3.0              # Max un-translated span before Wait-k flushes.
STREAM_MT_BACKEND = "nllb"               # "nllb" fits alongside Whisper in 4 GB VRAM (~2.6 GB total).
STREAM_MT_NUM_BEAMS = 1                  # Greedy decoding keeps clause translation ~300 ms on laptop GPU.
STREAM_MT_MAX_NEW_TOKENS = 96

# Phase 4 acoustic deadline, fallback controller & render sync (IMPLEMENTATION_PLAN.md §4.4).
STREAM_BUFFER_DELAY_SEC = 4.5            # Playback deadline buffer (Phase 4 Exit <= 4.5s).
STREAM_MAX_AVG_DELAY_SEC = 4.5           # Phase 4 Exit target: average delay <= 4.5s, zero drift.
STREAM_PRIMARY_TTS_RESERVE_SEC = 1.2     # Min remaining budget to try primary TTS before fast fallback.
STREAM_TTS_CONCURRENCY = 4               # Bounded async TTS tasks so edge-tts overlaps smoothly.
STREAM_CROSSFADE_MS = 60                 # Smooth fade when crossfading back to original audio on miss.

# Phase 5 local synced web player defaults (IMPLEMENTATION_PLAN.md §5).
STREAM_WS_WINDOW_SEC = 1.0               # Progressive 48 kHz PCM window pushed per WebSocket frame.
STREAM_LIVE_CHUNK_MIN_SEC = 1.0          # Snappier live player chunks avoid stalling fast dialogue.
STREAM_LIVE_CHUNK_MAX_SEC = 2.2          # Cap hold time so clauses start TTS well before playback.
STREAM_LIVE_MIN_SILENCE_MS = 280
STREAM_LIVE_SHORT_PAUSE_MS = 420
STREAM_LIVE_TTS_CONCURRENCY = 6          # Parallel edge-tts requests for fast multi-line banter.
STREAM_WEB_BUFFER_DELAY_SEC = 6.0        # Web player pre-roll gives remote edge-tts (~1-2.6s) room.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".m4v")
MAX_UPLOAD_MB = 500


def clip_output_dir(video_path: Path) -> Path:
    """Return the workspace output folder for a given input clip."""
    return OUTPUT_DIR / video_path.stem


def load_glossary(
    glossary_path: Path | None = None,
    clip_name: str | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load optional character/term translations and relationship notes from JSON."""
    import json

    candidates: list[Path] = []
    if glossary_path is not None:
        candidates.append(glossary_path)
    elif clip_name:
        candidates.append(GLOSSARIES_DIR / f"{clip_name}.json")
        candidates.append(GLOSSARIES_DIR / "default.json")

    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return {}, {}

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"[glossary] expected a JSON object in '{path}'")

    if "terms" in data or "relationships" in data:
        terms = {str(k): str(v) for k, v in data.get("terms", {}).items()}
        relationships = {str(k): str(v) for k, v in data.get("relationships", {}).items()}
        return terms, relationships

    return {str(k): str(v) for k, v in data.items()}, {}


def main() -> None:
    print(f"REPO_ROOT        : {REPO_ROOT}")
    print(f"ASR_SAMPLE_RATE  : {ASR_SAMPLE_RATE} Hz")
    print(f"MIX_SAMPLE_RATE  : {MIX_SAMPLE_RATE} Hz ({MIX_CHANNELS} ch)")
    print(f"WHISPER_MODEL    : {WHISPER_MODEL} ({WHISPER_DEVICE}, {WHISPER_COMPUTE})")
    print(f"TTS_DEFAULT_VOICE: {TTS_DEFAULT_VOICE}")
    print(f"SPEED_CLAMP      : {MIN_SPEED_RATIO:.2f}x - {MAX_SPEED_RATIO:.2f}x")
    print(f"DUCK_DB          : {DUCK_DB} dB | PEAK: {TARGET_PEAK_DBFS} dBFS")


if __name__ == "__main__":
    main()
