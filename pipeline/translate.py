"""Translation stage: English segments.json -> colloquial/normalized Khmer text_km.

Supports two offline GPU backends (never loaded together, staying within 4 GB VRAM):
- "llm" (default): 4-bit quantized Qwen3-4B-Instruct using the previous 3 dialogue
  lines, speaker gender, character/relationship glossary, and spoken syllable budget.
- "nllb": Meta's NLLB-200-distilled-600M (FP16) as a fast literal offline fallback.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from pipeline import config

log = logging.getLogger(__name__)

UNTRANSLATED_MARKER = "[UNTRANSLATED]"
# Khmer letters, dependent vowels, signs, and Khmer digits (excludes punctuation ។ ៖ etc.).
_KHMER_WORD_CHAR = r"[\u1780-\u17D3\u17DC-\u17E9]"
_KHMER_JOIN_RE = re.compile(rf"(?<={_KHMER_WORD_CHAR})\s+(?={_KHMER_WORD_CHAR})")
_KHMER_PUNCT_SPACE_RE = re.compile(rf"(?<=[A-Za-z0-9\u1780-\u17D3\u17DC-\u17E9])\s+(?=[\u17D4-\u17DA!?.,;:])")
_KHMER_NON_COENG_BASE_RE = re.compile(r"(?<!\u17D2)[\u1780-\u17B3]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_SPEAKER_PREFIX_RE = re.compile(r"^(?:SPEAKER_\d+|Khmer|Translation|Output)\s*[:\-]\s*", re.IGNORECASE)


def normalize_khmer_text(text: str) -> str:
    """Normalize whitespace and Unicode NFC for Khmer text without adding word spaces.

    Removing spaces between Khmer word characters prevents robotic micro-pauses
    in downstream Khmer TTS.
    """
    collapsed = re.sub(r"\s+", " ", text).strip()
    joined = _KHMER_JOIN_RE.sub("", collapsed)
    joined = _KHMER_PUNCT_SPACE_RE.sub("", joined)
    return unicodedata.normalize("NFC", joined)


def estimate_khmer_syllables(text: str) -> int:
    """Estimate spoken Khmer syllable count from base characters and Latin/digit tokens."""
    stripped = text.strip()
    if not stripped:
        return 0
    # Empirically, ~0.65 spoken syllables per non-coeng Khmer base consonant/independent vowel.
    bases = len(_KHMER_NON_COENG_BASE_RE.findall(stripped))
    khmer_syl = round(bases * 0.65)
    latin_syl = sum(
        max(1, len(re.findall(r"[aeiouy]+", word, re.IGNORECASE)))
        for word in _LATIN_WORD_RE.findall(stripped)
    )
    digit_syl = len(re.findall(r"[\d\u17E0-\u17E9]+", stripped))
    return max(1, khmer_syl + latin_syl + digit_syl) if (bases or latin_syl or digit_syl) else 0


def _clean_llm_output(raw_text: str) -> str:
    """Strip wrappers/labels that small chat models occasionally add around translations."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    first = first.replace("**", "").strip()
    first = _SPEAKER_PREFIX_RE.sub("", first).strip()
    if len(first) >= 2 and first[0] in ('"', "'", "«", "“") and first[-1] in ('"', "'", "»", "”"):
        first = first[1:-1].strip()
    return normalize_khmer_text(first)


def _load_speakers_meta(speakers_json: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional diarization speaker metadata (gender, median_f0_hz) if available."""
    if speakers_json is None or not speakers_json.exists():
        return {}
    data = json.loads(speakers_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"[translate] expected a JSON object in '{speakers_json}'")
    return data


def _free_vram() -> None:
    """Collect cyclic refs and clear CUDA cache after caller drops model references."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _resolve_device() -> str:
    import torch

    use_cuda = config.TRANSLATION_DEVICE == "cuda" and torch.cuda.is_available()
    if config.TRANSLATION_DEVICE == "cuda" and not use_cuda:
        raise RuntimeError("[translate] CUDA requested in config, but torch.cuda.is_available() is False")
    return "cuda" if use_cuda else "cpu"


def _load_nllb_model():
    """Load NLLB-200 tokenizer and float16 model onto the configured device."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = _resolve_device()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.TRANSLATION_NLLB_MODEL,
            src_lang=config.TRANSLATION_SRC_LANG,
            local_files_only=True,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            config.TRANSLATION_NLLB_MODEL,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(
            config.TRANSLATION_NLLB_MODEL,
            src_lang=config.TRANSLATION_SRC_LANG,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            config.TRANSLATION_NLLB_MODEL,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
    model = model.to(device)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    model.eval()
    return model, tokenizer, device


def _load_llm_model():
    """Load quantized 4-bit causal LLM onto GPU (cached first)."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_device()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    load_kwargs: dict[str, Any] = {"device_map": {"": 0}} if device == "cuda" else {"dtype": torch.float32}
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.TRANSLATION_LLM_MODEL, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            config.TRANSLATION_LLM_MODEL,
            local_files_only=True,
            **load_kwargs,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(config.TRANSLATION_LLM_MODEL)
        model = AutoModelForCausalLM.from_pretrained(config.TRANSLATION_LLM_MODEL, **load_kwargs)

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    model.eval()
    return model, tokenizer, device


def _build_llm_messages(
    seg: dict[str, Any],
    speaker_gender: str,
    history: list[tuple[str, str, str, str]],
    glossary_terms: dict[str, str],
    glossary_rels: dict[str, str],
    slot_duration: float,
    max_syllables: int,
) -> list[dict[str, str]]:
    """Build system + user messages carrying rolling context, speaker info, and syllable budget."""
    sys_prompt = (
        "You are a Cambodian movie dubbing translator.\n"
        "Translate ONLY the [TARGET] English line into natural spoken Khmer.\n"
        "Rules:\n"
        "1. Output ONLY the Khmer line (no quotes, no labels, no speaker tags, no English notes).\n"
        "2. Keep the exact perspective (I/my vs you/your) and core meaning of the English line.\n"
        "3. Use colloquial spoken Khmer pronouns matching the relationship "
        "(បង/អូន, គ្នា/ឯង, អញ/ហែង, or ខ្ញុំ/អ្នក) instead of textbook phrasing.\n"
        "4. Write no spaces between Khmer words (only between phrases if needed), and end with Khmer punctuation (។, !, or ?).\n"
        "5. Keep it concise to fit the target speaking duration."
    )

    terms_line = ", ".join(f"{k} -> {v}" for k, v in glossary_terms.items()) if glossary_terms else "(none)"
    rel_note = glossary_rels.get("default", "")
    speaker_id = str(seg.get("speaker", config.DEFAULT_SPEAKER))
    pair_note = glossary_rels.get(speaker_id, rel_note) or "casual spoken register matching scene tone"

    ctx_entries = history[-config.TRANSLATION_CONTEXT_LINES :]
    ctx_block = (
        "\n".join(f'- {spk} ({g}): "{en}" -> "{km}"' for spk, g, en, km in ctx_entries)
        if ctx_entries
        else "(start of scene)"
    )

    user_prompt = (
        f"Glossary: {terms_line}\n"
        f"Relationship note: {pair_note}\n\n"
        f"Previous lines:\n{ctx_block}\n\n"
        f"[TARGET] {speaker_id} ({speaker_gender}), {slot_duration:.1f}s slot, "
        f"target <= {max_syllables} spoken Khmer syllables:\n"
        f"{str(seg['text_en']).strip()}"
    )
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]


def _generate_llm_reply(
    model: Any,
    tokenizer: Any,
    device: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
) -> str:
    import torch

    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer([prompt_text], return_tensors="pt").to(device)
    pad_id = getattr(tokenizer, "eos_token_id", None)
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    new_tokens = generated[0][encoded["input_ids"].shape[1] :]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return _clean_llm_output(raw)


def _translate_with_llm(
    segments: list[dict[str, Any]],
    speakers_meta: dict[str, dict[str, Any]],
    glossary_terms: dict[str, str],
    glossary_rels: dict[str, str],
) -> float:
    import torch

    model = tokenizer = None
    peak_vram_mb = 0.0
    history: list[tuple[str, str, str, str]] = []

    try:
        model, tokenizer, device = _load_llm_model()
        for idx, seg in enumerate(segments):
            seg_id = seg.get("id", idx)
            text_en = str(seg.get("text_en", "")).strip()
            if not text_en:
                log.warning("[translate] segment %s has empty text_en; marking untranslated", seg_id)
                seg["text_km"] = UNTRANSLATED_MARKER
                continue

            speaker = str(seg.get("speaker", config.DEFAULT_SPEAKER))
            spk_info = speakers_meta.get(speaker, {})
            gender = str(spk_info.get("gender", "unknown")) if isinstance(spk_info, dict) else "unknown"
            slot_duration = max(float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)), 0.5)
            max_syllables = max(3, int(round(slot_duration * config.SYLLABLES_PER_SEC)))
            max_tokens = min(config.TRANSLATION_MAX_NEW_TOKENS, max(96, max_syllables * 4))

            messages = _build_llm_messages(
                seg=seg,
                speaker_gender=gender,
                history=history,
                glossary_terms=glossary_terms,
                glossary_rels=glossary_rels,
                slot_duration=slot_duration,
                max_syllables=max_syllables,
            )
            text_km = _generate_llm_reply(model, tokenizer, device, messages, max_tokens)

            est_syl = estimate_khmer_syllables(text_km)
            retry_limit = max(max_syllables + 2, int(round(max_syllables * config.TRANSLATION_SYLLABLE_RETRY_RATIO)))
            if text_km and est_syl > retry_limit:
                log.info(
                    "[translate] seg %s too long (~%d syl > %d limit for %.1fs); retrying shorter",
                    seg_id,
                    est_syl,
                    retry_limit,
                    slot_duration,
                )
                shorten_msgs = messages + [
                    {"role": "assistant", "content": text_km},
                    {
                        "role": "user",
                        "content": (
                            f"Too long (~{est_syl} syllables for a {slot_duration:.1f}s slot). "
                            f"Rewrite shorter in <= {max_syllables} spoken Khmer syllables while keeping the meaning. "
                            "Output ONLY the shorter Khmer line."
                        ),
                    },
                ]
                shorter = _generate_llm_reply(model, tokenizer, device, shorten_msgs, max_tokens)
                if shorter and estimate_khmer_syllables(shorter) < est_syl:
                    text_km = shorter

            if not text_km:
                log.warning("[translate] empty Khmer output for segment %s (%r); marking untranslated", seg_id, text_en)
                text_km = UNTRANSLATED_MARKER
            else:
                history.append((speaker, gender, text_en, text_km))

            seg["text_km"] = text_km

        if device == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    finally:
        # Drop caller-frame refs before GC so bitsandbytes/accelerate hooks release all VRAM.
        model = None
        tokenizer = None
        _free_vram()

    return peak_vram_mb


def _translate_with_nllb(segments: list[dict[str, Any]]) -> float:
    import torch

    model = tokenizer = None
    peak_vram_mb = 0.0

    try:
        model, tokenizer, device = _load_nllb_model()
        forced_bos_id = tokenizer.convert_tokens_to_ids(config.TRANSLATION_TGT_LANG)
        if forced_bos_id is None or forced_bos_id == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(
                f"[translate] target language token '{config.TRANSLATION_TGT_LANG}' not found in tokenizer"
            )

        non_empty_indices = [i for i, seg in enumerate(segments) if str(seg.get("text_en", "")).strip()]
        for i, seg in enumerate(segments):
            if i not in non_empty_indices:
                log.warning("[translate] segment %s has empty text_en; marking untranslated", seg.get("id", i))
                seg["text_km"] = UNTRANSLATED_MARKER

        for start_idx in range(0, len(non_empty_indices), config.TRANSLATION_BATCH_SIZE):
            batch_indices = non_empty_indices[start_idx : start_idx + config.TRANSLATION_BATCH_SIZE]
            batch_texts = [str(segments[i]["text_en"]).strip() for i in batch_indices]

            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos_id,
                    max_new_tokens=config.TRANSLATION_MAX_NEW_TOKENS,
                    num_beams=config.TRANSLATION_NUM_BEAMS,
                )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)

            for seg_idx, raw_km in zip(batch_indices, decoded):
                text_km = normalize_khmer_text(raw_km)
                if not text_km:
                    log.warning(
                        "[translate] empty Khmer output for segment %s (%r); marking untranslated",
                        segments[seg_idx].get("id", seg_idx),
                        segments[seg_idx].get("text_en", ""),
                    )
                    text_km = UNTRANSLATED_MARKER
                segments[seg_idx]["text_km"] = text_km

        if device == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    finally:
        model = None
        tokenizer = None
        _free_vram()

    return peak_vram_mb


def translate_segments(
    segments_json: Path,
    out_json: Path | None = None,
    backend: str | None = None,
    speakers_json: Path | None = None,
    glossary_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Read segments.json, translate text_en -> text_km, write JSON, and return segments."""
    if not segments_json.exists():
        raise FileNotFoundError(f"[translate] segments file not found: {segments_json}")

    segments: list[dict[str, Any]] = json.loads(segments_json.read_text(encoding="utf-8"))
    if not isinstance(segments, list):
        raise ValueError(f"[translate] expected a JSON list in '{segments_json}'")

    target_json = out_json if out_json is not None else segments_json
    if not segments:
        target_json.parent.mkdir(parents=True, exist_ok=True)
        target_json.write_text("[]", encoding="utf-8")
        log.warning("[translate] no segments found in %s", segments_json)
        return segments

    selected_backend = (backend or config.TRANSLATION_BACKEND).lower()
    if selected_backend not in ("llm", "nllb"):
        raise ValueError(f"[translate] unsupported backend '{selected_backend}' (expected 'llm' or 'nllb')")

    t0 = time.perf_counter()
    if selected_backend == "llm":
        meta_path = speakers_json if speakers_json is not None else (segments_json.parent / "speakers.json")
        speakers_meta = _load_speakers_meta(meta_path)
        glossary_terms, glossary_rels = config.load_glossary(glossary_path, clip_name=segments_json.parent.name)
        peak_vram_mb = _translate_with_llm(segments, speakers_meta, glossary_terms, glossary_rels)
    else:
        peak_vram_mb = _translate_with_nllb(segments)

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    audio_duration = max((float(seg.get("end", 0.0)) for seg in segments), default=0.0)
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    log.info(
        "[translate:%s] %d segments in %.2fs (RTF=%.3f, peak_vram=%.0f MB) -> %s",
        selected_backend,
        len(segments),
        elapsed,
        rtf,
        peak_vram_mb,
        target_json,
    )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate English segments.json into spoken Khmer.")
    parser.add_argument("segments", type=Path, help="Input segments.json path")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (default: updates input segments.json in place)",
    )
    parser.add_argument(
        "--backend",
        choices=["llm", "nllb"],
        default=None,
        help="Translation backend override (default from config.TRANSLATION_BACKEND)",
    )
    parser.add_argument("--speakers", type=Path, default=None, help="Optional speakers.json path")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional glossary JSON path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    segments = translate_segments(
        args.segments,
        out_json=args.out,
        backend=args.backend,
        speakers_json=args.speakers,
        glossary_path=args.glossary,
    )
    target = args.out or args.segments
    print(f"Translated {len(segments)} segments to Khmer in: {target}")


if __name__ == "__main__":
    main()
