"""Fast pytest checks for pipeline.translate (context LLM + NLLB fallback + syllable helpers)."""
from __future__ import annotations

import json
import logging
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pipeline import config, translate


def test_missing_segments_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"\[translate\]"):
        translate.translate_segments(tmp_path / "missing.json")


def test_normalize_khmer_text_applies_nfc() -> None:
    # Spaces inserted between Khmer words are stripped; spaces around Latin/after punctuation stay.
    sample = "  សួស្តី\n\tពិភព លោក ។  នៅ ជាមួយ Tony ។ "
    normalized = translate.normalize_khmer_text(sample)
    assert normalized == unicodedata.normalize("NFC", "សួស្តីពិភពលោក។ នៅជាមួយ Tony។")


def test_estimate_khmer_syllables_and_clean_output() -> None:
    assert translate.estimate_khmer_syllables("") == 0
    assert 1 <= translate.estimate_khmer_syllables("សេលៀ") <= 4
    assert translate.estimate_khmer_syllables("យើងត្រូវតែធ្វើតាមចំណង់ចំណូលចិត្តរបស់យើង") >= 10

    raw = '**SPEAKER_00:** "សួស្តី អូន។"\nExtra note ignored'
    assert translate._clean_llm_output(raw) == "សួស្តីអូន។"


def test_translate_segments_llm_context_glossary_and_shorten_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_dir = tmp_path / "demo_clip"
    clip_dir.mkdir()
    segments_path = clip_dir / "segments.json"
    initial = [
        {"id": 0, "start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text_en": "Look Celia"},
        {"id": 1, "start": 2.0, "end": 4.0, "speaker": "SPEAKER_01", "text_en": "Follow our dream"},
    ]
    segments_path.write_text(json.dumps(initial), encoding="utf-8")
    (clip_dir / "speakers.json").write_text(
        json.dumps({"SPEAKER_00": {"gender": "male"}, "SPEAKER_01": {"gender": "female"}}),
        encoding="utf-8",
    )
    glossary_path = tmp_path / "glossary.json"
    glossary_path.write_text(
        json.dumps({"terms": {"Celia": "សេលៀ"}, "relationships": {"default": "បង/អូន"}}, ensure_ascii=False),
        encoding="utf-8",
    )

    prompts_seen: list[list[dict[str, str]]] = []
    replies = [
        "មើលសេលៀ។",
        # Segment 1 first attempt deliberately exceeds 2.0s budget (max ~10 syl) to trigger 1 shorten retry:
        "យើងត្រូវតែធ្វើតាមចំណង់ចំណូលចិត្តនិងក្តីសុបិនដ៏វែងឆ្ងាយរបស់យើងទាំងអស់គ្នា។",
        "ធ្វើតាមក្តីសុបិន។",
    ]

    class FakeEncoded(dict):
        def to(self, device: str):
            return self

    class FakeChatTokenizer:
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            assert model_name == config.TRANSLATION_LLM_MODEL
            return cls()

        def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            prompts_seen.append(messages)
            return f"PROMPT_{len(prompts_seen)}"

        def __call__(self, texts: list[str], **kwargs):
            return FakeEncoded({"input_ids": torch.ones((1, 4), dtype=torch.long)})

        def decode(self, tokens, skip_special_tokens: bool = True) -> str:
            return replies[len(prompts_seen) - 1]

    class FakeCausalLM:
        generation_config = SimpleNamespace(max_length=262144)

        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            assert model_name == config.TRANSLATION_LLM_MODEL
            return cls()

        def to(self, device: str):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.ones((1, 8), dtype=torch.long)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024 * 2600)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeChatTokenizer, AutoModelForCausalLM=FakeCausalLM),
    )

    out = translate.translate_segments(segments_path, backend="llm", glossary_path=glossary_path)

    assert len(prompts_seen) == 3  # seg 0, seg 1 initial, seg 1 shorten retry
    # Glossary & relationship injected into system/user prompt:
    assert "Celia -> សេលៀ" in prompts_seen[0][1]["content"]
    assert "បង/អូន" in prompts_seen[0][1]["content"]
    # Rolling context + speaker gender carried from segment 0 to segment 1:
    assert 'SPEAKER_00 (male): "Look Celia" -> "មើលសេលៀ។"' in prompts_seen[1][1]["content"]
    assert "[TARGET] SPEAKER_01 (female)" in prompts_seen[1][1]["content"]
    # Shortened output kept cleanly:
    assert out[0]["text_km"] == "មើលសេលៀ។"
    assert out[1]["text_km"] == "ធ្វើតាមក្តីសុបិន។"


def test_translate_segments_nllb_fallback_marks_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    segments_path = tmp_path / "segments.json"
    initial = [
        {"id": 0, "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text_en": "Hello world."},
        {"id": 1, "start": 2.0, "end": 4.0, "speaker": "SPEAKER_00", "text_en": "Keep going."},
    ]
    segments_path.write_text(json.dumps(initial), encoding="utf-8")

    class FakeEncoded(dict):
        def to(self, device: str):
            return self

    class FakeTokenizer:
        unk_token_id = 3

        @classmethod
        def from_pretrained(cls, model_name: str, src_lang: str, **kwargs):
            assert model_name == config.TRANSLATION_NLLB_MODEL
            assert src_lang == config.TRANSLATION_SRC_LANG
            return cls()

        def convert_tokens_to_ids(self, tok: str) -> int:
            assert tok == config.TRANSLATION_TGT_LANG
            return 256092

        def __call__(self, texts: list[str], **kwargs):
            return FakeEncoded({"input_ids": torch.ones((len(texts), 4), dtype=torch.long)})

        def batch_decode(self, generated, skip_special_tokens: bool = True) -> list[str]:
            return ["សួស្តីពិភពលោក។", "   "]

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs):
            assert model_name == config.TRANSLATION_NLLB_MODEL
            return cls()

        def to(self, device: str):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            assert kwargs["forced_bos_token_id"] == 256092
            return torch.ones((2, 3), dtype=torch.long)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024 * 1200)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeTokenizer, AutoModelForSeq2SeqLM=FakeModel),
    )

    with caplog.at_level(logging.WARNING):
        out = translate.translate_segments(segments_path, backend="nllb")

    assert out[0]["text_km"] == "សួស្តីពិភពលោក។"
    assert out[1]["text_km"] == translate.UNTRANSLATED_MARKER
    assert "empty Khmer output" in caplog.text

    raw_text = segments_path.read_text(encoding="utf-8")
    assert "សួស្តីពិភពលោក។" in raw_text
