"""Sanity checks for pipeline.config constants and path helpers."""
from __future__ import annotations

from pathlib import Path

from pipeline import config


def test_sample_rates_and_channels() -> None:
    assert config.ASR_SAMPLE_RATE == 16_000
    assert config.MIX_SAMPLE_RATE == 48_000
    assert config.MIX_CHANNELS == 2


def test_speed_clamp_and_ducking_bounds() -> None:
    assert config.MIN_SPEED_RATIO == 1.00
    assert config.MAX_SPEED_RATIO == 1.30
    assert -10.0 <= config.DUCK_DB <= -6.0
    assert 10 <= config.FADE_MS <= 30
    assert config.TARGET_PEAK_DBFS < 0.0


def test_clip_output_dir_uses_stem() -> None:
    out = config.clip_output_dir(Path("data/samples/clip1_clean_30s.mp4"))
    assert out == config.OUTPUT_DIR / "clip1_clean_30s"
    assert not config.REPO_ROOT.is_relative_to(Path("C:/NonExistent"))


def test_load_glossary_supports_structured_and_flat(tmp_path: Path) -> None:
    structured = tmp_path / "structured.json"
    structured.write_text('{"terms": {"Celia": "សេលៀ"}, "relationships": {"default": "បង/អូន"}}', encoding="utf-8")
    terms, rels = config.load_glossary(glossary_path=structured)
    assert terms == {"Celia": "សេលៀ"}
    assert rels == {"default": "បង/អូន"}

    flat = tmp_path / "flat.json"
    flat.write_text('{"Thom": "ថម"}', encoding="utf-8")
    terms2, rels2 = config.load_glossary(glossary_path=flat)
    assert terms2 == {"Thom": "ថម"}
    assert rels2 == {}

    clip_terms, _ = config.load_glossary(clip_name="clip3_dialogue_60s")
    assert clip_terms.get("Celia") == "សេលៀ"
