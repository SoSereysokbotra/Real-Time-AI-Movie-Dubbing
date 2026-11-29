---
name: khmer-dubbing-text
description: Rules for producing natural spoken Khmer for dubbing - translation prompts, pronoun/register choice, length budgeting, text normalization before TTS, and Unicode handling. Use when editing translate.py, tts.py input text, glossaries, or any code that reads/writes Khmer strings.
---

# Khmer text for dubbing

Background: Blueprint §5 (`AI_KHMER_MOVIE_DUBBING_BLUEPRINT.md`).

## 1. Unicode & files
- Always `encoding="utf-8"` when reading/writing; JSON with `ensure_ascii=False`.
- Normalize Khmer strings with `unicodedata.normalize("NFC", text)` before storing or comparing.
- Khmer has no spaces between words. Do not split on spaces to count words. Do not insert spaces between words (only between phrases/sentences, as written Khmer does).
- PowerShell console may show Khmer as `????`. That's the console, not the data — check the file, or run with `$env:PYTHONIOENCODING="utf-8"`.

## 2. Spoken, not written Khmer
- Dubbing needs how people **talk**, not textbook Khmer. Prefer short colloquial words over long formal phrases.
- Keep emotion and tone of the English line (angry, joking, scared).
- End with Khmer punctuation `។` or `!` / `?` — TTS uses it for intonation.

## 3. Pronouns & register (biggest quality issue)
Do not translate every "I/you" as `ខ្ញុំ/អ្នក`. Pick by relationship:

| Relationship | Speaker | Listener |
|---|---|---|
| Polite / strangers / formal | ខ្ញុំ | លោក / អ្នក / លោកស្រី |
| Couple, older → younger sibling-like | បង | អូន |
| Younger → older (friendly) | អូន / ខ្ញុំ | បង |
| Friends, close & casual | គ្នា / ខ្ញុំ | ឯង |
| Enemies, anger, rough characters | អញ | ហែង |
| Elder → child | ពូ / មីង / យាយ / តា | ក្មួយ / ចៅ / ឯង |
| To royalty | ទូលបង្គំ | ព្រះករុណា |

- Keep a per-speaker-pair relationship map (Phase 3) and pass it in the prompt so the same pair stays consistent across the film.
- If the relationship is unknown, use polite neutral (`ខ្ញុំ / អ្នក`) and log it — don't guess rude forms.

## 4. Length budget (sync with the video)
- Khmer is often 20–35% longer than English. The mixer may only speed up to **1.30×**, so the translation must be short.
- Give the translator a budget: about **5 Khmer syllables per second** of slot time (`end - start`). Example: 2.2 s slot → max ~11 syllables.
- Prompt wording to include: *"Translate into natural spoken Khmer for movie dubbing. Be concise; it must be speakable in N seconds (about M syllables). Prefer short colloquial words."*
- If TTS output still needs > 1.30×, re-translate shorter (once) before giving up.

## 5. Context
- Send the previous 2–3 lines (English + chosen Khmer) and the speaker IDs with each line, so "he/she/they/it" and tone resolve correctly.
- Use a glossary file (`data/glossaries/<film>.json`) for character names and recurring terms so they stay the same every time.

## 6. Normalize before TTS
Do this in one function, applied right before TTS (keep `text_km` in segments.json as the translator wrote it, store the normalized version only for TTS):
- Numbers → Khmer words (e.g. `25` → `ម្ភៃប្រាំ`). Handle Khmer digits `០-៩` too.
- Symbols: `%` → `ភាគរយ`, `$` → `ដុល្លារ`, `&` → `និង`.
- English names → Khmer spelling from the glossary (e.g. `John` → `ចន`). Unknown Latin text: log a warning so the owner can add it to the glossary.
- Remove emojis, brackets, stage notes like `[music]`.

## 7. TTS voices (baseline)
- Male: `km-KH-PisethNeural`. Female: `km-KH-SreymomNeural`.
- Two speakers with the same gender: small rate/pitch offsets (±5%) so they sound different.

## 8. Quality checks
- The agent cannot judge Khmer naturalness reliably. After any translation change, show the owner 5–10 sample lines (English → Khmer) and ask them to rate them.
- Automatic checks you *can* do: no empty `text_km`, no leftover English words (except glossary-approved), no `?`/mojibake characters, syllable count within budget.
