---
name: next-step
description: Pick up the next unfinished step of the Khmer dubbing project and build it safely. Use when the owner says "continue", "next step", "keep building", "what's next", or at the start of a work session.
---

# Build the next step

Follow these steps in order. Do not skip the verify step.

## 1. Find where we are
- Read `PROGRESS.md`. The next step is the **first unticked box** in the current phase.
- Read that phase in `IMPLEMENTATION_PLAN.md` (tasks + exit criteria).
- Check the step's prerequisites actually exist (e.g. `.venv`, ffmpeg, test clips, earlier modules). If one is missing, that missing thing becomes the step.

## 2. Tell the owner the plan (short)
In 3–5 plain-English lines: which step, which files you will create/change, which command will prove it works.
If the step needs anything from the "Ask before you…" list in `AGENTS.md` (heavy install, big model download, paid API, contract change), ask now and wait.

## 3. Build the smallest version that works
- One step only. Don't pre-build later phases or add "nice to have" features.
- For pipeline modules, follow the `pipeline-stage` skill.
- For Khmer text work, follow the `khmer-dubbing-text` skill.
- New dependency → add it to `requirements.txt` with a pinned version, install into `.venv`.

## 4. Verify for real
- Run the module's CLI on the right sample clip, and run `.venv\Scripts\python -m pytest -q` if tests exist.
- Read the actual output (segments.json content, file durations via ffprobe, error messages). Fix and re-run until it passes.
- For audio results, name the exact file the owner should listen to and what to check.
- If you cannot verify (e.g. needs owner's ears, missing clip), say so — do not tick the box.

## 5. Record it
- Tick the box in `PROGRESS.md` and add one log line: `YYYY-MM-DD — what — how verified`.
- If a stage ran for the first time, add its RTF and peak VRAM to the Measurements table.
- If all exit criteria of the phase pass, update **Current phase**.

## 6. Report to the owner
Short, simple English:
- What was built (files as links).
- The command to run it themselves.
- What it showed (real numbers/output).
- What the next step will be.
