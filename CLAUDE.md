@AGENTS.md

## Claude Code specifics

Project skills in `.claude/skills/` — use them:

| Skill | Use when |
|---|---|
| `next-step` | The owner says "continue", "next step", "build the next part", or starts a new session. |
| `pipeline-stage` | Creating or changing any module in `pipeline/` or `streaming/`. |
| `khmer-dubbing-text` | Touching translation, TTS input text, glossaries, or any Khmer string. |

- Use the PowerShell tool for Windows commands; run Python through `.venv\Scripts\python`.
- Use the scratchpad for throwaway experiments, not the repo root.
