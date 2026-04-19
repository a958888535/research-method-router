# Install For Claude Code

Claude Code reads:

- `CLAUDE.md`
- `.claude/skills/research-method-router/`

## Minimal Install

Copy:

- `CLAUDE.md`
- `AGENTS.md`
- `.claude/skills/research-method-router/SKILL.md`

## Recommended Full Install

Also copy:

- `.agents/skills/research-method-router/`
- `src/`
- `scripts/`
- `tests/`

The Claude-visible mirror should remain identical to the canonical skill. Run:

```powershell
python scripts/sync_skill_mirrors.py
python scripts/validate_router_assets.py
```
