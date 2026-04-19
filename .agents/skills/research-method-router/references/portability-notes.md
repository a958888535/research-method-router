# Portability Notes

The canonical skill is designed to be safe across Codex, Claude Code, OpenClaw, and Hermes.

## Portability Rules

1. Keep frontmatter minimal.
   Only `name` and `description` are required in the canonical `SKILL.md`.
2. Keep platform-specific behavior outside the canonical skill.
   Put agent-specific notes in `AGENTS.md`, `CLAUDE.md`, or installation docs.
3. Mirror the skill verbatim.
   `.claude/skills/research-method-router/SKILL.md` and `skills/research-method-router/SKILL.md` must remain byte-for-byte identical to the canonical skill.
4. Keep the registry and policy files relative to the skill folder.
   This lets Agent-Skills-style runtimes discover adjacent YAML without vendor-specific imports.
5. Make scripts optional helpers, not the main system.
   The core logic is defined by the skill text and YAML policy layer.

## Platform Mapping

- Codex
  Uses `AGENTS.md` plus `.agents/skills/...`.
- Claude Code
  Uses `CLAUDE.md` plus `.claude/skills/...`.
- OpenClaw
  Can consume the canonical skill folder or the generic `skills/...` mirror.
- Hermes
  Uses the generic AgentSkills-compatible folder layout under `skills/...`.

## Source Of Truth

The source of truth is:

`/.agents/skills/research-method-router/SKILL.md`

All mirrors should be refreshed from that file using `scripts/sync_skill_mirrors.py`.
