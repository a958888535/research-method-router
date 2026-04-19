# Compatibility

## Goal

Keep one canonical skill definition that can be reused across multiple agent ecosystems without vendor lock-in.

## File Mapping

| Platform | Instruction File | Skill Folder |
|---|---|---|
| Codex | `AGENTS.md` | `.agents/skills/research-method-router/` |
| Claude Code | `CLAUDE.md` | `.claude/skills/research-method-router/` |
| OpenClaw | optional top-level docs | `skills/research-method-router/` or canonical folder |
| Hermes | optional top-level docs | `skills/research-method-router/` |

## Portability Rules

1. Keep frontmatter minimal.
   Only `name` and `description` are required in the canonical skill.
2. Avoid vendor-specific tool names inside the canonical skill.
3. Put platform-specific instructions in top-level agent files and install docs.
4. Keep the YAML policy files adjacent to the canonical skill.
5. Mirror the canonical skill verbatim.

## Why `CLAUDE.md` Imports `@AGENTS.md`

This keeps the behavioral doctrine in one place. Claude-specific notes stay small and focused while the global routing rules remain shared.

## OpenClaw And Hermes

Both OpenClaw and Hermes can consume the generic `skills/` layout. The mirror exists so the repository can be reused without requiring the `.agents/` path convention.
