from __future__ import annotations

from pathlib import Path


def repo_root(start: str | Path | None = None) -> Path:
    if start is None:
        return Path(__file__).resolve().parents[2]
    return Path(start).resolve()


def skill_root(start: str | Path | None = None) -> Path:
    return repo_root(start) / ".agents" / "skills" / "research-method-router"
