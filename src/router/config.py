from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _skill_root(root: str | Path | None = None) -> Path:
    if root is None:
        return Path(__file__).resolve().parents[2] / ".agents" / "skills" / "research-method-router"
    return Path(root).resolve() / ".agents" / "skills" / "research-method-router"


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
            if content is None:
                return {}
            return content
    except FileNotFoundError as exc:
        raise RuntimeError(f"YAML asset not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Failed to parse YAML file: {path}") from exc


def load_router_assets(root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    base = _skill_root(root)
    assets = {
        "intent_schema": "intent_schema.yaml",
        "method_rules": "method_rules.yaml",
        "method_registry": "method_registry.yaml",
        "domain_rules": "domain_rules.yaml",
        "task_presets": "task_presets.yaml",
    }
    result: dict[str, dict[str, Any]] = {}
    for key, filename in assets.items():
        try:
            result[key] = load_yaml(base / filename)
        except RuntimeError as exc:
            raise RuntimeError(f"Failed to load router asset '{key}' from {base / filename}: {exc}") from exc
    return result
