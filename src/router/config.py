from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from utils.paths import skill_root


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_router_assets(root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    base = skill_root(root)
    return {
        "intent_schema": load_yaml(base / "intent_schema.yaml"),
        "method_rules": load_yaml(base / "method_rules.yaml"),
        "method_registry": load_yaml(base / "method_registry.yaml"),
        "domain_rules": load_yaml(base / "domain_rules.yaml"),
        "task_presets": load_yaml(base / "task_presets.yaml"),
    }
