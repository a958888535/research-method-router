from __future__ import annotations

import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils.paths import repo_root, skill_root


def validate_yaml(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        yaml.safe_load(handle)


def main() -> None:
    root = repo_root()
    canonical = skill_root(root) / "SKILL.md"
    mirrors = [
        root / ".claude" / "skills" / "research-method-router" / "SKILL.md",
        root / "skills" / "research-method-router" / "SKILL.md",
    ]
    yaml_files = [
        skill_root(root) / "intent_schema.yaml",
        skill_root(root) / "method_rules.yaml",
        skill_root(root) / "method_registry.yaml",
        skill_root(root) / "domain_rules.yaml",
        skill_root(root) / "task_presets.yaml",
        skill_root(root) / "examples" / "routing_examples.yaml",
    ]

    for path in [canonical, *mirrors, *yaml_files]:
        if not path.exists():
            raise SystemExit(f"missing required asset: {path}")

    canonical_text = canonical.read_text(encoding="utf-8")
    for mirror in mirrors:
        mirror_text = mirror.read_text(encoding="utf-8")
        if mirror_text != canonical_text:
            raise SystemExit(f"skill mirror mismatch: {mirror}")

    for yaml_file in yaml_files:
        validate_yaml(yaml_file)

    print("router assets validated")


if __name__ == "__main__":
    main()
