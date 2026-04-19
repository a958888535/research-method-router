from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils.paths import repo_root


def main() -> None:
    root = repo_root()
    canonical = root / ".agents" / "skills" / "research-method-router" / "SKILL.md"
    mirrors = [
        root / ".claude" / "skills" / "research-method-router" / "SKILL.md",
        root / "skills" / "research-method-router" / "SKILL.md",
    ]

    contents = canonical.read_text(encoding="utf-8")
    for mirror in mirrors:
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_text(contents, encoding="utf-8")
        print(f"synced {mirror.relative_to(root)}")


if __name__ == "__main__":
    main()
