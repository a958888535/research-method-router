from __future__ import annotations

import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.router import MethodRouter
from utils.paths import repo_root, skill_root


def main() -> None:
    root = repo_root()
    router = MethodRouter.load_default(root)
    examples_path = skill_root(root) / "examples" / "routing_examples.yaml"
    examples = yaml.safe_load(examples_path.read_text(encoding="utf-8"))["examples"]

    mismatches = []
    for example in examples:
        decision = router.route(example["prompt"])
        if decision.primary_family != example["expected_method_family"]:
            mismatches.append((example["prompt"], example["expected_method_family"], decision.primary_family))

    if mismatches:
        for prompt, expected, actual in mismatches:
            print(f"mismatch: expected={expected} actual={actual} prompt={prompt}")
        raise SystemExit(1)

    print(f"validated {len(examples)} routing examples")


if __name__ == "__main__":
    main()
