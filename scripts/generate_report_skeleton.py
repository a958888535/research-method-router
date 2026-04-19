from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.router import MethodRouter
from utils.paths import repo_root, skill_root


def render_template(template: str, replacements: dict[str, str]) -> str:
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a routing report skeleton.")
    parser.add_argument("--prompt", required=True, help="Research request to route.")
    parser.add_argument("--output", help="Optional output path for the generated markdown.")
    args = parser.parse_args()

    root = repo_root()
    router = MethodRouter.load_default(root)
    decision = router.route(args.prompt)
    template_path = skill_root(root) / "templates" / "result-report.md"
    template = template_path.read_text(encoding="utf-8")

    rendered = render_template(
        template,
        {
            "prompt": args.prompt,
            "primary_family": decision.primary_family,
            "ranked_families": ", ".join(decision.ranked_families),
            "ambiguity_high": str(decision.ambiguity_high),
            "confidence": str(decision.confidence),
            "rationale": "\n".join(f"- {item}" for item in decision.rationale),
            "preferred_outputs": "\n".join(f"- {item}" for item in decision.preferred_outputs),
            "warnings": "\n".join(f"- {item}" for item in decision.warnings)
            or "- No domain-specific warning triggered.",
        },
    )

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(rendered, encoding="utf-8")
        print(f"wrote {output_path}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
