"""Template rendering and report generation utilities."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from execution.manifest import write_json
from router.models import RouteStatus, RoutingDecision
from utils.paths import repo_root, skill_root


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\u3400-\u9fff-]+", "-", value.casefold()).strip("-")
    return cleaned[:48] or "research-run"


def render_template(path: Path, replacements: dict[str, str]) -> str:
    rendered = path.read_text(encoding="utf-8")
    for key, value in replacements.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_package_dirs(package_dir: Path) -> None:
    for directory in [
        package_dir / "prepared",
        package_dir / "reports",
        package_dir / "artifacts",
        package_dir / "pipeline",
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def render_route_summary(
    decision: RoutingDecision, pipeline_name: str, root: Path
) -> str:
    template = root / "templates" / "execution" / "common" / "route_summary.md.tmpl"
    clarification_block = ""
    if decision.clarification_reason:
        clarification_block = f"## Clarification\n\n- {decision.clarification_reason}"
    return render_template(
        template,
        {
            "route_status": decision.route_status.value,
            "primary_family": decision.primary_family or "none",
            "pipeline_name": pipeline_name,
            "confidence": str(decision.confidence or "N/A"),
            "domain": decision.domain or "general",
            "task_family": decision.task_family or "unknown",
            "data_types": ", ".join(decision.data_types) or "none",
            "rationale": "\n".join(f"- {item}" for item in decision.rationale)
            or "- No rationale available.",
            "warnings": "\n".join(f"- {item}" for item in decision.warnings)
            or "- none",
            "recommended_estimators": ", ".join(decision.recommended_estimators)
            or "none",
            "recommended_preset_id": decision.recommended_preset_id or "none",
            "clarification_block": clarification_block,
        },
    )


def render_clarification_report(
    decision: RoutingDecision, root: Path
) -> str:
    template = root / "templates" / "execution" / "common" / "clarification_report.md.tmpl"
    questions = "\n".join(f"- {question}" for question in decision.clarification_questions) or "- none"
    return render_template(
        template,
        {
            "clarification_reason": decision.clarification_reason
            or "Need more information before routing.",
            "clarification_questions": questions,
        },
    )


def render_research_brief(
    prompt: str, decision: RoutingDecision, root: Path
) -> str:
    template = skill_root(root) / "templates" / "research-brief.md"
    primary_family = decision.primary_family or (
        decision.ranked_families[0] if decision.ranked_families else "none"
    )
    return render_template(
        template,
        {
            "prompt": prompt,
            "primary_family": primary_family,
            "rationale": "\n".join(f"- {item}" for item in decision.rationale)
            or "- No rationale available.",
            "domain": decision.domain,
            "task_family": decision.task_family,
            "data_types": ", ".join(decision.data_types) or "none",
            "output_style": decision.output_style,
            "preferred_outputs": "\n".join(f"- {item}" for item in decision.preferred_outputs)
            or "- none",
            "warnings": "\n".join(f"- {item}" for item in decision.warnings)
            or "- none",
        },
    )


def render_unsupported_report(decision: RoutingDecision) -> str:
    lines = [
        "# Unsupported Execution Family",
        "",
        f"- Primary family: {decision.primary_family or 'none'}",
        f"- Domain: {decision.domain}",
        f"- Task family: {decision.task_family}",
        f"- Preset: {decision.recommended_preset_id or 'none'}",
        "",
        "## Recommended next step",
        f"- {decision.recommended_next_step or 'Choose a stable executable family scaffold.'}",
    ]
    if decision.warnings:
        lines.extend(["", "## Warnings", *[f"- {warning}" for warning in decision.warnings]])
    return "\n".join(lines).strip() + "\n"
