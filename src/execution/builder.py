"""Run package builder — thin orchestrator that delegates to specialised modules.

Previously a 589-line monolith; now a ~110-line dispatcher.

Public entry points:
- scaffold_run_package()  — build directory structure from a pre-routed decision
- build_run_package()     — end-to-end: route → prepare → scaffold
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from execution.config_builder import build_config
from execution.deserialization import load_routing_decision, routing_decision_from_payload
from execution.manifest import ResearchRunManifest, write_json
from execution.manifest_ops import (
    build_prepared_manifest,
    load_prepared_manifest,
    prepare_run_inputs,
    write_prepared_manifest,
)
from execution.selection import select_pipeline
from execution.templates import (
    ensure_package_dirs,
    now_iso,
    render_clarification_report,
    render_research_brief,
    render_route_summary,
    render_template,
    render_unsupported_report,
    slugify,
)
from preprocessing.export import prepare_inputs
from router.hints import build_route_hints
from router.models import RouteStatus, RoutingDecision
from router.router import MethodRouter
from utils.paths import repo_root, skill_root

# Re-export for backward compatibility
__all__ = [
    "build_run_package",
    "scaffold_run_package",
    "routing_decision_from_payload",
    "load_routing_decision",
    "build_prepared_manifest",
    "write_prepared_manifest",
    "load_prepared_manifest",
    "prepare_run_inputs",
]


def _write_pipeline_files(package_dir: Path, pipeline_name: str, root: Path) -> None:
    templates_root = root / "templates" / "execution"
    replacements = {"repo_root": str(root)}

    common_run = render_template(templates_root / "common" / "run.py.tmpl", replacements)
    (package_dir / "run.py").write_text(common_run, encoding="utf-8")
    (package_dir / "pipeline" / "__init__.py").write_text("", encoding="utf-8")

    if pipeline_name in {"needs_clarification", "unsupported"}:
        return

    task_template = templates_root / pipeline_name / "task.py.tmpl"
    rendered_task = render_template(task_template, replacements)
    (package_dir / "pipeline" / "task.py").write_text(rendered_task, encoding="utf-8")


def _dependency_profile() -> dict[str, list[str]]:
    return {
        "core": ["pandas", "scikit-learn", "PyYAML", "networkx"],
        "image": ["Pillow"],
        "optional": [
            "statsmodels",
            "linearmodels",
            "xgboost",
            "transformers",
            "torch",
            "torch_geometric",
            "sentence_transformers",
        ],
    }


def scaffold_run_package(
    *,
    package_dir: str | Path,
    prompt: str,
    routing_decision: RoutingDecision,
    prepared_manifest: dict[str, Any],
    cli_command: str = "scaffold",
) -> Path:
    root = repo_root()
    resolved_dir = Path(package_dir).resolve()
    ensure_package_dirs(resolved_dir)

    run_id = str(prepared_manifest.get("run_id") or resolved_dir.name)
    created_at = str(prepared_manifest.get("created_at") or now_iso())
    pipeline_name = select_pipeline(routing_decision)

    write_json(
        resolved_dir / "request.json",
        {
            "run_id": run_id,
            "created_at": created_at,
            "prompt": prompt,
            "input_paths": [
                path
                for path in prepared_manifest.get("source_inputs", {}).values()
                if path
            ],
            "cli_command": cli_command,
        },
    )
    write_json(resolved_dir / "routing_decision.json", routing_decision)
    write_prepared_manifest(resolved_dir / "prepared_manifest.json", prepared_manifest)

    config = build_config(
        package_dir=resolved_dir,
        run_id=run_id,
        created_at=created_at,
        prompt=prompt,
        decision=routing_decision,
        prepared_manifest=prepared_manifest,
        pipeline_name=pipeline_name,
    )
    (resolved_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    reports_dir = resolved_dir / "reports"
    (reports_dir / "route_summary.md").write_text(
        render_route_summary(routing_decision, pipeline_name, root),
        encoding="utf-8",
    )
    (reports_dir / "research_brief.md").write_text(
        render_research_brief(prompt, routing_decision, root),
        encoding="utf-8",
    )
    if routing_decision.route_status != RouteStatus.READY:
        (reports_dir / "clarification_report.md").write_text(
            render_clarification_report(routing_decision, root),
            encoding="utf-8",
        )
    elif pipeline_name == "unsupported":
        (reports_dir / "unsupported_report.md").write_text(
            render_unsupported_report(routing_decision),
            encoding="utf-8",
        )

    _write_pipeline_files(resolved_dir, pipeline_name, root)

    manifest = ResearchRunManifest(
        run_id=run_id,
        created_at=created_at,
        package_root=str(resolved_dir),
        pipeline_name=pipeline_name,
        route_status=routing_decision.route_status.value,
        entrypoint="run.py",
        prepared_files=list(prepared_manifest.get("prepared_files", [])),
        artifact_files=[],
        report_files=[
            str(path.relative_to(resolved_dir))
            for path in sorted(reports_dir.glob("*"))
            if path.is_file()
        ],
        missing_inputs=list(prepared_manifest.get("missing_inputs", [])),
        dependency_profile=_dependency_profile(),
    )
    write_json(resolved_dir / "manifest.json", manifest)
    return resolved_dir


def build_run_package(
    *,
    prompt: str,
    output_root: str | Path,
    run_id: str | None = None,
    tabular_input: str | Path | None = None,
    text_input: str | Path | None = None,
    target_column: str | None = None,
    entity_column: str | None = None,
    time_column: str | None = None,
    label_column: str | None = None,
    vision_input: str | Path | None = None,
) -> Path:
    router = MethodRouter.load_default(repo_root())
    routing_decision = router.route(
        prompt,
        hints=build_route_hints(
            tabular_input=str(tabular_input) if tabular_input else None,
            text_input=str(text_input) if text_input else None,
            vision_input=str(vision_input) if vision_input else None,
            target_column=target_column,
            label_column=label_column,
            entity_column=entity_column,
            time_column=time_column,
        ),
    )
    created_at = now_iso()
    resolved_run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{slugify(prompt)}"
    package_dir = Path(output_root).resolve() / resolved_run_id

    prepared_manifest = prepare_run_inputs(
        package_dir=package_dir,
        run_id=resolved_run_id,
        created_at=created_at,
        tabular_input=tabular_input,
        text_input=text_input,
        vision_input=vision_input,
        target_column=target_column,
        entity_column=entity_column,
        time_column=time_column,
        label_column=label_column,
    )
    return scaffold_run_package(
        package_dir=package_dir,
        prompt=prompt,
        routing_decision=routing_decision,
        prepared_manifest=prepared_manifest,
        cli_command="build-run-package",
    )
