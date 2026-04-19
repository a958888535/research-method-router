from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from execution.manifest import ResearchRunManifest, serialize_value, write_json
from execution.selection import select_pipeline
from preprocessing.export import prepare_inputs
from router.hints import build_route_hints
from router.models import (
    InteractionMode,
    RequestedEstimatorSupport,
    RouteStatus,
    RoutingDecision,
    SpecificationLevel,
    WorkflowMode,
)
from router.router import MethodRouter
from utils.paths import repo_root, skill_root


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\u3400-\u9fff-]+", "-", value.casefold()).strip("-")
    return cleaned[:48] or "research-run"


def _render_template(path: Path, replacements: dict[str, str]) -> str:
    rendered = path.read_text(encoding="utf-8")
    for key, value in replacements.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _ensure_package_dirs(package_dir: Path) -> None:
    for directory in [
        package_dir / "prepared",
        package_dir / "reports",
        package_dir / "artifacts",
        package_dir / "pipeline",
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def _route_summary(decision: RoutingDecision, pipeline_name: str, root: Path) -> str:
    template = root / "templates" / "execution" / "common" / "route_summary.md.tmpl"
    clarification_block = ""
    if decision.clarification_reason:
        clarification_block = f"## Clarification\n\n- {decision.clarification_reason}"
    return _render_template(
        template,
        {
            "route_status": decision.route_status.value,
            "interaction_mode": decision.interaction_mode.value,
            "domain": decision.domain,
            "task_family": decision.task_family,
            "pipeline_name": pipeline_name,
            "ranked_families": ", ".join(decision.ranked_families) or "none",
            "primary_family": decision.primary_family or "none",
            "preset_id": decision.recommended_preset_id or "none",
            "preset_title": decision.recommended_preset_title or "none",
            "preset_variant": decision.preset_pipeline_variant or "none",
            "requested_estimator": decision.requested_estimator or "none",
            "requested_estimator_support": decision.requested_estimator_support.value,
            "runtime_estimator": decision.runtime_estimator or "none",
            "buildable_pipeline": decision.buildable_pipeline or "none",
            "clarification_block": clarification_block,
        },
    )


def _clarification_report(decision: RoutingDecision, root: Path) -> str:
    template = root / "templates" / "execution" / "common" / "clarification_report.md.tmpl"
    questions = "\n".join(f"- {question}" for question in decision.clarification_questions) or "- none"
    return _render_template(
        template,
        {
            "clarification_reason": decision.clarification_reason or "Need more information before routing.",
            "clarification_questions": questions,
        },
    )


def _research_brief(prompt: str, decision: RoutingDecision, root: Path) -> str:
    template = skill_root(root) / "templates" / "research-brief.md"
    primary_family = decision.primary_family or (decision.ranked_families[0] if decision.ranked_families else "none")
    return _render_template(
        template,
        {
            "prompt": prompt,
            "primary_family": primary_family,
            "rationale": "\n".join(f"- {item}" for item in decision.rationale) or "- No rationale available.",
            "domain": decision.domain,
            "task_family": decision.task_family,
            "data_types": ", ".join(decision.data_types) or "none",
            "output_style": decision.output_style,
            "preferred_outputs": "\n".join(f"- {item}" for item in decision.preferred_outputs) or "- none",
            "warnings": "\n".join(f"- {item}" for item in decision.warnings) or "- none",
        },
    )


def _unsupported_report(decision: RoutingDecision) -> str:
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


def _select_deep_learning_estimator(prepared_manifest: dict[str, Any], prompt: str) -> str:
    tabular = prepared_manifest.get("tabular") or {}
    text = prepared_manifest.get("text") or {}
    normalized_prompt = prompt.casefold()
    sequence_cues = (
        "lstm",
        "gru",
        "rnn",
        "tcn",
        "seq2seq",
        "deepar",
        "tft",
        "informer",
        "autoformer",
        "patchtst",
        "forecast",
    )

    if text.get("label_column"):
        return "torch_text_mlp"
    if tabular.get("time_column") and any(cue in normalized_prompt for cue in sequence_cues):
        return "torch_lstm"
    return "torch_tabular_mlp"


def routing_decision_from_payload(payload: dict[str, Any]) -> RoutingDecision:
    return RoutingDecision(
        route_status=RouteStatus(payload["route_status"]),
        primary_family=payload.get("primary_family"),
        ranked_families=list(payload.get("ranked_families", [])),
        ambiguity_high=bool(payload.get("ambiguity_high", False)),
        confidence=payload.get("confidence"),
        domain=str(payload.get("domain", "finance")),
        task_family=str(payload.get("task_family", "explanatory")),
        data_types=list(payload.get("data_types", [])),
        output_style=str(payload.get("output_style", "report")),
        preferred_outputs=list(payload.get("preferred_outputs", [])),
        rationale=list(payload.get("rationale", [])),
        warnings=list(payload.get("warnings", [])),
        clarification_reason=payload.get("clarification_reason"),
        clarification_questions=list(payload.get("clarification_questions", [])),
        recommended_next_step=payload.get("recommended_next_step"),
        missing_slots=list(payload.get("missing_slots", [])),
        conflicting_families=list(payload.get("conflicting_families", [])),
        workflow_mode=WorkflowMode(payload.get("workflow_mode", WorkflowMode.DIAGNOSE_THEN_SCAFFOLD.value)),
        interaction_mode=InteractionMode(payload.get("interaction_mode", InteractionMode.CONSULTATIVE_GUIDANCE.value)),
        specification_level=SpecificationLevel(payload.get("specification_level", SpecificationLevel.IMPLICIT.value)),
        recommended_estimators=list(payload.get("recommended_estimators", [])),
        requested_estimator=payload.get("requested_estimator"),
        requested_estimator_support=RequestedEstimatorSupport(
            payload.get("requested_estimator_support", RequestedEstimatorSupport.NATIVE.value)
        ),
        runtime_estimator=payload.get("runtime_estimator"),
        recommended_preset_id=payload.get("recommended_preset_id"),
        recommended_preset_title=payload.get("recommended_preset_title"),
        recommended_preset_summary=payload.get("recommended_preset_summary"),
        recommended_pipeline_name=payload.get("recommended_pipeline_name"),
        buildable_pipeline=payload.get("buildable_pipeline"),
        preset_pipeline_variant=payload.get("preset_pipeline_variant"),
        preset_execution_mode=payload.get("preset_execution_mode"),
        preset_required_inputs=list(payload.get("preset_required_inputs", [])),
        preset_optional_inputs=list(payload.get("preset_optional_inputs", [])),
        setup_questions=list(payload.get("setup_questions", [])),
        setup_checklist=list(payload.get("setup_checklist", [])),
        required_inputs=list(payload.get("required_inputs", [])),
        next_actions=list(payload.get("next_actions", [])),
    )


def load_routing_decision(path: str | Path) -> RoutingDecision:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return routing_decision_from_payload(payload)


def build_prepared_manifest(
    *,
    package_dir: Path,
    run_id: str,
    created_at: str,
    bundle: Any,
    source_inputs: dict[str, str | None],
) -> dict[str, Any]:
    prepared_dir = package_dir / "prepared"
    return {
        "run_id": run_id,
        "created_at": created_at,
        "package_root": str(package_dir),
        "prepared_dir": str(prepared_dir),
        "source_inputs": source_inputs,
        "prepared_files": [
            str(path.relative_to(package_dir))
            for path in sorted(prepared_dir.glob("*"))
            if path.is_file()
        ],
        "derived_files": {
            "split_assignment_path": str(prepared_dir / "split_assignment.csv")
            if (prepared_dir / "split_assignment.csv").exists()
            else None,
            "split_recommendation_path": str(prepared_dir / "split_recommendation.csv")
            if (prepared_dir / "split_recommendation.csv").exists()
            else None,
            "label_profile_path": str(prepared_dir / "label_profile.csv")
            if (prepared_dir / "label_profile.csv").exists()
            else None,
            "text_chunks_path": str(prepared_dir / "text_chunks.csv")
            if (prepared_dir / "text_chunks.csv").exists()
            else None,
        },
        "missing_inputs": list(bundle.missing_reasons.values()),
        "tabular": serialize_value(bundle.tabular) if bundle.tabular else None,
        "text": serialize_value(bundle.text) if bundle.text else None,
        "vision": serialize_value(bundle.vision) if bundle.vision else None,
    }


def write_prepared_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    resolved = Path(path).resolve()
    write_json(resolved, manifest)
    return resolved


def load_prepared_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_run_inputs(
    *,
    package_dir: str | Path,
    run_id: str,
    created_at: str | None = None,
    tabular_input: str | Path | None = None,
    text_input: str | Path | None = None,
    vision_input: str | Path | None = None,
    target_column: str | None = None,
    entity_column: str | None = None,
    time_column: str | None = None,
    label_column: str | None = None,
) -> dict[str, Any]:
    resolved_dir = Path(package_dir).resolve()
    _ensure_package_dirs(resolved_dir)

    bundle = prepare_inputs(
        output_dir=resolved_dir / "prepared",
        tabular_input=tabular_input,
        text_input=text_input,
        vision_input=vision_input,
        target_column=target_column,
        entity_column=entity_column,
        time_column=time_column,
        label_column=label_column,
    )
    prepared_manifest = build_prepared_manifest(
        package_dir=resolved_dir,
        run_id=run_id,
        created_at=created_at or _now(),
        bundle=bundle,
        source_inputs={
            "tabular_input": str(tabular_input) if tabular_input else None,
            "text_input": str(text_input) if text_input else None,
            "vision_input": str(vision_input) if vision_input else None,
        },
    )
    write_prepared_manifest(resolved_dir / "prepared_manifest.json", prepared_manifest)
    return prepared_manifest


def _select_estimator(
    pipeline_name: str,
    prepared_manifest: dict[str, Any],
    target_column: str | None,
    prompt: str,
    decision: RoutingDecision,
) -> str:
    if decision.runtime_estimator:
        return decision.runtime_estimator

    tabular = prepared_manifest.get("tabular") or {}
    if pipeline_name == "regression":
        if target_column and tabular.get("entity_column") and tabular.get("time_column"):
            return "fixed_effects"
        return "ols"
    if pipeline_name == "deep_learning":
        return _select_deep_learning_estimator(prepared_manifest, prompt)
    mapping = {
        "tabular_prediction": "baseline_plus_tree",
        "text_classification": "tfidf_logistic_regression",
        "text_retrieval": "tfidf_sparse_retrieval",
        "configurational_qca": "fsQCA",
        "necessity_nca": "ceiling_line_baseline",
        "social_network_analysis": "centrality_community",
        "graph_learning": "link_prediction",
        "vision_document": "layout",
        "mixed_method_synthesis": "cross_modal_synthesis_brief",
        "unsupported": "manual_followup",
        "needs_clarification": "clarification_required",
    }
    return mapping.get(pipeline_name, "generic")


def _build_config(
    *,
    package_dir: Path,
    run_id: str,
    created_at: str,
    prompt: str,
    decision: RoutingDecision,
    prepared_manifest: dict[str, Any],
    pipeline_name: str,
) -> dict[str, Any]:
    tabular = prepared_manifest.get("tabular") or {}
    text = prepared_manifest.get("text") or {}
    vision = prepared_manifest.get("vision") or {}
    derived_files = prepared_manifest.get("derived_files") or {}
    prepared_dir = Path(prepared_manifest["prepared_dir"])
    edge_list_path = prepared_dir / "edge_list_clean.csv"
    selected_estimator = _select_estimator(
        pipeline_name,
        prepared_manifest,
        tabular.get("target_column"),
        prompt,
        decision,
    )

    return {
        "run": {
            "run_id": run_id,
            "created_at": created_at,
            "package_root": str(package_dir),
            "prompt": prompt,
        },
        "task": {
            "route_status": decision.route_status.value,
            "primary_family": decision.primary_family,
            "pipeline_name": pipeline_name,
            "pipeline_variant": decision.preset_pipeline_variant,
            "task_family": decision.task_family,
            "domain": decision.domain,
            "data_types": decision.data_types,
            "workflow_mode": decision.workflow_mode.value,
            "interaction_mode": decision.interaction_mode.value,
            "preset_id": decision.recommended_preset_id,
            "preset_title": decision.recommended_preset_title,
            "preset_execution_mode": decision.preset_execution_mode,
            "preset_required_inputs": decision.preset_required_inputs,
            "preset_optional_inputs": decision.preset_optional_inputs,
            "buildable_pipeline": decision.buildable_pipeline,
        },
        "data": {
            "prepared_dir": str(prepared_dir),
            "tabular_path": tabular.get("cleaned_path"),
            "text_path": text.get("cleaned_path"),
            "vision_path": vision.get("cleaned_path"),
            "edge_list_path": str(edge_list_path) if edge_list_path.exists() else None,
            "split_assignment_path": derived_files.get("split_assignment_path"),
            "split_recommendation_path": derived_files.get("split_recommendation_path"),
            "label_profile_path": derived_files.get("label_profile_path"),
            "text_chunks_path": derived_files.get("text_chunks_path"),
        },
        "columns": {
            "target_column": tabular.get("target_column"),
            "entity_column": tabular.get("entity_column"),
            "time_column": tabular.get("time_column"),
            "text_column": text.get("text_column", "text"),
            "document_id_column": text.get("document_id_column", "document_id"),
            "label_column": text.get("label_column"),
            "vision_document_id_column": vision.get("document_id_column", "document_id"),
            "page_id_column": vision.get("page_id_column", "page_id"),
            "image_path_column": vision.get("image_path_column", "image_path"),
            "prepared_image_path_column": vision.get("prepared_image_path_column", "prepared_image_path"),
            "vision_label_column": vision.get("label_column"),
        },
        "modeling": {
            "estimator": selected_estimator,
            "requested_estimator": decision.requested_estimator,
            "requested_estimator_support": decision.requested_estimator_support.value,
            "runtime_estimator": decision.runtime_estimator or selected_estimator,
            "recommended_estimators": decision.recommended_estimators,
            "random_state": 42,
        },
        "guidance": {
            "required_inputs": decision.required_inputs,
            "next_actions": decision.next_actions,
            "setup_questions": decision.setup_questions,
        },
        "outputs": {
            "reports_dir": str(package_dir / "reports"),
            "artifacts_dir": str(package_dir / "artifacts"),
        },
    }


def _write_pipeline_files(package_dir: Path, pipeline_name: str, root: Path) -> None:
    templates_root = root / "templates" / "execution"
    replacements = {"repo_root": str(root)}

    common_run = _render_template(templates_root / "common" / "run.py.tmpl", replacements)
    (package_dir / "run.py").write_text(common_run, encoding="utf-8")
    (package_dir / "pipeline" / "__init__.py").write_text("", encoding="utf-8")

    if pipeline_name in {"needs_clarification", "unsupported"}:
        return

    task_template = templates_root / pipeline_name / "task.py.tmpl"
    rendered_task = _render_template(task_template, replacements)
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
    _ensure_package_dirs(resolved_dir)

    run_id = str(prepared_manifest.get("run_id") or resolved_dir.name)
    created_at = str(prepared_manifest.get("created_at") or _now())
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

    config = _build_config(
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
        _route_summary(routing_decision, pipeline_name, root),
        encoding="utf-8",
    )
    (reports_dir / "research_brief.md").write_text(
        _research_brief(prompt, routing_decision, root),
        encoding="utf-8",
    )
    if routing_decision.route_status != RouteStatus.READY:
        (reports_dir / "clarification_report.md").write_text(
            _clarification_report(routing_decision, root),
            encoding="utf-8",
        )
    elif pipeline_name == "unsupported":
        (reports_dir / "unsupported_report.md").write_text(
            _unsupported_report(routing_decision),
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
    created_at = _now()
    resolved_run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{_slugify(prompt)}"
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
