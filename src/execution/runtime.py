from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import yaml

from execution.builder import routing_decision_from_payload
from execution.manifest import write_json
from execution.prepared_schema import validate_prepared_assets
from execution.selection import select_pipeline


def _load_pipeline_module(package_dir: Path):
    task_path = package_dir / "pipeline" / "task.py"
    if not task_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"research_run_{package_dir.name}", task_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load pipeline task from {task_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Missing required package file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _update_manifest(package_dir: Path, *, artifact_files: list[str], report_files: list[str]) -> None:
    manifest_path = package_dir / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["artifact_files"] = sorted(set(artifact_files))
    manifest["report_files"] = sorted(set(report_files))
    write_json(manifest_path, manifest)


def _validate_package_contract(
    package_dir: Path,
    *,
    config: dict[str, Any],
    manifest: dict[str, Any],
    routing_payload: dict[str, Any],
) -> None:
    decision = routing_decision_from_payload(routing_payload)
    expected_pipeline = select_pipeline(decision)
    errors: list[str] = []

    if manifest.get("run_id") != config.get("run", {}).get("run_id"):
        errors.append("manifest.json and config.yaml disagree on run_id.")
    if manifest.get("pipeline_name") != config.get("task", {}).get("pipeline_name"):
        errors.append("manifest.json and config.yaml disagree on pipeline_name.")
    if manifest.get("route_status") != config.get("task", {}).get("route_status"):
        errors.append("manifest.json and config.yaml disagree on route_status.")
    if manifest.get("pipeline_name") != expected_pipeline:
        errors.append("routing_decision.json implies a different pipeline_name than manifest.json.")
    if config.get("task", {}).get("pipeline_name") != expected_pipeline:
        errors.append("routing_decision.json implies a different pipeline_name than config.yaml.")

    task_path = package_dir / "pipeline" / "task.py"
    if expected_pipeline not in {"needs_clarification", "unsupported"} and not task_path.exists():
        errors.append("Missing pipeline/task.py; scaffold did not produce an executable task entrypoint.")

    errors.extend(validate_prepared_assets(config))

    if errors:
        raise RuntimeError("Run package contract is invalid:\n- " + "\n- ".join(errors))


def run_package(package_dir: str | Path) -> dict[str, object]:
    resolved_dir = Path(package_dir).resolve()
    config_path = resolved_dir / "config.yaml"
    if not config_path.exists():
        raise RuntimeError(f"Missing required package file: {config_path.name}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = _load_json(resolved_dir / "manifest.json")
    routing_payload = _load_json(resolved_dir / "routing_decision.json")
    _validate_package_contract(
        resolved_dir,
        config=config,
        manifest=manifest,
        routing_payload=routing_payload,
    )

    pipeline_name = str(config["task"]["pipeline_name"])
    if config["task"]["route_status"] != "ready":
        report_path = resolved_dir / "reports" / "clarification_report.md"
        _update_manifest(
            resolved_dir,
            artifact_files=[],
            report_files=[str(report_path.relative_to(resolved_dir))] if report_path.exists() else [],
        )
        return {"status": "needs_clarification"}

    if pipeline_name == "unsupported":
        report_path = resolved_dir / "reports" / "unsupported_report.md"
        _update_manifest(
            resolved_dir,
            artifact_files=[],
            report_files=[str(report_path.relative_to(resolved_dir))] if report_path.exists() else [],
        )
        return {"status": "unsupported"}

    module = _load_pipeline_module(resolved_dir)
    if module is None or not hasattr(module, "run_pipeline"):
        raise RuntimeError(f"Pipeline task is missing run_pipeline(): {resolved_dir}")

    result = module.run_pipeline(resolved_dir, config)
    _update_manifest(
        resolved_dir,
        artifact_files=result.get("artifact_files", []),
        report_files=result.get("report_files", []),
    )
    return result
