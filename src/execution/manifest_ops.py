"""Prepared manifest build / read / write operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from execution.manifest import serialize_value, write_json
from execution.templates import ensure_package_dirs, now_iso
from preprocessing.export import prepare_inputs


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
    ensure_package_dirs(resolved_dir)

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
        created_at=created_at or now_iso(),
        bundle=bundle,
        source_inputs={
            "tabular_input": str(tabular_input) if tabular_input else None,
            "text_input": str(text_input) if text_input else None,
            "vision_input": str(vision_input) if vision_input else None,
        },
    )
    write_prepared_manifest(resolved_dir / "prepared_manifest.json", prepared_manifest)
    return prepared_manifest
