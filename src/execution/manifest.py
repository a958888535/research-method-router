from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ResearchRunManifest:
    run_id: str
    created_at: str
    package_root: str
    pipeline_name: str
    route_status: str
    entrypoint: str
    prepared_files: list[str]
    artifact_files: list[str]
    report_files: list[str]
    missing_inputs: list[str]
    dependency_profile: dict[str, Any]


def serialize_value(value: Any) -> Any:
    if is_dataclass(value):
        return {key: serialize_value(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: serialize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serialize_value(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(serialize_value(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
