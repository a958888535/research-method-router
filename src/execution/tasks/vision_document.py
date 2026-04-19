from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from execution.tasks.shared import load_vision_data, write_json, write_markdown


def _load_binary_image(path: str | Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    array = np.asarray(image, dtype=np.uint8)
    threshold = min(220, int(np.percentile(array, 85)))
    return array < threshold


def _component_stats(binary: np.ndarray) -> list[dict[str, object]]:
    height, width = binary.shape
    visited = np.zeros_like(binary, dtype=bool)
    components: list[dict[str, object]] = []

    for start_y in range(height):
        for start_x in range(width):
            if not binary[start_y, start_x] or visited[start_y, start_x]:
                continue
            queue = deque([(start_y, start_x)])
            visited[start_y, start_x] = True
            pixels: list[tuple[int, int]] = []

            while queue:
                y, x = queue.popleft()
                pixels.append((y, x))
                for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= next_y < height and 0 <= next_x < width and binary[next_y, next_x] and not visited[next_y, next_x]:
                        visited[next_y, next_x] = True
                        queue.append((next_y, next_x))

            if len(pixels) < 40:
                continue

            ys = np.array([y for y, _ in pixels])
            xs = np.array([x for _, x in pixels])
            min_y, max_y = int(ys.min()), int(ys.max())
            min_x, max_x = int(xs.min()), int(xs.max())
            component_mask = binary[min_y : max_y + 1, min_x : max_x + 1]
            row_density = component_mask.mean(axis=1)
            col_density = component_mask.mean(axis=0)
            components.append(
                {
                    "x0": min_x,
                    "y0": min_y,
                    "x1": max_x,
                    "y1": max_y,
                    "pixel_count": int(len(pixels)),
                    "width": int(max_x - min_x + 1),
                    "height": int(max_y - min_y + 1),
                    "row_peaks": int((row_density > 0.35).sum()),
                    "col_peaks": int((col_density > 0.35).sum()),
                    "density": float(component_mask.mean()),
                }
            )
    return components


def _classify_component(component: dict[str, object], page_width: int, page_height: int) -> tuple[str | None, float]:
    width_ratio = float(component["width"]) / max(page_width, 1)
    height_ratio = float(component["height"]) / max(page_height, 1)
    center_y_ratio = (float(component["y0"]) + float(component["y1"])) / 2 / max(page_height, 1)
    row_peaks = int(component["row_peaks"])
    col_peaks = int(component["col_peaks"])
    density = float(component["density"])

    if width_ratio >= 0.55 and height_ratio >= 0.25 and row_peaks >= 4 and col_peaks >= 3:
        score = min(0.99, 0.55 + width_ratio * 0.2 + height_ratio * 0.2 + density * 0.1)
        return "table_region", round(score, 4)
    if width_ratio >= 0.35 and height_ratio <= 0.3 and center_y_ratio >= 0.6:
        score = min(0.99, 0.5 + width_ratio * 0.2 + (1 - height_ratio) * 0.15 + density * 0.15)
        return "signature_block", round(score, 4)
    return None, 0.0


def run_vision_document_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_vision_data(package_dir)
    estimator = str(config.get("modeling", {}).get("runtime_estimator") or config.get("modeling", {}).get("estimator") or "layout")
    document_id_column = str(config["columns"]["vision_document_id_column"])
    page_id_column = str(config["columns"]["page_id_column"])
    prepared_image_path_column = str(config["columns"]["prepared_image_path_column"])

    rows: list[dict[str, object]] = []
    table_count = 0
    signature_count = 0

    for record in frame.itertuples(index=False):
        prepared_image_path = getattr(record, prepared_image_path_column)
        binary = _load_binary_image(prepared_image_path)
        page_height, page_width = binary.shape
        components = _component_stats(binary)
        region_index = 0
        for component in components:
            predicted_label, score = _classify_component(component, page_width, page_height)
            if predicted_label is None:
                continue
            region_index += 1
            if predicted_label == "table_region":
                table_count += 1
            elif predicted_label == "signature_block":
                signature_count += 1
            rows.append(
                {
                    "document_id": getattr(record, document_id_column),
                    "page_id": getattr(record, page_id_column),
                    "region_id": f"{getattr(record, page_id_column)}-r{region_index}",
                    "predicted_label": predicted_label,
                    "score": score,
                    "x0": int(component["x0"]),
                    "y0": int(component["y0"]),
                    "x1": int(component["x1"]),
                    "y1": int(component["y1"]),
                }
            )

    predictions = pd.DataFrame(
        rows,
        columns=[
            "document_id",
            "page_id",
            "region_id",
            "predicted_label",
            "score",
            "x0",
            "y0",
            "x1",
            "y1",
        ],
    )
    metrics = {
        "task_type": "vision_document",
        "variant": estimator if estimator in {"layout", "region", "page_level_classification"} else "layout",
        "page_count": int(len(frame)),
        "region_count": int(len(predictions)),
        "table_region_count": int(table_count),
        "signature_block_count": int(signature_count),
        "detector": "heuristic_region_detector",
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    predictions.to_csv(artifacts_dir / "vision_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "vision_metrics.json", metrics)
    write_markdown(
        reports_dir / "vision_document_report.md",
        [
            "# Vision Document Report",
            "",
            f"- Pages processed: {metrics['page_count']}",
            f"- Regions detected: {metrics['region_count']}",
            f"- Table regions: {metrics['table_region_count']}",
            f"- Signature blocks: {metrics['signature_block_count']}",
            "",
            "## Detector",
            "- Heuristic connected-component detector over standardized page images.",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/vision_predictions.csv",
            "artifacts/vision_metrics.json",
        ],
        "report_files": ["reports/vision_document_report.md", "reports/route_summary.md"],
    }
