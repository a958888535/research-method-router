from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from preprocessing.export import prepare_inputs  # noqa: E402


def _write_tabular_sources(tmp_path: Path) -> tuple[Path, Path]:
    frame = pd.DataFrame(
        {
            "Firm ID": ["A", "A", "B", "B"],
            "Year": [2022, 2023, 2022, 2023],
            "Governance Score": [70, 72, 61, 65],
            "Leverage": [0.20, None, 0.45, 0.42],
            "Disclosure Score": [78.2, 81.1, 63.5, 66.4],
        }
    )
    csv_path = tmp_path / "panel.csv"
    xlsx_path = tmp_path / "panel.xlsx"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    frame.to_excel(xlsx_path, index=False)
    return csv_path, xlsx_path


def _write_text_sources(tmp_path: Path) -> tuple[Path, Path]:
    rows = [
        {"document_id": "d1", "text": "net zero target verified by third party", "label": 0},
        {"document_id": "d2", "text": "industry leading green vision without metrics", "label": 1},
        {"document_id": "d2", "text": "industry leading green vision without metrics", "label": 1},
        {"document_id": "d3", "text": "  ", "label": 0},
        {"document_id": "d4", "text": "carbon reduction plan and audited emissions", "label": 0},
    ]
    csv_path = tmp_path / "reports.csv"
    jsonl_path = tmp_path / "reports.jsonl"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return csv_path, jsonl_path


def _write_edge_sources(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "Source": ["A", "A", "B", "C"],
            "Target": ["B", "C", "C", "D"],
            "Weight": [1, 2, 1, 1],
            "Year": [2023, 2023, 2023, 2023],
        }
    )
    path = tmp_path / "edges.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_vision_sources(tmp_path: Path) -> Path:
    image_dir = tmp_path / "vision_pages"
    image_dir.mkdir(parents=True, exist_ok=True)

    table_path = image_dir / "table_page.png"
    signature_path = image_dir / "signature_page.png"

    table_image = Image.new("RGB", (320, 420), "white")
    table_draw = ImageDraw.Draw(table_image)
    for x in [40, 120, 200, 280]:
        table_draw.line((x, 60, x, 260), fill="black", width=2)
    for y in [60, 110, 160, 210, 260]:
        table_draw.line((40, y, 280, y), fill="black", width=2)
    table_image.save(table_path)

    signature_image = Image.new("RGB", (320, 420), "white")
    signature_draw = ImageDraw.Draw(signature_image)
    signature_draw.rectangle((20, 300, 300, 380), outline="black", width=1)
    signature_draw.line((50, 340, 90, 320, 140, 360, 200, 330, 250, 350), fill="black", width=3)
    signature_image.save(signature_path)

    manifest = pd.DataFrame(
        [
            {"document_id": "doc-1", "page_id": "p1", "image_path": str(table_path), "doc_type": "table_page"},
            {"document_id": "doc-2", "page_id": "p1", "image_path": str(signature_path), "doc_type": "signature_page"},
        ]
    )
    manifest_path = tmp_path / "vision_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return manifest_path


def test_prepare_inputs_exports_stable_csv_bundle(tmp_path: Path) -> None:
    tabular_csv, _ = _write_tabular_sources(tmp_path)
    text_csv, _ = _write_text_sources(tmp_path)
    output_dir = tmp_path / "prepared"

    bundle = prepare_inputs(
        output_dir=output_dir,
        tabular_input=tabular_csv,
        text_input=text_csv,
        target_column="Disclosure Score",
        entity_column="Firm ID",
        time_column="Year",
        label_column="label",
    )

    assert bundle.tabular is not None
    assert bundle.text is not None
    assert (output_dir / "tabular_clean.csv").exists()
    assert (output_dir / "text_clean.csv").exists()
    assert (output_dir / "feature_manifest.csv").exists()
    assert (output_dir / "data_dictionary.csv").exists()
    assert (output_dir / "preprocess_report.md").exists()
    assert (output_dir / "split_recommendation.csv").exists()
    assert (output_dir / "split_assignment.csv").exists()
    assert (output_dir / "label_profile.csv").exists()
    assert (output_dir / "text_chunks.csv").exists()

    assert (output_dir / "tabular_clean.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (output_dir / "text_clean.csv").read_bytes().startswith(b"\xef\xbb\xbf")

    tabular_clean = pd.read_csv(output_dir / "tabular_clean.csv")
    text_clean = pd.read_csv(output_dir / "text_clean.csv")
    feature_manifest = pd.read_csv(output_dir / "feature_manifest.csv")
    data_dictionary = pd.read_csv(output_dir / "data_dictionary.csv")
    split_recommendation = pd.read_csv(output_dir / "split_recommendation.csv")
    split_assignment = pd.read_csv(output_dir / "split_assignment.csv")
    label_profile = pd.read_csv(output_dir / "label_profile.csv")
    text_chunks = pd.read_csv(output_dir / "text_chunks.csv")

    assert list(tabular_clean.columns) == [
        "firm_id",
        "year",
        "governance_score",
        "leverage",
        "disclosure_score",
    ]
    assert "text_length_chars" in text_clean.columns
    assert len(text_clean) == 3
    assert "panel_time_holdout" in set(split_recommendation["split_strategy"])
    assert "text_stratified_holdout" in set(split_recommendation["split_strategy"])
    assert {"source_modality", "split_name", "split_strategy"}.issubset(split_assignment.columns)
    assert {"train", "test"}.issubset(set(split_assignment["split_name"]))
    assert not label_profile.empty
    assert not text_chunks.empty
    assert {"chunk_id", "document_id", "chunk_order", "chunk_text"}.issubset(text_chunks.columns)
    assert {"feature_name", "feature_role", "source_modality"}.issubset(feature_manifest.columns)
    assert {"column_name", "normalized_name", "detected_type", "role"}.issubset(data_dictionary.columns)


def test_prepare_inputs_supports_xlsx_and_jsonl_sources(tmp_path: Path) -> None:
    _, tabular_xlsx = _write_tabular_sources(tmp_path)
    _, text_jsonl = _write_text_sources(tmp_path)
    output_dir = tmp_path / "prepared_alt"

    bundle = prepare_inputs(
        output_dir=output_dir,
        tabular_input=tabular_xlsx,
        text_input=text_jsonl,
        target_column="Disclosure Score",
        entity_column="Firm ID",
        time_column="Year",
        label_column="label",
    )

    assert bundle.tabular is not None
    assert bundle.text is not None
    assert bundle.tabular.row_count == 4
    assert bundle.text.document_count == 3
    report_text = (output_dir / "preprocess_report.md").read_text(encoding="utf-8")
    assert "Tabular rows: 4" in report_text
    assert "Text documents: 3" in report_text
    assert "Split recommendations:" in report_text


def test_prepare_inputs_exports_edge_list_when_graph_columns_exist(tmp_path: Path) -> None:
    edge_csv = _write_edge_sources(tmp_path)
    output_dir = tmp_path / "prepared_graph"

    bundle = prepare_inputs(output_dir=output_dir, tabular_input=edge_csv)

    assert bundle.tabular is not None
    assert (output_dir / "edge_list_clean.csv").exists()
    edge_list = pd.read_csv(output_dir / "edge_list_clean.csv")
    assert list(edge_list.columns[:3]) == ["source", "target", "weight"]
    assert len(edge_list) == 4


def test_prepare_inputs_exports_vision_manifest_and_metadata(tmp_path: Path) -> None:
    vision_manifest = _write_vision_sources(tmp_path)
    output_dir = tmp_path / "prepared_vision"

    bundle = prepare_inputs(output_dir=output_dir, vision_input=vision_manifest)

    assert bundle.vision is not None
    assert (output_dir / "vision_clean.csv").exists()
    vision_clean = pd.read_csv(output_dir / "vision_clean.csv")
    feature_manifest = pd.read_csv(output_dir / "feature_manifest.csv")
    data_dictionary = pd.read_csv(output_dir / "data_dictionary.csv")

    assert {"document_id", "page_id", "image_path", "width", "height", "aspect_ratio"}.issubset(vision_clean.columns)
    assert len(vision_clean) == 2
    assert "vision" in set(feature_manifest["source_modality"])
    assert "vision" in set(data_dictionary["source_modality"])
