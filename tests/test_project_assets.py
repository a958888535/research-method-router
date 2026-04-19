from __future__ import annotations

import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills" / "research-method-router"
CANONICAL_SKILL = SKILL_ROOT / "SKILL.md"

REQUIRED_FILES = [
    ROOT / "AGENTS.md",
    ROOT / "CLAUDE.md",
    ROOT / "README.md",
    ROOT / "docs" / "architecture.md",
    ROOT / "docs" / "method-selection-policy.md",
    ROOT / "docs" / "routing-logic.md",
    ROOT / "docs" / "compatibility.md",
    ROOT / "docs" / "supported-methods.md",
    ROOT / "docs" / "extension-guide.md",
    ROOT / "docs" / "install-codex.md",
    ROOT / "docs" / "install-claude-code.md",
    ROOT / "docs" / "install-openclaw.md",
    ROOT / "docs" / "install-hermes.md",
    CANONICAL_SKILL,
    SKILL_ROOT / "intent_schema.yaml",
    SKILL_ROOT / "method_rules.yaml",
    SKILL_ROOT / "method_registry.yaml",
    SKILL_ROOT / "domain_rules.yaml",
    SKILL_ROOT / "task_presets.yaml",
    SKILL_ROOT / "examples" / "routing_examples.yaml",
    SKILL_ROOT / "templates" / "research-brief.md",
    SKILL_ROOT / "templates" / "result-report.md",
    SKILL_ROOT / "references" / "method-taxonomy.md",
    SKILL_ROOT / "references" / "portability-notes.md",
    SKILL_ROOT / "scripts" / "README.md",
    ROOT / ".claude" / "skills" / "research-method-router" / "SKILL.md",
    ROOT / "skills" / "research-method-router" / "SKILL.md",
    ROOT / "scripts" / "sync_skill_mirrors.py",
    ROOT / "scripts" / "validate_router_assets.py",
    ROOT / "scripts" / "generate_report_skeleton.py",
    ROOT / "scripts" / "sanity_check_routes.py",
    ROOT / "scripts" / "research_cli.py",
    ROOT / "templates" / "execution" / "common" / "run.py.tmpl",
    ROOT / "templates" / "execution" / "common" / "route_summary.md.tmpl",
    ROOT / "templates" / "execution" / "common" / "clarification_report.md.tmpl",
    ROOT / "templates" / "execution" / "regression" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "tabular_prediction" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "text_classification" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "deep_learning" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "configurational_qca" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "necessity_nca" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "social_network_analysis" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "graph_learning" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "vision_document" / "task.py.tmpl",
    ROOT / "templates" / "execution" / "mixed_method_synthesis" / "task.py.tmpl",
    ROOT / "src" / "reports" / "diagnosis.py",
    ROOT / "src" / "router" / "hints.py",
    ROOT / "src" / "router" / "presets.py",
    ROOT / "src" / "utils" / "graph.py",
    ROOT / "src" / "execution" / "tasks" / "vision_document.py",
    ROOT / "src" / "preprocessing" / "vision.py",
    ROOT / "src" / "preprocessing" / "splits.py",
] 


def test_required_project_files_exist() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_FILES if not path.exists()]
    assert not missing, f"Missing required files: {missing}"


def test_skill_mirrors_match_canonical() -> None:
    canonical = CANONICAL_SKILL.read_text(encoding="utf-8")
    mirrors = [
        ROOT / ".claude" / "skills" / "research-method-router" / "SKILL.md",
        ROOT / "skills" / "research-method-router" / "SKILL.md",
    ]

    for mirror in mirrors:
        assert mirror.read_text(encoding="utf-8") == canonical


def test_yaml_assets_are_valid_and_examples_are_sufficient() -> None:
    yaml_files = [
        SKILL_ROOT / "intent_schema.yaml",
        SKILL_ROOT / "method_rules.yaml",
        SKILL_ROOT / "method_registry.yaml",
        SKILL_ROOT / "domain_rules.yaml",
        SKILL_ROOT / "task_presets.yaml",
        SKILL_ROOT / "examples" / "routing_examples.yaml",
    ]

    parsed = {}
    for path in yaml_files:
        with path.open("r", encoding="utf-8") as handle:
            parsed[path.name] = yaml.safe_load(handle)

    examples = parsed["routing_examples.yaml"]["examples"]
    assert len(examples) >= 25


def test_method_registry_covers_required_families_and_methods() -> None:
    registry_path = SKILL_ROOT / "method_registry.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))

    families = {entry["method_family"]: entry for entry in registry["method_families"]}
    expected_families = {
        "econometrics",
        "configurational_qca",
        "necessity_nca",
        "classical_ml",
        "deep_learning",
        "nlp_document_ai",
        "social_network_analysis",
        "graph_learning",
        "vision_document",
        "mixed_method_synthesis",
    }
    assert expected_families.issubset(families)

    assert "OLS" in families["econometrics"]["methods"]
    assert "two_way_fixed_effects" in families["econometrics"]["methods"]
    assert "fsQCA" in families["configurational_qca"]["methods"]
    assert "NCA" in families["necessity_nca"]["methods"]
    assert "XGBoost" in families["classical_ml"]["methods"]
    assert "Temporal Fusion Transformer" in families["deep_learning"]["methods"]
    assert "FinBERT" in families["nlp_document_ai"]["methods"]
    assert "Louvain" in families["social_network_analysis"]["methods"]
    assert "GCN" in families["graph_learning"]["methods"]
    assert "ViT" in families["vision_document"]["methods"]


def test_pyproject_metadata_and_package_discovery_match_research_router() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = payload["project"]
    setuptools_find = payload["tool"]["setuptools"]["packages"]["find"]

    assert project["name"] == "research-method-router"
    assert "research method router" in project["description"].lower()
    assert "src" in setuptools_find["where"]
    assert any(pattern.startswith("router") for pattern in setuptools_find["include"])


def test_docs_distinguish_registry_coverage_from_runnable_executors() -> None:
    supported_methods = (ROOT / "docs" / "supported-methods.md").read_text(encoding="utf-8")
    routing_logic = (ROOT / "docs" / "routing-logic.md").read_text(encoding="utf-8")
    extension_guide = (ROOT / "docs" / "extension-guide.md").read_text(encoding="utf-8")

    assert "Registry Method Library" in supported_methods
    assert "Currently Runnable Executors" in supported_methods
    assert "need_clarification" in routing_logic
    assert "selection.py" in extension_guide
    assert "templates/execution" in extension_guide
