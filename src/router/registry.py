from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from router.intent import normalize_text


def normalize_token(token: str) -> str:
    return normalize_text(token)


def _contains_cjk(text: str) -> bool:
    return any("\u3400" <= char <= "\u9fff" for char in text)


@dataclass(slots=True)
class MethodFamilyMetadata:
    method_family: str
    label: str
    aliases: list[str]
    methods: list[str]
    supported_tasks: list[str]
    supported_data_types: list[str]
    default_outputs: list[str]
    implementation_backend: str
    default_metrics: list[str]
    fallback_rules: list[str]
    raw: dict[str, Any]


class MethodRegistry:
    def __init__(self, method_families: dict[str, MethodFamilyMetadata]) -> None:
        self.method_families = method_families

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "MethodRegistry":
        families: dict[str, MethodFamilyMetadata] = {}
        for entry in payload["method_families"]:
            metadata = MethodFamilyMetadata(
                method_family=entry["method_family"],
                label=entry["label"],
                aliases=entry.get("aliases", []),
                methods=entry.get("methods", []),
                supported_tasks=entry.get("supported_tasks", []),
                supported_data_types=entry.get("supported_data_types", []),
                default_outputs=entry.get("default_outputs", []),
                implementation_backend=entry.get("implementation_backend", "python"),
                default_metrics=entry.get("default_metrics", []),
                fallback_rules=entry.get("fallback_rules", []),
                raw=entry,
            )
            families[metadata.method_family] = metadata
        return cls(families)

    def get(self, family: str) -> MethodFamilyMetadata:
        return self.method_families[family]

    def match_families(self, prompt: str) -> dict[str, list[str]]:
        normalized_prompt = normalize_token(prompt)
        matches: dict[str, list[str]] = {}
        for family, metadata in self.method_families.items():
            tokens = [family, metadata.label, *metadata.aliases, *metadata.methods]
            found = []
            for token in tokens:
                normalized = normalize_token(token)
                if not normalized:
                    continue
                if _contains_cjk(normalized):
                    token_matches = normalized in normalized_prompt
                elif " " not in normalized and len(normalized) <= 4:
                    # CJK prompts have no spaces around short abbreviations (qca, esg, nca…)
                    if _contains_cjk(normalized_prompt):
                        token_matches = normalized in normalized_prompt
                    else:
                        token_matches = f" {normalized} " in f" {normalized_prompt} "
                else:
                    token_matches = normalized in normalized_prompt
                if token_matches:
                    found.append(token)
            if found:
                matches[family] = sorted(set(found))
        return matches
