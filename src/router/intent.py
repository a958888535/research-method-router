from __future__ import annotations

import re
import unicodedata
from typing import Any

from router.hints import RouteContextHints
from router.models import IntentProfile, RouteStatus


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[a-z]")


def _is_cjk(char: str) -> bool:
    return bool(_CJK_RE.match(char))


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def normalize_text(text: str) -> str:
    normalized: list[str] = []
    last_was_space = False

    for raw_char in text.casefold():
        category = unicodedata.category(raw_char)
        if category.startswith("C"):
            if not last_was_space:
                normalized.append(" ")
                last_was_space = True
            continue
        if raw_char.isspace():
            if not last_was_space:
                normalized.append(" ")
                last_was_space = True
            continue
        if raw_char.isalnum() or _is_cjk(raw_char):
            normalized.append(raw_char)
            last_was_space = False
            continue
        if not last_was_space:
            normalized.append(" ")
            last_was_space = True

    return re.sub(r"\s+", " ", "".join(normalized)).strip()


def _normalize_cue(cue: str) -> str:
    return normalize_text(cue)


def _contains(normalized_text: str, normalized_cue: str) -> bool:
    if not normalized_cue:
        return False
    if _contains_cjk(normalized_cue):
        return normalized_cue in normalized_text
    if " " not in normalized_cue and len(normalized_cue) <= 4:
        return f" {normalized_cue} " in f" {normalized_text} "
    return normalized_cue in normalized_text


def _matching_cues(normalized_text: str, cues: list[str]) -> list[str]:
    matches = []
    for cue in cues:
        normalized_cue = _normalize_cue(cue)
        if _contains(normalized_text, normalized_cue):
            matches.append(cue)
    return matches


def _infer_language_signals(normalized_text: str, intent_schema: dict[str, Any]) -> list[str]:
    signals: list[str] = []
    if _CJK_RE.search(normalized_text):
        signals.append("cjk")
    if _LATIN_RE.search(normalized_text):
        signals.append("latin")

    for label, cues in intent_schema.get("language_rules", {}).get("cue_sets", {}).items():
        if _matching_cues(normalized_text, cues):
            signals.append(label)

    return sorted(set(signals))


def _infer_domain(
    normalized_text: str, domain_rules: dict[str, Any]
) -> tuple[str, dict[str, list[str]], int]:
    cue_trace: dict[str, list[str]] = {}
    best_domain = "finance"
    best_score = -1

    for domain, payload in domain_rules["domains"].items():
        matches = _matching_cues(normalized_text, payload.get("keywords", []))
        cue_trace[domain] = matches
        if len(matches) > best_score:
            best_domain = domain
            best_score = len(matches)

    return best_domain, cue_trace, max(best_score, 0)


def _infer_task_family(
    normalized_text: str, intent_schema: dict[str, Any]
) -> tuple[str, dict[str, list[str]], list[str]]:
    cue_trace: dict[str, list[str]] = {}
    best_family = intent_schema["defaults"]["task_family"]
    best_score = -1
    active_families: list[str] = []

    for family, payload in intent_schema["task_families"].items():
        matches = _matching_cues(normalized_text, payload.get("cues", []))
        cue_trace[family] = matches
        if matches:
            active_families.append(family)
        if len(matches) > best_score:
            best_family = family
            best_score = len(matches)

    return best_family, cue_trace, active_families


def _infer_data_types(
    normalized_text: str, intent_schema: dict[str, Any]
) -> tuple[list[str], dict[str, list[str]]]:
    found: list[str] = []
    trace: dict[str, list[str]] = {}
    for data_type, cues in intent_schema["data_type_cues"].items():
        matches = _matching_cues(normalized_text, cues)
        trace[data_type] = matches
        if matches:
            found.append(data_type)
    return found, trace


def _apply_context_hints_to_data_types(
    data_types: list[str],
    trace: dict[str, list[str]],
    hints: RouteContextHints | None,
) -> list[str]:
    if hints is None:
        return data_types

    hinted_types = hints.hinted_data_types()
    for data_type in hinted_types:
        trace.setdefault(data_type, [])
        trace[data_type].append("context_hint")
        if data_type not in data_types:
            data_types.append(data_type)
    return data_types


def _infer_output_style(
    normalized_text: str, intent_schema: dict[str, Any]
) -> tuple[str, dict[str, list[str]]]:
    best_style = intent_schema["defaults"]["output_style"]
    best_score = -1
    trace: dict[str, list[str]] = {}
    for style, cues in intent_schema["output_style_cues"].items():
        matches = _matching_cues(normalized_text, cues)
        trace[style] = matches
        if len(matches) > best_score:
            best_style = style
            best_score = len(matches)
    return best_style, trace


def _flag(normalized_text: str, intent_schema: dict[str, Any], key: str) -> bool:
    return bool(_matching_cues(normalized_text, intent_schema["flags"].get(key, [])))


def _task_conflict_detected(
    active_task_families: list[str],
    explicit_family_matches: dict[str, list[str]],
    intent_schema: dict[str, Any],
) -> bool:
    family_set = set(active_task_families)
    explicit_families = set(explicit_family_matches)
    for rule in intent_schema.get("clarification_rules", {}).get("conflicting_task_groups", []):
        rule_set = set(rule)
        if not rule_set.issubset(family_set):
            continue
        if rule_set == {"relational", "graph_prediction"} and "graph_learning" in explicit_families:
            continue
        if rule_set == {"explanatory", "predictive"} and explicit_families == {"econometrics"}:
            continue
        if rule_set == {"causal_panel", "predictive"} and explicit_families == {"econometrics"}:
            continue
        return True
    return False


def _default_clarification_questions(intent_schema: dict[str, Any]) -> list[str]:
    return intent_schema.get("clarification_rules", {}).get(
        "default_questions",
        [
            "你的目标是解释因果/机制，还是做预测/分类？",
            "你的输入数据主要是表格、文本，还是两者都有？",
            "你更看重可解释性，还是预测效果？",
        ],
    )


def _determine_missing_slots(
    *,
    active_task_families: list[str],
    data_types: list[str],
    explicit_family_matches: dict[str, list[str]],
    matched_cues_count: int,
    intent_schema: dict[str, Any],
    hints: RouteContextHints | None,
) -> list[str]:
    missing_slots: list[str] = []

    if matched_cues_count == 0:
        return missing_slots

    if not active_task_families and not explicit_family_matches:
        missing_slots.append("research_goal")

    clarification_rules = intent_schema.get("clarification_rules", {})
    require_data_type_for_tasks = set(clarification_rules.get("require_data_type_for_tasks", []))
    if (
        not data_types
        and set(active_task_families) & require_data_type_for_tasks
        and not explicit_family_matches
    ):
        missing_slots.append("data_type")

    if not active_task_families and not data_types:
        missing_slots.append("analysis_preference")

    return list(dict.fromkeys(missing_slots))


def parse_intent(
    prompt: str,
    *,
    intent_schema: dict[str, Any],
    domain_rules: dict[str, Any],
    explicit_family_matches: dict[str, list[str]] | None = None,
    hints: RouteContextHints | None = None,
) -> IntentProfile:
    normalized = normalize_text(prompt)
    explicit_family_matches = explicit_family_matches or {}

    domain, domain_trace, domain_score = _infer_domain(normalized, domain_rules)
    task_family, task_trace, active_task_families = _infer_task_family(normalized, intent_schema)
    data_types, data_trace = _infer_data_types(normalized, intent_schema)
    data_types = _apply_context_hints_to_data_types(data_types, data_trace, hints)
    output_style, output_trace = _infer_output_style(normalized, intent_schema)
    language_signals = _infer_language_signals(normalized, intent_schema)
    hint_cue_count = 0 if hints is None else len(hints.hinted_data_types()) + int(hints.has_outcome_signal())

    matched_cues_count = (
        domain_score
        + sum(len(matches) for matches in task_trace.values())
        + sum(len(matches) for matches in data_trace.values())
        + sum(len(matches) for matches in output_trace.values())
        + sum(len(matches) for matches in explicit_family_matches.values())
        + hint_cue_count
    )

    missing_slots = _determine_missing_slots(
        active_task_families=active_task_families,
        data_types=data_types,
        explicit_family_matches=explicit_family_matches,
        matched_cues_count=matched_cues_count,
        intent_schema=intent_schema,
        hints=hints,
    )

    conflicting_families = sorted(explicit_family_matches)
    if _task_conflict_detected(active_task_families, explicit_family_matches, intent_schema):
        route_status = RouteStatus.NEED_CLARIFICATION
    elif matched_cues_count <= intent_schema.get("unknown_rules", {}).get("max_total_cues_for_unknown", 0):
        route_status = RouteStatus.UNKNOWN
    elif missing_slots:
        route_status = RouteStatus.NEED_CLARIFICATION
    else:
        route_status = RouteStatus.READY

    if route_status == RouteStatus.NEED_CLARIFICATION and not conflicting_families:
        conflicting_families = [
            family
            for family, matches in explicit_family_matches.items()
            if matches
        ]

    return IntentProfile(
        raw_request=prompt,
        normalized_request=normalized,
        domain=domain,
        task_family=task_family,
        data_types=data_types or [intent_schema["defaults"]["data_type"]],
        output_style=output_style,
        interpretability_required=_flag(normalized, intent_schema, "interpretability"),
        deep_learning_requested=_flag(normalized, intent_schema, "deep_learning"),
        mixed_method_requested=_flag(normalized, intent_schema, "mixed_method"),
        small_sample_flag=_flag(normalized, intent_schema, "small_sample"),
        explicit_family_matches=explicit_family_matches,
        cue_trace={
            "domain": domain_trace.get(domain, []),
            "task": task_trace.get(task_family, []),
            "data_types": [cue for matches in data_trace.values() for cue in matches],
            "output_style": output_trace.get(output_style, []),
        },
        language_signals=language_signals,
        matched_cues_count=matched_cues_count,
        missing_slots=missing_slots,
        conflicting_families=conflicting_families,
        route_status=route_status,
        active_task_families=active_task_families,
    )


def clarification_questions(intent_schema: dict[str, Any]) -> list[str]:
    return _default_clarification_questions(intent_schema)
