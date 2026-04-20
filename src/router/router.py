from __future__ import annotations

from pathlib import Path
from typing import Any

from router.config import load_router_assets
from router.guidance import (
    build_clarification_questions,
    infer_interaction_mode,
    infer_specification_level,
    infer_workflow_mode,
    next_actions_for_decision,
    recommended_estimators_for_family,
    recommended_next_step_for_workflow,
    setup_checklist_for_workflow,
    setup_questions_for_family,
    support_rationale,
)
from router.hints import RouteContextHints
from router.intent import clarification_questions, parse_intent
from router.models import RouteStatus, RoutingDecision
from router.presets import TaskPresetLibrary
from router.registry import MethodRegistry


class MethodRouter:
    def __init__(
        self,
        *,
        intent_schema: dict[str, Any],
        method_rules: dict[str, Any],
        domain_rules: dict[str, Any],
        registry: MethodRegistry,
        preset_library: TaskPresetLibrary,
    ) -> None:
        self.intent_schema = intent_schema
        self.method_rules = method_rules
        self.domain_rules = domain_rules
        self.registry = registry
        self.preset_library = preset_library

    @classmethod
    def load_default(cls, root: str | Path | None = None) -> "MethodRouter":
        assets = load_router_assets(root)
        return cls(
            intent_schema=assets["intent_schema"],
            method_rules=assets["method_rules"],
            domain_rules=assets["domain_rules"],
            registry=MethodRegistry.from_payload(assets["method_registry"]),
            preset_library=TaskPresetLibrary.from_payload(assets["task_presets"]),
        )

    def _candidate_families_for_clarification(self, intent: Any) -> list[str]:
        candidates: dict[str, float] = {}

        for family, matches in intent.explicit_family_matches.items():
            if matches:
                candidates[family] = candidates.get(family, 0.0) + len(matches) + 5.0

        for task_family in intent.active_task_families:
            for family, bonus in self.method_rules["task_family_rules"].get(task_family, {}).items():
                candidates[family] = candidates.get(family, 0.0) + float(bonus)

        if not candidates:
            domain_payload = self.domain_rules["domains"].get(intent.domain, {})
            for family, bonus in domain_payload.get("method_family_priors", {}).items():
                candidates[family] = candidates.get(family, 0.0) + float(bonus)

        ordered = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
        shortlist_limit = self.method_rules["selection_policy"]["shortlist_limit"]
        return [family for family, _ in ordered[:shortlist_limit]]

    def _preset_payload(
        self,
        *,
        prompt: str,
        family: str | None,
        task_family: str,
        data_types: list[str],
        recommended_estimators: list[str],
        explicit_family_matches: dict[str, list[str]],
    ) -> tuple[object | None, list[str], str | None, str | None, Any]:
        preset = self.preset_library.select(
            prompt=prompt,
            family=family,
            task_family=task_family,
            data_types=data_types,
        )

        explicit_for_family = explicit_family_matches.get(family or "", [])
        if preset is not None and preset.estimator_preferences and not explicit_for_family:
            recommended_estimators = preset.estimator_preferences[:3]

        requested_estimator = recommended_estimators[0] if recommended_estimators else None
        runtime_estimator = self.preset_library.runtime_estimator_for(
            family=family,
            requested_estimator=requested_estimator,
            preset=preset,
            task_family=task_family,
            data_types=data_types,
        )
        support = self.preset_library.classify_estimator_support(
            requested_estimator=requested_estimator,
            runtime_estimator=runtime_estimator,
            preset=preset,
            explicit_matches=explicit_for_family,
        )
        return preset, recommended_estimators, requested_estimator, runtime_estimator, support

    def route(self, prompt: str, *, hints: RouteContextHints | None = None) -> RoutingDecision:
        explicit_family_matches = self.registry.match_families(prompt)
        intent = parse_intent(
            prompt,
            intent_schema=self.intent_schema,
            domain_rules=self.domain_rules,
            explicit_family_matches=explicit_family_matches,
            hints=hints,
        )
        policy = self.method_rules["selection_policy"]
        domain_payload = self.domain_rules["domains"].get(intent.domain, {})
        specification_level = infer_specification_level(explicit_family_matches, self.registry)
        workflow_mode = infer_workflow_mode(intent.route_status, specification_level)
        interaction_mode = infer_interaction_mode(intent.route_status, specification_level)

        if intent.route_status != RouteStatus.READY:
            if intent.route_status == RouteStatus.UNKNOWN:
                rationale = [
                    "The prompt does not yet contain enough stable cues about the research goal, data structure, or preferred method path."
                ]
                clarification_reason = "The current request is too underspecified to assign a reliable primary method family."
                ranked_families: list[str] = []
            else:
                rationale = [
                    "The prompt contains either cross-family conflicts or missing design inputs that block a stable one-family decision."
                ]
                clarification_reason = (
                    "Detected competing method-family signals that need prioritization."
                    if intent.conflicting_families
                    else "Detected missing design slots that are required before choosing one primary family."
                )
                ranked_families = self._candidate_families_for_clarification(intent)

            guidance_family = ranked_families[0] if ranked_families else None
            guidance_metadata = self.registry.get(guidance_family) if guidance_family else None
            recommended_estimators = recommended_estimators_for_family(
                family=guidance_family,
                task_family=intent.task_family,
                data_types=intent.data_types,
                explicit_family_matches=explicit_family_matches,
                registry=self.registry,
            )
            (
                preset,
                recommended_estimators,
                requested_estimator,
                runtime_estimator,
                support,
            ) = self._preset_payload(
                prompt=prompt,
                family=guidance_family,
                task_family=intent.task_family,
                data_types=intent.data_types,
                recommended_estimators=recommended_estimators,
                explicit_family_matches=explicit_family_matches,
            )
            required_inputs = list(preset.required_inputs) if preset else []
            next_actions = next_actions_for_decision(
                route_status=intent.route_status,
                workflow_mode=workflow_mode,
                required_inputs=required_inputs,
                buildable_pipeline=preset.pipeline_name if preset and preset.execution_mode == "runnable" else None,
            )
            mapping_note = support_rationale(
                support,
                requested_estimator=requested_estimator,
                runtime_estimator=runtime_estimator,
            )
            if mapping_note:
                rationale.append(mapping_note)
            return RoutingDecision(
                route_status=intent.route_status,
                primary_family=guidance_family if intent.route_status == RouteStatus.NEED_CLARIFICATION else None,
                ranked_families=ranked_families,
                ambiguity_high=intent.route_status == RouteStatus.NEED_CLARIFICATION,
                confidence=None,
                domain=intent.domain,
                task_family=intent.task_family,
                data_types=intent.data_types,
                output_style=intent.output_style,
                preferred_outputs=guidance_metadata.default_outputs if guidance_metadata else [],
                rationale=rationale,
                warnings=list(domain_payload.get("leakage_warnings", []))[:4],
                clarification_reason=clarification_reason,
                clarification_questions=build_clarification_questions(
                    route_status=intent.route_status,
                    missing_slots=intent.missing_slots,
                    conflicting_families=intent.conflicting_families,
                    family=guidance_family,
                    intent_schema=self.intent_schema,
                )
                or (clarification_questions(self.intent_schema) if intent.route_status == RouteStatus.NEED_CLARIFICATION else []),
                recommended_next_step=recommended_next_step_for_workflow(
                    route_status=intent.route_status,
                    workflow_mode=workflow_mode,
                ),
                missing_slots=intent.missing_slots,
                conflicting_families=intent.conflicting_families,
                workflow_mode=workflow_mode,
                interaction_mode=interaction_mode,
                specification_level=specification_level,
                recommended_estimators=recommended_estimators,
                requested_estimator=requested_estimator,
                requested_estimator_support=support,
                runtime_estimator=runtime_estimator,
                recommended_preset_id=preset.preset_id if preset else None,
                recommended_preset_title=preset.title if preset else None,
                recommended_preset_summary=preset.summary if preset else None,
                recommended_pipeline_name=preset.pipeline_name if preset else None,
                buildable_pipeline=preset.pipeline_name if preset and preset.execution_mode == "runnable" else None,
                preset_pipeline_variant=preset.pipeline_variant if preset else None,
                preset_execution_mode=preset.execution_mode if preset else None,
                preset_required_inputs=required_inputs,
                preset_optional_inputs=list(preset.optional_inputs) if preset else [],
                setup_questions=setup_questions_for_family(
                    family=guidance_family,
                    workflow_mode=workflow_mode,
                ),
                setup_checklist=setup_checklist_for_workflow(
                    family=guidance_family,
                    workflow_mode=workflow_mode,
                ),
                required_inputs=required_inputs,
                next_actions=next_actions,
            )

        scores = {family: 0.0 for family in self.registry.method_families}
        reasons = {family: [] for family in self.registry.method_families}
        active_task_families = intent.active_task_families or [intent.task_family]
        active_task_family_set = set(active_task_families)

        def add(family: str, delta: float, reason: str) -> None:
            scores[family] += delta
            reasons[family].append(reason)

        if explicit_family_matches:
            for family, matches in explicit_family_matches.items():
                add(
                    family,
                    policy["bonus_rules"]["explicit_family_match"],
                    f"Explicit family or estimator cue: {', '.join(matches)}.",
                )

        for task_family in active_task_families:
            for family, bonus in self.method_rules["task_family_rules"].get(task_family, {}).items():
                add(family, bonus, f"Task family '{task_family}' favors {family}.")

        for data_type in intent.data_types:
            for family, bonus in self.method_rules["data_type_rules"].get(data_type, {}).items():
                add(family, bonus, f"Data type '{data_type}' favors {family}.")

        for family, bonus in self.method_rules["output_style_rules"].get(intent.output_style, {}).items():
            add(family, bonus, f"Requested output style '{intent.output_style}' aligns with {family}.")

        for family, bonus in domain_payload.get("method_family_priors", {}).items():
            add(family, bonus, f"Domain prior for '{intent.domain}' nudges {family}.")

        if intent.interpretability_required:
            for family, bonus in policy["bonus_rules"]["interpretability_preference"].items():
                add(family, bonus, "Interpretability preference increases weight.")
            for family, penalty in policy["penalty_rules"]["interpretability_sensitive"].items():
                add(family, penalty, "Interpretability preference penalizes opaque methods.")

        if intent.deep_learning_requested:
            add("deep_learning", policy["bonus_rules"]["deep_learning_request"], "User requested deep learning.")

        if intent.mixed_method_requested:
            add(
                "mixed_method_synthesis",
                policy["bonus_rules"]["mixed_method_request"],
                "User explicitly requested mixed-method integration.",
            )

        if intent.small_sample_flag:
            for family, penalty in policy["penalty_rules"]["small_sample"].items():
                add(family, penalty, "Small-sample cue discourages data-hungry models.")

        if "predictive" in active_task_family_set and "time_series" in intent.data_types and not intent.deep_learning_requested:
            add(
                "econometrics",
                policy["bonus_rules"]["simple_baseline_preference"]["econometrics"],
                "Forecasting defaults to classical time-series baselines before deep models.",
            )

        if active_task_family_set & {"predictive", "anomaly_detection", "exploratory_unsupervised"} and not intent.deep_learning_requested:
            add(
                "classical_ml",
                policy["bonus_rules"]["simple_baseline_preference"]["classical_ml"],
                "Prediction-centric tasks prefer established ML baselines before complex models.",
            )

        if "mixed_method" not in active_task_family_set and not intent.mixed_method_requested:
            for family, penalty in policy["penalty_rules"]["non_mixed_method_request"].items():
                add(family, penalty, "No mixed-method cue detected.")

        if "text_corpus" not in intent.data_types:
            for family, penalty in policy["penalty_rules"]["non_text_request"].items():
                add(family, penalty, "No text corpus cue detected.")

        if "document_images" not in intent.data_types:
            for family, penalty in policy["penalty_rules"]["non_visual_request"].items():
                add(family, penalty, "No visual document cue detected.")

        if "graph_prediction" not in active_task_family_set:
            for family, penalty in policy["penalty_rules"]["non_graph_prediction_request"].items():
                add(family, penalty, "Request is not graph-predictive.")

        if "relational" not in active_task_family_set:
            for family, penalty in policy["penalty_rules"]["non_relational_request"].items():
                add(family, penalty, "Request is not descriptive network analysis.")

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        # ── mixed-method priority override ──────────────────────────
        # When the user explicitly signals mixed-method intent (e.g. "combine
        # quantitative and qualitative"), mixed_method_synthesis should win
        # over any single-method family even if that family scores higher due
        # to strong explicit-family cues like "回归".
        if intent.mixed_method_requested:
            mm_score = scores.get("mixed_method_synthesis", 0.0)
            if mm_score > 0:
                best_family, best_score = ordered[0]
                if best_family != "mixed_method_synthesis":
                    # Boost mixed_method_synthesis above the current leader
                    scores["mixed_method_synthesis"] = best_score + 1.0
                    reasons["mixed_method_synthesis"].append(
                        "Mixed-method flag overrides single-family preference."
                    )
                    ordered = sorted(
                        scores.items(), key=lambda item: item[1], reverse=True
                    )

        primary_family, primary_score = ordered[0]

        minimum_score = policy["minimum_positive_score"]
        fallback_triggered = False
        if primary_score < minimum_score:
            fallback_triggered = True
            primary_family = policy["fallback_family"]
            primary_score = minimum_score
            reasons[primary_family].append("Fallback family used because no stronger signal was present.")
            ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            ordered = [(primary_family, primary_score), *[(family, score) for family, score in ordered if family != primary_family]]

        second_score = ordered[1][1] if len(ordered) > 1 else -999.0
        ambiguity_gap = primary_score - second_score
        ambiguity_high = ambiguity_gap <= policy["ambiguity_gap"]

        ranked_families = [
            family
            for family, _score in ordered[: policy["shortlist_limit"] if ambiguity_high else 1]
        ]

        warnings = list(domain_payload.get("leakage_warnings", []))
        if fallback_triggered:
            confidence = max(0.51, min(0.65, round(0.6 + (ambiguity_gap / 10.0), 2)))
        else:
            confidence = max(0.51, min(0.99, round(0.6 + (ambiguity_gap / 10.0), 2)))
        metadata = self.registry.get(primary_family)
        workflow_mode = infer_workflow_mode(RouteStatus.READY, specification_level)
        interaction_mode = infer_interaction_mode(RouteStatus.READY, specification_level)
        recommended_estimators = recommended_estimators_for_family(
            family=primary_family,
            task_family=intent.task_family,
            data_types=intent.data_types,
            explicit_family_matches=explicit_family_matches,
            registry=self.registry,
        )
        (
            preset,
            recommended_estimators,
            requested_estimator,
            runtime_estimator,
            support,
        ) = self._preset_payload(
            prompt=prompt,
            family=primary_family,
            task_family=intent.task_family,
            data_types=intent.data_types,
            recommended_estimators=recommended_estimators,
            explicit_family_matches=explicit_family_matches,
        )
        if support_rationale(support, requested_estimator=requested_estimator, runtime_estimator=runtime_estimator):
            reasons[primary_family].append(
                support_rationale(support, requested_estimator=requested_estimator, runtime_estimator=runtime_estimator)
            )
        required_inputs = list(preset.required_inputs) if preset else []
        buildable_pipeline = preset.pipeline_name if preset and preset.execution_mode == "runnable" else None
        next_actions = next_actions_for_decision(
            route_status=RouteStatus.READY,
            workflow_mode=workflow_mode,
            required_inputs=required_inputs,
            buildable_pipeline=buildable_pipeline,
        )

        return RoutingDecision(
            route_status=RouteStatus.READY,
            primary_family=primary_family,
            ranked_families=ranked_families,
            ambiguity_high=ambiguity_high,
            confidence=confidence,
            domain=intent.domain,
            task_family=intent.task_family,
            data_types=intent.data_types,
            output_style=intent.output_style,
            preferred_outputs=metadata.default_outputs,
            rationale=reasons[primary_family][:6],
            warnings=warnings[:4],
            recommended_next_step=recommended_next_step_for_workflow(
                route_status=RouteStatus.READY,
                workflow_mode=workflow_mode,
            ),
            missing_slots=intent.missing_slots,
            conflicting_families=intent.conflicting_families,
            workflow_mode=workflow_mode,
            interaction_mode=interaction_mode,
            specification_level=specification_level,
            recommended_estimators=recommended_estimators,
            requested_estimator=requested_estimator,
            requested_estimator_support=support,
            runtime_estimator=runtime_estimator,
            recommended_preset_id=preset.preset_id if preset else None,
            recommended_preset_title=preset.title if preset else None,
            recommended_preset_summary=preset.summary if preset else None,
            recommended_pipeline_name=preset.pipeline_name if preset else None,
            buildable_pipeline=buildable_pipeline,
            preset_pipeline_variant=preset.pipeline_variant if preset else None,
            preset_execution_mode=preset.execution_mode if preset else None,
            preset_required_inputs=required_inputs,
            preset_optional_inputs=list(preset.optional_inputs) if preset else [],
            setup_questions=setup_questions_for_family(
                family=primary_family,
                workflow_mode=workflow_mode,
            ),
            setup_checklist=setup_checklist_for_workflow(
                family=primary_family,
                workflow_mode=workflow_mode,
            ),
            required_inputs=required_inputs,
            next_actions=next_actions,
        )
