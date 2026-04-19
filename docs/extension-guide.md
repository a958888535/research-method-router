# Extension Guide

## Add A New Method Family

1. Add the family to `method_registry.yaml`.
2. Add family bonuses and penalties to `method_rules.yaml`.
3. Add any new intent cues to `intent_schema.yaml`.
4. Add domain priors if the family matters for a target domain.
5. Decide whether the family is routing-only or also ships an executable runtime.
6. If it is executable, wire it into `src/execution/selection.py`.
7. If it is executable, add estimator selection or normalization logic in `src/execution/builder.py`.
8. If it is executable, add `templates/execution/<pipeline>/task.py.tmpl` and the corresponding task implementation in `src/execution/tasks/`.
9. Add routing examples that should select the new family.
10. Add or update tests.

## Add A New Domain Pack

1. Add a new domain entry in `domain_rules.yaml`.
2. Define keywords, baseline variables, metrics, report style, and leakage warnings.
3. Add method-family priors that are strong enough to help but not strong enough to overrule explicit intent.
4. Add example prompts using the new domain.

## Add A New Example

1. Add the prompt and expected family to `examples/routing_examples.yaml`.
2. Run `python scripts/sanity_check_routes.py`.
3. If the example fails, revise either the example wording or the routing rules.

## Add Or Change A Runnable Executor

1. Update the family-to-pipeline mapping in `src/execution/selection.py`.
2. Update runtime estimator normalization in `src/execution/builder.py` if the executor only supports a stable subset of the registry library.
3. Add or update the execution template under `templates/execution/`.
4. Add or update the implementation under `src/execution/tasks/`.
5. Add smoke tests in `tests/test_research_cli_run_package.py`.
6. Add focused behavior tests when the executor has critical edge cases.

## Change The Canonical Skill

1. Edit `.agents/skills/research-method-router/SKILL.md`.
2. Run `python scripts/sync_skill_mirrors.py`.
3. Run `python scripts/validate_router_assets.py`.
4. Run `pytest tests -q`.

## Guardrails For Extensions

- Do not weaken the one-family default.
- Do not add a new family when a submethod would fit inside an existing family.
- Do not let domain priors overpower explicit method or task-family cues.
