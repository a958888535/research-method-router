# Skill Scripts

This skill is instruction-first. The scripts are optional helpers that support maintenance and validation:

- `scripts/sync_skill_mirrors.py`
  Copies the canonical skill into the Claude and generic AgentSkills mirrors.
- `scripts/validate_router_assets.py`
  Verifies that required files exist, YAML is valid, and mirrors are consistent.
- `scripts/generate_report_skeleton.py`
  Produces a report stub from a routed decision.
- `scripts/sanity_check_routes.py`
  Runs the router against curated examples and checks expected families.

Agents should not rely on these scripts to understand the skill. They exist to keep the repository auditable and easy to maintain.
