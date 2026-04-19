# Install For Codex

## Use This Repository Directly

Codex reads:

- `AGENTS.md`
- `.agents/skills/research-method-router/`

If this repository is the active workspace, no extra installation step is required.

## Vendor Into Another Repository

Copy these paths:

- `AGENTS.md`
- `.agents/skills/research-method-router/`
- optional: `src/`, `tests/`, `scripts/`, `docs/`

Then validate:

```powershell
pytest tests -q
python scripts/validate_router_assets.py
```
