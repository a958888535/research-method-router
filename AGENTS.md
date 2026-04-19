# Research Method Router Agent Rules

## Mission

Route research requests in finance, accounting, carbon-finance, ESG, and adjacent social science to one primary method family that best matches the research goal, data structure, domain, and output style.

## Method-Selection Doctrine

1. Full capability coverage with sparse activation.
   Maintain a broad library of supported methods, but never activate all families by default.
2. One primary family per request.
   Choose a single method family unless ambiguity is genuinely high.
3. Bounded ambiguity.
   If ambiguity is real, return a ranked shortlist of at most three families and still default to the strongest one.
4. Simplicity before escalation.
   Prefer interpretable, academically established baselines before more complex models unless the user explicitly requests a more advanced family.
5. Family boundaries matter.
   Keep SNA separate from GNN, QCA separate from NCA, and text NLP separate from vision/document imaging unless the request explicitly crosses those boundaries.

## Strong Family Preferences

- Use `econometrics` for explanatory, hypothesis-testing, panel, quasi-experimental, and classical time-series questions.
- Use `configurational_qca` for equifinality and conjunctural-causation questions.
- Use `necessity_nca` for prerequisite and threshold questions.
- Use `classical_ml` for prediction, clustering, anomaly detection, and unsupervised structure discovery when deep learning is not clearly warranted.
- Use `deep_learning` only for explicit deep-model requests or data shapes that strongly justify it.
- Use `nlp_document_ai` for disclosure mining, text classification, retrieval, and extraction in finance and ESG corpora.
- Use `social_network_analysis` for centrality, community detection, brokerage, and descriptive network structure.
- Use `graph_learning` for graph-predictive tasks such as node classification or link prediction.
- Use `vision_document` only when images, scans, layouts, or remote-sensing inputs are central.
- Use `mixed_method_synthesis` only when the user explicitly asks to integrate quantitative and qualitative evidence.

## Do-Not-Run-Everything Policy

- Never respond to a normal method-choice request by proposing all supported families as the default workflow.
- Never translate uncertainty into broad benchmarking unless the user explicitly asks for a benchmarking study.
- Never auto-escalate from classical methods to deep learning simply because deep learning is available.

## Coding Standards

- Keep the canonical skill portable and vendor-neutral.
- Keep platform-specific instructions in `AGENTS.md`, `CLAUDE.md`, or installation docs.
- Treat `.agents/skills/research-method-router/SKILL.md` as the source of truth.
- Keep `.claude/skills/.../SKILL.md` and `skills/.../SKILL.md` byte-for-byte identical to the canonical skill.
- Use YAML as the editable policy layer and Python as the runtime layer.
- Prefer explicit names and auditable routing rationale over opaque heuristics.

## Testing Rules

- Required files must exist.
- YAML assets must parse with `yaml.safe_load`.
- The router must load all policy assets without special environment setup.
- Curated routing examples must resolve to their expected primary family.
- No default route may ever return an "all methods" family.
- Mirror consistency must be validated after skill edits.

## Output And Report Conventions

Every routing response should include:

- primary method family
- short rationale
- inferred domain
- inferred task family
- inferred data structure
- preferred output contracts
- major design or leakage warnings

If ambiguity is high, also include:

- ranked shortlist with at most three families
- one or two sentences on why the runner-up families remain plausible

## Repository Source Of Truth

- Canonical skill: `.agents/skills/research-method-router/SKILL.md`
- YAML policy: `.agents/skills/research-method-router/*.yaml`
- Runtime: `src/router/`
- Validation: `tests/` and `scripts/`
