# Method Selection Policy

## Foundational Principle

The router must maximize capability coverage while minimizing unnecessary activation.

That means:

- broad method support in the registry
- narrow runtime activation for any single request

## Default Rule

Choose one primary method family.

Do not default to:

- all supported families
- benchmarking every family
- deep learning by prestige
- GNN because graph data is present

## Family Preference Rules

### Explanatory And Hypothesis-Testing Work

Prefer `econometrics`, especially when the user asks for:

- coefficients
- effect sizes
- interpretable estimates
- panel or quasi-experimental designs

### Configurational Questions

Prefer `configurational_qca` when the user is looking for:

- pathways
- recipes
- equifinality
- conjunctural causation

### Necessary-Condition Questions

Prefer `necessity_nca` when the user asks about:

- prerequisites
- bottlenecks
- thresholds
- necessary-but-not-sufficient logic

### Prediction-Centric Questions

Prefer `classical_ml` for default predictive work unless:

- the user explicitly requests deep learning
- the data shape strongly favors sequential or transformer-based modeling

### Relational Network Questions

Prefer `social_network_analysis` for:

- centrality
- communities
- brokerage
- descriptive network structure

Do not replace this with `graph_learning` unless the question is predictive.

### Graph-Predictive Questions

Prefer `graph_learning` only when the task is explicitly:

- node classification
- link prediction
- graph classification
- graph representation learning

### Disclosure And Report Mining

Prefer `nlp_document_ai` for:

- text classification
- extraction
- retrieval
- disclosure analysis

Use `vision_document` only when scans, layouts, or image-like inputs are central.

## Ambiguity Handling

Ambiguity is high when the gap between the top candidates is small and both are genuinely plausible.

When that happens:

- keep the shortlist to at most three
- still pick a default winner
- explain what would make the runner-up preferable

## Anti-Patterns

- "This question mentions a graph, so use GNN."
- "This is predictive, so default to deep learning."
- "The library contains many methods, so run all of them."
- "Network analysis and link prediction are basically the same."
- "QCA and NCA are interchangeable."
