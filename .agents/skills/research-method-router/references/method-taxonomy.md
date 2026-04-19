# Method Taxonomy

The router organizes methods at the family level because agents should decide on a coherent research path before selecting a specific estimator. The family hierarchy is:

1. `econometrics`
   Use for explanatory, coefficient-based, panel, causal, quasi-experimental, and classical time-series questions.
2. `configurational_qca`
   Use for equifinality, conjunctural causation, and multiple-pathway questions.
3. `necessity_nca`
   Use for prerequisite, threshold, and necessary-but-not-sufficient questions.
4. `classical_ml`
   Use for predictive tabular modeling, clustering, anomaly detection, and unsupervised structure discovery.
5. `deep_learning`
   Use only when the user explicitly wants deep models or the data shape strongly justifies them.
6. `nlp_document_ai`
   Use for text classification, extraction, retrieval, and disclosure mining in finance and ESG corpora.
7. `social_network_analysis`
   Use for descriptive network structure, centrality, community detection, and brokerage.
8. `graph_learning`
   Use for node classification, link prediction, graph classification, and representation learning on graphs.
9. `vision_document`
   Use when document images, scans, tables, signatures, or satellite imagery are central inputs.
10. `mixed_method_synthesis`
    Use only for explicit integration of quantitative and qualitative evidence.

This taxonomy deliberately separates:

- `social_network_analysis` from `graph_learning`
- `configurational_qca` from `necessity_nca`
- `econometrics` from `classical_ml`
- `nlp_document_ai` from `vision_document`

The separation prevents method inflation and keeps routing aligned with mainstream research design logic.
