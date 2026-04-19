# Supported Methods

## Currently Runnable Executors

下面这些能力已经能通过运行包端到端执行。

### Econometrics -> `regression`

- `ols`
- `logit`
- `probit`
- `quantile_regression`
- `fixed_effects`
- `two_way_fixed_effects`
- `did_event_study_baseline`
- `arima_sarimax_baseline`
- `tobit_scaffold`

### Classical ML -> `tabular_prediction`

- 监督预测
  - `logistic_or_linear_regression`
  - `random_forest`
  - `xgboost_or_gradient_boosting`
- 聚类
  - `kmeans_clustering`
  - `hierarchical_clustering`
- 异常检测
  - `isolation_forest`
  - `one_class_svm`
  - `local_outlier_factor`

### NLP -> `text_classification` / `text_retrieval`

- 分类
  - `tfidf_logistic_regression`
- 检索/抽取基线
  - `tfidf_sparse_retrieval`
  - 可选 `sentence_transformer_embeddings` rerank

### Deep Learning -> `deep_learning`

- `torch_tabular_mlp`
- `torch_text_mlp`
- `torch_lstm`

显式 `GRU / TabNet / TFT / Informer / PatchTST` 会映射到最近的稳定 runtime，而不是伪装成完全独立实现。

### Configurational / Necessity

- `fsQCA / csQCA / mvQCA`
- `ceiling_line_baseline`
- `bottleneck_table`

### Network / Graph / Vision / Mixed

- SNA
  - `centrality_community`
  - `centrality`
  - `community`
  - `ego_network`
- Graph
  - `link_prediction`
  - 节点/图分类目前保留 scaffold 指向
- Vision
  - `layout`
  - `region`
  - `page_level_classification` scaffold
- Mixed
  - `cross_modal_synthesis_brief`

## Registry Method Library

router 的识别范围仍然比 runnable runtime 更宽。

这意味着：

- 路由层可以识别更完整的主流方法库
- 执行层只落到稳定、轻量、可审计的 baseline
- 明确但未原生支持的模型会被标成 `mapped` 或 `guidance_only`

## Notable Mapped / Guidance-Only Cases

- `XGBoost / LightGBM / CatBoost`
  通常映射到 `xgboost_or_gradient_boosting`
- `GRU / TCN / seq2seq / PatchTST / Informer / TFT`
  通常映射到 `torch_lstm`
- `sentence_transformer_embeddings`
  在检索任务中作为可选增强，不是默认强依赖
- `HAN / HGT / RGCN / node classification / graph classification`
  当前保留为图学习扩展目标，不作为默认 runnable 高频路径
