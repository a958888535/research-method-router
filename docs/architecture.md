# Architecture

## Overview

系统分成五层，尽量让“方法选择”和“执行落地”解耦：

1. 指令层
   `AGENTS.md`、`CLAUDE.md`、`SKILL.md`
2. Policy 层
   YAML 维护意图、方法族、领域规则、task preset
3. 路由层
   `src/router/` 产出结构化 `RoutingDecision`
4. 预处理层
   `src/preprocessing/` 输出稳定的 `prepared/*.csv`
5. 执行层
   `src/execution/` 生成并运行 `exports/research_runs/<run_id>/`

## Router

`MethodRouter` 的职责是“研究协作决策”，不是直接跑所有方法。

它会输出：

- `route_status`
- `workflow_mode`
- `interaction_mode`
- `primary_family`
- `requested_estimator`
- `requested_estimator_support`
- `recommended_estimators`
- `required_inputs`
- `next_actions`
- `buildable_pipeline`

当前两种协作模式：

- `consultative_guidance`
  用于模糊请求，强调方法建议、缺失信息、下一步搭建动作
- `execution_blueprint`
  用于明确请求，强调 preset、runtime estimator、运行包与配置

## Presets

`task_presets.yaml` 是高频任务的轻量配置真源。

每个 preset 负责：

- family 到 runnable pipeline 的映射
- estimator preference
- `native / mapped / guidance_only` 支持分层
- required / optional inputs
- pipeline variant

这样可以让 agent 优先复用稳定模板，而不是每次现写一套 ML/NLP 实证代码。

## Preprocessing

所有执行器共享同一套 prepared contract，不再各自解析原始输入。

常用产物包括：

- `tabular_clean.csv`
- `text_clean.csv`
- `edge_list_clean.csv`
- `vision_clean.csv`
- `feature_manifest.csv`
- `data_dictionary.csv`
- `split_assignment.csv`
- `split_recommendation.csv`
- `label_profile.csv`
- `text_chunks.csv`

## Execution

执行层只做两件事：

1. 根据 `RoutingDecision + prepared_manifest` 生成运行包
2. 调用薄模板包装的 family executor

当前高频 runnable pipeline：

- `regression`
- `tabular_prediction`
- `text_classification`
- `text_retrieval`
- `deep_learning`
- `configurational_qca`
- `necessity_nca`
- `social_network_analysis`
- `graph_learning`
- `vision_document`
- `mixed_method_synthesis`

## Why This Shape

这种结构的目的不是“展示方法很多”，而是：

- 让 agent 先做对的方法判断
- 用最少 token 进入稳定的 empirical scaffold
- 保留完整预处理链和可审计输出
- 把高变动逻辑留在 YAML，把可测试逻辑留在 Python
