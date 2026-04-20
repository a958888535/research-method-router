---
name: research-method-router
description: Use this skill when a request asks how to study, model, analyze, explain, predict, classify, forecast, mine disclosures, evaluate networks, or choose methods for finance, accounting, carbon-finance, ESG, or adjacent social-science research. It routes the request to one primary method family instead of running every possible method.
triggers:
  - 研究方法选择|研究设计|实证设计|方法论
  - 分析.*影响|研究.*关系|检验.*假设
  - 用.*(回归|QCA|NCA|SVM|LSTM|深度学习|机器学习|网络分析|文本分析|面板|DID|断点回归)
  - 预测|分类|聚类|主题建模|情感分析
  - choose.*method|select.*model|how to study|research design
  - panel.*regression|fixed effects|difference in differences
negative_triggers:
  - 纯编码|写代码|debug|部署|运维
  - 文献综述|文献检索|找论文|search papers
  - benchmark.*all methods|跑所有模型|compare all
---

# Research Method Router

## Trigger

用在这些场景：

- 研究方法选择
- 财务/会计/ESG/碳金融实证设计
- 预测、分类、检索、组态、必要条件、网络、图学习、文档分析
- "分析 X 对 Y 的影响"或"用某模型研究某问题"

不要用于：

- 纯编码任务
- 泛泛文献综述
- 默认跑所有方法做 benchmark

## Core Rule

一次只选一个主方法族。

只有在真实歧义存在时，才返回最多 3 个备选方法族，但仍要给出默认首选。

不要把"不确定"翻译成"全部跑一遍"。

## Method Families

- `econometrics`
- `configurational_qca`
- `necessity_nca`
- `classical_ml`
- `deep_learning`
- `nlp_document_ai`
- `social_network_analysis`
- `graph_learning`
- `vision_document`
- `mixed_method_synthesis`

## Workflow

先判断请求属于哪种协作模式：

- `consultative_guidance`
  适合模糊请求
  目标是给出主方法族、推荐 estimator、缺失信息、下一步搭建动作
- `execution_blueprint`
  适合明确 family / model 请求
  目标是给出 preset、runtime estimator、support 状态和 buildable pipeline

同时保留内部执行语义：

- `diagnose_then_scaffold`
- `direct_scaffold_and_run`

### Execution Blueprint Bridge

当 `route_status == ready` 且 `buildable_pipeline == true` 时，路由结果可直接传递给 `build_run_package()` 生成完整的研究运行包：

```python
from execution.builder import build_run_package

result = build_run_package(
    prompt="分析A股上市公司碳信息披露质量与财务绩效的关系",
    output_root="./research-runs",
    tabular_input="data/panel.csv",
    entity_column="firm_id",
    time_column="year",
    target_column="roa",
)
```

运行包结构：
```
research-runs/<run-id>/
├── config.yaml            # 完整配置（方法族、estimator、列映射、输出目录）
├── manifest.json          # 元数据清单
├── prepared/              # 清洗后的数据
├── pipeline/task.py       # 方法族特定执行脚本
├── reports/
│   ├── route_summary.md   # 路由决策摘要
│   └── research_brief.md  # 研究设计简报
└── artifacts/             # 模型输出
```

当 `buildable_pipeline == false` 时，走 `consultative_guidance` 路径，返回 `required_inputs` 和 `next_actions` 指导用户补充信息。

## Selection Doctrine

按这个顺序判断：

1. 研究目标
2. 数据结构
3. 领域语境
4. 输出偏好
5. 是否存在显式 family / estimator 请求

默认偏好：

- 解释/因果/面板 -> `econometrics`
- 组态/多重路径 -> `configurational_qca`
- 必要条件/门槛 -> `necessity_nca`
- 表格预测/聚类/异常 -> `classical_ml`
- 文本分类/检索/抽取 -> `nlp_document_ai`
- 中心性/社区/结构描述 -> `social_network_analysis`
- 图预测 -> `graph_learning`
- 图像/扫描件版面 -> `vision_document`
- 明确混合方法整合 -> `mixed_method_synthesis`

## Estimator Policy

显式模型请求必须标明：

- `native`
- `mapped`
- `guidance_only`

不要静默替换。

默认优先：

- 先稳定 baseline，再复杂模型
- 先可解释，再不必要的复杂度
- 不因为"能做深度学习"就默认升到深度学习

## Output

返回紧凑结果，至少包含：

- `primary_family`
- `route_status`
- `workflow_mode`
- `interaction_mode`
- `domain`
- `task_family`
- `data_types`
- `recommended_estimators`
- `requested_estimator`
- `requested_estimator_support`
- `runtime_estimator`
- `required_inputs`
- `next_actions`
- `buildable_pipeline`
- `warnings`

如果是澄清状态，再额外包含：

- `clarification_reason`
- `clarification_questions`

## Assets

优先使用这些 YAML 真源：

- `intent_schema.yaml`
- `method_rules.yaml`
- `method_registry.yaml`
- `domain_rules.yaml`
- `task_presets.yaml`

只在需要时再看：

- `examples/routing_examples.yaml`
- `templates/research-brief.md`
- `scripts/validate_router_assets.py`
- `scripts/sanity_check_routes.py`

## Validation Scripts

```bash
# 验证所有 YAML 资产完整性
python scripts/validate_router_assets.py

# 快速路由健康检查
python scripts/sanity_check_routes.py
```

## Architecture

```
src/
├── router/                    # 路由核心
│   ├── router.py              # MethodRouter 主类
│   ├── intent.py              # 意图解析（cue 匹配）
│   ├── registry.py            # 方法族注册表
│   ├── presets.py             # 任务预设库
│   ├── guidance.py            # 指导文本生成
│   ├── guidance_constants.py  # 指导文本常量
│   ├── models.py              # 数据模型
│   ├── hints.py               # 路由提示
│   └── utils.py               # 共享工具（CJK/词边界）
├── execution/                 # 执行引擎
│   ├── builder.py             # 运行包构建（调度器）
│   ├── templates.py           # 模板渲染 + 报告生成
│   ├── manifest_ops.py        # Manifest 读写
│   ├── estimator_selection.py # Estimator 选择逻辑
│   ├── config_builder.py      # 配置构建
│   ├── deserialization.py     # RoutingDecision 反序列化
│   ├── selection.py           # Pipeline 选择
│   └── tasks/                 # 方法族特定任务
│       ├── regression.py      # OLS/FE/RE/DID
│       ├── classical_ml.py    # SVM/RF/XGBoost
│       ├── deep_learning.py   # LSTM/MLP
│       ├── configurational.py # fsQCA
│       ├── qca.py             # QCA 校准/分析
│       ├── nca.py             # NCA 必要条件
│       ├── graph.py           # GNN
│       ├── nlp.py             # 文本分析
│       ├── social_network.py  # 网络分析
│       └── export.py          # 数据导出
├── preprocessing/             # 预处理
│   ├── splits.py              # 数据拆分
│   ├── validators.py          # 数据验证
│   └── export.py              # 输入准备
└── contracts.py               # 数据契约
```
