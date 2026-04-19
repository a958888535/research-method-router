# Research Method Router

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Interface](https://img.shields.io/badge/interface-CLI--first-4b5563)
![Agents](https://img.shields.io/badge/agents-Codex%20%7C%20Claude%20Code%20%7C%20OpenClaw%20%7C%20Hermes-0f766e)
![Tests](https://img.shields.io/badge/tests-pytest-6b7280)

中文：该仓库提供一个面向财务、会计、碳金融、ESG 及相邻社会科学研究任务的研究方法路由系统。它接收自然语言研究请求，选择一个主方法族，输出结构化路由决策，并在需要时生成可执行的运行包。  
English: This repository provides a research-method routing system for finance, accounting, carbon-finance, ESG, and adjacent social-science tasks. It accepts natural-language research requests, selects one primary method family, emits a structured routing decision, and generates runnable packages when needed.

中文：仓库边界是“跨 agent 技能定义 + YAML 策略层 + Python runtime + CLI + tests”。默认行为不是同时运行全部方法族。  
English: The repository boundary is "cross-agent skill definitions + YAML policy layer + Python runtime + CLI + tests." The default behavior is not to run every supported family at once.

## 概览 | Overview

中文：系统支持两类工作流。对“分析 X 对 Y 的影响”这类模糊请求，系统进入 `consultative_guidance`，给出主方法族、推荐 estimator、所缺字段和下一步搭建建议。对“用 fsQCA / 用 CatBoost / 做链路预测”这类明确请求，系统进入 `execution_blueprint`，输出可执行 preset、runtime estimator 和运行包配置。  
English: The system supports two workflows. For ambiguous requests such as "analyze the effect of X on Y," it enters `consultative_guidance` and returns a primary family, recommended estimators, missing inputs, and next build steps. For explicit requests such as "use fsQCA / use CatBoost / do link prediction," it enters `execution_blueprint` and returns an executable preset, runtime estimator, and run-package configuration.

```mermaid
flowchart LR
    A["Research Prompt / 研究请求"] --> B["Method Router / 方法路由"]
    B --> C{"Route Status / 路由状态"}
    C -->|ready| D["Preset + Runtime Estimator"]
    C -->|need_clarification| E["Clarification Report / 澄清报告"]
    C -->|unknown| E
    D --> F["Prepared Inputs / 标准化输入"]
    F --> G["Run Package / 运行包"]
    G --> H["Reports + Artifacts / 报告与产物"]
```

## 它做什么，不做什么 | What It Does and Does Not Do

中文：它会做这些事。  
English: It does the following.

- 中文：把请求路由到一个主方法族，而不是默认展开全家桶 benchmark。  
  English: Route each request to one primary method family instead of defaulting to a broad benchmark suite.
- 中文：输出结构化 `RoutingDecision`，包含 `route_status`、`interaction_mode`、`requested_estimator_support`、`required_inputs` 和 `next_actions`。  
  English: Emit a structured `RoutingDecision` with `route_status`, `interaction_mode`, `requested_estimator_support`, `required_inputs`, and `next_actions`.
- 中文：把表格、文本、图边列表和文档图像输入预处理成稳定的 `prepared/*.csv`。  
  English: Preprocess tabular, text, graph edge-list, and document-image inputs into stable `prepared/*.csv` assets.
- 中文：基于 preset 与模板生成运行包，并导出报告与产物文件。  
  English: Build run packages from presets and templates, then export reports and artifacts.

中文：它不会做这些事。  
English: It does not do the following.

- 中文：不会把 QCA、NCA、SNA、GNN、NLP 或 vision 混成同一个默认流程。  
  English: It does not merge QCA, NCA, SNA, GNN, NLP, or vision into a single default workflow.
- 中文：不会把未原生支持的 estimator 静默伪装成原生实现。  
  English: It does not silently present a non-native estimator as a native implementation.
- 中文：不会因为可用深度学习就自动跳过可解释的基线方法。  
  English: It does not skip interpretable baselines just because deep learning is available.

## 快速开始 | Quick Start

### 1. 安装 | Install

```bash
python -m pip install -e .[dev]
```

中文：按需安装扩展依赖。  
English: Install optional extras only when needed.

```bash
python -m pip install -e .[dev,research-panel,research-boosting,research-transformers,research-graph]
```

### 2. 验证仓库 | Validate the Repository

```bash
pytest tests -q
python scripts/validate_router_assets.py
python scripts/sanity_check_routes.py
```

### 3. 诊断一个研究请求 | Diagnose a Research Request

```bash
python scripts/research_cli.py diagnose \
  --prompt "Analyze how governance affects carbon disclosure quality." \
  --output exports/research_runs/demo/diagnosis.json \
  --report-output exports/research_runs/demo/diagnosis.md
```

### 4. 一步生成运行包 | Build a Run Package in One Step

```bash
python scripts/research_cli.py build-run-package \
  --prompt "Estimate the effect of governance on carbon disclosure using panel data." \
  --tabular-input examples/demo_firms.csv \
  --target-column disclosure_score \
  --entity-column firm_id \
  --time-column year \
  --output-root exports/research_runs
```

### 5. 执行运行包 | Run the Package

```bash
python scripts/research_cli.py run --package-dir exports/research_runs/your-run-id
```

## 能力概览 | Capability Snapshot

中文：路由识别范围大于当前可执行 runtime 范围。README 只列出方法族与典型任务；完整方法清单见 [docs/supported-methods.md](docs/supported-methods.md)。  
English: Routing coverage is broader than the current runnable runtime coverage. The README lists method families and typical tasks only; see [docs/supported-methods.md](docs/supported-methods.md) for the full method inventory.

| Method family | Typical questions | Main outputs |
|---|---|---|
| `econometrics` | effect estimation, panel regression, DID, event study, time-series baselines | `RegressionResult`, `PanelCausalResult` |
| `configurational_qca` | configurations, equifinality, conjunctural causation | `QCAResult` |
| `necessity_nca` | necessary conditions, bottlenecks, thresholds | `NCAResult` |
| `classical_ml` | tabular prediction, clustering, anomaly detection | `PredictiveMLResult` |
| `deep_learning` | explicit deep-model requests, tabular DL, time-series DL | `DeepForecastResult` |
| `nlp_document_ai` | text classification, retrieval, extraction, disclosure mining | `NLPResult` |
| `social_network_analysis` | centrality, community detection, ego networks | `SNAResult` |
| `graph_learning` | link prediction, node classification, graph classification | `GNNResult` |
| `vision_document` | layout analysis, document regions, page-level document imaging | `NLPResult`, `MixedMethodSynthesisResult` |
| `mixed_method_synthesis` | explicit qualitative + quantitative synthesis requests | `MixedMethodSynthesisResult` |

## CLI 工作流 | CLI Workflow

中文：对初次使用者，推荐路径是 `diagnose -> build-run-package -> run`。  
English: For first-time use, the recommended path is `diagnose -> build-run-package -> run`.

```mermaid
flowchart LR
    A["New Visitor / 初次访问"] --> B["diagnose"]
    B --> C["See family, warnings, required inputs / 查看方法、警告与输入要求"]
    C --> D["build-run-package"]
    D --> E["run"]
```

| Command | Purpose |
|---|---|
| `route` | Emit a routing decision only |
| `diagnose` | Emit a routing decision and a human-readable diagnosis report |
| `prepare` | Normalize inputs into shared prepared assets |
| `scaffold` | Generate a run package from a routing decision and prepared manifest |
| `run` | Execute an existing run package |
| `build-run-package` | Route, prepare, and scaffold in one command |

## 输出结构 | Output Structure

中文：默认输出目录为 `exports/research_runs/<run_id>/`。  
English: The default output directory is `exports/research_runs/<run_id>/`.

```text
exports/research_runs/<run_id>/
├── request.json
├── routing_decision.json
├── manifest.json
├── config.yaml
├── prepared/
├── pipeline/
├── reports/
├── artifacts/
└── run.py
```

## 多平台兼容 | Cross-Agent Compatibility

| Platform | Top-level instruction file | Skill path |
|---|---|---|
| Codex | `AGENTS.md` | `.agents/skills/research-method-router/` |
| Claude Code | `CLAUDE.md` | `.claude/skills/research-method-router/` |
| OpenClaw | optional top-level docs | `skills/research-method-router/` |
| Hermes | optional top-level docs | `skills/research-method-router/` |

中文：canonical skill 位于 `.agents/skills/research-method-router/SKILL.md`，镜像 skill 保持与 canonical 一致。  
English: The canonical skill lives at `.agents/skills/research-method-router/SKILL.md`, and mirror skills stay aligned with the canonical copy.

## 仓库结构 | Repository Layout

```text
.
├── AGENTS.md
├── CLAUDE.md
├── README.md
├── .agents/skills/research-method-router/
├── .claude/skills/research-method-router/
├── skills/research-method-router/
├── docs/
├── scripts/
├── src/
├── templates/
└── tests/
```

## 验证与质量保证 | Validation

中文：当前测试与校验覆盖 skill 资产存在性、镜像一致性、YAML 解析、路由行为、CLI 工作流、运行包生成、预处理输出和多类 executor smoke path。  
English: Current tests and validation cover skill asset presence, mirror consistency, YAML parsing, routing behavior, CLI workflows, run-package generation, preprocessing outputs, and multiple executor smoke paths.

```bash
pytest tests -q
python scripts/validate_router_assets.py
python scripts/sanity_check_routes.py
```

## 延伸阅读 | Further Reading

### Architecture and Runtime

- [Architecture](docs/architecture.md)
- [Extension Guide](docs/extension-guide.md)

### Routing and Policy

- [Routing Logic](docs/routing-logic.md)
- [Method Selection Policy](docs/method-selection-policy.md)
- [Supported Methods](docs/supported-methods.md)

### Compatibility and Installation

- [Compatibility](docs/compatibility.md)
- [Install for Codex](docs/install-codex.md)
- [Install for Claude Code](docs/install-claude-code.md)
- [Install for OpenClaw](docs/install-openclaw.md)
- [Install for Hermes](docs/install-hermes.md)
