# Routing Logic

## Inputs

路由只看四类核心信号：

1. 研究目标
2. 数据结构
3. 领域语境
4. 输出偏好

## Decision Order

1. 规范化 prompt，保留 CJK
2. 从 registry 提取显式 family / estimator cue
3. 从 intent schema 提取 task family、data type、output style
4. 先判断 `unknown / need_clarification / ready`
5. 只有 `ready` 才进入方法族打分
6. 选一个主方法族
7. 选一个高频 preset
8. 归一化为稳定 runtime estimator
9. 给出 `consultative_guidance` 或 `execution_blueprint`

## State Rules

- `unknown`
  cue 太弱，不能稳定分配方法族
- `need_clarification`
  cue 够多，但存在跨任务冲突或关键设计槽位缺失
- `ready`
  已能稳定选出一个主方法族

`unknown / need_clarification` 不再强行 fallback 到 `econometrics`。

## Workflow vs Interaction

- `workflow_mode`
  偏内部执行语义
  - `diagnose_then_scaffold`
  - `direct_scaffold_and_run`
- `interaction_mode`
  偏 agent-facing 输出语义
  - `consultative_guidance`
  - `execution_blueprint`

通常：

- 模糊请求 -> `consultative_guidance`
- 明确 family / model 请求 -> `execution_blueprint`

## Estimator Support

显式模型请求会被标成三类：

- `native`
  当前 runtime 直接支持
- `mapped`
  会映射到最近的稳定模板
- `guidance_only`
  只保留为目标方法提示，不默认假装已原生实现

这一步的目标是避免静默替换。

## Preset Layer

`task_presets.yaml` 负责高频任务的稀疏激活。

它决定：

- 推荐 pipeline
- pipeline variant
- estimator preference
- required inputs
- support classification

因此，router 不需要把所有逻辑硬编码在 Python 里。

## Output Contract

每次路由至少输出：

- 主方法族
- route status
- workflow / interaction mode
- recommended estimators
- requested/runtime estimator
- required inputs
- next actions
- buildable pipeline
- leakage / design warnings
