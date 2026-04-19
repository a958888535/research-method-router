from __future__ import annotations

from collections import OrderedDict

from router.models import (
    InteractionMode,
    RequestedEstimatorSupport,
    RouteStatus,
    SpecificationLevel,
    WorkflowMode,
)
from router.registry import MethodRegistry, normalize_token


def infer_specification_level(
    explicit_family_matches: dict[str, list[str]],
    registry: MethodRegistry,
) -> SpecificationLevel:
    if not explicit_family_matches:
        return SpecificationLevel.IMPLICIT

    for family, matches in explicit_family_matches.items():
        metadata = registry.get(family)
        method_tokens = {normalize_token(token) for token in metadata.methods}
        if any(normalize_token(match) in method_tokens for match in matches):
            return SpecificationLevel.MODEL_EXPLICIT
    return SpecificationLevel.FAMILY_EXPLICIT


def infer_workflow_mode(
    route_status: RouteStatus,
    specification_level: SpecificationLevel,
) -> WorkflowMode:
    if route_status == RouteStatus.READY and specification_level != SpecificationLevel.IMPLICIT:
        return WorkflowMode.DIRECT_SCAFFOLD_AND_RUN
    return WorkflowMode.DIAGNOSE_THEN_SCAFFOLD


def infer_interaction_mode(
    route_status: RouteStatus,
    specification_level: SpecificationLevel,
) -> InteractionMode:
    if route_status == RouteStatus.READY and specification_level != SpecificationLevel.IMPLICIT:
        return InteractionMode.EXECUTION_BLUEPRINT
    return InteractionMode.CONSULTATIVE_GUIDANCE


def build_clarification_questions(
    *,
    route_status: RouteStatus,
    missing_slots: list[str],
    conflicting_families: list[str],
    family: str | None,
    intent_schema: dict[str, object],
) -> list[str]:
    if route_status != RouteStatus.NEED_CLARIFICATION:
        return []

    defaults = list(
        OrderedDict.fromkeys(
            intent_schema.get("clarification_rules", {}).get("default_questions", [])
        )
    )
    questions: list[str] = []
    slot_questions = {
        "research_goal": "你的主要目标是解释影响/机制，还是做预测/分类？",
        "data_type": "你的输入数据主要是表格、文本、边列表，还是文档图像？",
        "analysis_preference": "你更看重可解释性，还是预测效果？",
        "target_column": "请确认目标列，也就是你最终要解释或预测的结果变量。",
        "label_column": "如果是分类任务，请确认标签列；如果还没有标签，更适合先做诊断与语料整理。",
        "time_column": "如果要做面板或时间序列分析，请确认时间列名和时间粒度。",
        "entity_column": "如果要做面板、多期跟踪或按主体分组，请确认实体 ID 列名。",
        "output_contract": "你现在更想先拿到系数表、预测结果表，还是研究设计与搭建建议？",
    }

    if conflicting_families:
        questions.append(
            f"当前请求同时触发了 {', '.join(conflicting_families[:3])}，请先确认这一轮优先研究哪一类问题。"
        )

    for slot in missing_slots:
        question = slot_questions.get(slot)
        if question and question not in questions:
            questions.append(question)

    if family and len(questions) < 3:
        for question in setup_questions_for_family(
            family=family,
            workflow_mode=WorkflowMode.DIAGNOSE_THEN_SCAFFOLD,
        ):
            if question not in questions:
                questions.append(question)
            if len(questions) >= 3:
                break

    for question in defaults:
        if question not in questions:
            questions.append(question)
        if len(questions) >= 3:
            break

    return questions[:3]


def recommended_estimators_for_family(
    *,
    family: str | None,
    task_family: str,
    data_types: list[str],
    explicit_family_matches: dict[str, list[str]],
    registry: MethodRegistry,
) -> list[str]:
    if family is None:
        return []

    explicit_matches = list(explicit_family_matches.get(family, []))
    if explicit_matches:
        metadata = registry.get(family)
        method_tokens = {normalize_token(token) for token in metadata.methods}
        explicit_models = [
            token
            for token in explicit_matches
            if normalize_token(token) in method_tokens
        ]
        if explicit_models:
            return list(OrderedDict.fromkeys(explicit_models))[:3]

    if family == "econometrics":
        if "panel_data" in data_types or task_family == "causal_panel":
            return ["fixed_effects", "did_event_study_baseline", "two_way_fixed_effects"]
        if "time_series" in data_types:
            return ["arima_sarimax_baseline", "ols", "fixed_effects_if_panel_extension"]
        return ["ols", "logit", "quantile_regression"]
    if family == "classical_ml":
        if task_family == "exploratory_unsupervised":
            return ["kmeans_clustering", "hierarchical_clustering"]
        if task_family == "anomaly_detection":
            return ["isolation_forest", "local_outlier_factor"]
        return ["logistic_or_linear_regression", "random_forest", "xgboost_or_gradient_boosting"]
    if family == "deep_learning":
        if "text_corpus" in data_types:
            return ["torch_text_mlp", "FinBERT_if_large_labeled_corpus"]
        if "time_series" in data_types:
            return ["torch_lstm", "patchtst_if_requested"]
        return ["torch_tabular_mlp", "tabnet_if_requested"]
    if family == "nlp_document_ai":
        if task_family == "text_mining":
            return ["tfidf_sparse_retrieval", "sentence_transformer_embeddings"]
        return ["tfidf_logistic_regression", "FinBERT_if_large_labeled_corpus"]
    if family == "configurational_qca":
        return ["fsQCA", "csQCA", "mvQCA"]
    if family == "necessity_nca":
        return ["ceiling_line_baseline", "bottleneck_table"]
    if family == "social_network_analysis":
        return ["centrality_community", "centrality", "community"]
    if family == "graph_learning":
        return ["link_prediction", "gcn", "graphsage"]
    if family == "vision_document":
        return ["layout", "region", "page_level_classification"]
    if family == "mixed_method_synthesis":
        return ["cross_modal_synthesis_brief"]
    return []


def setup_questions_for_family(
    *,
    family: str | None,
    workflow_mode: WorkflowMode,
) -> list[str]:
    if workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN:
        return [
            "请确认原始数据路径，以及主要模态是表格、文本、边列表还是文档图像。",
            "请确认目标列/标签列，以及实体列、时间列或文本列名。",
        ]

    if family == "econometrics":
        return [
            "你的因变量和核心自变量分别是什么？",
            "你的数据是截面、面板，还是时间序列？",
            "你更偏向解释机制，还是识别政策冲击下的因果效应？",
        ]
    if family == "classical_ml":
        return [
            "你的任务是分类、回归、聚类，还是异常检测？",
            "样本量大概多少，是否存在类别不平衡？",
            "你更看重可解释性，还是预测效果？",
        ]
    if family == "nlp_document_ai":
        return [
            "你的语料来自年报、ESG 报告，还是碳披露文件？",
            "是否已经有标签列，还是先做检索/筛查/抽取？",
            "你要做分类、抽取，还是相似度检索？",
        ]
    if family == "configurational_qca":
        return [
            "结果变量和条件变量分别是什么？",
            "你准备做 fsQCA、csQCA 还是 mvQCA？",
            "是否已经有校准阈值或理论上的集合划分依据？",
        ]
    if family == "necessity_nca":
        return [
            "结果变量是什么，候选必要条件有哪些？",
            "这些变量是否能转换成连续或有序刻度？",
            "你希望输出必要条件判定，还是瓶颈表？",
        ]
    if family == "social_network_analysis":
        return [
            "你的网络数据是边列表、二部网络，还是共现关系？",
            "你更关注中心性、社区发现，还是 ego 网络？",
            "边是否有方向和权重？",
        ]
    if family == "graph_learning":
        return [
            "你的任务是链路预测、节点分类，还是图分类？",
            "当前是否已经有标准 edge list 或图结构数据？",
            "你想先跑稳定 baseline，还是直接记录更高级的 GNN 需求？",
        ]
    if family == "vision_document":
        return [
            "你的输入是扫描件页清单，还是原始图片目录？",
            "你要检测的是版式、区域，还是页级标签？",
            "是否已经整理好 document_id / page_id / image_path 字段？",
        ]
    if family == "mixed_method_synthesis":
        return [
            "表格证据和文本证据能否通过同一实体 ID 对齐？",
            "文本侧是否已经有主题、标签或编码结果？",
            "你希望先输出整合摘要，还是先做证据盘点？",
        ]
    return [
        "你的研究目标更偏解释、预测，还是组态/必要条件分析？",
        "你的输入数据主要是表格、文本、网络，还是图像清单？",
        "你希望先搭建哪一种稳定 baseline？",
    ]


def setup_checklist_for_workflow(
    *,
    family: str | None,
    workflow_mode: WorkflowMode,
) -> list[str]:
    common = [
        "确认研究目标、样本范围和最终输出形式。",
        "先运行 prepare，保留标准化 CSV 预处理产物。",
    ]
    if workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN:
        return common + [
            "补齐列映射、目标列/标签列，以及实体列或时间列。",
            "运行 build-run-package 生成运行包，再检查 reports/ 与 artifacts/ 输出。",
        ]

    family_step = {
        "econometrics": "先确认因变量、自变量、控制变量和数据结构，再决定 OLS、固定效应或 DID 基线。",
        "classical_ml": "先确认任务类型、标签定义和评估指标，再选择监督、聚类或异常检测 baseline。",
        "nlp_document_ai": "先确认文本字段和标签来源，再决定做分类还是检索/抽取 baseline。",
        "configurational_qca": "先确认条件变量、结果变量和校准逻辑，再搭建 QCA。",
        "necessity_nca": "先确认候选必要条件和结果变量刻度，再生成 NCA 输出。",
        "social_network_analysis": "先确认边列表结构、方向和权重，再做网络报告。",
        "graph_learning": "先确认图任务和 edge list 结构，再决定稳定 baseline 或高阶 GNN 记录。",
        "mixed_method_synthesis": "先确认跨模态实体是否可对齐，再做 synthesis。",
        "vision_document": "先确认页面清单字段和目标版面元素，再执行视觉 baseline。",
    }.get(family, "先确认数据结构和目标变量，再进入模板化搭建。")
    return common + [
        family_step,
        "拿到关键字段后，再进入 scaffold 或 build-run-package 阶段。",
    ]


def next_actions_for_decision(
    *,
    route_status: RouteStatus,
    workflow_mode: WorkflowMode,
    required_inputs: list[str],
    buildable_pipeline: str | None,
) -> list[str]:
    if route_status != RouteStatus.READY:
        return [
            "回答关键澄清问题。",
            "确认数据模态与核心字段。",
            "再进入运行包搭建。",
        ]

    actions = [
        "准备原始数据路径。",
        "补齐关键列映射。",
    ]
    if required_inputs:
        actions.append(f"优先确认: {', '.join(required_inputs[:4])}.")
    if workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN and buildable_pipeline:
        actions.append(f"运行 build-run-package 生成 {buildable_pipeline} 运行包。")
    else:
        actions.append("先完成诊断，再进入 scaffold。")
    return actions


def recommended_next_step_for_workflow(
    *,
    route_status: RouteStatus,
    workflow_mode: WorkflowMode,
) -> str:
    if route_status != RouteStatus.READY:
        return "先回答关键澄清问题，再根据推荐方法族继续搭建实证。"
    if workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN:
        return "当前需求已足够明确，补齐数据路径与列映射后可直接生成运行包。"
    return "先按诊断建议确认变量、数据结构与输出目标，再进入模板化搭建。"


def support_rationale(
    support: RequestedEstimatorSupport,
    *,
    requested_estimator: str | None,
    runtime_estimator: str | None,
) -> str | None:
    if not requested_estimator:
        return None
    if support == RequestedEstimatorSupport.NATIVE:
        return f"Requested estimator `{requested_estimator}` is supported natively."
    if support == RequestedEstimatorSupport.MAPPED:
        return f"Requested estimator `{requested_estimator}` is mapped to stable runtime `{runtime_estimator}`."
    return f"Requested estimator `{requested_estimator}` is kept as a guidance-only target; runtime stays on `{runtime_estimator}`."
