"""Family-specific guidance data extracted from guidance.py to eliminate if-family chains."""

RECOMMENDED_ESTIMATORS: dict[str, dict[str, list[str]]] = {
    "econometrics": {
        "panel_data": ["fixed_effects", "did_event_study_baseline", "two_way_fixed_effects"],
        "time_series": ["arima_sarimax_baseline", "ols", "fixed_effects_if_panel_extension"],
        "default": ["ols", "logit", "quantile_regression"],
    },
    "classical_ml": {
        "exploratory_unsupervised": ["kmeans_clustering", "hierarchical_clustering"],
        "anomaly_detection": ["isolation_forest", "local_outlier_factor"],
        "default": ["logistic_or_linear_regression", "random_forest", "xgboost_or_gradient_boosting"],
    },
    "deep_learning": {
        "text_corpus": ["torch_text_mlp", "FinBERT_if_large_labeled_corpus"],
        "time_series": ["torch_lstm", "patchtst_if_requested"],
        "default": ["torch_tabular_mlp", "tabnet_if_requested"],
    },
    "nlp_document_ai": {
        "text_mining": ["tfidf_sparse_retrieval", "sentence_transformer_embeddings"],
        "default": ["tfidf_logistic_regression", "FinBERT_if_large_labeled_corpus"],
    },
    "configurational_qca": {
        "default": ["fsQCA", "csQCA", "mvQCA"],
    },
    "necessity_nca": {
        "default": ["ceiling_line_baseline", "bottleneck_table"],
    },
    "social_network_analysis": {
        "default": ["centrality_community", "centrality", "community"],
    },
    "graph_learning": {
        "default": ["link_prediction", "gcn", "graphsage"],
    },
    "vision_document": {
        "default": ["layout", "region", "page_level_classification"],
    },
    "mixed_method_synthesis": {
        "default": ["cross_modal_synthesis_brief"],
    },
}

SETUP_QUESTIONS: dict[str, list[str]] = {
    "econometrics": [
        "你的因变量和核心自变量分别是什么？",
        "你的数据是截面、面板，还是时间序列？",
        "你更偏向解释机制，还是识别政策冲击下的因果效应？",
    ],
    "classical_ml": [
        "你的任务是分类、回归、聚类，还是异常检测？",
        "样本量大概多少，是否存在类别不平衡？",
        "你更看重可解释性，还是预测效果？",
    ],
    "nlp_document_ai": [
        "你的语料来自年报、ESG 报告，还是碳披露文件？",
        "是否已经有标签列，还是先做检索/筛查/抽取？",
        "你要做分类、抽取，还是相似度检索？",
    ],
    "configurational_qca": [
        "结果变量和条件变量分别是什么？",
        "你准备做 fsQCA、csQCA 还是 mvQCA？",
        "是否已经有校准阈值或理论上的集合划分依据？",
    ],
    "necessity_nca": [
        "结果变量是什么，候选必要条件有哪些？",
        "这些变量是否能转换成连续或有序刻度？",
        "你希望输出必要条件判定，还是瓶颈表？",
    ],
    "social_network_analysis": [
        "你的网络数据是边列表、二部网络，还是共现关系？",
        "你更关注中心性、社区发现，还是 ego 网络？",
        "边是否有方向和权重？",
    ],
    "graph_learning": [
        "你的任务是链路预测、节点分类，还是图分类？",
        "当前是否已经有标准 edge list 或图结构数据？",
        "你想先跑稳定 baseline，还是直接记录更高级的 GNN 需求？",
    ],
    "vision_document": [
        "你的输入是扫描件页清单，还是原始图片目录？",
        "你要检测的是版式、区域，还是页级标签？",
        "是否已经整理好 document_id / page_id / image_path 字段？",
    ],
    "mixed_method_synthesis": [
        "表格证据和文本证据能否通过同一实体 ID 对齐？",
        "文本侧是否已经有主题、标签或编码结果？",
        "你希望先输出整合摘要，还是先做证据盘点？",
    ],
}

FAMILY_SETUP_STEPS: dict[str, str] = {
    "econometrics": "先确认因变量、自变量、控制变量和数据结构，再决定 OLS、固定效应或 DID 基线。",
    "classical_ml": "先确认任务类型、标签定义和评估指标，再选择监督、聚类或异常检测 baseline。",
    "nlp_document_ai": "先确认文本字段和标签来源，再决定做分类还是检索/抽取 baseline。",
    "configurational_qca": "先确认条件变量、结果变量和校准逻辑，再搭建 QCA。",
    "necessity_nca": "先确认候选必要条件和结果变量刻度，再生成 NCA 输出。",
    "social_network_analysis": "先确认边列表结构、方向和权重，再做网络报告。",
    "graph_learning": "先确认图任务和 edge list 结构，再决定稳定 baseline 或高阶 GNN 记录。",
    "mixed_method_synthesis": "先确认跨模态实体是否可对齐，再做 synthesis。",
    "vision_document": "先确认页面清单字段和目标版面元素，再执行视觉 baseline。",
}

DEFAULT_SETUP_QUESTIONS: list[str] = [
    "你的研究目标更偏解释、预测，还是组态/必要条件分析？",
    "你的输入数据主要是表格、文本、网络，还是图像清单？",
    "你希望先搭建哪一种稳定 baseline？",
]
