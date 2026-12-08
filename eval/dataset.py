"""Curated enterprise multi-hop QA corpus and benchmark queries for reproducible RAG evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalDocument:
    doc_id: str
    source: str
    content: str


@dataclass(frozen=True)
class MultiHopSample:
    sample_id: str
    question: str
    required_doc_ids: tuple[str, ...]
    expected_facts: tuple[str, ...]
    category: str  # "table_lookup" | "exact_code" | "multi_hop"


EVAL_CORPUS: list[EvalDocument] = [
    EvalDocument(
        doc_id="fin_q4_2025",
        source="2025_Q4_云基础设施财报.md",
        content="""# 2025 Q4 云基础设施事业部财务研报

## 1. 经营业绩概览

2025 年第四季度，云基础设施事业部实现营收 142.8 亿元，同比增长 28.4%，毛利率提升至 41.2%。
核心增长来自企业级大模型推理集群（代号 CLUSTER-A9000）以及行业知识库 SaaS 订阅。

## 2. 分季度财务指标明细

| 季度 | 营收(亿元) | 同比增长 | 毛利率 | GPU集群利用率 | 推理P95首字延迟 |
| --- | --- | --- | --- | --- | --- |
| 2025 Q1 | 112.0 | 18.2% | 36.5% | 71.0% | 520ms |
| 2025 Q2 | 121.5 | 21.0% | 38.1% | 75.4% | 460ms |
| 2025 Q3 | 133.2 | 24.6% | 39.8% | 80.2% | 410ms |
| 2025 Q4 | 142.8 | 28.4% | 41.2% | 84.6% | 340ms |

## 3. 资本开支与算力采购

本季度资本开支为 38.6 亿元，其中 62% 用于采购推理加速卡与高速互联交换机。
""",
    ),
    EvalDocument(
        doc_id="arch_cluster_a9000",
        source="CLUSTER-A9000_推理集群架构白皮书.md",
        content="""# CLUSTER-A9000 企业级大模型推理集群架构白皮书

## 1. 模型与部署拓扑

CLUSTER-A9000 采用双卡 RTX 4090 / A100 混部架构，基于 vLLM 0.6.4 的 PagedAttention 技术提升显存利用率。
在线推理默认部署三套核心服务：
- 主对话模型：Qwen2.5-14B-Instruct（端口 8000）
- 稠密向量模型：BAAI/bge-m3（端口 8002，1024 维归一化向量）
- 精排重排模型：BAAI/bge-reranker-v2-m3（端口 8003）

## 2. 检索与缓存参数

| 组件 | 关键配置 | 目标指标 |
| --- | --- | --- |
| Qdrant HNSW | m=16, ef_construct=128, Cosine | P99 召回 < 25ms |
| BM25 稀疏索引 | jieba 搜索分词 + 标识符保留 | 专有名词 100% 命中 |
| Redis db0 | Checkpoint TTL 86400s | 断点恢复 < 15ms |

## 3. 冗余折叠策略

在多跳研报检索中，同源冗余折叠（Parent ID 合并 + Jaccard >= 0.75 近似折叠）可将上下文 Token 浪费降低 35%。
""",
    ),
    EvalDocument(
        doc_id="ops_runbook",
        source="推理与检索故障排障手册_Runbook.md",
        content="""# 推理与检索生产故障排障手册

## 1. 常见错误码与处置预案

| 错误码 | 触发模块 | 根因说明 | 标准处置动作 |
| --- | --- | --- | --- |
| ERR_VLLM_OOM | vLLM 推理节点 | 长上下文并发导致 KV Cache 耗尽 | 将 gpu-memory-utilization 调至 0.85 并限制 max-num-seqs=64 |
| ERR_QDRANT_503 | Qdrant 向量库 | 索引段合并期间连接池打满 | 启用客户端指数退避重试并临时降级至 BM25 单路 |
| ERR_RERANK_TIMEOUT | BGE-Reranker | 精排请求超过 1.5s 超时阈值 | 自动熔断精排并降级返回 RRF 融合排序结果 |
| ERR_REDIS_OOM | Redis db0 | 会话快照未清理导致内存超限 | 检查 Checkpoint TTL=86400s 配置并触发惰性淘汰 |

## 2. 死循环防呆规范

LangGraph 检索充分性自检循环必须配置硬熔断上限 `max_iterations=3`，防止低质量文档库导致无限改写 Query 消耗预算。
""",
    ),
    EvalDocument(
        doc_id="sla_compliance",
        source="企业知识库SLA与安全合规规范.md",
        content="""# 企业知识库 SLA 与安全合规规范

## 1. 服务可用性与延迟 SLA

企业版 DeepResearch 引擎需满足核心接口 99.95% 月度可用性。
流式问答接口（POST /api/v1/research/stream）要求禁用反向代理缓冲（X-Accel-Buffering: no），首字延迟 TTFT P95 需低于 400ms。

## 2. 数据隔离与引用溯源

所有研报生成结论必须附带 `[ref]` 行内引用角标，且支持按 `doc_id` 进行租户与文档级 Payload 过滤。
禁止将用户私有财务数据在未脱敏状态下发送至未授权第三方公网 API，私有化场景统一通过 `MODEL_PROVIDER=vllm` 切换至内网推理节点。
""",
    ),
    EvalDocument(
        doc_id="industry_benchmark_2025",
        source="2025_中国AI云推理行业对比简报.md",
        content="""# 2025 中国 AI 云推理行业对比简报

## 1. 行业增速与毛利均值

2025 年第四季度，国内头部云厂商 AI 算力与推理业务平均营收同比增速为 19.5%，行业平均毛利率为 34.0%。
采用混合检索（Dense + BM25 + Reranker）的企业知识库产品，其多跳问答忠实度（Faithfulness）普遍比单路向量方案高 18 至 25 个百分点。

## 2. 主流协议生态

2025 下半年起，Model Context Protocol（MCP）已成为工具解耦事实标准，主流 Agent 均采用 LangGraph 状态机配合 MCP Server 实现多源并行检索。
""",
    ),
    EvalDocument(
        doc_id="hr_onboarding_2025",
        source="2025_研发团队入职与考勤制度.md",
        content="""# 2025 研发团队入职与考勤制度

## 1. 弹性办公与休假规则

研发中心实行弹性打卡制度，核心协作时间为工作日 10:00 至 17:00。
实习生每周出勤不少于 4 天，试用期配备专属导师与代码评审流程。
""",
    ),
    EvalDocument(
        doc_id="marketing_q4_campaign",
        source="2025_Q4_市场品牌推广复盘.md",
        content="""# 2025 Q4 市场品牌推广复盘

## 1. 开发者大会与社区活动

第四季度共举办 6 场城市技术沙龙，覆盖超过 3200 名 Python 与 AI 应用开发者。
线上直播累计观看人次达 18.5 万，带来 420 条企业级试用线索。
""",
    ),
    EvalDocument(
        doc_id="frontend_ui_guidelines",
        source="Web控制台前端设计规范_v2.md",
        content="""# Web 控制台前端设计规范 v2

## 1. 视觉与交互组件

企业控制台统一采用深色/浅色双主题，表格支持按列排序与 CSV 导出。
所有异步操作按钮需提供加载态反馈，避免用户重复提交表单。
""",
    ),
    EvalDocument(
        doc_id="security_access_policy",
        source="办公网VPN与账号权限管理规定.md",
        content="""# 办公网 VPN 与账号权限管理规定

## 1. 最小权限原则

生产环境服务器仅允许通过堡垒机与双因素认证（2FA）登录，严禁共享 root 账号。
离职或实习结束当日由管理员自动回收全部代码仓库与跳板机权限。
""",
    ),
    EvalDocument(
        doc_id="legacy_storage_migration",
        source="2024_对象存储迁移归档记录.md",
        content="""# 2024 对象存储迁移归档记录

## 1. 冷数据归档方案

2024 年历史日志已全部迁移至低频对象存储桶，生命周期策略设置为 180 天自动转冰川存储。
迁移过程采用断点续传与 MD5 校验，零数据丢失。
""",
    ),
]


MULTIHOP_EVAL_SET: list[MultiHopSample] = [
    MultiHopSample(
        sample_id="q01",
        question="2025 Q4 云基础设施营收和毛利率分别是多少？",
        required_doc_ids=("fin_q4_2025",),
        expected_facts=("142.8", "41.2%"),
        category="table_lookup",
    ),
    MultiHopSample(
        sample_id="q02",
        question="2025 Q1 到 Q4 的 GPU 集群利用率分别是怎么变化的？",
        required_doc_ids=("fin_q4_2025",),
        expected_facts=("71.0%", "84.6%"),
        category="table_lookup",
    ),
    MultiHopSample(
        sample_id="q03",
        question="遇到错误码 ERR_VLLM_OOM 时应该采取什么标准处置动作？",
        required_doc_ids=("ops_runbook",),
        expected_facts=("ERR_VLLM_OOM", "0.85", "64"),
        category="exact_code",
    ),
    MultiHopSample(
        sample_id="q04",
        question="ERR_QDRANT_503 错误码的根因和降级方案是什么？",
        required_doc_ids=("ops_runbook",),
        expected_facts=("ERR_QDRANT_503", "BM25"),
        category="exact_code",
    ),
    MultiHopSample(
        sample_id="q05",
        question="ERR_RERANK_TIMEOUT 发生时系统如何保障接口不 500？",
        required_doc_ids=("ops_runbook",),
        expected_facts=("ERR_RERANK_TIMEOUT", "RRF"),
        category="exact_code",
    ),
    MultiHopSample(
        sample_id="q06",
        question="CLUSTER-A9000 集群部署了哪三个核心模型及其端口？",
        required_doc_ids=("arch_cluster_a9000",),
        expected_facts=("Qwen2.5-14B-Instruct", "bge-m3", "bge-reranker-v2-m3"),
        category="exact_code",
    ),
    MultiHopSample(
        sample_id="q07",
        question="对比 2025 Q4 本公司云算力营收增速与行业平均增速差距有多大？",
        required_doc_ids=("fin_q4_2025", "industry_benchmark_2025"),
        expected_facts=("28.4%", "19.5%"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q08",
        question="2025 Q4 毛利率相比行业平均毛利率高出多少，背后核心集群代号是什么？",
        required_doc_ids=("fin_q4_2025", "industry_benchmark_2025"),
        expected_facts=("41.2%", "34.0%", "CLUSTER-A9000"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q09",
        question="2025 Q4 推理 P95 首字延迟是否满足企业 SLA 规范要求？",
        required_doc_ids=("fin_q4_2025", "sla_compliance"),
        expected_facts=("340ms", "400ms"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q10",
        question="Redis db0 发生 ERR_REDIS_OOM 时应检查什么配置，目标恢复延迟是多少？",
        required_doc_ids=("ops_runbook", "arch_cluster_a9000"),
        expected_facts=("86400s", "15ms"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q11",
        question="私有化部署场景如何切换内网推理节点，且防止 LangGraph 死循环的轮次上限是多少？",
        required_doc_ids=("sla_compliance", "ops_runbook"),
        expected_facts=("MODEL_PROVIDER=vllm", "max_iterations=3"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q12",
        question="Qdrant HNSW 的建图参数是什么，同源冗余折叠能节省多少上下文 Token？",
        required_doc_ids=("arch_cluster_a9000",),
        expected_facts=("m=16", "ef_construct=128", "35%"),
        category="table_lookup",
    ),
    MultiHopSample(
        sample_id="q13",
        question="流式接口为了降低 TTFT 需要设置哪个 HTTP 响应头，同时资本开支中算力占比多少？",
        required_doc_ids=("sla_compliance", "fin_q4_2025"),
        expected_facts=("X-Accel-Buffering", "62%"),
        category="multi_hop",
    ),
    MultiHopSample(
        sample_id="q14",
        question="2025 Q3 营收和毛利率分别是多少？",
        required_doc_ids=("fin_q4_2025",),
        expected_facts=("133.2", "39.8%"),
        category="table_lookup",
    ),
    MultiHopSample(
        sample_id="q15",
        question="2025 下半年 Agent 工具解耦的事实标准是什么，如何与状态机配合？",
        required_doc_ids=("industry_benchmark_2025",),
        expected_facts=("MCP", "LangGraph"),
        category="exact_code",
    ),
    MultiHopSample(
        sample_id="q16",
        question="CLUSTER-A9000 使用的 vLLM 版本是什么，发生 OOM 时最大并发应限制为多少？",
        required_doc_ids=("arch_cluster_a9000", "ops_runbook"),
        expected_facts=("0.6.4", "64"),
        category="multi_hop",
    ),
]
