# 企业级混合检索（Hybrid RAG）与深度研究智能体引擎

面向含复杂表格与多跳关联的企业文档（财报、架构白皮书、排障手册、合规规范）的生产级 **Hybrid RAG + LangGraph + MCP** 异步后端引擎。支持 **OpenAI 兼容 API / 本地 vLLM 一键切换**、**Redis `db0` 会话状态持久化**、**带 `[ref]` 行内角标溯源的 FastAPI SSE 流式输出**，以及可复现的消融与并发压测流水线。

![System Architecture](docs/assets/architecture.png)

---

## 核心特性

1. **表格保真解析 & Parent-Child 父子分块**
   - 原生识别 Markdown 多级标题、代码块与管道表格（PDF/DOCX 支持懒加载 `Docling` 转换）。
   - 小块（Child ~256 tokens + 章节面包屑）建索引保检索精度，命中后回溯大块（Parent ~1024 tokens）喂给 LLM 防上下文截断；大表格按行切分时**每个子块自动重复表头与分隔行**。
2. **Asyncio 并发混合召回 + RRF + BGE-Reranker + 同源冗余折叠**
   - `asyncio.gather` 并发调度 **Qdrant HNSW（BGE-M3）** 稠密检索与 **BM25**（`jieba` + 专有错误码/型号完整保留）稀疏检索（BM25 通过 `asyncio.to_thread` 避免阻塞事件循环）。
   - 无量纲加权 **RRF** 融合 → **BGE-Reranker-v2-m3** 精排（超时自动降级回 RRF，防接口 500）→ 两级**同源冗余折叠**（同 `parent_id` 合并 + 同文档 Jaccard ≥ 0.75 去重）。
3. **LangGraph 有状态循环图 + MCP 解耦 + 3 轮防死循环熔断**
   - 状态流转：`route_intent` → `parallel_retrieve`（并发调用标准 **MCP** 知识库 & 网页工具，单工具超时隔离）→ `check_sufficiency` → 不足则 `rewrite_query` 补搜（**硬熔断 `max_iterations=3`**）→ `generate_answer`（严格 `[1][2]` 角标溯源）。
   - 接入异步 **Redis Checkpointer (`db0`)**（带 TTL 自动过期）支持多轮会话恢复，内置 **Langfuse** 可选全链路追踪。
4. **低延迟 FastAPI SSE 流式服务 & 模型一键切换**
   - `POST /api/v1/research/stream` 按顺序流式推送 `status → citations → token → done`，禁用反向代理缓冲（`X-Accel-Buffering: no`）。
   - 通过单一环境变量 `MODEL_PROVIDER=openai | vllm` 一键切换云端 OpenAI 兼容 API 与本地 vLLM（Qwen + BGE-M3 + BGE-Reranker）。

---

## 实时流式演示（SSE Console）

![SSE Streaming Demo](docs/assets/demo.gif)

---

## 实测评测指标（RTX 4090 真实公开数据集，100% 可复现）

### 1. 公开多跳数据集 HotpotQA（`distractor` 验证集，`N=150`，`seed=42`，1,490 篇真实 Wikipedia 文章）三组消融

> 模型：`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` + `Qwen/Qwen3-8B`（RTX 4090 GPU 实测）
> 原始日志：[eval/results/hotpotqa_real_ablation.json](eval/results/hotpotqa_real_ablation.json) 与逐题 Trace [eval/results/hotpotqa_real_traces.jsonl](eval/results/hotpotqa_real_traces.jsonl)
> 一键复现：`bash eval/run_wp_gpu_eval.sh`（或 `python3 -m eval.real_hotpotqa_ablation --num-samples 150 --seed 42`）

| Pipeline Variant | Context Recall@5 | Both-Hops Recall@5 | MRR@5 | Ragas Faithfulness (N=40, `c[:2000]`) | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| (a) Baseline（固定切分 + BGE-M3 单路向量） | 87.67% | 76.00% | 0.9333 | 0.8104 | 32.97 ms |
| (b) Improved 1（Parent-Child + BGE-M3 & BM25 + RRF，未去重） | 83.67% | 68.00% | 0.9241 | **0.8167** | 35.40 ms |
| **(c) Full（+ BGE-Reranker-v2-m3 + 同源折叠 + 改写补搜）** | **94.33%** | **88.67%** | **0.9900** | 0.7937 | 121.20 ms |

- **核心工程发现**：
  1. **为什么 (b) 未去重时反而低于 (a)**：Parent-Child 把长文章拆成多个子块后，若不做同源折叠，第一跳文档的多个子块会重复占据 Top-5 槽位、挤掉第二跳证据（详见 `docs/项目理解与面试速通.md` Badcase 1）；
  2. **完整版 (c) 实测收益**：开启同源冗余折叠 + `BGE-Reranker-v2-m3` + LangGraph 改写补搜后，**Context Recall@5 达 94.33%（+6.66 pp vs Baseline / +10.66 pp vs 未去重混合检索）**，**双跳完整召回 Both-Hops Recall@5 从 76.00% 跃升至 88.67%（+12.67 pp）**，**MRR@5 达 0.9900**；
  3. **如实归因 `Faithfulness (N=40, c[:2000])`**：将评测器上下文预算从 `c[:600]` 修复为 `c[:2000]` 后重测（原始逐题日志：[hotpotqa_faithfulness_c2000.json](eval/results/hotpotqa_faithfulness_c2000.json)），三组均稳定在 `0.79–0.82` 区间（差异约 2 pp 属 8B Judge 小样本波动）。逐题排查显示：Full 召回双跳证据后倾向生成包含多条原子事实的完整回答（如跨文档桥接 `Tommy's Honour → Jack Lowden → War & Peace`），而 8B Judge 对跨文档多断言拆分更严苛，反观 Baseline 缺证据时输出极短单句反而容易拿 `1.0`——因此工程上必须将 **Faithfulness 与 Both-Hops Recall@5 联合评估**，不可单看一项。

### 2. 真实 GPU 并发流式压测（FastAPI SSE + `Qwen/Qwen3-8B` + `BGE-M3` + `BGE-Reranker`）

> 原始日志：[eval/results/real_gpu_ttft_report.json](eval/results/real_gpu_ttft_report.json) & 真实 SSE 捕获流 [eval/results/real_sse_transcript.json](eval/results/real_sse_transcript.json)
> 一键复现：`python3 -m eval.real_gpu_ttft_bench --concurrencies 1 5 10`（接入独立 vLLM Continuous Batching 服务时可改跑 `python3 -m eval.bench_ttft --mode live --url http://localhost:8001`）

| Concurrency | Success Rate | Error Rate | TTFT / E2E P50 (Transformers Eager 串行) | TTFT / E2E P95 | Throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100% | 0.0% | 4,511.6 ms | 4,511.6 ms | 0.22 req/s |
| 5 | 100% | 0.0% | 17,135.2 ms | 22,513.8 ms | 0.22 req/s |
| 10 | 100% | 0.0% | 32,839.5 ms | 45,150.0 ms | 0.22 req/s |

- **真实压测结论**：FastAPI 全异步链路在 10 并发下 **0% 错误率、100% 成功**；同时如实暴露了单卡 `Transformers` 串行 `generate()`（无 Continuous Batching）在并发下的排队瓶颈（吞吐锁定 `0.22 req/s`），这正是生产环境通过 `MODEL_PROVIDER=vllm` 一键切换至 **vLLM PagedAttention + Continuous Batching** 的核心架构依据。

---

## 面试与源码导读文档

- [docs/项目理解与面试速通.md](docs/项目理解与面试速通.md) — 全模块设计动机、高频面试追问答法、**3 个真实 HotpotQA Badcase 排障复盘**与简历描述模板
- [docs/核心代码走读清单.md](docs/核心代码走读清单.md) — 精选 7 个最核心函数/类的源码走读路线

---

## 快速启动

### 固定端口约定
- **FastAPI 服务**：`8001`
- **Qdrant 向量库**：`6333`（gRPC `6334`）
- **Redis Checkpointer**：`6379`（固定 `db0`）

### 方式 A：Docker Compose 一键启动
```bash
cp .env.example .env
# 按需修改 .env 中的 MODEL_PROVIDER=openai 或 vllm
docker-compose up -d --build
curl http://localhost:8001/health?check_deps=true
```

### 方式 B：本地开发与运行测试
```bash
pip install -e ".[dev,rag,agent]"
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

### 一键切换 OpenAI 兼容 API / 本地 vLLM
在 `.env` 中仅需修改 `MODEL_PROVIDER`：
```env
# 云端 OpenAI / DeepSeek / DashScope 等兼容 API
MODEL_PROVIDER=openai
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-xxx

# 或一键切换本地 vLLM（Qwen + BGE-M3 + BGE-Reranker）
MODEL_PROVIDER=vllm
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_EMBEDDING_BASE_URL=http://localhost:8002/v1
VLLM_RERANK_BASE_URL=http://localhost:8003/v1
```

---

## 核心 API 示例

```bash
# 1. 文档入库（表格保真 + Parent-Child 分块 + Qdrant/BM25 双写）
curl -X POST http://localhost:8001/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "q4.md", "content": "# 2025 Q4\n\n| 指标 | 数值 |\n| --- | --- |\n| 营收 | 142.8亿元 |"}'

# 2. 混合检索（支持 use_hybrid / use_rerank / use_dedup 消融开关）
curl -X POST http://localhost:8001/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "2025 Q4 营收是多少", "top_k": 3}'

# 3. 深度研究 SSE 流式问答（带 [ref] 角标与思考进度）
curl -N -X POST http://localhost:8001/api/v1/research/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "2025 Q4 营收表现如何？", "thread_id": "session-001"}'
```

---

## 项目目录结构

```text
.
├── app/                  # FastAPI 应用入口与 lifespan 装配 (端口 8001)
├── api/                  # /health, /api/v1/ingest, /retrieve, /research, /research/stream
├── core/
│   ├── config.py         # Pydantic V2 统一配置层 (OpenAI / vLLM 一键切换)
│   ├── llm.py            # AsyncOpenAI 统一客户端工厂
│   ├── observability.py  # 节点耗时/Token 统计 + Langfuse 可选上报
│   └── rag/              # 表格解析、Parent-Child 分块、BM25、Qdrant、RRF、Reranker、折叠
├── agents/               # LangGraph StateGraph (3轮熔断) + Redis db0 Checkpointer
├── mcp_servers/          # 标准 MCP 知识库 Server 与超时隔离调度器
├── eval/                 # 多跳 QA 消融评测、SSE TTFT 并发压测与图表生成
├── docs/                 # 架构图、演示 GIF 与《项目理解与面试速通手册》
├── tests/                # 29 个单元与集成测试 (pytest 全覆盖)
├── Dockerfile
└── docker-compose.yml
```
