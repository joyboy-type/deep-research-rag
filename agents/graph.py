"""LangGraph StateGraph: Intent Route -> Parallel MCP Retrieve -> Sufficiency -> Rewrite (Max 3) -> Cite."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.state import DeepResearchState, RouteType
from core.llm import ModelClientFactory
from core.observability import AgentTracer
from core.rag.models import RetrievedChunk
from mcp_servers.kb_server import MCPToolRegistry

logger = logging.getLogger(__name__)

_GREETING_RE = re.compile(r"^(hi|hello|hey|你好|您好|早上好|晚上好|谢谢|感谢)[!！。.\s]*$", re.IGNORECASE)
_EXTERNAL_HINT_RE = re.compile(r"(对比|行业|最新|市场|竞品|compare|industry|latest|benchmark)", re.IGNORECASE)


@runtime_checkable
class AgentLLMProvider(Protocol):
    """Minimal async LLM interface decoupled from any specific vendor SDK."""

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        """Return `(text, prompt_tokens, completion_tokens)`."""
        ...

    def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        """Stream answer tokens asynchronously for low-TTFT SSE delivery."""
        ...


class OpenAICompatibleAgentLLM:
    """Production LLM adapter backed by `ModelClientFactory` (OpenAI-compatible or local vLLM)."""

    def __init__(self, factory: ModelClientFactory | None = None) -> None:
        self._factory = factory or ModelClientFactory()

    async def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        cfg = self._factory.chat_config()
        client = self._factory.create_chat_client()
        try:
            resp = await client.chat.completions.create(
                model=cfg.model,
                temperature=self._factory.settings.llm_temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            prompt_tok = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
            comp_tok = int(usage.completion_tokens) if usage and usage.completion_tokens else 0
            return text.strip(), prompt_tok, comp_tok
        finally:
            await client.close()

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        cfg = self._factory.chat_config()
        client = self._factory.create_chat_client()
        try:
            stream_resp = await client.chat.completions.create(
                model=cfg.model,
                temperature=self._factory.settings.llm_temperature,
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            async for chunk in stream_resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        finally:
            await client.close()


def _parse_json_object(raw: str) -> dict[str, Any]:
    """Extract a JSON object safely even if the LLM wraps it in markdown fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def build_citation_prompt(question: str, evidence: list[dict[str, Any]]) -> tuple[str, str]:
    """Construct the grounded synthesis prompt enforcing `[1]`, `[2]` inline reference markers."""
    system_prompt = (
        "你是企业级深度研究助手。请严格基于下方提供的编号证据回答问题：\n"
        "1. 每个关键事实、数据或结论后必须标注对应证据角标，如 [1] 或 [1][2]；\n"
        "2. 严禁编造证据中不存在的数据；若证据不足以回答某部分，请明确说明；\n"
        "3. 回答结构清晰、简洁准确。"
    )
    if not evidence:
        return (
            "你是专业 AI 助手，请直接、简洁地回答用户问题。",
            question,
        )

    evidence_blocks: list[str] = []
    for item in evidence:
        heading = " > ".join(item.get("heading_path", []))
        header_line = f"[{item['ref_id']}] 来源: {item['source']}"
        if heading:
            header_line += f" | 章节: {heading}"
        evidence_blocks.append(f"{header_line}\n{item['parent_content']}")

    user_prompt = (
        f"用户问题：\n{question}\n\n"
        f"检索到的参考证据：\n" + "\n\n---\n\n".join(evidence_blocks)
    )
    return system_prompt, user_prompt


def build_citations_manifest(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a structured citation list mapping `[ref_id]` to source, heading, and preview snippet."""
    return [
        {
            "ref_id": item["ref_id"],
            "source": item["source"],
            "heading_path": item.get("heading_path", []),
            "score": round(float(item.get("score", 0.0)), 4),
            "channels": item.get("channels", []),
            "snippet": str(item.get("parent_content", ""))[:220],
        }
        for item in evidence
    ]


class DeepResearchAgent:
    """Compiled LangGraph DeepResearch workflow with MCP tools, 3-round circuit breaker & checkpointer."""

    def __init__(
        self,
        tools: MCPToolRegistry,
        llm: AgentLLMProvider,
        *,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        max_iterations: int = 3,
        top_k_per_round: int = 4,
    ) -> None:
        self.tools = tools
        self.llm = llm
        self.checkpointer = checkpointer or MemorySaver()
        self.max_iterations = max(1, max_iterations)
        self.top_k_per_round = top_k_per_round
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph[DeepResearchState] = StateGraph(DeepResearchState)
        builder.add_node("route_intent", self._route_intent)
        builder.add_node("parallel_retrieve", self._parallel_retrieve)
        builder.add_node("check_sufficiency", self._check_sufficiency)
        builder.add_node("rewrite_query", self._rewrite_query)
        builder.add_node("generate_answer", self._generate_answer)

        builder.add_edge(START, "route_intent")
        builder.add_conditional_edges(
            "route_intent",
            self._after_route,
            {
                "direct_chat": "generate_answer",
                "retrieve": "parallel_retrieve",
            },
        )
        builder.add_edge("parallel_retrieve", "check_sufficiency")
        builder.add_conditional_edges(
            "check_sufficiency",
            self._after_sufficiency,
            {
                "generate": "generate_answer",
                "rewrite": "rewrite_query",
            },
        )
        builder.add_edge("rewrite_query", "parallel_retrieve")
        builder.add_edge("generate_answer", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def _route_intent(self, state: DeepResearchState) -> dict[str, Any]:
        question = state["question"].strip()
        if _GREETING_RE.match(question):
            route: RouteType = "direct_chat"
        elif _EXTERNAL_HINT_RE.search(question):
            route = "hybrid_research"
        else:
            route = "kb_only"

        log = list(state.get("status_log", []))
        log.append(f"route_intent:{route}")
        return {
            "route": route,
            "current_query": state.get("current_query") or question,
            "iteration": state.get("iteration", 0),
            "max_iterations": state.get("max_iterations", self.max_iterations),
            "evidence": list(state.get("evidence", [])),
            "rewrite_history": list(state.get("rewrite_history", [])),
            "status_log": log,
        }

    @staticmethod
    def _after_route(state: DeepResearchState) -> str:
        return "direct_chat" if state.get("route") == "direct_chat" else "retrieve"

    async def _parallel_retrieve(self, state: DeepResearchState) -> dict[str, Any]:
        query = state["current_query"]
        route = state.get("route", "kb_only")
        doc_id = state.get("doc_id")
        iteration = state.get("iteration", 0) + 1

        tasks: list[Any] = [
            self.tools.call_kb_search(query, top_k=self.top_k_per_round, doc_id=doc_id)
        ]
        if route == "hybrid_research":
            tasks.append(self.tools.call_web_search(query, top_k=2))

        # Isolate per-tool failures so a timeout in web search never aborts KB evidence
        results = await asyncio.gather(*tasks, return_exceptions=True)

        new_chunks: list[RetrievedChunk] = []
        for res in results:
            if isinstance(res, Exception):
                logger.warning("MCP retrieval tool failed in round %d: %s", iteration, res)
                continue
            new_chunks.extend(res)

        # Merge into existing evidence deduplicated by parent_id with stable [1..N] ref_ids
        evidence = list(state.get("evidence", []))
        seen_parents = {item["parent_id"] for item in evidence}
        for chunk in new_chunks:
            if chunk.parent_id in seen_parents:
                continue
            seen_parents.add(chunk.parent_id)
            evidence.append(
                {
                    "ref_id": len(evidence) + 1,
                    "parent_id": chunk.parent_id,
                    "child_id": chunk.child_id,
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "heading_path": chunk.heading_path,
                    "parent_content": chunk.parent_content,
                    "score": chunk.score,
                    "channels": chunk.channels,
                }
            )

        log = list(state.get("status_log", []))
        log.append(f"parallel_retrieve:round={iteration},evidence={len(evidence)}")
        return {
            "iteration": iteration,
            "evidence": evidence,
            "status_log": log,
        }

    async def _check_sufficiency(self, state: DeepResearchState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", self.max_iterations)
        log = list(state.get("status_log", []))

        # Hard circuit breaker: never exceed max_iterations (default 3)
        if iteration >= max_iter:
            log.append(f"check_sufficiency:circuit_breaker_at_round_{iteration}")
            return {
                "sufficiency_passed": True,
                "sufficiency_reason": f"达到最大检索轮次上限 ({max_iter})，进入汇总生成。",
                "status_log": log,
            }

        if not evidence:
            log.append("check_sufficiency:insufficient_empty")
            return {
                "sufficiency_passed": False,
                "sufficiency_reason": "当前未检索到相关证据，需要改写查询补搜。",
                "status_log": log,
            }

        snippets = "\n".join(
            f"[{e['ref_id']}] {e['parent_content'][:300]}" for e in evidence[:6]
        )
        system_prompt = (
            "你是检索充分性评估器。判断已有证据是否足够完整回答用户问题。"
            '请只输出 JSON：{"sufficient": true/false, "reason": "简短原因"}'
        )
        user_prompt = f"用户问题：{state['question']}\n\n已有证据：\n{snippets}"
        raw, _, _ = await self.llm.complete(system_prompt, user_prompt)
        parsed = _parse_json_object(raw)

        # Conservative default: if JSON parse fails but evidence exists, treat as sufficient
        passed = bool(parsed.get("sufficient", True))
        reason = str(parsed.get("reason", "证据评估完成"))
        log.append(f"check_sufficiency:{'pass' if passed else 'retry'}")
        return {
            "sufficiency_passed": passed,
            "sufficiency_reason": reason,
            "status_log": log,
        }

    @staticmethod
    def _after_sufficiency(state: DeepResearchState) -> str:
        if state.get("sufficiency_passed", False):
            return "generate"
        if state.get("iteration", 0) >= state.get("max_iterations", 3):
            return "generate"
        return "rewrite"

    async def _rewrite_query(self, state: DeepResearchState) -> dict[str, Any]:
        history = list(state.get("rewrite_history", []))
        system_prompt = (
            "你是检索查询改写专家。根据原问题与已有证据缺口，输出一条更精准的补充检索查询词。"
            "只输出改写后的查询字符串，不要附加解释。"
        )
        user_prompt = (
            f"原问题：{state['question']}\n"
            f"上一轮查询：{state['current_query']}\n"
            f"不足原因：{state.get('sufficiency_reason', '')}\n"
            f"历史改写：{history}"
        )
        rewritten, _, _ = await self.llm.complete(system_prompt, user_prompt)
        rewritten = rewritten.strip().strip('"').strip("'") or state["question"]

        history.append(rewritten)
        log = list(state.get("status_log", []))
        log.append(f"rewrite_query:{rewritten[:40]}")
        return {
            "current_query": rewritten,
            "rewrite_history": history,
            "status_log": log,
        }

    async def _generate_answer(self, state: DeepResearchState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        sys_prompt, usr_prompt = build_citation_prompt(state["question"], evidence)
        answer, _, _ = await self.llm.complete(sys_prompt, usr_prompt)
        citations = build_citations_manifest(evidence)

        log = list(state.get("status_log", []))
        log.append("generate_answer:done")
        return {
            "answer": answer,
            "citations": citations,
            "status_log": log,
        }

    async def run(
        self,
        question: str,
        *,
        thread_id: str = "default",
        doc_id: str | None = None,
        tracer: AgentTracer | None = None,
    ) -> DeepResearchState:
        """Execute the full LangGraph StateGraph synchronously (non-streaming)."""
        initial: DeepResearchState = {
            "question": question,
            "current_query": question,
            "doc_id": doc_id,
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "evidence": [],
            "rewrite_history": [],
            "status_log": [],
        }
        config = {"configurable": {"thread_id": thread_id}}
        if tracer is not None:
            with tracer.span("deep_research_graph", thread_id=thread_id):
                result = await self.graph.ainvoke(initial, config=config)
        else:
            result = await self.graph.ainvoke(initial, config=config)
        return result

    async def stream_research(
        self,
        question: str,
        *,
        thread_id: str = "default",
        doc_id: str | None = None,
        tracer: AgentTracer | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run retrieval/sufficiency stages then stream grounded answer tokens via SSE events.

        Yields structured events:
        - `{"event": "status", "data": {"stage": ..., "detail": ...}}`
        - `{"event": "citations", "data": {"citations": [...]}}`
        - `{"event": "token", "data": {"content": "..."}}`
        - `{"event": "done", "data": {"thread_id": ..., "iterations": ..., "trace": ...}}`
        """
        active_tracer = tracer or AgentTracer("deep_research_sse", thread_id=thread_id)
        state: DeepResearchState = {
            "question": question,
            "current_query": question,
            "doc_id": doc_id,
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "evidence": [],
            "rewrite_history": [],
            "status_log": [],
        }

        # 1. Intent Routing
        with active_tracer.span("route_intent"):
            state.update(await self._route_intent(state))
        yield {
            "event": "status",
            "data": {"stage": "route_intent", "route": state["route"]},
        }

        # 2. Iterative MCP Retrieval + Sufficiency Check + Rewrite Loop (max 3 rounds)
        if state["route"] != "direct_chat":
            while True:
                with active_tracer.span("parallel_retrieve", round=state["iteration"] + 1):
                    state.update(await self._parallel_retrieve(state))
                yield {
                    "event": "status",
                    "data": {
                        "stage": "parallel_retrieve",
                        "round": state["iteration"],
                        "evidence_count": len(state["evidence"]),
                    },
                }

                with active_tracer.span("check_sufficiency", round=state["iteration"]):
                    state.update(await self._check_sufficiency(state))
                yield {
                    "event": "status",
                    "data": {
                        "stage": "check_sufficiency",
                        "passed": state["sufficiency_passed"],
                        "reason": state["sufficiency_reason"],
                    },
                }

                if self._after_sufficiency(state) == "generate":
                    break

                with active_tracer.span("rewrite_query", round=state["iteration"]):
                    state.update(await self._rewrite_query(state))
                yield {
                    "event": "status",
                    "data": {
                        "stage": "rewrite_query",
                        "rewritten_query": state["current_query"],
                    },
                }

        # 3. Emit citations manifest before token streaming starts
        citations = build_citations_manifest(state.get("evidence", []))
        yield {"event": "citations", "data": {"citations": citations}}

        # 4. Stream grounded answer tokens with inline [ref] citations
        sys_prompt, usr_prompt = build_citation_prompt(state["question"], state.get("evidence", []))
        full_tokens: list[str] = []
        with active_tracer.span("generate_answer_stream"):
            token_stream = self.llm.stream(sys_prompt, usr_prompt)
            try:
                async for token in token_stream:
                    full_tokens.append(token)
                    yield {"event": "token", "data": {"content": token}}
            finally:
                aclose = getattr(token_stream, "aclose", None)
                if callable(aclose):
                    await aclose()

        yield {
            "event": "done",
            "data": {
                "thread_id": thread_id,
                "iterations": state.get("iteration", 0),
                "citation_count": len(citations),
                "answer_length": len("".join(full_tokens)),
                "trace": active_tracer.summary(),
            },
        }
