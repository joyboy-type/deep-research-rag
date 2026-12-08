"""Standalone runnable MCP Stdio Server exposing the Hybrid RAG knowledge base.

Launch via:
    python3 -m mcp_servers.stdio_server [--demo-corpus]
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from core.config import get_settings
from core.llm import ModelClientFactory
from core.rag.reranker import BGERerankerClient, LexicalOverlapReranker
from core.rag.retriever import HybridRetriever
from core.rag.vector_store import OpenAICompatibleEmbedder, QdrantVectorStore
from eval.dataset import EVAL_CORPUS
from eval.run_benchmark import OfflineSemanticHashEmbedder
from mcp_servers.kb_server import create_knowledge_base_mcp_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG MCP server over stdio.")
    parser.add_argument(
        "--demo-corpus",
        action="store_true",
        help="Pre-index the sample enterprise corpus in-memory for standalone stdio verification.",
    )
    args = parser.parse_args()

    if args.demo_corpus:
        store = QdrantVectorStore(
            embedder=OfflineSemanticHashEmbedder(dim=64),
            collection_name="mcp_stdio_demo",
            in_memory=True,
        )
        retriever = HybridRetriever(vector_store=store, reranker=LexicalOverlapReranker())

        async def _seed() -> None:
            for doc in EVAL_CORPUS[:3]:
                await retriever.ingest_markdown(doc.content, source=doc.source, doc_id=doc.doc_id)

        asyncio.run(_seed())
    else:
        settings = get_settings()
        factory = ModelClientFactory(settings)
        store = QdrantVectorStore(
            embedder=OpenAICompatibleEmbedder(factory),
            settings=settings,
        )
        retriever = HybridRetriever(
            vector_store=store,
            reranker=BGERerankerClient(factory),
        )

    server = create_knowledge_base_mcp_server(retriever)
    # Run standard JSON-RPC over stdin/stdout (never print logs to stdout!)
    server.run(transport="stdio")


if __name__ == "__main__":
    # Ensure stdout stays strictly reserved for JSON-RPC frames
    sys.stderr.write("[mcp_stdio_server] starting hybrid-rag-kb-server over stdio\n")
    main()
