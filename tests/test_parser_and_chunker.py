"""Unit tests for table-preserving Markdown/Docling parser and Parent-Child chunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.rag.chunker import ParentChildChunker, estimate_tokens
from core.rag.parser import DocumentParser

SAMPLE_FINANCIAL_MD = """# 2025 Q4 云计算业务财务研报

## 1. 核心经营概览

2025 年第四季度，云基础设施事业部实现营收 142.8 亿元，同比增长 28.4%。
AI 算力租赁与大模型推理平台（vLLM 集群）成为核心增长引擎，毛利率提升至 41.2%。

## 2. 分季度财务指标对比

| 季度 | 营收(亿元) | 同比增长 | 毛利率 | GPU集群利用率 |
| --- | --- | --- | --- | --- |
| 2025 Q1 | 112.0 | 18.2% | 36.5% | 71.0% |
| 2025 Q2 | 121.5 | 21.0% | 38.1% | 75.4% |
| 2025 Q3 | 133.2 | 24.6% | 39.8% | 80.2% |
| 2025 Q4 | 142.8 | 28.4% | 41.2% | 84.6% |

## 3. 风险提示

上游算力芯片供应周期波动可能影响资本开支节奏。企业客户私有化部署验收周期较长。
"""


def test_markdown_parser_preserves_tables_and_headings() -> None:
    parser = DocumentParser()
    doc = parser.parse_markdown(SAMPLE_FINANCIAL_MD, source="q4_report.md")

    assert doc.title == "2025 Q4 云计算业务财务研报"
    table_blocks = [b for b in doc.blocks if b.block_type == "table"]
    assert len(table_blocks) == 1
    assert table_blocks[0].table_headers == [
        "季度",
        "营收(亿元)",
        "同比增长",
        "毛利率",
        "GPU集群利用率",
    ]
    assert table_blocks[0].heading_path == ["2025 Q4 云计算业务财务研报", "2. 分季度财务指标对比"]
    assert "2025 Q4 | 142.8" in table_blocks[0].content


def test_parent_child_chunker_links_children_to_parents() -> None:
    parser = DocumentParser()
    doc = parser.parse_markdown(SAMPLE_FINANCIAL_MD, source="q4_report.md", doc_id="fin_2025_q4")
    chunker = ParentChildChunker(parent_max_tokens=512, child_max_tokens=128, child_overlap_tokens=16)

    parents, children = chunker.chunk(doc)
    assert len(parents) >= 1
    assert len(children) >= 3

    parent_ids = {p.parent_id for p in parents}
    for child in children:
        assert child.parent_id in parent_ids
        assert child.doc_id == "fin_2025_q4"

    table_children = [c for c in children if c.is_table]
    assert len(table_children) >= 1
    for tc in table_children:
        assert "| 季度 | 营收(亿元) |" in tc.content


def test_large_table_splits_by_rows_with_repeated_header() -> None:
    rows = "\n".join(
        f"| SKU-{i:03d} | 推理加速节点集群配置方案说明 | {100 + i}.5 | 99.{i % 10}% |"
        for i in range(1, 25)
    )
    md = (
        "# 产品目录\n\n"
        "| 编码 | 描述 | 价格(万元) | SLA |\n"
        "| --- | --- | --- | --- |\n"
        f"{rows}\n"
    )
    parser = DocumentParser()
    doc = parser.parse_markdown(md, source="catalog.md")
    chunker = ParentChildChunker(parent_max_tokens=1024, child_max_tokens=90, child_overlap_tokens=10)

    parents, children = chunker.chunk(doc)
    table_children = [c for c in children if c.is_table]
    assert len(table_children) > 1
    for tc in table_children:
        # Every split table child MUST retain the Markdown header & separator row
        assert "| 编码 | 描述 | 价格(万元) | SLA |" in tc.content
        assert "| --- | --- | --- | --- |" in tc.content
    assert any(p.has_table for p in parents)


def test_parse_file_markdown_and_missing_file(tmp_path: Path) -> None:
    md_file = tmp_path / "memo.md"
    md_file.write_text("# 标题\n\n正文内容测试。", encoding="utf-8")

    parser = DocumentParser()
    doc = parser.parse_file(md_file)
    assert doc.source == "memo.md"
    assert doc.title == "标题"

    with pytest.raises(FileNotFoundError):
        parser.parse_file(tmp_path / "does_not_exist.md")


def test_bilingual_token_estimator() -> None:
    assert estimate_tokens("Hello world 2026") == 3
    assert estimate_tokens("混合检索RAG") == 5  # 4 CJK chars + 1 English token
