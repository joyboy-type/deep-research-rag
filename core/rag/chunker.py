"""Parent-Child chunking with table-header preservation and bilingual token estimation."""

from __future__ import annotations

import re

from core.rag.models import ChildChunk, ParentChunk, ParsedBlock, ParsedDocument

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")


def estimate_tokens(text: str) -> int:
    """Fast, deterministic bilingual token count (CJK chars + English/number words)."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


class ParentChildChunker:
    """Builds coarse Parent chunks (~1024 tokens) and fine Child chunks (~256 tokens).

    Guarantees:
    - Markdown tables are never torn mid-row.
    - When a large table must be split into multiple child chunks, the header and separator
      rows are repeated on every child chunk so each chunk remains self-contained.
    - Every child chunk carries a section breadcrumb (`heading_path`) and exact `parent_id`.
    """

    def __init__(
        self,
        *,
        parent_max_tokens: int = 1024,
        child_max_tokens: int = 256,
        child_overlap_tokens: int = 32,
    ) -> None:
        if parent_max_tokens < child_max_tokens:
            raise ValueError("parent_max_tokens must be >= child_max_tokens")
        if child_overlap_tokens >= child_max_tokens:
            raise ValueError("child_overlap_tokens must be < child_max_tokens")
        self.parent_max_tokens = parent_max_tokens
        self.child_max_tokens = child_max_tokens
        self.child_overlap_tokens = child_overlap_tokens

    def chunk(self, doc: ParsedDocument) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Split a ParsedDocument into linked `(parents, children)` lists."""
        parent_groups = self._group_blocks_into_parents(doc.blocks)
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        for p_idx, blocks in enumerate(parent_groups):
            parent_id = f"{doc.doc_id}::p{p_idx}"
            heading_path = self._best_heading_path(blocks)
            parent_text = "\n\n".join(b.content for b in blocks).strip()
            if not parent_text:
                continue

            has_table = any(b.block_type == "table" for b in blocks)
            parent_chunk = ParentChunk(
                parent_id=parent_id,
                doc_id=doc.doc_id,
                source=doc.source,
                heading_path=heading_path,
                content=parent_text,
                token_count=estimate_tokens(parent_text),
                has_table=has_table,
                metadata={**doc.metadata, "title": doc.title},
            )
            parents.append(parent_chunk)

            child_idx = 0
            for block in blocks:
                if block.block_type == "heading":
                    continue
                if block.block_type == "table":
                    table_pieces = self._split_table_block(block)
                    for piece in table_pieces:
                        enriched = self._prefix_heading(piece, block.heading_path or heading_path)
                        children.append(
                            ChildChunk(
                                child_id=f"{parent_id}::c{child_idx}",
                                parent_id=parent_id,
                                doc_id=doc.doc_id,
                                source=doc.source,
                                heading_path=block.heading_path or heading_path,
                                content=enriched,
                                token_count=estimate_tokens(enriched),
                                chunk_index=child_idx,
                                is_table=True,
                                metadata={**doc.metadata, "title": doc.title},
                            )
                        )
                        child_idx += 1
                else:
                    text_pieces = self._split_text_block(block.content)
                    for piece in text_pieces:
                        enriched = self._prefix_heading(piece, block.heading_path or heading_path)
                        children.append(
                            ChildChunk(
                                child_id=f"{parent_id}::c{child_idx}",
                                parent_id=parent_id,
                                doc_id=doc.doc_id,
                                source=doc.source,
                                heading_path=block.heading_path or heading_path,
                                content=enriched,
                                token_count=estimate_tokens(enriched),
                                chunk_index=child_idx,
                                is_table=False,
                                metadata={**doc.metadata, "title": doc.title},
                            )
                        )
                        child_idx += 1

            # Fallback: if a parent only contained headings, emit one child so it isn't orphaned
            if child_idx == 0:
                children.append(
                    ChildChunk(
                        child_id=f"{parent_id}::c0",
                        parent_id=parent_id,
                        doc_id=doc.doc_id,
                        source=doc.source,
                        heading_path=heading_path,
                        content=parent_text,
                        token_count=estimate_tokens(parent_text),
                        chunk_index=0,
                        is_table=False,
                        metadata={**doc.metadata, "title": doc.title},
                    )
                )

        return parents, children

    def _group_blocks_into_parents(self, blocks: list[ParsedBlock]) -> list[list[ParsedBlock]]:
        groups: list[list[ParsedBlock]] = []
        current: list[ParsedBlock] = []
        current_tokens = 0
        current_top_section: str | None = None

        for block in blocks:
            block_tokens = estimate_tokens(block.content)
            top_section = block.heading_path[0] if block.heading_path else None

            # Start a new parent when top-level heading changes or token budget would overflow
            section_changed = (
                current
                and block.block_type == "heading"
                and top_section != current_top_section
            )
            would_overflow = current and (current_tokens + block_tokens > self.parent_max_tokens)

            if section_changed or would_overflow:
                groups.append(current)
                current = []
                current_tokens = 0

            current.append(block)
            current_tokens += block_tokens
            if top_section is not None:
                current_top_section = top_section

        if current:
            groups.append(current)
        return groups

    def _split_table_block(self, block: ParsedBlock) -> list[str]:
        """Split a Markdown table by rows while always repeating header + separator rows."""
        lines = [ln for ln in block.content.split("\n") if ln.strip()]
        if len(lines) <= 2 or estimate_tokens(block.content) <= self.child_max_tokens:
            return [block.content]

        header = lines[0]
        separator = lines[1]
        data_rows = lines[2:]
        header_tokens = estimate_tokens(f"{header}\n{separator}")

        pieces: list[str] = []
        buf: list[str] = []
        buf_tokens = header_tokens

        for row in data_rows:
            row_tokens = estimate_tokens(row)
            if buf and buf_tokens + row_tokens > self.child_max_tokens:
                pieces.append("\n".join([header, separator, *buf]))
                buf = [row]
                buf_tokens = header_tokens + row_tokens
            else:
                buf.append(row)
                buf_tokens += row_tokens

        if buf:
            pieces.append("\n".join([header, separator, *buf]))
        return pieces

    def _split_text_block(self, text: str) -> list[str]:
        """Split a paragraph/code block into overlapping windows bounded by `child_max_tokens`."""
        if estimate_tokens(text) <= self.child_max_tokens:
            return [text.strip()]

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return [text.strip()]

        pieces: list[str] = []
        buf: list[str] = []
        buf_tokens = 0

        for sent in sentences:
            sent_tokens = estimate_tokens(sent)
            # If a single sentence itself exceeds child_max_tokens, hard-slice by tokens
            if sent_tokens > self.child_max_tokens:
                if buf:
                    pieces.append(" ".join(buf).strip())
                    buf = []
                    buf_tokens = 0
                pieces.extend(self._hard_slice(sent))
                continue

            if buf and buf_tokens + sent_tokens > self.child_max_tokens:
                pieces.append(" ".join(buf).strip())
                # Keep trailing overlap sentences within child_overlap_tokens
                overlap_buf: list[str] = []
                overlap_tokens = 0
                for prev in reversed(buf):
                    pt = estimate_tokens(prev)
                    if overlap_tokens + pt > self.child_overlap_tokens:
                        break
                    overlap_buf.insert(0, prev)
                    overlap_tokens += pt
                buf = [*overlap_buf, sent]
                buf_tokens = overlap_tokens + sent_tokens
            else:
                buf.append(sent)
                buf_tokens += sent_tokens

        if buf:
            pieces.append(" ".join(buf).strip())
        return pieces

    def _hard_slice(self, text: str) -> list[str]:
        tokens = _TOKEN_RE.findall(text)
        step = max(1, self.child_max_tokens - self.child_overlap_tokens)
        slices: list[str] = []
        for start in range(0, len(tokens), step):
            window = tokens[start : start + self.child_max_tokens]
            if not window:
                break
            slices.append(" ".join(window))
            if start + self.child_max_tokens >= len(tokens):
                break
        return slices

    @staticmethod
    def _prefix_heading(content: str, heading_path: list[str]) -> str:
        if not heading_path:
            return content
        return f"[{' > '.join(heading_path)}]\n{content}"

    @staticmethod
    def _best_heading_path(blocks: list[ParsedBlock]) -> list[str]:
        for block in blocks:
            if block.heading_path:
                return list(block.heading_path)
        return []
