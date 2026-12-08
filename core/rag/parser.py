"""Table-preserving Markdown parser with optional Docling adapter for PDF/DOCX."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from core.rag.models import ParsedBlock, ParsedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len(stripped) >= 3


def _extract_table_headers(header_line: str) -> list[str]:
    cells = [cell.strip() for cell in header_line.strip().strip("|").split("|")]
    return [c for c in cells if c]


def _make_doc_id(source: str, content: str) -> str:
    digest = hashlib.sha256(f"{source}:{content[:512]}".encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


class DocumentParser:
    """Parses Markdown/text natively and delegates PDF/DOCX to Docling when available."""

    def parse_markdown(
        self,
        text: str,
        *,
        source: str = "inline.md",
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ParsedDocument:
        """Parse Markdown into structural blocks while keeping tables and code blocks intact."""
        lines = text.replace("\r\n", "\n").split("\n")
        blocks: list[ParsedBlock] = []
        heading_stack: list[tuple[int, str]] = []
        title = Path(source).stem or "Untitled"

        i = 0
        n = len(lines)
        paragraph_buf: list[str] = []

        def flush_paragraph() -> None:
            if not paragraph_buf:
                return
            joined = "\n".join(paragraph_buf).strip()
            paragraph_buf.clear()
            if joined:
                blocks.append(
                    ParsedBlock(
                        block_type="paragraph",
                        content=joined,
                        heading_path=[h for _, h in heading_stack],
                    )
                )

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Blank line closes current paragraph
            if not stripped:
                flush_paragraph()
                i += 1
                continue

            # Fenced code block
            if stripped.startswith("```"):
                flush_paragraph()
                code_lines = [line]
                i += 1
                while i < n:
                    code_lines.append(lines[i])
                    if lines[i].strip().startswith("```"):
                        i += 1
                        break
                    i += 1
                blocks.append(
                    ParsedBlock(
                        block_type="code",
                        content="\n".join(code_lines).strip(),
                        heading_path=[h for _, h in heading_stack],
                    )
                )
                continue

            # Markdown heading
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush_paragraph()
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                if level == 1 and title == (Path(source).stem or "Untitled"):
                    title = heading_text
                blocks.append(
                    ParsedBlock(
                        block_type="heading",
                        content=f"{'#' * level} {heading_text}",
                        heading_path=[h for _, h in heading_stack],
                    )
                )
                i += 1
                continue

            # Markdown pipe table (header row + separator row + 0..N data rows)
            if i + 1 < n and _is_table_row(line) and _TABLE_SEP_RE.match(lines[i + 1]):
                flush_paragraph()
                headers = _extract_table_headers(line)
                table_lines = [line.strip(), lines[i + 1].strip()]
                i += 2
                while i < n and _is_table_row(lines[i]) and lines[i].strip():
                    table_lines.append(lines[i].strip())
                    i += 1
                blocks.append(
                    ParsedBlock(
                        block_type="table",
                        content="\n".join(table_lines),
                        heading_path=[h for _, h in heading_stack],
                        table_headers=headers,
                    )
                )
                continue

            paragraph_buf.append(line)
            i += 1

        flush_paragraph()

        resolved_doc_id = doc_id or _make_doc_id(source, text)
        return ParsedDocument(
            doc_id=resolved_doc_id,
            source=source,
            title=title,
            blocks=blocks,
            metadata=metadata or {},
        )

    def parse_file(
        self,
        file_path: str | Path,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ParsedDocument:
        """Parse a local Markdown, text, PDF, or DOCX file into a ParsedDocument."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        suffix = path.suffix.lower()
        if suffix in {".md", ".markdown", ".txt"}:
            text = path.read_text(encoding="utf-8")
            return self.parse_markdown(
                text,
                source=str(path.name),
                doc_id=doc_id,
                metadata={"file_path": str(path), **(metadata or {})},
            )

        if suffix in {".pdf", ".docx", ".pptx", ".html"}:
            markdown_text, parser_name = self._convert_binary_document(path)
            return self.parse_markdown(
                markdown_text,
                source=str(path.name),
                doc_id=doc_id,
                metadata={"file_path": str(path), "parser": parser_name, **(metadata or {})},
            )

        raise ValueError(f"Unsupported file extension: {suffix}")

    @classmethod
    def _convert_binary_document(cls, path: Path) -> tuple[str, str]:
        """Convert PDF/DOCX to table-preserving Markdown (Docling primary, pdfplumber fallback for PDF)."""
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]

            converter = DocumentConverter()
            result = converter.convert(str(path))
            return result.document.export_to_markdown(), "docling"
        except ImportError:
            if path.suffix.lower() == ".pdf":
                return cls._convert_pdf_with_pdfplumber(path), "pdfplumber"
            raise RuntimeError(
                "Docling is required to parse DOCX/PPTX files. Install with `pip install -e '.[rag]'`."
            )

    @staticmethod
    def _convert_pdf_with_pdfplumber(path: Path) -> str:
        """Extract real PDF text and multi-column tables into structured Markdown via pdfplumber."""
        try:
            import pdfplumber  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Install `docling` or `pdfplumber` to parse PDF files."
            ) from exc

        md_parts: list[str] = [f"# {path.stem}"]
        with pdfplumber.open(str(path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                md_parts.append(f"## Page {page_idx}")
                tables = page.find_tables()
                table_bboxes = [t.bbox for t in tables]

                # Filter out text inside table bounding boxes to prevent duplicate text extraction
                if table_bboxes:
                    filtered_page = page
                    for bbox in table_bboxes:
                        x0, top, x1, bottom = bbox
                        filtered_page = filtered_page.outside_bbox((x0, top, x1, bottom))
                    body_text = (filtered_page.extract_text() or "").strip()
                else:
                    body_text = (page.extract_text() or "").strip()

                if body_text:
                    md_parts.append(body_text)

                for table in tables:
                    rows = table.extract() or []
                    cleaned_rows = [
                        [str(cell or "").replace("\n", " ").strip() for cell in row]
                        for row in rows
                        if any(str(cell or "").strip() for cell in row)
                    ]
                    if len(cleaned_rows) < 2:
                        continue
                    header = cleaned_rows[0]
                    col_count = len(header)
                    sep = ["---"] * col_count
                    table_md = [
                        "| " + " | ".join(header) + " |",
                        "| " + " | ".join(sep) + " |",
                    ]
                    for row in cleaned_rows[1:]:
                        padded = (row + [""] * col_count)[:col_count]
                        table_md.append("| " + " | ".join(padded) + " |")
                    md_parts.append("\n".join(table_md))

        return "\n\n".join(md_parts)
