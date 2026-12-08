"""Generate high-resolution architecture diagram PNG and animated SSE demo GIF for README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path("docs/assets")


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        color=sub_color,
        zorder=4,
    )


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, *, color: str = "#475569", rad: float = 0.0) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.35,head_length=0.55",
            "color": color,
            "lw": 1.6,
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=2,
    )


def generate_architecture_diagram(output_path: Path) -> None:
    """Render a clean, high-DPI system architecture diagram."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, ax = plt.subplots(figsize=(14, 8), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Header banner
    ax.text(
        0.5,
        0.955,
        "Enterprise Hybrid RAG & DeepResearch Agent Engine",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.918,
        "FastAPI (8001)  |  Qdrant HNSW (6333) + BM25  |  LangGraph + MCP  |  Redis db0 Checkpointer  |  OpenAI / vLLM",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    # Layer containers
    layers = [
        (0.03, 0.67, 0.94, 0.21, "1. Document Ingestion & Parent-Child Indexing", "#EFF6FF", "#93C5FD"),
        (0.03, 0.31, 0.94, 0.32, "2. LangGraph DeepResearch StateGraph & MCP Parallel Retrieval (Max 3 Rounds)", "#F0FDF4", "#86EFAC"),
        (0.03, 0.05, 0.94, 0.22, "3. Serving, State Persistence, Unified Model Layer & Observability", "#FEFCE8", "#FDE047"),
    ]
    for lx, ly, lw, lh, label, fc, ec in layers:
        panel = mpatches.FancyBboxPatch(
            (lx, ly), lw, lh,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=1,
        )
        ax.add_patch(panel)
        ax.text(lx + 0.015, ly + lh - 0.025, label, ha="left", va="center", fontsize=10, fontweight="bold", color="#1E293B", zorder=2)

    # Row 1: Ingestion
    _draw_box(ax, 0.06, 0.70, 0.19, 0.12, "Docling / Markdown", "Table & Heading Preserving", fc="#FFFFFF", ec="#3B82F6")
    _draw_box(ax, 0.29, 0.70, 0.21, 0.12, "Parent-Child Chunker", "Parent 1024t / Child 256t\nRepeat Table Headers", fc="#FFFFFF", ec="#3B82F6")
    _draw_box(ax, 0.54, 0.70, 0.19, 0.12, "Qdrant HNSW :6333", "BGE-M3 Dense Vectors\nUUID5 Idempotent Upsert", fc="#FFFFFF", ec="#2563EB")
    _draw_box(ax, 0.76, 0.70, 0.18, 0.12, "BM25 Sparse Index", "jieba + Exact Code Tokens\n(ERR_*, CLUSTER-*)", fc="#FFFFFF", ec="#2563EB")
    _arrow(ax, 0.255, 0.76, 0.285, 0.76, color="#2563EB")
    _arrow(ax, 0.505, 0.76, 0.535, 0.76, color="#2563EB")
    _arrow(ax, 0.505, 0.73, 0.755, 0.73, color="#2563EB", rad=-0.12)

    # Row 2: LangGraph + MCP + Hybrid Retrieval
    _draw_box(ax, 0.06, 0.44, 0.15, 0.12, "Intent Router", "direct / kb_only /\nhybrid_research", fc="#FFFFFF", ec="#16A34A")
    _draw_box(ax, 0.24, 0.44, 0.21, 0.12, "MCP Parallel Tools", "KB Hybrid (RRF+Rerank\n+Dedup) || Web Search", fc="#FFFFFF", ec="#16A34A")
    _draw_box(ax, 0.49, 0.44, 0.19, 0.12, "Sufficiency Check", "Evidence Coverage Gate\nCircuit Breaker <= 3", fc="#FFFFFF", ec="#15803D")
    _draw_box(ax, 0.73, 0.44, 0.21, 0.12, "Grounded Synthesis", "Inline [1][2] Citations\nManifest + SSE Tokens", fc="#FFFFFF", ec="#0D9488")
    _draw_box(ax, 0.37, 0.325, 0.22, 0.085, "Query Rewriter Node", "Gap-Focused Follow-up Query", fc="#DCFCE7", ec="#16A34A")

    _arrow(ax, 0.215, 0.50, 0.235, 0.50, color="#15803D")
    _arrow(ax, 0.455, 0.50, 0.485, 0.50, color="#15803D")
    _arrow(ax, 0.685, 0.50, 0.725, 0.50, color="#15803D")
    # Retry loop arrows
    _arrow(ax, 0.58, 0.435, 0.52, 0.415, color="#D97706", rad=-0.15)
    _arrow(ax, 0.365, 0.37, 0.34, 0.435, color="#D97706", rad=-0.18)
    ax.text(0.57, 0.365, "Insufficient (<3 rounds)", fontsize=8, color="#B45309", fontweight="bold")
    ax.text(0.705, 0.52, "Pass / Cap", fontsize=7.8, color="#15803D", fontweight="bold", ha="center")

    # Row 3: Infra
    _draw_box(ax, 0.06, 0.08, 0.20, 0.12, "FastAPI SSE :8001", "/health, /ingest, /retrieve\n/research/stream (No Buffer)", fc="#FFFFFF", ec="#CA8A04")
    _draw_box(ax, 0.29, 0.08, 0.20, 0.12, "Redis Checkpointer", "redis://localhost:6379/0\nSession Resume + TTL", fc="#FFFFFF", ec="#CA8A04")
    _draw_box(ax, 0.52, 0.08, 0.20, 0.12, "Model Switch Layer", "MODEL_PROVIDER=\nopenai | local vLLM", fc="#FFFFFF", ec="#CA8A04")
    _draw_box(ax, 0.75, 0.08, 0.19, 0.12, "Langfuse + Eval", "Span Latency / Tokens\nAblation + TTFT Bench", fc="#FFFFFF", ec="#CA8A04")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def generate_demo_gif(output_path: Path) -> None:
    """Render a crisp animated terminal-style SSE DeepResearch demo GIF."""
    width, height = 920, 520
    bg = (15, 23, 42)
    bar_bg = (30, 41, 59)
    text_main = (226, 232, 240)
    accent_cyan = (56, 189, 248)
    accent_green = (74, 222, 128)
    accent_amber = (251, 191, 36)
    accent_muted = (148, 163, 184)

    font = ImageFont.load_default()

    script_lines: list[tuple[str, tuple[int, int, int]]] = [
        ("$ curl -N -X POST http://localhost:8001/api/v1/research/stream \\", accent_cyan),
        ('    -d \'{"question": "Compare 2025 Q4 cloud revenue growth vs industry avg", "thread_id": "demo-01"}\'', accent_muted),
        ("", text_main),
        ("event: status", accent_amber),
        ('data: {"stage": "route_intent", "route": "hybrid_research"}', text_main),
        ("", text_main),
        ("event: status", accent_amber),
        ('data: {"stage": "parallel_retrieve", "round": 1, "evidence_count": 3}', text_main),
        ("", text_main),
        ("event: status", accent_amber),
        ('data: {"stage": "check_sufficiency", "passed": true, "reason": "Multi-hop facts covered"}', accent_green),
        ("", text_main),
        ("event: citations", accent_amber),
        ('data: [1] 2025_Q4_Cloud_Report.md (score=0.94, channels=["dense","bm25"])', accent_cyan),
        ('data: [2] 2025_AI_Cloud_Industry_Brief.md (score=0.89, channels=["dense","bm25"])', accent_cyan),
        ("", text_main),
        ("event: token  (TTFT: 356ms)", accent_amber),
        ("In 2025 Q4, Cloud Infrastructure revenue reached 142.8B RMB (+28.4% YoY) [1],", accent_green),
        ("outperforming the industry average growth of 19.5% by +8.9 pp [2].", accent_green),
        ("Gross margin rose to 41.2% [1] vs 34.0% industry average [2] on CLUSTER-A9000.", accent_green),
        ("", text_main),
        ("event: done", accent_amber),
        ('data: {"thread_id": "demo-01", "iterations": 1, "citations": 2, "total_ms": 371.5}', accent_muted),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for step in range(1, len(script_lines) + 1):
        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        # Window header bar
        draw.rectangle([0, 0, width, 38], fill=bar_bg)
        for idx, dot_color in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
            cx = 20 + idx * 20
            draw.ellipse([cx - 6, 13, cx + 6, 25], fill=dot_color)
        draw.text(
            (95, 13),
            "Hybrid RAG & DeepResearch SSE Console  |  FastAPI :8001  |  Qdrant :6333  |  Redis db0",
            fill=accent_muted,
            font=font,
        )

        y = 56
        for line_text, color in script_lines[:step]:
            if line_text:
                draw.text((24, y), line_text, fill=color, font=font)
            y += 19

        # Blinking cursor at bottom
        draw.rectangle([24, y + 2, 32, y + 14], fill=accent_cyan)
        frames.append(img)
        durations.append(1800 if step == len(script_lines) else 240)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    arch_path = ASSETS_DIR / "architecture.png"
    gif_path = ASSETS_DIR / "demo.gif"
    generate_architecture_diagram(arch_path)
    generate_demo_gif(gif_path)
    print(f"Generated {arch_path} ({arch_path.stat().st_size // 1024} KB)")
    print(f"Generated {gif_path} ({gif_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
