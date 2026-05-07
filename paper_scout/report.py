from __future__ import annotations

from datetime import date
from pathlib import Path

from .models import Paper


def write_report(output_dir: Path, papers: list[Paper], llm_summary: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{date.today().isoformat()}-paper-scout.md"
    lines = [
        f"# Daily Paper Scout - {date.today().isoformat()}",
        "",
        "## Selected Papers",
        "",
    ]
    for i, paper in enumerate(papers, 1):
        authors = ", ".join(paper.authors[:8])
        lines.extend(
            [
                f"### {i}. {paper.title}",
                "",
                f"- Score: {_format_score(paper.score)}",
                f"- Reason: {paper.score_reason}",
                f"- Authors: {authors}",
                f"- Source: {paper.source}",
                f"- Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                f"- Published: {paper.published}",
                f"- URL: {paper.url}",
                "",
            ]
        )
    lines.extend(["## DeepSeek Summary", "", llm_summary, ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _format_score(score: float) -> str:
    if score <= 1.0:
        score *= 100.0
    return f"{score:.1f}/100"
