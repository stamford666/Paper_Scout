from __future__ import annotations

import html
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from .config import LLMConfig
from .llm import chat_json


def generate_research_profile(
    config: LLMConfig,
    advisor_url: str,
    papers: list[str],
    extra_interests: str = "",
) -> dict[str, Any]:
    advisor_text = _read_url_text(advisor_url) if advisor_url else ""
    paper_texts = [_read_reference(path) for path in papers]
    prompt = _build_profile_prompt(advisor_url, advisor_text, papers, paper_texts, extra_interests)
    data = chat_json(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You create precise research-interest profiles for a paper recommendation system. "
                    "Return only valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=4096,
    )
    return _normalize_profile(data, advisor_url)


def write_generated_profile(profile: dict[str, Any], output: str | Path, overwrite: bool = False) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite or choose another --output.")
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_reference(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        if path_or_url.lower().endswith(".pdf"):
            return _read_pdf_bytes(urllib.request.urlopen(path_or_url, timeout=60).read())
        return _read_url_text(path_or_url)

    path = Path(path_or_url)
    if path.suffix.lower() == ".pdf":
        return _read_pdf_path(path)
    return path.read_text(encoding="utf-8", errors="ignore")[:12000]


def _read_url_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read()
    text = raw.decode("utf-8", errors="ignore")
    text = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return " ".join(text.split())[:16000]


def _read_pdf_path(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError("Reading PDF references requires pypdf. Run: python install_deps.py") from exc

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages[:8]:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)[:16000]


def _read_pdf_bytes(data: bytes) -> str:
    tmp = Path("data/_tmp_profile_reference.pdf")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    try:
        return _read_pdf_path(tmp)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _build_profile_prompt(
    advisor_url: str,
    advisor_text: str,
    paper_paths: list[str],
    paper_texts: list[str],
    extra_interests: str,
) -> str:
    papers_block = []
    for i, (path, text) in enumerate(zip(paper_paths, paper_texts), 1):
        papers_block.append(f"Reference paper {i}: {path}\n{text[:12000]}")

    return f"""
Create a research_profile.json for a daily paper recommender.

Advisor homepage URL:
{advisor_url}

Advisor homepage extracted text:
{advisor_text}

User extra interests:
{extra_interests}

Reference papers:
{chr(10).join(papers_block)}

Return only JSON with exactly these keys:
{{
  "advisor_homepage": "...",
  "research_interests": ["3-8 broad but specific directions"],
  "positive_keywords": ["specific retrieval/ranking keywords"],
  "negative_keywords": ["false-positive topics to suppress"],
  "seed_papers": [
    {{
      "title": "...",
      "url": "...",
      "keywords": ["..."],
      "notes": "why this paper represents the desired taste"
    }}
  ]
}}

Guidelines:
- Keep the profile precise. Avoid generic terms such as AI, deep learning, neural network.
- Include negative keywords for likely false positives.
- Seed-paper notes should be concise and useful for ranking.
- Do not include explanations outside JSON.
""".strip()


def _normalize_profile(data: dict[str, Any], advisor_url: str) -> dict[str, Any]:
    profile = {
        "advisor_homepage": str(data.get("advisor_homepage") or advisor_url),
        "research_interests": _string_list(data.get("research_interests")),
        "positive_keywords": _string_list(data.get("positive_keywords")),
        "negative_keywords": _string_list(data.get("negative_keywords")),
        "seed_papers": data.get("seed_papers") if isinstance(data.get("seed_papers"), list) else [],
    }
    return profile


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
