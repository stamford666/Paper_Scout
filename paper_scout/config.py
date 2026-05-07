from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union


@dataclass
class SourceConfig:
    arxiv_categories: list[str] = field(default_factory=list)
    ccf_a_venues: list[str] = field(default_factory=list)
    days_back: int = 30
    max_candidates: int = 50
    arxiv_cache_path: Path = Path("data/arxiv_cache.json")
    arxiv_min_interval_hours: int = 6
    arxiv_query_delay_seconds: float = 4.0
    arxiv_retry_delay_seconds: float = 30.0
    force_arxiv_refresh: bool = False
    openalex_enabled: bool = True
    openalex_min_interval_hours: int = 168
    openalex_cache_path: Path = Path("data/openalex_cache.json")


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    selection_model: str = "deepseek-v4-flash"
    summary_model: str = "deepseek-v4-pro"
    temperature: float = 0.2
    max_tokens: int = 4096
    rerank_enabled: bool = True
    title_filter_enabled: bool = True
    title_filter_pool_size: int = 120
    rerank_pool_size: int = 30
    min_relevance: float = 0.65
    score_cache_path: Path = Path("data/deepseek_score_cache.json")


@dataclass
class AppConfig:
    source: SourceConfig
    llm: LLMConfig
    output_dir: Path
    database_path: Path
    daily_recommendations: int = 5


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config(path: Union[str, Path]) -> AppConfig:
    raw = _read_json(Path(path))
    source_raw = raw.get("source", {})
    llm_raw = raw.get("llm", {})
    llm_model = str(llm_raw.get("model", "deepseek-v4-flash"))
    return AppConfig(
        source=SourceConfig(
            arxiv_categories=list(source_raw.get("arxiv_categories", [])),
            ccf_a_venues=list(source_raw.get("ccf_a_venues", [])),
            days_back=int(source_raw.get("days_back", 30)),
            max_candidates=int(source_raw.get("max_candidates", 50)),
            arxiv_cache_path=Path(source_raw.get("arxiv_cache_path", "data/arxiv_cache.json")),
            arxiv_min_interval_hours=int(source_raw.get("arxiv_min_interval_hours", 6)),
            arxiv_query_delay_seconds=float(source_raw.get("arxiv_query_delay_seconds", 4.0)),
            arxiv_retry_delay_seconds=float(source_raw.get("arxiv_retry_delay_seconds", 30.0)),
            openalex_enabled=bool(source_raw.get("openalex_enabled", True)),
            openalex_min_interval_hours=int(source_raw.get("openalex_min_interval_hours", 168)),
            openalex_cache_path=Path(source_raw.get("openalex_cache_path", "data/openalex_cache.json")),
        ),
        llm=LLMConfig(
            provider=str(llm_raw.get("provider", "deepseek")),
            base_url=str(llm_raw.get("base_url", "https://api.deepseek.com")).rstrip("/"),
            model=llm_model,
            selection_model=str(llm_raw.get("selection_model", "deepseek-v4-flash")),
            summary_model=str(llm_raw.get("summary_model", "deepseek-v4-pro")),
            temperature=float(llm_raw.get("temperature", 0.2)),
            max_tokens=int(llm_raw.get("max_tokens", 4096)),
            rerank_enabled=bool(llm_raw.get("rerank_enabled", True)),
            title_filter_enabled=bool(llm_raw.get("title_filter_enabled", True)),
            title_filter_pool_size=int(llm_raw.get("title_filter_pool_size", 120)),
            rerank_pool_size=int(llm_raw.get("rerank_pool_size", 30)),
            min_relevance=float(llm_raw.get("min_relevance", 0.65)),
            score_cache_path=Path(llm_raw.get("score_cache_path", "data/deepseek_score_cache.json")),
        ),
        output_dir=Path(raw.get("output_dir", "reports")),
        database_path=Path(raw.get("database_path", "data/papers.sqlite3")),
        daily_recommendations=int(raw.get("daily_recommendations", 5)),
    )


def load_profile(path: Union[str, Path]) -> dict[str, Any]:
    profile = _read_json(Path(path))
    profile.setdefault("positive_keywords", [])
    profile.setdefault("negative_keywords", [])
    profile.setdefault("seed_papers", [])
    profile.setdefault("advisor_homepage", "")
    profile.setdefault("research_interests", [])
    return profile


def deepseek_api_key() -> str:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")
    return key
