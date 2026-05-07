from __future__ import annotations

import json
import math
import time
from urllib.error import HTTPError
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import SourceConfig
from .models import Paper
from .progress import ProgressBar

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}
UTC = timezone.utc


def _get_text(entry: ET.Element, path: str) -> str:
    node = entry.find(path, ARXIV_NS)
    return "" if node is None or node.text is None else " ".join(node.text.split())


def fetch_arxiv(config: SourceConfig, profile: dict) -> list[Paper]:
    if not config.arxiv_categories:
        return []

    if config.force_arxiv_refresh:
        print("[info] Today report is missing; refreshing arXiv instead of using cache.", flush=True)
    else:
        cached = _read_cache(config.arxiv_cache_path)
        if cached and not _cache_expired(cached, config.arxiv_min_interval_hours):
            print("[info] Using cached arXiv results.", flush=True)
            return _limit_papers(_papers_from_cache(cached.get("papers", [])), config.max_candidates)

    focused_terms = _focused_arxiv_terms(profile)
    queries = _build_arxiv_queries(config.arxiv_categories, focused_terms)
    query_limit = _per_query_limit(config.max_candidates, len(queries))
    papers_by_id: dict[str, Paper] = {}
    progress = ProgressBar(len(queries), "arXiv queries")
    for i, query in enumerate(queries, 1):
        try:
            batch = _fetch_arxiv_query(config, query, query_limit)
        except Exception as exc:
            print(f"[warn] arXiv query {i}/{len(queries)} failed: {exc}", flush=True)
            progress.update(detail=f"{len(papers_by_id)} candidates")
            continue
        for paper in batch:
            papers_by_id[paper.paper_id] = paper
        progress.update(detail=f"{len(papers_by_id)} candidates")
        if i < len(queries):
            time.sleep(config.arxiv_query_delay_seconds)
    papers = _limit_papers(list(papers_by_id.values()), config.max_candidates)
    _write_arxiv_cache(config.arxiv_cache_path, papers)
    return papers


def _fetch_arxiv_query(config: SourceConfig, query: str, max_results: int) -> list[Paper]:
    print(f"[info] arXiv query: {query[:180]}", flush=True)
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max(1, min(max_results, 50)),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "paper-scout/0.1 (local research recommendation tool)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            payload = response.read()
    except HTTPError as exc:
        if exc.code != 429:
            raise
        retry_after = exc.headers.get("Retry-After")
        delay = int(retry_after) if retry_after and retry_after.isdigit() else config.arxiv_retry_delay_seconds
        print(f"[warn] arXiv rate limited; waiting {delay}s before one retry.", flush=True)
        time.sleep(delay)
        with urllib.request.urlopen(request, timeout=35) as response:
            payload = response.read()

    root = ET.fromstring(payload)
    cutoff = datetime.now(UTC) - timedelta(days=config.days_back)
    papers: list[Paper] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        published = _get_text(entry, "atom:published")
        try:
            published_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
        except ValueError:
            published_dt = datetime.now(UTC)
        if published_dt < cutoff:
            continue

        authors = [
            _get_text(author, "atom:name")
            for author in entry.findall("atom:author", ARXIV_NS)
        ]
        categories = [
            cat.attrib.get("term", "")
            for cat in entry.findall("atom:category", ARXIV_NS)
            if cat.attrib.get("term")
        ]
        paper_id = _get_text(entry, "atom:id")
        papers.append(
            Paper(
                paper_id=paper_id,
                title=_get_text(entry, "atom:title"),
                abstract=_get_text(entry, "atom:summary"),
                authors=authors,
                published=published,
                updated=_get_text(entry, "atom:updated"),
                url=paper_id,
                source="arxiv",
                categories=categories,
            )
        )
    return papers


def _paper_to_cache(paper: Paper) -> dict:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "authors": paper.authors,
        "published": paper.published,
        "updated": paper.updated,
        "url": paper.url,
        "source": paper.source,
        "venue": paper.venue,
        "categories": paper.categories,
    }


def _papers_from_cache(items: list[dict]) -> list[Paper]:
    papers: list[Paper] = []
    for item in items:
        papers.append(
            Paper(
                paper_id=str(item.get("paper_id", "")),
                title=str(item.get("title", "")),
                abstract=str(item.get("abstract", "")),
                authors=list(item.get("authors", [])),
                published=str(item.get("published", "")),
                updated=str(item.get("updated", "")),
                url=str(item.get("url", "")),
                source=str(item.get("source", "arxiv")),
                venue=str(item.get("venue", "")),
                categories=list(item.get("categories", [])),
            )
        )
    return [paper for paper in papers if paper.paper_id]


def _write_arxiv_cache(path: Path, papers: list[Paper]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "fetched_at": datetime.now(UTC).isoformat(),
            "papers": [_paper_to_cache(paper) for paper in papers],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        print(f"[warn] Could not write arXiv cache {path}: {exc}", flush=True)


def _focused_arxiv_terms(profile: dict) -> list[str]:
    preferred = [
        "vision-language model",
        "visual reasoning",
        "spatial reasoning",
        "visual question answering",
        "multimodal foundation model",
        "medical vision-language",
        "fMRI",
        "EEG",
        "brain decoding",
        "sparse autoencoder",
        "concept activation",
        "query-guided",
    ]
    seen: set[str] = set()
    terms: list[str] = []
    all_terms = preferred + list(profile.get("research_interests", [])) + list(profile.get("positive_keywords", []))
    for term in all_terms:
        value = str(term).strip().lower()
        if len(value) < 3 or value in seen:
            continue
        if value in {"ai", "vlm", "llm", "foundation model", "medical imaging"}:
            continue
        seen.add(value)
        terms.append(value)
    return terms[:12]


def _build_arxiv_queries(categories: list[str], terms: list[str]) -> list[str]:
    cat_query = "(" + " OR ".join(f"cat:{cat}" for cat in categories) + ")"
    if not terms:
        return [cat_query]

    queries: list[str] = []
    chunk_size = 4
    for i in range(0, len(terms), chunk_size):
        chunk = terms[i : i + chunk_size]
        term_query = "(" + " OR ".join(_arxiv_all_term(term) for term in chunk) + ")"
        queries.append(f"{cat_query} AND {term_query}")
    return queries


def _arxiv_all_term(term: str) -> str:
    escaped = term.replace('"', "")
    words = [word for word in escaped.replace("-", " ").split() if len(word) > 2]
    if len(words) <= 1:
        return f"all:{escaped}"
    return "(" + " AND ".join(f"all:{word}" for word in words[:4]) + ")"


def fetch_openalex_ccf(config: SourceConfig, profile: dict) -> list[Paper]:
    """Fetch recent works and keep those whose venue name matches the configured CCF-A list.

    OpenAlex coverage is broader than arXiv, but venue metadata is not perfect. Treat this
    source as a discovery channel and keep the final venue list configurable.
    """
    if not config.openalex_enabled or not config.ccf_a_venues:
        return []

    cached = _read_openalex_cache(config.openalex_cache_path)
    if cached and not _cache_expired(cached, config.openalex_min_interval_hours):
        print("[info] Using cached OpenAlex results.")
        return _papers_from_openalex_payload(cached.get("payload", {}), config)

    since = (datetime.now(UTC) - timedelta(days=config.days_back)).date().isoformat()
    terms = profile.get("positive_keywords") or profile.get("research_interests") or []
    search = " ".join(str(term) for term in terms[:8])
    params = urllib.parse.urlencode(
        {
            "search": search,
            "filter": f"from_publication_date:{since}",
            "per-page": min(config.max_candidates, 200),
            "sort": "publication_date:desc",
        }
    )
    url = f"https://api.openalex.org/works?{params}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        _write_openalex_cache(config.openalex_cache_path, {"results": [], "error": str(exc)})
        print(f"[warn] OpenAlex fetch failed; cached skip window started: {exc}")
        return []
    _write_openalex_cache(config.openalex_cache_path, payload)

    return _papers_from_openalex_payload(payload, config)


def _papers_from_openalex_payload(payload: dict, config: SourceConfig) -> list[Paper]:
    venue_aliases = [venue.lower() for venue in config.ccf_a_venues]
    papers: list[Paper] = []
    for item in payload.get("results", []):
        source = (item.get("primary_location") or {}).get("source") or {}
        venue = source.get("display_name") or ""
        if venue and not any(alias in venue.lower() for alias in venue_aliases):
            continue
        title = item.get("title") or ""
        abstract = _openalex_abstract(item.get("abstract_inverted_index") or {})
        authorships = item.get("authorships") or []
        authors = [
            (auth.get("author") or {}).get("display_name", "")
            for auth in authorships
            if (auth.get("author") or {}).get("display_name")
        ]
        papers.append(
            Paper(
                paper_id=item.get("id") or item.get("doi") or title,
                title=title,
                abstract=abstract,
                authors=authors,
                published=item.get("publication_date") or "",
                updated=item.get("updated_date") or "",
                url=item.get("doi") or item.get("id") or "",
                source="openalex",
                venue=venue,
            )
        )
    return papers


def _read_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _read_openalex_cache(path: Path) -> dict:
    return _read_cache(path)


def _write_openalex_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"fetched_at": datetime.now(UTC).isoformat(), "payload": payload}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _cache_expired(cache: dict, min_interval_hours: int) -> bool:
    fetched_at = cache.get("fetched_at", "")
    try:
        fetched = datetime.fromisoformat(fetched_at)
    except ValueError:
        return True
    return datetime.now(UTC) - fetched >= timedelta(hours=min_interval_hours)


def _openalex_abstract(index: dict[str, list[int]]) -> str:
    if not index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, offsets in index.items():
        positions.extend((offset, word) for offset in offsets)
    return " ".join(word for _, word in sorted(positions))


def fetch_all(config: SourceConfig, profile: dict) -> list[Paper]:
    papers: list[Paper] = []
    papers.extend(fetch_arxiv(config, profile))
    try:
        papers.extend(fetch_openalex_ccf(config, profile))
    except Exception as exc:
        print(f"[warn] OpenAlex fetch failed: {exc}")
    return _limit_papers(papers, config.max_candidates)


def _per_query_limit(max_candidates: int, query_count: int) -> int:
    if query_count <= 0:
        return max_candidates
    return max(1, math.ceil(max_candidates / query_count))


def _limit_papers(papers: list[Paper], max_candidates: int) -> list[Paper]:
    if max_candidates <= 0:
        return []
    return papers[:max_candidates]
