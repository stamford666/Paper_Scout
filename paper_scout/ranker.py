from __future__ import annotations

import math
from collections import Counter

from .feedback import feedback_terms
from .models import Paper

SEED_STOPWORDS = {
    "with",
    "that",
    "this",
    "from",
    "model",
    "models",
    "paper",
    "papers",
    "method",
    "methods",
    "using",
    "visual",
    "reasoning",
    "representative",
    "direction",
    "multimodal",
    "foundation",
}


def rank_papers(papers: list[Paper], profile: dict, feedback: dict | None = None) -> list[Paper]:
    positive = [str(x).lower() for x in profile.get("positive_keywords", [])]
    negative = [str(x).lower() for x in profile.get("negative_keywords", [])]
    interests = [str(x).lower() for x in profile.get("research_interests", [])]
    seed_terms = _terms_from_seed_papers(profile.get("seed_papers", []))
    feedback = feedback or {}
    liked_terms = _terms_from_feedback(feedback_terms(feedback, "liked"))
    disliked_terms = _terms_from_feedback(feedback_terms(feedback, "disliked"))

    ranked: list[Paper] = []
    for paper in papers:
        text = paper.text_for_matching
        pos_hits = [kw for kw in positive + interests if kw and kw in text]
        neg_hits = [kw for kw in negative if kw and kw in text]
        seed_overlap = sum(count for term, count in seed_terms.items() if term in text)
        liked_overlap = sum(count for term, count in liked_terms.items() if term in text)
        disliked_overlap = sum(count for term, count in disliked_terms.items() if term in text)
        source_boost = 0.4 if paper.source == "openalex" and paper.venue else 0.0
        score = (
            len(pos_hits) * 2.0
            + math.log1p(seed_overlap)
            + math.log1p(liked_overlap) * 1.5
            + source_boost
            - len(neg_hits) * 2.5
            - math.log1p(disliked_overlap) * 3.0
        )
        paper.score = round(score, 3)
        paper.score_reason = _reason(
            pos_hits, neg_hits, seed_overlap, paper.venue, liked_overlap, disliked_overlap
        )
        ranked.append(paper)
    return sorted(ranked, key=lambda p: p.score, reverse=True)


def _terms_from_seed_papers(seed_papers: list[dict]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for paper in seed_papers:
        text = " ".join(
            str(paper.get(key, ""))
            for key in ("title", "abstract", "keywords")
        ).lower()
        for token in _tokenize(text):
            if len(token) > 4 and token not in SEED_STOPWORDS:
                counter[token] += 1
    return counter


def _terms_from_feedback(items: list[str]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for text in items:
        for token in _tokenize(text):
            if len(token) > 3:
                counter[token] += 1
    return counter


def _tokenize(text: str) -> list[str]:
    token = []
    tokens = []
    for char in text:
        if char.isalnum() or char in "-_":
            token.append(char)
        elif token:
            tokens.append("".join(token))
            token = []
    if token:
        tokens.append("".join(token))
    return tokens


def _reason(
    pos_hits: list[str],
    neg_hits: list[str],
    seed_overlap: int,
    venue: str,
    liked_overlap: int = 0,
    disliked_overlap: int = 0,
) -> str:
    parts: list[str] = []
    if pos_hits:
        parts.append("matched: " + ", ".join(sorted(set(pos_hits))[:8]))
    if seed_overlap:
        parts.append(f"seed overlap: {seed_overlap}")
    if liked_overlap:
        parts.append(f"liked feedback overlap: {liked_overlap}")
    if disliked_overlap:
        parts.append(f"disliked feedback penalty: {disliked_overlap}")
    if venue:
        parts.append(f"venue: {venue}")
    if neg_hits:
        parts.append("penalty: " + ", ".join(sorted(set(neg_hits))[:5]))
    return "; ".join(parts) or "weak lexical match"
