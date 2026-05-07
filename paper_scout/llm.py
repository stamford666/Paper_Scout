from __future__ import annotations

import json
import hashlib
import urllib.request
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import Any

from .config import LLMConfig, deepseek_api_key
from .models import Paper
from .progress import ProgressBar

PLACEHOLDER_REASONS = {"", "...", "example reason", "sample reason", "this is a sample reason."}


def _chat_completion(
    config: LLMConfig,
    messages: list[dict],
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": max_tokens or config.max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    request = urllib.request.Request(
        f"{config.base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {deepseek_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"].strip()


def chat_json(config: LLMConfig, messages: list[dict], max_tokens: int = 4096) -> dict[str, Any]:
    content = _chat_completion(config, messages, max_tokens=max_tokens, json_mode=True)
    data = _load_json_loose(content)
    if not isinstance(data, dict):
        raise ValueError("DeepSeek did not return a JSON object.")
    return data


def title_filter_papers(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
) -> list[Paper]:
    if not papers:
        return []

    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You are a conservative research-paper title filter. "
                    "Reject weakly related papers. Return only valid JSON."
                ),
            },
            {"role": "user", "content": _build_title_filter_prompt(profile, feedback, papers)},
        ],
        max_tokens=2048,
        json_mode=True,
    )
    _write_debug_response(content, "data/deepseek_title_filter_last_response.txt")
    accepted = _parse_filter_json(content)
    if not accepted:
        print("[warn] DeepSeek title filter returned no accepted papers.", flush=True)
        return []

    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    kept: list[Paper] = []
    seen: set[int] = set()
    for item in accepted:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        paper = by_index[idx]
        reason = str(item.get("reason") or "").strip()
        if reason:
            paper.score_reason = _append_reason(paper.score_reason, f"title filter: {reason}")
        kept.append(paper)
        seen.add(idx)
    return kept


def semantic_select_papers(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> list[Paper]:
    """Score abstracts with DeepSeek once, then select the top target_count papers."""
    if target_count <= 0 or not papers:
        return []

    target_count = min(target_count, len(papers))
    pool_size = min(len(papers), max(config.rerank_pool_size, target_count * 10))
    pool = papers[:pool_size]
    cached, missing = _load_score_cache_hits(config, profile, feedback, pool)
    if cached:
        print(f"[paper-scout] Loaded {len(cached)} cached DeepSeek paper scores.", flush=True)
    if missing:
        print(f"[paper-scout] {len(missing)} candidates need new DeepSeek scores.", flush=True)
    else:
        print("[paper-scout] All candidate scores found in cache.", flush=True)

    print(
        f"[paper-scout] DeepSeek abstract scoring: ranking {len(pool)} candidates and taking top {target_count}.",
        flush=True,
    )
    newly_scored = _semantic_score_candidates(config, profile, feedback, missing, target_count) if missing else []
    if newly_scored:
        _write_score_cache_entries(config, profile, feedback, newly_scored)

    scored = _dedupe_papers(cached + newly_scored)
    scored.sort(key=lambda paper: paper.score, reverse=True)
    selected = scored[:target_count]
    if len(selected) < target_count:
        print(
            f"[warn] DeepSeek scored only {len(selected)}/{target_count} usable papers. "
            "The report will contain fewer papers instead of local fallback.",
            flush=True,
        )
    return selected[:target_count]


def _semantic_score_candidates(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> list[Paper]:
    if not papers:
        return []

    progress = ProgressBar(1, "DeepSeek abstract scoring")
    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You score research papers for a daily recommendation system. "
                    "Use title and abstract semantics. Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": _build_abstract_score_prompt(profile, feedback, papers, target_count),
            },
        ],
        max_tokens=4096,
        json_mode=True,
    )
    progress.update()
    _write_debug_response(content, "data/deepseek_abstract_scores_last_response.txt")
    items, parsed = _parse_score_json_with_status(content)
    if not parsed:
        print("[warn] DeepSeek abstract scoring returned unparsable JSON; trying one repair call.", flush=True)
        repaired = _repair_scores_json(config, content)
        _write_debug_response(repaired, "data/deepseek_abstract_scores_last_response.txt")
        items, _ = _parse_score_json_with_status(repaired)

    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    scored: list[tuple[float, int, Paper, str]] = []
    seen: set[int] = set()
    for item in items:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        score = _coerce_score(item)
        reason = _clean_reason(item.get("reason")) or "DeepSeek gave this candidate a usable semantic score."
        paper = by_index[idx]
        paper.score = score
        paper.score_reason = _append_reason(paper.score_reason, f"DeepSeek abstract score: {reason}")
        scored.append((score, -idx, paper, reason))
        seen.add(idx)

    scored.sort(reverse=True, key=lambda row: (row[0], row[1]))
    selected = [paper for _score, _neg_idx, paper, _reason in scored]
    print(f"[paper-scout] DeepSeek abstract scoring produced {len(scored)} usable scores.", flush=True)
    return selected


def _old_semantic_select_papers(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> list[Paper]:
    if target_count <= 0 or not papers:
        return []

    target_count = min(target_count, len(papers))
    print("[paper-scout] DeepSeek selection step 1/3: adaptive title screening.", flush=True)
    accepted = _semantic_title_screen_batches(config, profile, feedback, papers, target_count)
    print(f"[paper-scout] Title screening kept {len(accepted)} candidate papers.", flush=True)

    min_pool_size = max(target_count * 4, target_count)
    if len(accepted) >= min_pool_size:
        pool = accepted
    else:
        print(
            "[paper-scout] Title screen was too narrow; passing a broader candidate pool to abstract selection.",
            flush=True,
        )
        pool = _merge_paper_lists(accepted, papers)

    pool_size = min(len(pool), max(config.rerank_pool_size, target_count * 10))
    pool = pool[:pool_size]
    print(f"[paper-scout] DeepSeek selection step 2/3: abstract selection from {len(pool)} papers.", flush=True)
    selected = _semantic_abstract_select(config, profile, feedback, pool, target_count)

    if len(selected) < target_count:
        missing = target_count - len(selected)
        remaining = [paper for paper in pool if paper.paper_id not in {p.paper_id for p in selected}]
        print(
            f"[paper-scout] DeepSeek returned {len(selected)}/{target_count}; force-filling {missing} best available papers.",
            flush=True,
        )
        selected.extend(_semantic_force_fill(config, profile, feedback, remaining, selected, missing))
    else:
        print("[paper-scout] DeepSeek selection step 3/3: quota already filled.", flush=True)

    if len(selected) < target_count:
        missing = target_count - len(selected)
        remaining = [paper for paper in pool if paper.paper_id not in {p.paper_id for p in selected}]
        print(
            f"[paper-scout] DeepSeek still short; using LLM score rescue for {missing} papers.",
            flush=True,
        )
        selected.extend(_semantic_score_rescue(config, profile, feedback, remaining, selected, missing))

    if len(selected) < target_count:
        print(
            f"[warn] DeepSeek still returned {len(selected)}/{target_count}. Report will contain fewer papers.",
            flush=True,
        )

    return _dedupe_papers(selected)[:target_count]


def _semantic_title_screen_batches(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> list[Paper]:
    batch_size = 50
    accepted: list[Paper] = []
    progress = ProgressBar(ceil(len(papers) / batch_size), "DeepSeek title screen")
    for start in range(0, len(papers), batch_size):
        batch = papers[start : start + batch_size]
        content = _chat_completion(
            config,
            [
            {
                "role": "system",
                "content": (
                    "You are a semantic research-paper screener. "
                    "Use meaning, not keyword rules. This is a daily recommendation pipeline, "
                    "so preserve plausible candidates for later abstract reading. Return only valid JSON."
                ),
            },
                {
                    "role": "user",
                    "content": _build_semantic_title_prompt(profile, feedback, batch, target_count),
                },
            ],
            max_tokens=2048,
            json_mode=True,
        )
        _write_debug_response(content, "data/deepseek_title_filter_last_response.txt")
        items = _parse_filter_json(content)
        by_index = {i + 1: paper for i, paper in enumerate(batch)}
        for item in items:
            idx = _coerce_id(item)
            if idx not in by_index:
                continue
            paper = by_index[idx]
            reason = _clean_reason(item.get("reason"))
            if reason:
                paper.score_reason = _append_reason(paper.score_reason, f"semantic title screen: {reason}")
            accepted.append(paper)
        progress.update(detail=f"kept {len(accepted)}")
    return accepted


def _semantic_abstract_select(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> list[Paper]:
    progress = ProgressBar(1, "DeepSeek abstract select")
    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You are a semantic research-paper selector. "
                    "Use title and abstract meaning. This is a quota-based daily recommendation task, "
                    "not a strict accept/reject review. Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": _build_semantic_abstract_prompt(profile, feedback, papers, target_count),
            },
        ],
        max_tokens=3072,
        json_mode=True,
    )
    progress.update()
    _write_debug_response(content, "data/deepseek_rerank_last_response.txt")
    items, parsed = _parse_rerank_json_with_status(content)
    if not parsed:
        print("[warn] DeepSeek abstract selection returned unparsable JSON; trying one repair call.", flush=True)
        repaired = _repair_json(config, content)
        _write_debug_response(repaired, "data/deepseek_rerank_last_response.txt")
        repaired_items = _parse_rerank_json(repaired)
        items = repaired_items
    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    selected: list[Paper] = []
    seen: set[int] = set()
    for item in items:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        paper = by_index[idx]
        reason = _clean_reason(item.get("reason"))
        if not reason:
            continue
        paper.score = _coerce_score(item)
        if reason:
            paper.score_reason = _append_reason(paper.score_reason, f"DeepSeek semantic select: {reason}")
        selected.append(paper)
        seen.add(idx)
        if len(selected) >= target_count:
            break
    return selected


def _semantic_force_fill(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    already_selected: list[Paper],
    missing_count: int,
) -> list[Paper]:
    if missing_count <= 0 or not papers:
        return []
    missing_count = min(missing_count, len(papers))
    progress = ProgressBar(1, "DeepSeek force fill")
    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You are a pragmatic research-paper selector. "
                    "The user needs the daily quota filled. Choose the best available papers "
                    "by relative semantic fit. Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": _build_force_fill_prompt(profile, feedback, papers, already_selected, missing_count),
            },
        ],
        max_tokens=2048,
        json_mode=True,
    )
    progress.update()
    _write_debug_response(content, "data/deepseek_force_fill_last_response.txt")
    items, parsed = _parse_rerank_json_with_status(content)
    if not parsed:
        print("[warn] DeepSeek force fill returned unparsable JSON; trying one repair call.", flush=True)
        repaired = _repair_json(config, content)
        _write_debug_response(repaired, "data/deepseek_force_fill_last_response.txt")
        repaired_items = _parse_rerank_json(repaired)
        items = repaired_items
    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    selected: list[Paper] = []
    seen: set[int] = set()
    for item in items:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        paper = by_index[idx]
        reason = _clean_reason(item.get("reason"))
        if not reason:
            continue
        paper.score = _coerce_score(item)
        if reason:
            paper.score_reason = _append_reason(paper.score_reason, f"DeepSeek force fill: {reason}")
        selected.append(paper)
        seen.add(idx)
        if len(selected) >= missing_count:
            break
    return selected


def _semantic_score_rescue(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    already_selected: list[Paper],
    missing_count: int,
) -> list[Paper]:
    if missing_count <= 0 or not papers:
        return []
    missing_count = min(missing_count, len(papers))
    progress = ProgressBar(1, "DeepSeek score rescue")
    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You score research papers for a quota-based daily recommendation system. "
                    "Scores must reflect semantic usefulness to the user, not keyword overlap. "
                    "Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": _build_score_rescue_prompt(profile, feedback, papers, already_selected, missing_count),
            },
        ],
        max_tokens=3072,
        json_mode=True,
    )
    progress.update()
    _write_debug_response(content, "data/deepseek_score_rescue_last_response.txt")
    items, parsed = _parse_score_json_with_status(content)
    if not parsed:
        print("[warn] DeepSeek score rescue returned unparsable JSON; trying one repair call.", flush=True)
        repaired = _repair_json(config, content)
        _write_debug_response(repaired, "data/deepseek_score_rescue_last_response.txt")
        items, _ = _parse_score_json_with_status(repaired)

    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    scored: list[tuple[float, int, Paper, str]] = []
    seen: set[int] = set()
    for item in items:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        score = _coerce_score(item)
        reason = _clean_reason(item.get("reason")) or "best available by DeepSeek semantic score"
        scored.append((score, -idx, by_index[idx], reason))
        seen.add(idx)

    scored.sort(reverse=True, key=lambda row: (row[0], row[1]))
    selected: list[Paper] = []
    for score, _neg_idx, paper, reason in scored[:missing_count]:
        paper.score = score
        paper.score_reason = _append_reason(paper.score_reason, f"DeepSeek score rescue: {reason}")
        selected.append(paper)
    return selected


def rerank_papers(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    top_k: int,
) -> list[Paper]:
    if not papers:
        return []

    content = _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You are a strict research-paper ranking assistant. "
                    "Return only valid JSON with a top-level selected array."
                ),
            },
            {"role": "user", "content": _build_rerank_prompt(profile, feedback, papers, top_k)},
        ],
        max_tokens=2048,
        json_mode=True,
    )
    _write_debug_response(content, "data/deepseek_rerank_last_response.txt")

    ranking = _parse_rerank_json(content)
    if not ranking:
        print("[warn] DeepSeek rerank JSON parse failed; trying one repair call...", flush=True)
        repaired = _repair_json(config, content)
        _write_debug_response(repaired, "data/deepseek_rerank_last_response.txt")
        ranking = _parse_rerank_json(repaired)

    if not ranking:
        print("[warn] DeepSeek rerank returned unparsable JSON; returning no papers instead of noisy fallback.", flush=True)
        return []

    by_index = {i + 1: paper for i, paper in enumerate(papers)}
    selected: list[Paper] = []
    seen: set[int] = set()
    for item in ranking:
        idx = _coerce_id(item)
        if idx in seen or idx not in by_index:
            continue
        relevance = _coerce_relevance(item)
        if relevance is not None and relevance < config.min_relevance:
            continue
        paper = by_index[idx]
        reason = str(item.get("reason") or "").strip()
        if reason:
            paper.score_reason = _append_reason(paper.score_reason, f"DeepSeek rerank: {reason}")
        selected.append(paper)
        seen.add(idx)
        if len(selected) >= top_k:
            break
    return selected


def summarize_papers(config: LLMConfig, profile: dict, papers: list[Paper]) -> str:
    if not papers:
        return "No matching papers passed the DeepSeek relevance filter today."

    return _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": (
                    "You are a rigorous research assistant. Write in Chinese. "
                    "Focus on novelty, technical mechanism, limitations, and concrete next research ideas."
                ),
            },
            {"role": "user", "content": _build_summary_prompt(profile, papers)},
        ],
    )


def _repair_json(config: LLMConfig, content: str) -> str:
    return _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": "Return only valid JSON. Preserve paper ids and reasons. No markdown.",
            },
            {
                "role": "user",
                "content": (
                    "Fix this response into a JSON object with a selected array. "
                    "Each item must contain an integer id, a concrete reason, and optional relevance. "
                    "Do not use placeholder reasons such as ellipses, sample reason, or example reason.\n"
                    + content
                ),
            },
        ],
        max_tokens=2048,
        json_mode=True,
    )


def _repair_scores_json(config: LLMConfig, content: str) -> str:
    return _chat_completion(
        config,
        [
            {
                "role": "system",
                "content": "Return only valid JSON. Preserve paper ids, numeric scores, and concrete reasons.",
            },
            {
                "role": "user",
                "content": (
                    "Fix this response into a JSON object with a scores array. "
                    "Each item must contain integer id, numeric score from 0 to 100, and concrete reason. "
                    "Do not use placeholder reasons.\n"
                    + content
                ),
            },
        ],
        max_tokens=2048,
        json_mode=True,
    )


def _build_abstract_score_prompt(
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    policy_text = _selection_policy_text(profile)
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"ID: {i}",
                    f"Title: {paper.title}",
                    f"Authors: {', '.join(paper.authors[:8])}",
                    f"Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                    f"Published: {paper.published}",
                    f"Abstract: {paper.abstract[:1400]}",
                ]
            )
        )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Selection policy:
{policy_text}

Task:
Score every candidate paper from 0 to 100 by semantic usefulness for this user's daily reading list.
After scoring, the program will sort by score and recommend the top {target_count} papers.
Do not choose or reject papers; just score all candidates.
Use the abstract and title meaning, not literal keyword matching.

Scoring guide:
- 90-100: direct hit for VLM visual reasoning, medical VLM, brain-inspired multimodal foundation models, fMRI/EEG visual modeling, query-guided visual concepts, sparse/concept mechanisms, or close seed-paper route.
- 70-89: strong adjacent paper that could clearly inspire the user's research.
- 40-69: weak but usable adjacent paper.
- 1-39: mostly unrelated but has a small transferable idea.
- 0: hard negative, such as software/security, text-only RAG/alignment, generic recommender systems, tabular ML, unrelated surveys, or clearly outside the profile.

Return JSON only with a scores array.
Score every listed candidate if possible.
Each item must have integer id, numeric score from 0 to 100, and a concrete reason grounded in the abstract.
Do not output a selected list. Do not use placeholder reasons like "...", "sample reason", or "example reason".

Candidates:
{chr(10).join(paper_blocks)}
""".strip()


def _build_semantic_title_prompt(
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    policy_text = _selection_policy_text(profile)
    titles = "\n".join(
        f"ID: {i}\nTitle: {paper.title}\nVenue/Categories: {paper.venue or ', '.join(paper.categories)}"
        for i, paper in enumerate(papers, 1)
    )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Selection policy:
{policy_text}

Task:
Screen these paper titles semantically for a user who wants papers related to their profile.
Do not use rigid keyword matching. Use broad semantic similarity to the research taste.
This is only a cheap title screen before abstract reading, so keep clearly relevant and plausibly adjacent titles.
Reject only papers that are clearly unrelated.
The full run needs {target_count} final papers; keep enough candidates for the abstract selector.
For a normal batch, prefer accepting too many plausible titles over starving the abstract selector.
Do not behave like a conference reviewer; this is a discovery/recommendation shortlist.
Return JSON only with an accepted array. Each item must have an integer id and a concrete reason.
Do not use placeholder reasons like "...", "sample reason", or "example reason".

Candidates:
{titles}
""".strip()


def _build_semantic_abstract_prompt(
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    target_count: int,
) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    policy_text = _selection_policy_text(profile)
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"ID: {i}",
                    f"Title: {paper.title}",
                    f"Authors: {', '.join(paper.authors[:8])}",
                    f"Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                    f"Published: {paper.published}",
                    f"Abstract: {paper.abstract[:1800]}",
                ]
            )
        )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Selection policy:
{policy_text}

Task:
Select exactly {target_count} papers if at least {target_count} candidates are available.
Use semantic judgment from title and abstract. Do not rely on literal keywords.
Prefer papers that can inspire the user's research, including close adjacent work.
This is a daily reading recommendation task, not an accept/reject peer review.
You are ranking the candidate pool by relative fit. If the pool contains at least {target_count} papers, the selected array must contain exactly {target_count} unique ids.
Only exclude a paper if it is clearly unrelated and there are enough better alternatives.
Do not leave the selected list short just because the fit is imperfect; choose the best available adjacent papers to fill the quota.
Relevant adjacent work can include VLM visual reasoning, multimodal reasoning/evaluation, medical vision-language models, brain-inspired representation learning, sparse/concept mechanisms, fMRI/EEG visual modeling, and biomedical multimodal foundation models.

Return JSON only with a selected array.
Each item must have an integer id, a concrete reason grounded in the paper content, and a relevance score from 0 to 1.
Do not use placeholder reasons like "...", "sample reason", or "example reason".

Candidates:
{chr(10).join(paper_blocks)}
""".strip()


def _build_force_fill_prompt(
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    already_selected: list[Paper],
    missing_count: int,
) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    policy_text = _selection_policy_text(profile)
    selected_titles = "\n".join(f"- {paper.title}" for paper in already_selected) or "None"
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"ID: {i}",
                    f"Title: {paper.title}",
                    f"Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                    f"Published: {paper.published}",
                    f"Abstract: {paper.abstract[:1400]}",
                ]
            )
        )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Selection policy:
{policy_text}

Already selected papers:
{selected_titles}

Task:
Choose exactly {missing_count} additional papers from the remaining candidates.
This is a quota fill step. You must return exactly {missing_count} unique ids if at least {missing_count} candidates are listed.
Use semantic judgment and pick the best available papers even if they are adjacent rather than perfect.
Avoid duplicating the already selected direction when a different relevant angle is available.
Do not return an empty or short list unless there are fewer candidates than requested.
Return JSON only with a selected array.
Each item must have an integer id and a concrete reason grounded in the paper content.
Do not use placeholder reasons like "...", "sample reason", or "example reason".

Remaining candidates:
{chr(10).join(paper_blocks)}
""".strip()


def _build_score_rescue_prompt(
    profile: dict,
    feedback: dict,
    papers: list[Paper],
    already_selected: list[Paper],
    missing_count: int,
) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    policy_text = _selection_policy_text(profile)
    selected_titles = "\n".join(f"- {paper.title}" for paper in already_selected) or "None"
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"ID: {i}",
                    f"Title: {paper.title}",
                    f"Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                    f"Abstract: {paper.abstract[:1200]}",
                ]
            )
        )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Selection policy:
{policy_text}

Already selected papers:
{selected_titles}

Task:
Score every remaining candidate from 0 to 100 by semantic usefulness for filling {missing_count} missing daily recommendation slots.
This is a rescue step after a too-strict selector, so do not refuse to score adjacent papers.
High scores should go to papers that are useful for VLM visual reasoning, multimodal reasoning/evaluation, medical VLMs, brain-inspired representation, sparse/concept mechanisms, fMRI/EEG visual modeling, or biomedical multimodal foundation models.
Low scores should go to hard negatives such as software engineering, security, text-only RAG, generic recommender systems, tabular ML, or unrelated surveys.
Return JSON only with a scores array.
Each item must have integer id, numeric score, and a concrete reason grounded in the paper content.
Do not use placeholder reasons like "...", "sample reason", or "example reason".

Remaining candidates:
{chr(10).join(paper_blocks)}
""".strip()


def _merge_paper_lists(*groups: list[Paper]) -> list[Paper]:
    merged: list[Paper] = []
    seen: set[str] = set()
    for group in groups:
        for paper in group:
            if paper.paper_id in seen:
                continue
            merged.append(paper)
            seen.add(paper.paper_id)
    return merged


def _dedupe_papers(papers: list[Paper]) -> list[Paper]:
    return _merge_paper_lists(papers)


def _load_score_cache_hits(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
) -> tuple[list[Paper], list[Paper]]:
    cache = _read_score_cache(config.score_cache_path)
    entries = cache.get("scores", {}) if isinstance(cache.get("scores"), dict) else {}
    cached: list[Paper] = []
    missing: list[Paper] = []
    for paper in papers:
        key = _score_cache_key(config, profile, feedback, paper)
        entry = entries.get(key)
        if not isinstance(entry, dict):
            missing.append(paper)
            continue
        reason = _clean_reason(entry.get("reason")) or "cached DeepSeek semantic score"
        paper.score = _coerce_score(entry)
        paper.score_reason = _append_reason(paper.score_reason, f"cached DeepSeek abstract score: {reason}")
        cached.append(paper)
    return cached, missing


def _write_score_cache_entries(
    config: LLMConfig,
    profile: dict,
    feedback: dict,
    papers: list[Paper],
) -> None:
    cache = _read_score_cache(config.score_cache_path)
    scores = cache.get("scores")
    if not isinstance(scores, dict):
        scores = {}
    now = datetime.now(timezone.utc).isoformat()
    for paper in papers:
        reason = _score_reason_for_cache(paper.score_reason)
        scores[_score_cache_key(config, profile, feedback, paper)] = {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "score": round(float(paper.score), 4),
            "reason": reason,
            "model": config.model,
            "scored_at": now,
        }
    data = {"version": 1, "scores": scores}
    try:
        config.score_cache_path.parent.mkdir(parents=True, exist_ok=True)
        config.score_cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[paper-scout] Wrote {len(papers)} DeepSeek scores to {config.score_cache_path}.", flush=True)
    except OSError as exc:
        print(f"[warn] Could not write DeepSeek score cache {config.score_cache_path}: {exc}", flush=True)


def _read_score_cache(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "scores": {}}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "scores": {}}
    if not isinstance(data, dict):
        return {"version": 1, "scores": {}}
    data.setdefault("scores", {})
    return data


def _score_cache_key(config: LLMConfig, profile: dict, feedback: dict, paper: Paper) -> str:
    payload = {
        "model": config.model,
        "profile": profile,
        "feedback": feedback,
        "paper_id": paper.paper_id,
        "title": paper.title,
        "abstract": paper.abstract,
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _score_reason_for_cache(reason: str) -> str:
    marker = "DeepSeek abstract score:"
    if marker in reason:
        return reason.rsplit(marker, 1)[1].strip()
    marker = "cached DeepSeek abstract score:"
    if marker in reason:
        return reason.rsplit(marker, 1)[1].strip()
    return reason.strip()


def _build_title_filter_prompt(profile: dict, feedback: dict, papers: list[Paper]) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    titles = "\n".join(
        f"ID: {i}\nTitle: {paper.title}\nVenue/Categories: {paper.venue or ', '.join(paper.categories)}"
        for i, paper in enumerate(papers, 1)
    )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Title-only filter task:
Accept a paper ONLY if the title strongly suggests one of these directions:
- VLM / vision-language / multimodal foundation model visual reasoning
- query-guided visual concept activation, sparse concept/neuron mechanisms, or brain-inspired visual reasoning
- medical vision-language or biomedical multimodal foundation models
- fMRI/EEG/neuroscience work clearly connected to visual representation, brain decoding, or AI/VLM modeling

Reject titles about:
- agents, tool use, software/security/vulnerability reasoning
- text-only LLM alignment/evaluation/RAG/recommendation systems
- generic CNN/classification/segmentation medical imaging without VLM, multimodal foundation model, brain, fMRI, or EEG signal
- generic causal theory, tabular ML, pure optimization, or surveys

Be strict. It is acceptable to return fewer than 5, or an empty list.

Return only JSON:
{{"accepted":[{{"id":1,"reason":"short reason"}}]}}

Candidates:
{titles}
""".strip()


def _build_rerank_prompt(profile: dict, feedback: dict, papers: list[Paper], top_k: int) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    feedback_text = json.dumps(feedback, ensure_ascii=False, indent=2)
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"ID: {i}",
                    f"Title: {paper.title}",
                    f"Authors: {', '.join(paper.authors[:8])}",
                    f"Source: {paper.source}",
                    f"Venue/Categories: {paper.venue or ', '.join(paper.categories)}",
                    f"Published: {paper.published}",
                    f"Local score reason: {paper.score_reason}",
                    f"Abstract: {paper.abstract[:1600]}",
                ]
            )
        )
    return f"""
Research profile:
{profile_text}

User feedback:
{feedback_text}

Abstract-based screening task:
Choose up to {top_k} papers for this user from the candidates below.
Keep only papers strongly relevant to VLM visual reasoning, query-guided visual concepts,
brain-inspired multimodal vision mechanisms, medical VLMs, or fMRI/EEG visual representation modeling.
Reject weakly related papers even if they mention AI, foundation models, medical images, reliability, or evaluation.
Do not include papers just to fill the quota.
If no paper is strongly relevant, return an empty selected list.

Return only JSON:
{{"selected":[{{"id":1,"reason":"short reason","relevance":0.0}}]}}

Candidates:
{chr(10).join(paper_blocks)}
""".strip()


def _build_summary_prompt(profile: dict, papers: list[Paper]) -> str:
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2)
    paper_blocks = []
    for i, paper in enumerate(papers, 1):
        paper_blocks.append(
            "\n".join(
                [
                    f"#{i} {paper.title}",
                    f"Authors: {', '.join(paper.authors[:12])}",
                    f"Source: {paper.source} {paper.venue}".strip(),
                    f"Published: {paper.published}",
                    f"URL: {paper.url}",
                    f"Rank reason: {paper.score_reason}",
                    f"Abstract: {paper.abstract}",
                ]
            )
        )
    papers_text = "\n\n".join(paper_blocks)
    return f"""
Research profile:
{profile_text}

Analyze the selected candidate papers according to the research profile.
Write the final answer in Simplified Chinese Markdown with these sections:
1. Recommended reading order: one-sentence verdict, relevance, and why it is worth reading.
2. Core innovation of each paper: problem, key method, and difference from existing routes.
3. Research ideas: 3-5 concrete directions that could become projects, with verifiable experiments.
4. Risks and uncertainties: what cannot be confirmed from the abstract alone.

Candidate papers:
{papers_text}
""".strip()


def _parse_rerank_json(content: str) -> list[dict]:
    data = _load_json_loose(content)
    if isinstance(data, list):
        return _normalize_selected(data)
    if not isinstance(data, dict):
        return []
    selected = data.get("selected") or data.get("papers") or data.get("ranking") or data.get("recommendations")
    return _normalize_selected(selected)


def _parse_rerank_json_with_status(content: str) -> tuple[list[dict], bool]:
    data = _load_json_loose(content)
    if isinstance(data, list):
        return _normalize_selected(data), True
    if not isinstance(data, dict):
        return [], False
    selected = data.get("selected") or data.get("papers") or data.get("ranking") or data.get("recommendations")
    return _normalize_selected(selected), True


def _parse_score_json_with_status(content: str) -> tuple[list[dict], bool]:
    data = _load_json_loose(content)
    if isinstance(data, list):
        return _normalize_selected(data), True
    if not isinstance(data, dict):
        return [], False
    scores = data.get("scores") or data.get("scored") or data.get("candidates") or data.get("ranking")
    return _normalize_selected(scores), True


def _parse_filter_json(content: str) -> list[dict]:
    data = _load_json_loose(content)
    if isinstance(data, list):
        return _normalize_selected(data)
    if not isinstance(data, dict):
        return []
    accepted = data.get("accepted") or data.get("selected") or data.get("papers")
    return _normalize_selected(accepted)


def _load_json_loose(content: str) -> Any:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for candidate in _json_object_slices(text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _json_object_slices(text: str) -> list[str]:
    slices: list[str] = []
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = text.find(open_char)
        while start >= 0:
            end = text.rfind(close_char)
            while end > start:
                slices.append(text[start : end + 1])
                end = text.rfind(close_char, start, end)
            start = text.find(open_char, start + 1)
    return slices


def _normalize_selected(selected: Any) -> list[dict]:
    if not isinstance(selected, list):
        return []
    normalized: list[dict] = []
    for item in selected:
        if isinstance(item, dict):
            normalized.append(item)
        elif isinstance(item, int):
            normalized.append({"id": item, "reason": ""})
        elif isinstance(item, str) and item.strip().isdigit():
            normalized.append({"id": int(item.strip()), "reason": ""})
    return normalized


def _coerce_id(item: dict) -> int:
    raw_id = item.get("id") or item.get("paper_id") or item.get("rank")
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        return 0


def _coerce_relevance(item: dict) -> float | None:
    raw = item.get("relevance") or item.get("score")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value > 1.0:
        value = value / 100.0
    return value


def _coerce_score(item: dict) -> float:
    raw = item.get("score") or item.get("relevance") or item.get("semantic_score")
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if value <= 1.0:
        value *= 100.0
    return value


def _clean_reason(raw: Any) -> str:
    reason = str(raw or "").strip()
    if reason.lower() in PLACEHOLDER_REASONS:
        return ""
    return reason


def _append_reason(existing: str, addition: str) -> str:
    if not existing:
        return addition
    return f"{existing}; {addition}"


def _selection_policy_text(profile: dict) -> str:
    policy = profile.get("selection_policy")
    if policy:
        return json.dumps(policy, ensure_ascii=False, indent=2)
    return (
        "Core: VLM visual reasoning, query-guided visual concepts, medical VLMs, "
        "brain-inspired multimodal representation, sparse/concept mechanisms, fMRI/EEG visual modeling. "
        "Adjacent papers are acceptable when they provide reusable methods or benchmarks for these directions. "
        "Hard negatives: software engineering, security, text-only RAG/alignment, generic recommender systems, "
        "tabular ML, unrelated surveys."
    )


def _write_debug_response(content: str, path_str: str) -> None:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
