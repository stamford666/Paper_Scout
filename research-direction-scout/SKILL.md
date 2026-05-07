---
name: research-direction-scout
description: Build and maintain a reusable research taste profile for daily paper scouting. Use when Codex needs to convert an advisor homepage, a student's interests, seed papers, preferred venues, disliked topics, or paper-reading feedback into structured keywords, ranking criteria, and summarization guidance for an automated arXiv/CCF-A recommendation system.
---

# Research Direction Scout

Use this skill to keep the paper scout aligned with the user's evolving research taste.
The output should update `config/research_profile.json` and, when needed, `config/settings.json`.

## Workflow

1. Extract research signals from user-provided material:
   - advisor homepage: projects, publications, group themes, recurring tasks or datasets
   - seed papers: title, abstract, method, problem, venue, why the user likes it
   - user feedback: "more like this", "not relevant", "too application-oriented", etc.
2. Convert signals into structured fields:
   - `research_interests`: 3-8 broad phrases
   - `selection_policy`: a quota-aware policy with `core_topics`, `acceptable_adjacent_topics`, `soft_downrank`, and `hard_reject`
   - `positive_keywords`: concrete technical terms, datasets, tasks, methods, metrics
   - `negative_keywords`: topics that create false positives
   - `seed_papers`: compact notes explaining why each paper is representative
3. Keep terms precise enough for retrieval. Prefer phrases like `retrieval augmented generation`, `tool learning`, `long-context evaluation`, `multi-agent planning` over generic words like `AI`.
4. Tune `config/settings.json` only when the direction implies different sources, such as adding `cs.CR` for security, `cs.DB` for databases, or venue aliases for a specific CCF-A area.
5. Preserve existing useful signals unless the user explicitly says their direction changed.

## Ranking Guidance

Favor papers that:

- attack the same problem family as the profile
- introduce a reusable method, benchmark, dataset, system design, or evaluation protocol
- suggest experiments the user could realistically adapt
- are recent and from arXiv, OpenAlex venue matches, or user-provided accepted-paper sources
- are adjacent but useful for filling the user's daily reading quota

Downrank papers that:

- are surveys unless the user is mapping a new area
- only share broad application words but not methods
- are outside the configured venue/category scope
- match `negative_keywords`

## Quota-Aware Selection

For daily recommendations, avoid an accept/reject reviewer mindset. The selector should:

- fill the requested recommendation count by relative semantic fit when enough candidates exist
- keep core papers first, then useful adjacent papers, then only best-available weak matches
- treat adjacent VLM, grounding, localization, multimodal robustness, medical VLM, sparse representation, concept discovery, and brain-inspired vision work as acceptable when the exact seed-paper route is scarce
- hard-reject only clear false positives such as software engineering, security, text-only RAG/alignment, generic recommendation systems, tabular ML, and unrelated surveys
- require concrete reasons grounded in the paper content; never output placeholder reasons like `...`, `sample reason`, or `example reason`

## Summary Guidance

When summarizing selected papers, ask the LLM to output:

- one-sentence recommendation
- core problem and bottleneck
- technical mechanism
- difference from the user's seed-paper route
- limitations that need reading the full paper
- 3-5 research ideas with concrete experiments

## References

Read `references/profile-template.md` when creating or substantially reshaping a profile.
