# Research Profile Template

Use this structure for `config/research_profile.json`.

```json
{
  "advisor_homepage": "https://example.edu/lab-or-professor",
  "research_interests": [
    "broad direction",
    "another broad direction"
  ],
  "positive_keywords": [
    "specific method",
    "specific task",
    "specific dataset or benchmark"
  ],
  "negative_keywords": [
    "topic that causes false positives"
  ],
  "seed_papers": [
    {
      "title": "Representative paper title",
      "url": "https://...",
      "keywords": ["method", "task"],
      "notes": "Why this paper captures the user's taste."
    }
  ]
}
```

Extraction hints:

- From an advisor homepage, prioritize publication titles from the last 3-5 years.
- Treat repeated nouns and method names as stronger signals than one-off project labels.
- Split broad areas and concrete keywords. Example: `LLM agents` belongs in `research_interests`; `tool learning`, `trajectory reflection`, and `web navigation` belong in `positive_keywords`.
- Include Chinese and English terms only when both are likely to appear in sources the system searches.
