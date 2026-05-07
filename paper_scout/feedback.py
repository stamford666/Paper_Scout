from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def load_feedback(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {"liked": [], "disliked": []}
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("liked", [])
    data.setdefault("disliked", [])
    return data


def add_feedback(
    path: str | Path,
    sentiment: str,
    title: str,
    url: str = "",
    reason: str = "",
    keywords: list[str] | None = None,
) -> None:
    if sentiment not in {"liked", "disliked"}:
        raise ValueError("sentiment must be 'liked' or 'disliked'")

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_feedback(file_path)
    data[sentiment].append(
        {
            "title": title,
            "url": url,
            "reason": reason,
            "keywords": keywords or [],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def feedback_terms(feedback: dict[str, Any], sentiment: str) -> list[str]:
    terms: list[str] = []
    for item in feedback.get(sentiment, []):
        terms.append(str(item.get("title", "")))
        terms.append(str(item.get("reason", "")))
        terms.extend(str(x) for x in item.get("keywords", []))
    return [term.lower() for term in terms if term]
