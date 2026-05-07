from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    authors: list[str]
    published: str
    updated: str
    url: str
    source: str
    venue: str = ""
    categories: list[str] = field(default_factory=list)
    score: float = 0.0
    score_reason: str = ""

    @property
    def text_for_matching(self) -> str:
        return " ".join(
            [
                self.title,
                self.abstract,
                self.venue,
                " ".join(self.categories),
                " ".join(self.authors),
            ]
        ).lower()
