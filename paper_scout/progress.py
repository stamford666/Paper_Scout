from __future__ import annotations

import sys


class ProgressBar:
    def __init__(self, total: int, label: str, width: int = 28) -> None:
        self.total = max(total, 1)
        self.label = label
        self.width = width
        self.current = 0

    def update(self, step: int = 1, detail: str = "") -> None:
        self.current = min(self.total, self.current + step)
        filled = int(self.width * self.current / self.total)
        bar = "#" * filled + "-" * (self.width - filled)
        suffix = f" {detail}" if detail else ""
        sys.stdout.write(f"\r[paper-scout] {self.label} [{bar}] {self.current}/{self.total}{suffix}")
        sys.stdout.flush()
        if self.current >= self.total:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def finish(self, detail: str = "done") -> None:
        if self.current < self.total:
            self.current = self.total - 1
            self.update(1, detail)
