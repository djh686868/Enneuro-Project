"""Structured, read-only evidence returned by one specialist."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExpertFeedback:
    expert: str
    summary: str
    findings: dict[str, Any]
    candidate: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
