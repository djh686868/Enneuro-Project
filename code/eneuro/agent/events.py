"""Normalize local experiment status and push messages for serial dispatch."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any


_EVENT_TYPES = frozenset({"started", "anomaly", "threshold", "completed"})


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class ExperimentEvent:
    """A trigger received from a training process or an experiment monitor."""

    event_id: str
    source: str
    event_type: str
    subject: Mapping[str, Any]
    summary: str
    artifacts: Mapping[str, str]

    @property
    def experiment_id(self) -> str:
        return self.subject["experiment_id"]

    @classmethod
    def from_dict(cls, message: Mapping[str, Any]) -> ExperimentEvent:
        if not isinstance(message, Mapping):
            raise ValueError("an event must be a JSON object")
        source = _text(message.get("source"), "source")
        event_type = _text(message.get("type"), "type")
        if event_type not in _EVENT_TYPES:
            raise ValueError(f"unknown event type {event_type!r}")
        subject = message.get("object")
        if not isinstance(subject, Mapping):
            raise ValueError("object must be a mapping with experiment_id")
        subject = deepcopy(dict(subject))
        subject["experiment_id"] = _text(subject.get("experiment_id"), "object.experiment_id")
        if "config" in subject and not isinstance(subject["config"], Mapping):
            raise ValueError("object.config must be a JSON object")
        summary = _text(message.get("summary"), "summary")
        paths = message.get("artifacts", {})
        if not isinstance(paths, Mapping):
            raise ValueError("artifacts must map names to paths")
        artifacts = {_text(name, "artifact name"): _text(path, "artifact path") for name, path in paths.items()}

        event = cls("", source, event_type, subject, summary, artifacts)
        canonical = event.to_dict()
        del canonical["event_id"]
        identity = json.dumps(canonical, sort_keys=True, ensure_ascii=False, allow_nan=False)
        event_id = (_text(message["event_id"], "event_id") if "event_id" in message
                    else hashlib.sha256(identity.encode("utf-8")).hexdigest())
        return cls(event_id, source, event_type, subject, summary, artifacts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "source": self.source,
            "type": self.event_type,
            "object": deepcopy(dict(self.subject)),
            "summary": self.summary,
            "artifacts": dict(self.artifacts),
        }


def publish_event(inbox: str | Path, event: ExperimentEvent | Mapping[str, Any]) -> Path:
    """Append one UTF-8 JSONL record for a listener to pick up."""
    record = ExperimentEvent.from_dict(event.to_dict() if isinstance(event, ExperimentEvent) else event)
    line = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False) + "\n"
    target = Path(inbox)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("ab") as stream:
        stream.write(line.encode("utf-8"))
    return target


class EventListener:
    """Poll a status snapshot and/or an append-only event inbox in one loop.

    The handler is called serially and only successful calls are deduplicated.
    Handler errors propagate so a caller can retry without dropping the event.
    The cursor and deduplication state last for the lifetime of this listener.
    """

    def __init__(self, *, snapshot: str | Path | None = None, inbox: str | Path | None = None):
        if snapshot is None and inbox is None:
            raise ValueError("configure a status snapshot or an event inbox")
        self.snapshot = Path(snapshot) if snapshot is not None else None
        self.inbox = Path(inbox) if inbox is not None else None
        self._handled_ids: set[str] = set()
        self._inbox_position = 0
        self._inbox_file: tuple[int, int] | None = None
        self._errors: list[str] = []
        self._snapshot_error: str | None = None

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(self._errors)

    def _dispatch(self, event: ExperimentEvent, handler: Callable[[ExperimentEvent], None]) -> int:
        if event.event_id in self._handled_ids:
            return 0
        handler(event)
        self._handled_ids.add(event.event_id)
        return 1

    def _poll_snapshot(self, path: Path, handler: Callable[[ExperimentEvent], None]) -> int:
        try:
            message = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(message, dict) and "type" not in message and "status" in message:
                message["type"] = message["status"]
            event = ExperimentEvent.from_dict(message)
        except FileNotFoundError:
            return 0
        except (UnicodeError, TypeError, ValueError) as exc:
            error = f"{path}: {exc}"
            if error != self._snapshot_error:
                self._errors.append(error)
                self._snapshot_error = error
            return 0
        self._snapshot_error = None
        return self._dispatch(event, handler)

    def _poll_inbox(self, path: Path, handler: Callable[[ExperimentEvent], None]) -> int:
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return 0

        dispatched = 0
        with stream:
            info = os.fstat(stream.fileno())
            identity = (info.st_dev, info.st_ino)
            if self._inbox_file != identity or self._inbox_position > info.st_size:
                self._inbox_file = identity
                self._inbox_position = 0
            stream.seek(self._inbox_position)
            # Process the bytes visible at the start of the tick, then yield to the next poll.
            while self._inbox_position < info.st_size:
                line = stream.readline(info.st_size - self._inbox_position)
                if not line.endswith(b"\n"):
                    break
                if line.strip():
                    try:
                        event = ExperimentEvent.from_dict(json.loads(line.decode("utf-8-sig")))
                    except (UnicodeError, TypeError, ValueError) as exc:
                        self._errors.append(f"{path} at byte {self._inbox_position}: {exc}")
                    else:
                        dispatched += self._dispatch(event, handler)
                self._inbox_position = stream.tell()
        return dispatched

    def run_once(self, handler: Callable[[ExperimentEvent], None]) -> int:
        """Dispatch newly observed triggers and return the number handled."""
        dispatched = self._poll_snapshot(self.snapshot, handler) if self.snapshot is not None else 0
        if self.inbox is not None:
            dispatched += self._poll_inbox(self.inbox, handler)
        return dispatched

    def run(self, handler: Callable[[ExperimentEvent], None], *, interval_s: float = 1.0,
            polls: int | None = None) -> int:
        """Poll immediately and then at intervals until the optional poll limit."""
        if not isfinite(interval_s) or interval_s <= 0:
            raise ValueError("interval_s must be finite and positive")
        if polls is not None and (type(polls) is not int or polls < 1):
            raise ValueError("polls must be a positive integer")
        dispatched = self.run_once(handler)
        remaining = None if polls is None else polls - 1
        while remaining is None or remaining > 0:
            time.sleep(interval_s)
            dispatched += self.run_once(handler)
            if remaining is not None:
                remaining -= 1
        return dispatched
