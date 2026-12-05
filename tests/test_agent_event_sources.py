import json
import sys

import pytest

sys.path.insert(0, "code")

from eneuro.agent import events
from eneuro.agent.events import EventListener, ExperimentEvent, publish_event


def _message(event_type="anomaly", **fields):
    return {
        "source": "train-01",
        "type": event_type,
        "object": {"experiment_id": "mnist-07", "config": {"lr": 0.01}},
        "summary": "训练状态发生变化",
        "artifacts": {"log": "runs/mnist-07/train.log"},
        **fields,
    }


def _snapshot(path, message):
    payload = dict(message)
    payload["status"] = payload.pop("type")
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_snapshot_and_push_dispatch_a_normalized_event_once(tmp_path):
    snapshot = tmp_path / "status.json"
    inbox = tmp_path / "inbox.jsonl"
    listener = EventListener(snapshot=snapshot, inbox=inbox)
    observed = []

    assert listener.run_once(observed.append) == 0
    message = _message()
    _snapshot(snapshot, message)
    publish_event(inbox, message)

    assert listener.run_once(observed.append) == 1
    assert listener.run_once(observed.append) == 0
    assert observed == [ExperimentEvent.from_dict(message)]
    assert observed[0].experiment_id == "mnist-07"
    assert observed[0].to_dict()["artifacts"] == message["artifacts"]

    _snapshot(snapshot, _message("completed"))
    publish_event(inbox, _message("threshold", event_id="memory-threshold"))
    assert listener.run_once(observed.append) == 2
    assert [event.event_type for event in observed] == ["anomaly", "completed", "threshold"]


def test_inbox_ignores_bad_lines_and_waits_for_an_incomplete_write(tmp_path):
    inbox = tmp_path / "inbox.jsonl"
    listener = EventListener(inbox=inbox)
    observed = []
    valid_line = (json.dumps(_message(), ensure_ascii=False) + "\n").encode("utf-8")
    cut = valid_line.index("训".encode("utf-8")) + 1
    inbox.write_bytes(b"bad JSON\n[]\n\xff\n" + valid_line[:cut])

    assert listener.run_once(observed.append) == 0
    assert len(listener.errors) == 3
    assert listener.run_once(observed.append) == 0
    assert len(listener.errors) == 3
    with inbox.open("ab") as stream:
        stream.write(valid_line[cut:])

    assert listener.run_once(observed.append) == 1
    assert observed[0].summary == "训练状态发生变化"


def test_failed_handler_can_retry_without_replaying_successful_events(tmp_path):
    inbox = tmp_path / "inbox.jsonl"
    listener = EventListener(inbox=inbox)
    publish_event(inbox, _message("started", event_id="first"))
    publish_event(inbox, _message(event_id="second"))
    handled = []

    def handler(event):
        if event.event_id == "second":
            raise RuntimeError("handler failed")
        handled.append(event.event_id)

    with pytest.raises(RuntimeError, match="handler failed"):
        listener.run_once(handler)
    assert listener.run_once(lambda event: handled.append(event.event_id)) == 1
    assert handled == ["first", "second"]


def test_bounded_polling_dispatches_status_updates_and_recovers_invalid_snapshot(tmp_path, monkeypatch):
    snapshot = tmp_path / "status.json"
    listener = EventListener(snapshot=snapshot)
    observed = []
    delays = []
    snapshot.write_text("{", encoding="utf-8")

    def wait(interval_s):
        delays.append(interval_s)
        _snapshot(snapshot, _message("started" if len(delays) == 1 else "completed"))

    monkeypatch.setattr(events.time, "sleep", wait)
    assert listener.run(observed.append, interval_s=0.25, polls=3) == 2
    assert delays == [0.25, 0.25]
    assert [event.event_type for event in observed] == ["started", "completed"]
    assert len(listener.errors) == 1


def test_listener_can_read_new_messages_after_inbox_rotation(tmp_path):
    inbox = tmp_path / "inbox.jsonl"
    listener = EventListener(inbox=inbox)
    observed = []
    publish_event(inbox, _message("started"))
    assert listener.run_once(observed.append) == 1
    inbox.rename(tmp_path / "inbox.old.jsonl")
    publish_event(inbox, _message("started"))
    publish_event(inbox, _message("completed"))
    assert listener.run_once(observed.append) == 1
    assert [event.event_type for event in observed] == ["started", "completed"]
