# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The GKB event feed: per-project sequences, the one-time backfill, recovery and pruning."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from geonemo.client.artifacts import ArtifactDraft, EvidenceRef, Source, stable_artifact_id
from geonemo.core.events.feed import CursorExpired, prune_event_feeds
from geonemo.core.events.gkb import GkbEventSource
from geonemo.core.events.models import Origin, publishing
from geonemo.knowledge.gkb import KnowledgeArtifact
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository


def _artifact(number: int, project: str = "coast") -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id=stable_artifact_id(f"{project}-{number}"),
            kind="observation",
            title=f"Observation {number}",
            summary="A deterministic event feed fixture.",
            source=Source("event-feed-test", "1"),
            confidence=0.8,
            finding=f"Finding {number}.",
            evidence=[EvidenceRef("s3://evidence/scene.tif")],
            limitations=["Synthetic evidence."],
            project_id=project,
            created_at=datetime(2026, 7, 24, 12, tzinfo=UTC),
        )
    )


def _age(source: GkbEventSource, days: float) -> None:
    """Move every intent and feed entry ``days`` into the past."""
    files = [*source._intents(), *source.feeds.glob("*/events/*.json")]
    for path in files:
        value = json.loads(path.read_text())
        event = value["event"]
        occurred = datetime.fromisoformat(event["occurred_at"].replace("Z", "+00:00"))
        event["occurred_at"] = (occurred - timedelta(days=days)).isoformat()
        source._write(path, value)


def test_sequences_are_per_project_and_pages_are_ordered(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    for number in range(5):
        repository.commit(_artifact(number))
    repository.commit(_artifact(0, project="harbor"))
    source = GkbEventSource(repository)

    page = source.read("coast", after=0, limit=2)
    assert [item["sequence"] for item in page.items] == [1, 2]
    assert (page.latest, page.earliest) == (5, 1)
    rest = source.read("coast", after=2, limit=100)
    assert [item["sequence"] for item in rest.items] == [3, 4, 5]
    ids = [item["artifact_id"] for item in [*page.items, *rest.items]]
    assert ids == [_artifact(number).artifact_id for number in range(5)]
    assert source.read("coast", after=5).items == []
    harbor = source.read("harbor")
    assert [item["sequence"] for item in harbor.items] == [1] and harbor.latest == 1
    assert source.read("unknown").latest == 0
    # A retried commit of the same artifact is not a new event.
    repository.commit(_artifact(4))
    assert source.read("coast").latest == 5


def test_a_position_past_the_feed_or_before_what_it_keeps_has_expired(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    for number in range(3):
        repository.commit(_artifact(number))
    source = GkbEventSource(repository)
    with pytest.raises(CursorExpired) as ahead:
        source.read("coast", after=4)
    assert ahead.value.latest == 3


def test_items_carry_the_publication_origin_exactly_as_produced(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    origin = Origin(instance_id="A", run_id="run-A", wake_id="wake-A", ancestry=["B", "A"])
    with publishing(origin):
        repository.commit(_artifact(0))
    repository.commit(_artifact(1))
    items = GkbEventSource(repository).read("coast").items
    assert items[0]["origin"] == origin.model_dump(mode="json")
    assert items[1]["origin"] == Origin().model_dump(mode="json")
    assert "uri" not in items[0]  # canonical host paths stay private


@pytest.mark.parametrize("crash_after_commit", [False, True])
def test_interrupted_commits_are_recovered_only_when_the_artifact_is_verified(
    tmp_path, monkeypatch, crash_after_commit
):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    artifact = _artifact(0)
    original = repository._atomic_write

    def write(path, data):
        if path.suffix == ".md" and path.name == artifact.artifact_id + ".md":
            if crash_after_commit:
                original(path, data)
            raise ConnectionError("canonical write interrupted")
        return original(path, data)

    monkeypatch.setattr(repository, "_atomic_write", write)
    with publishing(Origin(instance_id="A", ancestry=["B", "A"])):
        with pytest.raises(ConnectionError):
            repository.commit(artifact)
    monkeypatch.setattr(repository, "_atomic_write", original)
    source = GkbEventSource(repository)
    assert source.read("coast").items == []
    assert source.recover() == int(crash_after_commit)
    if not crash_after_commit:
        repository.commit(artifact)
    items = source.read("coast").items
    assert [item["sequence"] for item in items] == [1]
    assert items[0]["origin"]["instance_id"] == "A"
    assert items[0]["origin"]["ancestry"] == ["B", "A"]
    assert source.recover() == 0


def test_corrupt_or_wrong_identity_intents_are_never_sequenced(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    source = GkbEventSource(repository)
    repository.commit(_artifact(0))
    path = source._intents()[0]
    value = json.loads(path.read_text())
    value.update(ready=False, sequence=None)
    value["event"]["content_hash"] = "different-bytes"
    source._write(path, value)
    assert source.recover() == 0
    assert source.read("coast").latest == 1


def test_concurrent_ready_and_recovery_assign_one_sequence(tmp_path, monkeypatch):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    source = GkbEventSource(repository)
    monkeypatch.setattr("geonemo.core.events.gkb.GkbEventSource.ready", lambda self, path: None)
    repository.commit(_artifact(0))  # committed, but its event was never made ready
    monkeypatch.undo()
    path = source._intents()[0]
    assert "sequence" not in json.loads(path.read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda action: action(),
                [lambda: source.ready(path), source.recover, lambda: source.ready(path)],
            )
        )
    page = source.read("coast")
    assert page.latest == 1 and [item["sequence"] for item in page.items] == [1]
    assert json.loads(path.read_text())["sequence"] == 1


def test_the_backfill_sequences_older_events_once_in_creation_order(tmp_path):
    root = tmp_path / "gkb"
    repository = FilesystemKnowledgeRepository(root)
    for number in range(3):
        repository.commit(_artifact(number))
    source = GkbEventSource(repository)
    # Rewrite the root as a release before sequences left it: ready intents, some already
    # acknowledged by the old consumer, no feed, and creation order unlike file order.
    created = datetime.now(UTC) - timedelta(hours=1)
    minutes = {_artifact(n).artifact_id: offset for n, offset in ((0, 2), (1, 1), (2, 0))}
    for path in source._intents():
        value = json.loads(path.read_text())
        offset = minutes[value["event"]["artifact_id"]]
        value["event"]["occurred_at"] = (created + timedelta(minutes=offset)).isoformat()
        value.pop("sequence")
        value["acknowledged_at"] = created.isoformat() if offset else None
        source._write(path, value)
    for path in sorted(source.feeds.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    source.feeds.rmdir()

    reopened = FilesystemKnowledgeRepository(root)
    order = [item["artifact_id"] for item in GkbEventSource(reopened).read("coast").items]
    assert order == [_artifact(n).artifact_id for n in (2, 1, 0)]
    assert (GkbEventSource(reopened).feeds / ".backfilled").is_file()
    # The backfill runs once: a later intent without a sequence waits for recovery.
    path = GkbEventSource(reopened)._intents()[0]
    value = json.loads(path.read_text())
    value.pop("sequence")
    GkbEventSource(reopened)._write(path, value)
    assert GkbEventSource(reopened).backfill() is False
    FilesystemKnowledgeRepository(root)
    assert "sequence" not in json.loads(path.read_text())
    # New events follow the backfilled ones.
    reopened.commit(_artifact(3))
    assert GkbEventSource(reopened).read("coast", after=3).items[0]["sequence"] == 4


def test_a_fresh_root_gets_no_feed_files_until_its_first_event(tmp_path):
    root = tmp_path / "gkb"
    FilesystemKnowledgeRepository(root)
    assert not (root / ".operations" / "knowledge-events").exists()


def test_pruning_drops_old_events_as_a_prefix_and_expires_older_positions(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    source = GkbEventSource(repository)
    for number in range(3):
        repository.commit(_artifact(number))
    _age(source, 8)
    for number in range(3, 5):
        repository.commit(_artifact(number))
    assert source.prune() == 6  # three feed entries and their three intents
    page = source.read("coast", after=3)
    assert [item["sequence"] for item in page.items] == [4, 5]
    assert (page.latest, page.earliest) == (5, 4)
    with pytest.raises(CursorExpired) as expired:
        source.read("coast", after=2)
    assert (expired.value.latest, expired.value.earliest) == (5, 4)
    assert len(source._intents()) == 2
    assert source.prune() == 0


def test_pruning_keeps_an_old_event_behind_a_newer_one_and_old_unready_intents_go(
    tmp_path, monkeypatch
):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    source = GkbEventSource(repository)
    repository.commit(_artifact(0))
    repository.commit(_artifact(1))
    first, second = sorted(source.feeds.glob("coast/events/*.json"))
    value = json.loads(second.read_text())
    value["event"]["occurred_at"] = (datetime.now(UTC) - timedelta(days=9)).isoformat()
    source._write(second, value)
    # The newer first entry stops the prefix, so the older second one stays.
    assert source.prune() == 0
    assert source.read("coast").latest == 2

    original = repository._atomic_write

    def interrupted(path, data):
        if path.suffix == ".md":
            raise ConnectionError("canonical write interrupted")
        return original(path, data)

    monkeypatch.setattr(repository, "_atomic_write", interrupted)
    with pytest.raises(ConnectionError):
        repository.commit(_artifact(2))
    monkeypatch.setattr(repository, "_atomic_write", original)
    _age(source, 10)
    assert source.prune() == 2 + 2 + 1  # two entries, their intents, the unready intent
    assert source._intents() == []


def test_pruning_during_a_read_expires_that_read(tmp_path, monkeypatch):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    source = GkbEventSource(repository)
    for number in range(3):
        repository.commit(_artifact(number))
    _age(source, 8)
    states = iter([source._state("coast")])
    real = source._state

    def stale_then_real(project):
        # The first look at the watermark predates a prune that runs during the read.
        try:
            return next(states)
        except StopIteration:
            return real(project)

    monkeypatch.setattr(source, "_state", stale_then_real)
    GkbEventSource(repository).prune()
    with pytest.raises(CursorExpired):
        source.read("coast", after=0)


def test_core_prunes_both_feeds_and_reports_a_failing_one(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    repository.commit(_artifact(0))
    _age(GkbEventSource(repository), 8)
    captured = []

    class BrokenCatalog:
        def _connect(self):
            raise ConnectionError("catalog database unavailable")

    runtime = SimpleNamespace(
        settings=SimpleNamespace(gkb_enabled=True),
        repository=repository,
        spatial_catalog=BrokenCatalog(),
        error_reporter=SimpleNamespace(capture=lambda exc, **kw: captured.append(kw)),
    )
    assert prune_event_feeds(runtime) == {"gkb": 2}
    assert captured == [{"component": "event-feeds", "operation": "prune-catalog-events"}]


def _stop_writer(monkeypatch, stop_before):
    """Make the GKB writer stop at one step of its next sequence assignment."""
    original = GkbEventSource._write
    armed = [True]

    def write(self, path, value):
        if armed[0]:
            step = None
            if path.name == "sequence.json" and "pending" not in value:
                step = "cleared"
            elif path.parent.name == "events":
                step = "entry"
            elif len(path.parent.name) == 2 and value.get("sequence") is not None:
                step = "intent"
            if step == stop_before:
                armed[0] = False
                raise OSError("the writer stopped")
        return original(self, path, value)

    monkeypatch.setattr(GkbEventSource, "_write", write)
    return lambda: monkeypatch.setattr(GkbEventSource, "_write", original)


@pytest.mark.parametrize("stop_before", ["intent", "entry", "cleared"])
@pytest.mark.parametrize("completed_by", ["next-event", "recover"])
def test_a_writer_stopped_mid_assignment_leaves_no_event_behind(
    tmp_path, monkeypatch, stop_before, completed_by
):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    repository.commit(_artifact(0))
    restore = _stop_writer(monkeypatch, stop_before)
    with pytest.raises(OSError, match="the writer stopped"):
        repository.commit(_artifact(1))
    restore()
    source = GkbEventSource(repository)
    # A reader never steps past the half-assigned event.
    written = [1, 2] if stop_before == "cleared" else [1]
    assert [item["sequence"] for item in source.read("coast").items] == written
    if completed_by == "next-event":
        repository.commit(_artifact(2))
        expected = [0, 1, 2]
    else:
        source.recover()
        expected = [0, 1]
    items = source.read("coast").items
    assert [item["sequence"] for item in items] == list(range(1, len(expected) + 1))
    assert [item["artifact_id"] for item in items] == [
        _artifact(number).artifact_id for number in expected
    ]
    assert "pending" not in json.loads(source._state_path("coast").read_text())


def test_recovery_fills_an_older_hole_from_its_intent_or_with_a_skip_marker(tmp_path):
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    for number in range(3):
        repository.commit(_artifact(number))
    source = GkbEventSource(repository)
    entry = source._entry_path("coast", 1)
    entry.unlink()
    # Reads stop at the hole rather than passing event 1.
    assert source.read("coast").items == []
    source.recover()
    assert [item["sequence"] for item in source.read("coast").items] == [1, 2, 3]

    # An event whose intent is gone too leaves a skip marker, so the feed moves on.
    entry.unlink()
    intent = next(
        path for path in source._intents() if json.loads(path.read_text())["sequence"] == 1
    )
    intent.unlink()
    source.recover()
    assert json.loads(entry.read_text()) == {"sequence": 1, "skipped": True}
    page = source.read("coast")
    assert [item["sequence"] for item in page.items] == [2, 3]
    assert source.read("coast", after=1).items == page.items
