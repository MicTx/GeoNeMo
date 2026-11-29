# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Thread

import pytest

from geonemo.knowledge.gkb import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository
from geonemo.knowledge.gkb.reset import CONFIRMATION, reset_gkb
from geonemo.knowledge.gkb.sink import RepositoryKnowledgeSink
from geonemo.knowledge.gkb.writer_lease import FilesystemWriterSetLease, WriterSetConflictError


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 8, 17, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _lease(root: Path, writer_set_id: str, clock: _Clock) -> FilesystemWriterSetLease:
    return FilesystemWriterSetLease(
        root,
        writer_set_id=writer_set_id,
        ttl_seconds=30,
        refresh_seconds=10,
        clock=clock,
    )


def _artifact() -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_01J00000000000000000000001",
            kind="observation",
            title="Writer lease fixture",
            summary="A deterministic writer ownership fixture.",
            source=Source("contract-test", "1"),
            confidence=1,
            finding="Only one writer set may mutate the canonical root.",
            project_id="lease-test",
            created_at=datetime(2026, 8, 17, tzinfo=UTC),
        )
    )


def test_processes_in_one_writer_set_cooperate_concurrently(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    leases = [_lease(root, "deployment-a", clock) for _ in range(12)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        states = list(pool.map(lambda lease: lease.ensure_active(), leases))

    assert {state.writer_set_id for state in states} == {"deployment-a"}
    assert {state.generation for state in states} == {1}
    assert FilesystemWriterSetLease.inspect(root) is not None


def test_competing_writer_sets_fail_closed_until_expiry(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    first = _lease(root, "deployment-a", clock)
    second = _lease(root, "deployment-b", clock)
    assert first.ensure_active().generation == 1

    with pytest.raises(WriterSetConflictError, match="deployment-a"):
        second.ensure_active()

    clock.advance(31)
    takeover = second.ensure_active()
    assert takeover.writer_set_id == "deployment-b"
    assert takeover.generation == 2
    with pytest.raises(WriterSetConflictError, match="deployment-b"):
        first.ensure_active()


def test_refresh_extends_ttl_and_inspection_is_read_only(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    assert FilesystemWriterSetLease.inspect(root) is None
    assert not root.exists()

    clock = _Clock()
    lease = _lease(root, "deployment-a", clock)
    initial = lease.ensure_active()
    clock.advance(11)
    refreshed = lease.ensure_active()
    assert refreshed.acquired_at == initial.acquired_at
    assert refreshed.refreshed_at != initial.refreshed_at
    assert refreshed.expiration > initial.expiration

    inspected = FilesystemWriterSetLease.inspect(root)
    assert inspected == refreshed


def test_takeover_waits_for_an_in_flight_canonical_write(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    entered = Event()
    finished = Event()
    result = []

    def attempt_takeover() -> None:
        entered.set()
        result.append(competitor.ensure_active())
        finished.set()

    with owner.write_access():
        clock.advance(31)
        thread = Thread(target=attempt_takeover)
        thread.start()
        assert entered.wait(timeout=1)
        assert not finished.wait(timeout=0.05)

    thread.join(timeout=1)
    assert finished.is_set()
    assert result[0].writer_set_id == "deployment-b"


def test_same_runtime_can_nest_writer_guard_during_maintenance(tmp_path: Path) -> None:
    lease = _lease(tmp_path / "gkb", "deployment-a", _Clock())
    with lease.write_access() as outer:
        assert lease.ensure_active() == outer
        with lease.write_access() as inner:
            assert inner == outer


def test_sink_rejects_competing_writer_before_canonical_write(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    owner.ensure_active()
    sink = RepositoryKnowledgeSink(
        FilesystemKnowledgeRepository(root),
        writer_guard=competitor.ensure_active,
        writer_access=competitor.write_access,
    )

    with pytest.raises(WriterSetConflictError):
        sink.contribute_artifact(_artifact(), idempotency_key="must-not-write")
    assert sink.repository.get(_artifact().artifact_id) is None


def test_managed_root_initialization_is_fenced(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    owner.ensure_active()

    with pytest.raises(WriterSetConflictError):
        FilesystemKnowledgeRepository(root, writer_access=competitor.write_access)

    assert not (root / ".gkb-root").exists()


def test_repository_operational_mutation_rechecks_writer_fence(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    repository = FilesystemKnowledgeRepository(root, writer_access=owner.write_access)
    clock.advance(31)
    competitor.ensure_active()

    with pytest.raises(WriterSetConflictError):
        repository.record_locator("fixture", "file:///fixture", "0" * 64)

    assert repository.locator_index is not None
    assert repository.locator_index.lookup("fixture") is None


def test_idempotency_reservation_and_finalize_share_one_write_fence(
    tmp_path: Path,
) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    repository = FilesystemKnowledgeRepository(root, writer_access=owner.write_access)
    sink = RepositoryKnowledgeSink(
        repository,
        writer_guard=owner.ensure_active,
        writer_access=owner.write_access,
    )
    assert sink.idempotency is not None
    reserved = Event()
    release = Event()
    original_reserve = sink.idempotency.reserve

    def paused_reserve(**kwargs):
        receipt = original_reserve(**kwargs)
        reserved.set()
        assert release.wait(timeout=2)
        return receipt

    sink.idempotency.reserve = paused_reserve  # type: ignore[method-assign]
    contribution = []
    contribution_thread = Thread(
        target=lambda: contribution.append(
            sink.contribute_artifact(_artifact(), idempotency_key="one-operation")
        )
    )
    contribution_thread.start()
    assert reserved.wait(timeout=1)
    clock.advance(31)

    takeover = []
    takeover_thread = Thread(target=lambda: takeover.append(competitor.ensure_active()))
    takeover_thread.start()
    takeover_thread.join(timeout=0.05)
    assert takeover_thread.is_alive()
    release.set()
    contribution_thread.join(timeout=2)
    takeover_thread.join(timeout=2)

    assert contribution[0].durability == "committed"
    assert takeover[0].writer_set_id == "deployment-b"
    receipts = list(sink.idempotency.iter_committed())
    assert len(receipts) == 1
    assert receipts[0].state == "committed"


def test_reset_preserves_the_active_lock_domain_until_it_finishes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "gkb"
    clock = _Clock()
    owner = _lease(root, "deployment-a", clock)
    competitor = _lease(root, "deployment-b", clock)
    FilesystemKnowledgeRepository(root, writer_access=owner.write_access)
    (root / "discard-me").write_text("fixture", encoding="utf-8")
    entered = Event()
    release = Event()

    class PausedCatalog:
        def reset_all_gkb_state(self) -> None:
            entered.set()
            assert release.wait(timeout=2)

    result = []
    reset_thread = Thread(
        target=lambda: result.append(
            reset_gkb(
                root,
                "unused",
                confirmation=CONFIRMATION,
                catalog=PausedCatalog(),  # type: ignore[arg-type]
                writer_access=owner.write_access,
            )
        )
    )
    reset_thread.start()
    assert entered.wait(timeout=1)
    assert (root / ".writer-set" / "lease.lock").exists()
    clock.advance(31)
    takeover = []
    takeover_thread = Thread(target=lambda: takeover.append(competitor.ensure_active()))
    takeover_thread.start()
    takeover_thread.join(timeout=0.05)
    assert takeover_thread.is_alive()
    release.set()
    reset_thread.join(timeout=2)
    takeover_thread.join(timeout=2)

    assert result[0].filesystem_entries_removed >= 1
    assert not (root / "discard-me").exists()
    assert (root / ".writer-set" / "lease.lock").exists()
    assert takeover[0].writer_set_id == "deployment-b"
