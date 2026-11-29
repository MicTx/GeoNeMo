# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recoverable event intents at the canonical filesystem durability boundary.

A canonical write records an intent before the Markdown and marks it ready after. When
the writer marks an event ready, under the writer lease, it gives the event its project's
next sequence and writes the event into the project's feed (decision P91). The read-only
event feed serves each project's events by sequence.

Under ``<gkb_root>/.operations/knowledge-events/``:

- ``<ab>/<identity>.json``: an intent: the event, whether it is ready, the canonical URI
  and, once ready, its sequence.
- ``feeds/<project>/sequence.json``: the project's last sequence, the newest sequence
  that pruning dropped, and the intent whose sequence is being assigned, if any.
- ``feeds/<project>/events/<sequence>.json``: the feed's copy of a ready event, or a skip
  marker for a sequence whose event is gone.
- ``feeds/.backfilled``: written once all events from before sequences have one.

Under the project's sequence lock, the sequence file is written first, naming the intent
being assigned, then the intent and the feed entry, then the sequence file again without
it. A writer that stops part way leaves that note; the next assignment, ``recover`` and
GKB maintenance complete it, and ``recover`` fills any other hole. A reader returns
entries only while their sequences are contiguous, so it never steps past an event that
is still being written or was left half written.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from contextlib import contextmanager
from datetime import UTC, datetime

from .feed import RETENTION, CursorExpired, FeedPage, expired
from .models import Origin, SourceEvent, now, publication_origin

_PROJECT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# An intent's path under the events root, as the sequence file names it.
_INTENT = re.compile(r"^[0-9a-f]{2}/[0-9a-f]{64}\.json$")
_EPOCH = datetime.min.replace(tzinfo=UTC)


def _occurred(value) -> datetime:
    """When an intent's event happened; unreadable values sort first."""
    try:
        parsed = datetime.fromisoformat(str(value["event"]["occurred_at"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return _EPOCH
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class GkbEventSource:
    def __init__(self, repository):
        self.repository = repository
        self.root = repository.root / ".operations" / "knowledge-events"
        self.feeds = self.root / "feeds"

    @contextmanager
    def _locked(self, path):
        with self.repository._mutation_access():
            locks = self.repository.root / ".locks"
            locks.mkdir(exist_ok=True)
            stripe = hashlib.sha256(path.name.encode()).hexdigest()[:3]
            with (locks / ("event-" + stripe + ".lock")).open("a+b") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                yield

    @contextmanager
    def _sequence_lock(self, project):
        """Serialize sequence assignment and pruning of one project's feed."""
        with self.repository._mutation_access():
            locks = self.repository.root / ".locks"
            locks.mkdir(exist_ok=True)
            stripe = hashlib.sha256(("sequence\0" + project).encode()).hexdigest()[:3]
            with (locks / ("event-sequence-" + stripe + ".lock")).open("a+b") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                yield

    def _write(self, path, value):
        self.repository._atomic_write(path, json.dumps(value, sort_keys=True).encode())

    def _intents(self):
        """Intent files; feed files live deeper and are never matched."""
        return [path for path in self.root.glob("*/*.json") if len(path.parent.name) == 2]

    def _state_path(self, project):
        return self.feeds / project / "sequence.json"

    def _entry_path(self, project, sequence):
        return self.feeds / project / "events" / f"{sequence:020d}.json"

    def _state(self, project):
        try:
            value = json.loads(self._state_path(project).read_text())
        except FileNotFoundError:
            value = {}
        state = {
            "sequence": int(value.get("sequence", 0)),
            "pruned_through": int(value.get("pruned_through", 0)),
        }
        if isinstance(value.get("pending"), str):
            state["pending"] = value["pending"]
        return state

    def _entries(self, project):
        """The project's feed entries as (sequence, path), oldest first."""
        directory = self.feeds / project / "events"
        if not directory.is_dir():
            return []
        entries = []
        for path in directory.glob("*.json"):
            if path.stem.isdigit():
                entries.append((int(path.stem), path))
        return sorted(entries)

    def intent(self, artifact, canonical_path):
        project = str(artifact.metadata.get("project_id") or "default")
        identity = hashlib.sha256(
            json.dumps([project, artifact.artifact_id, artifact.content_hash]).encode()
        ).hexdigest()
        event = SourceEvent(
            id="gkb:" + identity,
            type="gkb.project.changed.v1",
            project_id=project,
            artifact_id=artifact.artifact_id,
            content_hash=artifact.content_hash,
            origin=(publication_origin.get() or Origin()).model_copy(deep=True),
        )
        path = self.root / identity[:2] / (identity + ".json")
        with self._locked(path):
            if not path.exists():
                self._write(
                    path,
                    {
                        "event": event.model_dump(mode="json"),
                        "ready": False,
                        "uri": canonical_path.as_uri(),
                        "acknowledged_at": None,
                    },
                )
        return path

    def ready(self, path):
        """Mark a committed event ready and give it its project's next sequence."""
        self.backfill()
        with self._locked(path):
            value = json.loads(path.read_text())
            if value.get("sequence") is None:
                self._assign(path, value)

    def _assign(self, path, value):
        """Sequence a ready event and add it to its project's feed; hold the intent's lock."""
        event = value["event"]
        project = str(event.get("project_id") or "")
        if not _PROJECT.fullmatch(project):
            raise ValueError("GKB event has an unsafe project identifier")
        with self._sequence_lock(project):
            self._complete(project)
            # Completing may have sequenced this very intent.
            assigned = json.loads(path.read_text()).get("sequence")
            if assigned is not None:
                value.update(ready=True, sequence=assigned)
                return assigned
            state = self._state(project)
            sequence = state["sequence"] + 1
            pending = path.relative_to(self.root).as_posix()
            self._write(
                self._state_path(project), {**state, "sequence": sequence, "pending": pending}
            )
            value.update(ready=True, sequence=sequence)
            self._write(path, value)
            self._write(self._entry_path(project, sequence), {"sequence": sequence, "event": event})
            self._write(self._state_path(project), {**state, "sequence": sequence})
        return sequence

    def _complete(self, project):
        """Finish the assignment a stopped writer left part done; hold the sequence lock.

        The sequence is already taken, so the noted intent gets it and its feed entry. If
        that intent is gone or unreadable, the sequence gets a skip marker instead, so the
        feed has no hole.
        """
        state = self._state(project)
        pending = state.pop("pending", None)
        if pending is None:
            return
        sequence = state["sequence"]
        if not self._entry_path(project, sequence).exists():
            value = None
            if _INTENT.fullmatch(pending):
                try:
                    value = json.loads((self.root / pending).read_text())
                except (OSError, ValueError):
                    value = None
            if value and value.get("sequence") in (None, sequence) and "event" in value:
                value.update(ready=True, sequence=sequence)
                self._write(self.root / pending, value)
                self._fill(project, sequence, value["event"])
            else:
                self._fill(project, sequence, None)
        self._write(self._state_path(project), state)

    def _fill(self, project, sequence, event):
        """Write a missing feed entry: the event, or a skip marker without one."""
        entry = {"sequence": sequence, "event": event} if event else {"sequence": sequence}
        if not event:
            entry["skipped"] = True
        self._write(self._entry_path(project, sequence), entry)

    def _repair(self, project, claimed):
        """Fill every hole in a project's feed; ``claimed`` maps sequences to intents."""
        with self._sequence_lock(project):
            self._complete(project)
            state = self._state(project)
            present = {sequence for sequence, _ in self._entries(project)}
            filled = 0
            for sequence in range(state["pruned_through"] + 1, state["sequence"] + 1):
                if sequence in present:
                    continue
                event = None
                path = claimed.get(sequence)
                if path is not None:
                    try:
                        value = json.loads(path.read_text())
                    except (OSError, ValueError):
                        value = {}
                    if value.get("sequence") == sequence:
                        event = value.get("event")
                self._fill(project, sequence, event)
                filled += 1
        return filled

    def _verified(self, value):
        """Whether an intent's canonical artifact was committed with the event's identity."""
        try:
            event = SourceEvent.model_validate(value["event"])
            artifact = self.repository.get_uri(value["uri"]) or self.repository.get(
                event.artifact_id
            )
        except Exception:  # noqa: BLE001 - an unreadable intent is never admitted
            return False
        return bool(
            artifact is not None
            and artifact.artifact_id == event.artifact_id
            and artifact.content_hash == event.content_hash
            and str(artifact.metadata.get("project_id") or "default") == event.project_id
        )

    def recover(self, *, now=None, verify=True):
        """Sequence every recent event that is ready, or committed, and has no sequence.

        This covers a writer that crashed between the canonical write and marking the
        event ready, and events from before sequences. Events go in creation order.
        Intents older than the retention are left for pruning. With ``verify`` false, only
        events already marked ready are sequenced, and no canonical artifact is read.
        """
        cutoff = (now or _now()) - RETENTION
        candidates = []
        claimed = {}
        for path in self._intents():
            try:
                value = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            sequence = value.get("sequence")
            if sequence is not None:
                project = str((value.get("event") or {}).get("project_id") or "")
                claimed.setdefault(project, {})[sequence] = path
                continue
            if _occurred(value) < cutoff:
                continue
            candidates.append((_occurred(value), path.name, path))
        # Holes first, so the events sequenced below come after every repaired one.
        if self.feeds.is_dir():
            for state_path in sorted(self.feeds.glob("*/sequence.json")):
                project = state_path.parent.name
                if _PROJECT.fullmatch(project):
                    self._repair(project, claimed.get(project, {}))
        assigned = 0
        for _, _, path in sorted(candidates):
            with self._locked(path):
                try:
                    value = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if value.get("sequence") is not None:
                    continue
                if not value.get("ready") and not (verify and self._verified(value)):
                    continue
                try:
                    self._assign(path, value)
                except ValueError:
                    continue
                assigned += 1
        return assigned

    def backfill(self):
        """Once per GKB root: sequence the events written before sequences existed.

        Runs under the writer lease, before the first new event is sequenced, so the older
        events keep their creation order ahead of new ones. It takes only events already
        marked ready, so it reads no canonical artifact and never races a commit in flight;
        GKB maintenance recovers committed events that a crash left unready.
        """
        marker = self.feeds / ".backfilled"
        if marker.exists() or not self.root.is_dir():
            return False
        with self.repository._mutation_access():
            if marker.exists():
                return False
            self.recover(verify=False)
            self.repository._atomic_write(marker, b"events before sequences are sequenced\n")
        return True

    def read(self, project, *, after=0, limit=100):
        """The project's events after ``after``, by sequence (the feed's read)."""
        state = self._state(project)
        latest = state["sequence"]
        entries = [entry for entry in self._entries(project) if entry[0] <= latest]
        earliest = entries[0][0] if entries else None
        if expired(after, latest=latest, pruned_through=state["pruned_through"]):
            raise CursorExpired(latest, earliest)
        items = []
        expected = after + 1
        for sequence, path in entries:
            if sequence <= after:
                continue
            # Stop at a hole: an assignment still in progress, or one a stopped writer left
            # for ``recover`` to complete. Skipping it would pass its event for good.
            if sequence != expected:
                break
            try:
                value = json.loads(path.read_text())
            except FileNotFoundError:
                break  # pruned meanwhile; the watermark check below reports it
            expected += 1
            if value.get("skipped"):
                continue
            items.append({**value["event"], "sequence": sequence})
            if len(items) >= limit:
                break
        # Pruning raises the watermark before it deletes entries; a prune that ran during
        # this read may have removed events this page skipped.
        if after < self._state(project)["pruned_through"]:
            raise CursorExpired(latest, earliest)
        return FeedPage(items, latest, earliest)

    def prune(self, *, now=None, budget=10_000):
        """Drop events older than the retention; at most ``budget`` files per call.

        Each project's feed loses its oldest entries in sequence order, so it never has a
        hole a reader could skip without noticing. The watermark is raised first.
        """
        cutoff = (now or _now()) - RETENTION
        removed = 0
        projects = []
        if self.feeds.is_dir():
            projects = sorted(path for path in self.feeds.iterdir() if path.is_dir())
        for directory in projects:
            project = directory.name
            if not _PROJECT.fullmatch(project):
                continue
            aged = []
            for sequence, path in self._entries(project):
                if removed + len(aged) >= budget:
                    break
                try:
                    value = json.loads(path.read_text())
                except FileNotFoundError:
                    continue
                except ValueError:
                    value = {}
                if _age(value, path) >= cutoff:
                    break
                aged.append((sequence, path))
            if not aged:
                continue
            with self._sequence_lock(project):
                state = self._state(project)
                through = max(state["pruned_through"], aged[-1][0])
                self._write(self._state_path(project), {**state, "pruned_through": through})
            with self.repository._mutation_access():
                for _, path in aged:
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        continue
                    removed += 1
                self.repository._fsync_directory(directory / "events")
        for path in self._intents():
            if removed >= budget:
                break
            with self._locked(path):
                try:
                    value = json.loads(path.read_text())
                except FileNotFoundError:
                    continue
                except ValueError:
                    value = {}
                if _age(value, path) >= cutoff:
                    continue
                sequence = value.get("sequence")
                project = str((value.get("event") or {}).get("project_id") or "")
                if (
                    sequence is not None
                    and _PROJECT.fullmatch(project)
                    and sequence > self._state(project)["pruned_through"]
                ):
                    continue  # still in its project's feed
                path.unlink()
                self.repository._fsync_directory(path.parent)
                removed += 1
        return removed


def _now():
    return now()


def _age(value, path) -> datetime:
    """When an intent or entry's event happened, or when an unreadable file was written."""
    if value:
        return _occurred(value)
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    except OSError:
        return _EPOCH


__all__ = ["GkbEventSource"]
