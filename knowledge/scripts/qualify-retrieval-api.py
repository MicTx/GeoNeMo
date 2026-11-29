#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate an explicit labelled query set through the public Services SDK.

Default operation is an offline preflight. --run enables bounded API reads/searches.
Concurrency, repeated queries and excluded warmup are explicit opt-ins. Tokens
come only from getpass or an owned mode-0600 regular file.
Output contains aggregate metrics and input hashes, never queries, labels or URLs.

Query-set JSON requires kind (synthetic/scientific), corpus_id, profile_id,
expected_manifest_id, expected_membership_revision, expected_source_watermark,
expected_coverage and queries. Coverage supplies source_count, eligible_sources,
missing_source_spaces=0 and searchable_vectors. Each query supplies request,
expected_artifacts and expected_sources. Request contains the public SDK queries
map, optional filters/execution_setup_id/snapshot_id; source labels contain
authority and source_id. At least one label list per query must be nonempty.
Scientific input requires the user's --min-recall-at-k target. k counts result
items; recalls are macro averages over labelled queries. Latencies include the
complete SDK request, including any explicit query encoding.
Percentiles use nearest rank. Requests/s counts validated successful searches
over first measured search start through last response, including dispatch gaps
and failed requests, excluding corpus pin reads and explicit warmup. Repeats do
not create additional independent scientific labels; no retries are performed.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import ipaddress
import json
import math
import os
import ssl
import stat
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from geonemo.client import GeoNeMoClient, validate_project_id
from geonemo.client.retrieval import RetrievalSearch

MAX_BYTES = 8 * 1024 * 1024
MAX_QUERIES = 256
COVERAGE_FIELDS = {
    "source_count",
    "eligible_sources",
    "missing_source_spaces",
    "searchable_vectors",
}


class QualificationError(ValueError):
    """A stable diagnostic code safe to include in an aggregate report."""


@dataclass(frozen=True)
class LabelledQuery:
    request: RetrievalSearch
    artifacts: frozenset[str]
    sources: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class QuerySet:
    kind: str
    sha256: str
    corpus_id: str
    profile_id: str
    manifest_id: str
    membership_revision: int
    source_watermark: str | None
    coverage: dict[str, int]
    queries: tuple[LabelledQuery, ...]


def _text(value, *, maximum=4096):
    if not isinstance(value, str) or not value or len(value.encode()) > maximum:
        raise QualificationError("invalid_label_contract")
    return value


def _integer(value):
    if type(value) is not int or value < 0:
        raise QualificationError("invalid_inventory_pin")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise QualificationError("duplicate_json_key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise QualificationError("non_finite_json_number")


def load_queryset(path: Path, *, k: int, min_recall: float | None) -> QuerySet:
    """Validate bounded explicit labels without opening a connection or token."""
    if not 1 <= k <= 240:
        raise QualificationError("invalid_k")
    if min_recall is not None and (not math.isfinite(min_recall) or not 0 <= min_recall <= 1):
        raise QualificationError("invalid_recall_target")
    if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > MAX_BYTES:
        raise QualificationError("queryset_exceeds_file_budget")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise QualificationError("queryset_exceeds_file_budget")
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        required = {
            "kind",
            "corpus_id",
            "profile_id",
            "expected_manifest_id",
            "expected_membership_revision",
            "expected_source_watermark",
            "expected_coverage",
            "queries",
        }
        if not isinstance(value, dict) or set(value) != required:
            raise QualificationError("invalid_queryset_contract")
        if value["kind"] not in {"synthetic", "scientific"}:
            raise QualificationError("invalid_evaluation_kind")
        if value["kind"] == "scientific" and min_recall is None:
            raise QualificationError("scientific_recall_target_required")
        coverage = value["expected_coverage"]
        if not isinstance(coverage, dict) or set(coverage) != COVERAGE_FIELDS:
            raise QualificationError("invalid_coverage_pin")
        coverage = {key: _integer(item) for key, item in coverage.items()}
        if (
            coverage["missing_source_spaces"] != 0
            or not coverage["source_count"]
            or not coverage["searchable_vectors"]
            or coverage["eligible_sources"] != coverage["source_count"]
        ):
            raise QualificationError("complete_coverage_pin_required")
        watermark = value["expected_source_watermark"]
        if watermark is not None:
            _text(watermark)
        manifest = _text(value["expected_manifest_id"], maximum=128)
        revision = _integer(value["expected_membership_revision"])
        rows = value["queries"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_QUERIES:
            raise QualificationError("query_count_exceeds_budget")
        queries = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "request",
                "expected_artifacts",
                "expected_sources",
            }:
                raise QualificationError("invalid_query_labels")
            if not isinstance(row["request"], dict) or not set(row["request"]) <= {
                "queries",
                "filters",
                "execution_setup_id",
                "snapshot_id",
            }:
                raise QualificationError("invalid_public_request")
            artifacts, sources = row["expected_artifacts"], row["expected_sources"]
            if (
                not isinstance(artifacts, list)
                or not isinstance(sources, list)
                or max(len(artifacts), len(sources)) > 256
            ):
                raise QualificationError("label_count_exceeds_budget")
            artifact_labels = frozenset(_text(item, maximum=128) for item in artifacts)
            source_labels = []
            for item in sources:
                if not isinstance(item, dict) or set(item) != {"authority", "source_id"}:
                    raise QualificationError("invalid_source_label")
                source_labels.append(
                    (_text(item["authority"], maximum=128), _text(item["source_id"]))
                )
            source_labels = frozenset(source_labels)
            if (
                len(artifact_labels) != len(artifacts)
                or len(source_labels) != len(sources)
                or not (artifact_labels or source_labels)
            ):
                raise QualificationError("unique_nonempty_labels_required")
            request = RetrievalSearch(
                corpus_id=value["corpus_id"],
                profile_id=value["profile_id"],
                limit=k,
                require_current=True,
                **row["request"],
            )
            queries.append(LabelledQuery(request, artifact_labels, source_labels))
        return QuerySet(
            value["kind"],
            hashlib.sha256(raw).hexdigest(),
            queries[0].request.corpus_id,
            queries[0].request.profile_id,
            manifest,
            revision,
            watermark,
            coverage,
            tuple(queries),
        )
    except QualificationError:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise QualificationError("invalid_queryset_contract") from None


def validate_endpoint(value: str):
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError
        if parsed.scheme == "http" and parsed.hostname != "localhost":
            if not ipaddress.ip_address(parsed.hostname).is_loopback:
                raise ValueError
    except ValueError:
        raise QualificationError("https_or_loopback_endpoint_required") from None
    return value.rstrip("/")


def read_token(path: Path | None):
    if path is None:
        if not sys.stdin.isatty():
            raise QualificationError("interactive_prompt_or_token_file_required")
        token = getpass.getpass("Services access token: ")
    else:
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_size > 8192
                ):
                    raise QualificationError("owned_mode_0600_token_file_required")
                token = stream.read(8193).decode("utf-8").strip()
        except (OSError, UnicodeError):
            raise QualificationError("owned_mode_0600_token_file_required") from None
    if not token or len(token.encode()) > 8192 or any(char.isspace() for char in token):
        raise QualificationError("invalid_access_token")
    return token


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _mean(values):
    return sum(values) / len(values) if values else None


def _corpus_matches(corpus, queries):
    return (
        corpus.id == queries.corpus_id
        and corpus.manifest_id == queries.manifest_id
        and corpus.revision == queries.membership_revision
        and corpus.source_watermark == queries.source_watermark
        and corpus.counts.get("sources") == queries.coverage["source_count"]
    )


def _check_result(result, row, queries):
    if (
        result.manifest_id != queries.manifest_id
        or result.profile_id != queries.profile_id
        or result.membership_revision != queries.membership_revision
        or result.source_watermark != queries.source_watermark
    ):
        raise QualificationError("serving_pin_changed")
    if result.partial or result.coverage != queries.coverage:
        raise QualificationError("complete_coverage_changed")
    if result.snapshot_id != row.request.snapshot_id or result.historical:
        raise QualificationError("snapshot_contract_changed")
    if len(result.items) > row.request.limit or len({item.id for item in result.items}) != len(
        result.items
    ):
        raise QualificationError("result_budget_or_identity_changed")
    top = result.items[: row.request.limit]
    found_artifacts = {match.artifact_id for item in top for match in item.matches}
    found_sources = {
        (match.source.authority, match.source.source_id) for item in top for match in item.matches
    }
    return (
        len(found_artifacts & row.artifacts) / len(row.artifacts) if row.artifacts else None,
        len(found_sources & row.sources) / len(row.sources) if row.sources else None,
    )


def _sample(api, row, queries, clock):
    started = clock()
    finished = started
    try:
        try:
            result = api.search(row.request)
        finally:
            finished = clock()
        elapsed = (finished - started) * 1000
        if not math.isfinite(elapsed) or elapsed < 0:
            raise QualificationError("invalid_latency_sample")
        artifacts, sources = _check_result(result, row, queries)
        return started, finished, artifacts, sources, None
    except QualificationError as error:
        return started, finished, None, None, str(error)
    except Exception:
        # Never export SDK/network/provider endpoints, headers or response bodies.
        return started, finished, None, None, "public_sdk_request_failed"


def _samples(api, queries, *, count, concurrency, clock):
    """Bound in-flight work; stop dispatch on failure and drain admitted requests."""
    rows = queries.queries
    if concurrency == 1:
        for number in range(count):
            sample = _sample(api, rows[number % len(rows)], queries, clock)
            yield sample
            if sample[-1]:
                break
        return
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending, dispatched, failed = {}, 0, False
        while pending or (dispatched < count and not failed):
            while not failed and len(pending) < concurrency and dispatched < count:
                future = pool.submit(_sample, api, rows[dispatched % len(rows)], queries, clock)
                pending[future] = dispatched
                dispatched += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Inspect the whole completed batch before admitting any more work.
            completed = [future.result() for future in sorted(done, key=pending.__getitem__)]
            failed = failed or any(sample[-1] for sample in completed)
            for future in done:
                del pending[future]
            yield from completed


def validate_workload(queries, *, concurrency, repeat, warmup):
    if (
        type(concurrency) is not int
        or not 1 <= concurrency <= 8
        or type(repeat) is not int
        or not 1 <= repeat <= 100
        or type(warmup) is not int
        or not 0 <= warmup <= 100
        or len(queries.queries) * repeat + warmup > 10000
    ):
        raise QualificationError("invalid_workload_budget")


def evaluate(
    api,
    queries: QuerySet,
    *,
    min_recall=None,
    max_p95_ms=None,
    concurrency=1,
    repeat=1,
    warmup=0,
    clock=time.perf_counter,
):
    """Use public SDK methods with fixed pins and bounded, explicit workload options."""
    validate_workload(queries, concurrency=concurrency, repeat=repeat, warmup=warmup)
    planned = len(queries.queries) * repeat
    report = {
        "status": "measured",
        "kind": queries.kind,
        "queryset_sha256": queries.sha256,
        "manifest_sha256": hashlib.sha256(queries.manifest_id.encode()).hexdigest(),
        "k": queries.queries[0].request.limit,
        "unique_queries": len(queries.queries),
        "repeat": repeat,
        "concurrency": concurrency,
        "warmup_requested": warmup,
        "warmup_completed": 0,
        "planned_queries": planned,
        "completed_queries": 0,
        "failed_queries": 0,
        "coverage": queries.coverage,
        "failure": None,
        "min_recall_target": min_recall,
        "max_p95_ms_target": max_p95_ms,
        "scope": "User-labelled evaluation; labels are not independently verified.",
        "aggregation": "macro average over labelled requests; k counts result items",
        "percentile_method": "nearest_rank",
        "latency_scope": "complete SDK search through response parsing; excludes result validation",
        "throughput_scope": (
            f"concurrency={concurrency}; validated successful searches / first search start to "
            "last search response, including dispatch gaps and failed requests; excludes "
            "corpus pin reads and explicit warmup; no retries; in-flight requests drain on failure"
        ),
    }
    artifacts, sources, latencies = [], [], []
    sequence_started = sequence_finished = None
    try:
        if not _corpus_matches(api.corpus(queries.corpus_id), queries):
            raise QualificationError("initial_inventory_pin_mismatch")
        for sample in _samples(api, queries, count=warmup, concurrency=1, clock=clock):
            if sample[-1]:
                raise QualificationError("warmup_" + sample[-1])
            report["warmup_completed"] += 1
        for started, finished, artifact_recall, source_recall, error in _samples(
            api,
            queries,
            count=planned,
            concurrency=concurrency,
            clock=clock,
        ):
            sequence_started = (
                started if sequence_started is None else min(sequence_started, started)
            )
            sequence_finished = (
                finished if sequence_finished is None else max(sequence_finished, finished)
            )
            if error:
                report["failed_queries"] += 1
                if report["failure"] is None:
                    report.update(status="failed", failure=error)
                continue
            if artifact_recall is not None:
                artifacts.append(artifact_recall)
            if source_recall is not None:
                sources.append(source_recall)
            latencies.append((finished - started) * 1000)
            report["completed_queries"] += 1
        if report["failure"] is None and not _corpus_matches(
            api.corpus(queries.corpus_id), queries
        ):
            raise QualificationError("final_inventory_pin_changed")
    except QualificationError as error:
        report.update(status="failed", failure=str(error))
    except Exception:
        report.update(status="failed", failure="public_sdk_request_failed")
    report["not_started_queries"] = planned - report["completed_queries"] - report["failed_queries"]
    report["serving_pins_and_full_coverage_stable"] = report["status"] != "failed"
    elapsed_seconds = sequence_finished - sequence_started if sequence_finished is not None else 0.0
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        report.update(status="failed", failure="invalid_latency_sample")
        report["serving_pins_and_full_coverage_stable"] = False
        elapsed_seconds = None
    throughput = report["completed_queries"] / elapsed_seconds if elapsed_seconds else None
    report.update(
        artifact_recall_at_k=_mean(artifacts),
        source_recall_at_k=_mean(sources),
        artifact_labelled_queries=len(artifacts),
        source_labelled_queries=len(sources),
        p50_ms=percentile(latencies, 0.5),
        p95_ms=percentile(latencies, 0.95),
        p99_ms=percentile(latencies, 0.99),
        min_ms=min(latencies, default=None),
        max_ms=max(latencies, default=None),
        elapsed_seconds=elapsed_seconds,
        successful_requests_per_second=throughput,
        sequential_successful_requests_per_second=throughput if concurrency == 1 else None,
    )
    if report["status"] != "failed":
        recalls = [
            value
            for value in (report["artifact_recall_at_k"], report["source_recall_at_k"])
            if value is not None
        ]
        passed = (min_recall is None or all(value >= min_recall for value in recalls)) and (
            max_p95_ms is None or report["p95_ms"] <= max_p95_ms
        )
        report["status"] = (
            ("passed_user_targets" if passed else "failed_user_targets")
            if (min_recall is not None or max_p95_ms is not None)
            else "measured_without_acceptance_target"
        )
    return report


def main(argv=None, *, client_factory=GeoNeMoClient):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queryset", required=True, type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--project", default="default")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--min-recall-at-k", type=float)
    parser.add_argument("--max-p95-ms", type=float)
    parser.add_argument("--timeout-seconds", type=float, default=30)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        endpoint = validate_endpoint(args.url)
        validate_project_id(args.project)
        queries = load_queryset(args.queryset, k=args.k, min_recall=args.min_recall_at_k)
        validate_workload(
            queries, concurrency=args.concurrency, repeat=args.repeat, warmup=args.warmup
        )
        if (
            not math.isfinite(args.timeout_seconds)
            or not 0 < args.timeout_seconds <= 300
            or (
                args.max_p95_ms is not None
                and (not math.isfinite(args.max_p95_ms) or args.max_p95_ms <= 0)
            )
        ):
            raise QualificationError("invalid_time_budget")
        context = ssl.create_default_context(cafile=str(args.ca_file) if args.ca_file else None)
        report = {
            "status": "preflight",
            "kind": queries.kind,
            "queryset_sha256": queries.sha256,
            "planned_queries": len(queries.queries) * args.repeat,
            "unique_queries": len(queries.queries),
            "concurrency": args.concurrency,
            "repeat": args.repeat,
            "warmup_requested": args.warmup,
            "k": args.k,
            "min_recall_target": args.min_recall_at_k,
            "max_p95_ms_target": args.max_p95_ms,
            "api_calls": 0,
        }
        if args.run:
            import httpx

            token = read_token(args.token_file)
            with httpx.Client(verify=context, follow_redirects=False, trust_env=False) as http:
                with client_factory(
                    endpoint,
                    project_id=args.project,
                    token=token,
                    timeout=args.timeout_seconds,
                    client=http,
                ) as sdk:
                    report = evaluate(
                        sdk.retrieval,
                        queries,
                        min_recall=args.min_recall_at_k,
                        max_p95_ms=args.max_p95_ms,
                        concurrency=args.concurrency,
                        repeat=args.repeat,
                        warmup=args.warmup,
                    )
    except QualificationError as error:
        report = {"status": "failed", "failure": str(error)}
    except Exception:
        report = {"status": "failed", "failure": "invalid_preflight_or_transport"}
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(encoded)
    print(encoded, end="")
    return 1 if report["status"].startswith("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
