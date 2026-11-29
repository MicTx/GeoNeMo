# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operational records, correlation context and time-range helpers.

Core status history and the monitoring store share these. They moved from
`telemetry/models.py` to core so core no longer imported monitoring, and from core to the
contracts so monitoring and the agent service no longer import core for them.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, TypeVar
from uuid import uuid4

from .telemetry_sanitization import (
    ATTRIBUTE_VALUE_LIMIT,
    sanitize_attributes,
    sanitize_multiline_text,
    sanitize_text,
    truncate_utf8,
)

MAX_QUERY_RANGE_DAYS = 90
MAX_QUERY_OFFSET = 1_000_000
MAX_PAGE_LIMIT = 500
_CONTEXT_FIELDS = frozenset(
    {
        "request_id",
        "project_id",
        "run_id",
        "session_id",
        "job_id",
        "service_id",
        "component",
        "operation",
        "runner",
        "model",
        "collection",
        "tool",
        "outcome",
        "error_id",
        "trace_id",
        "span_id",
    }
)
_context: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "geonemo_telemetry_context",
    default=None,
)
T = TypeVar("T")


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO 8601 string (``Z`` allowed) or datetime into UTC.

    Raises:
        ValueError: If the value has no UTC offset or is not a valid timestamp.
    """
    parsed = (
        datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    )
    if parsed.tzinfo is None:
        raise ValueError("telemetry timestamps must include a UTC offset")
    return parsed.astimezone(UTC)


def normalize_timestamp(value: str | datetime | None) -> str:
    """Return ``value`` as a UTC ISO 8601 string, or the current time when ``value`` is ``None``.

    Raises:
        ValueError: If ``value`` has no UTC offset.
    """
    return parse_utc(value).isoformat() if value is not None else utc_now()


def normalize_time_range(
    from_time: str | datetime | None,
    to_time: str | datetime | None,
    *,
    max_days: int = MAX_QUERY_RANGE_DAYS,
) -> tuple[str | None, str | None]:
    """Normalize an explicit UTC range and enforce the resource bound."""

    start = parse_utc(from_time) if from_time is not None else None
    end = parse_utc(to_time) if to_time is not None else None
    if start is not None and end is not None:
        if start > end:
            raise ValueError("'from_time' must not be later than 'to_time'")
        if end - start > timedelta(days=max(1, max_days)):
            raise ValueError(f"time range must not exceed {max(1, max_days)} days")
    return (
        start.isoformat() if start is not None else None,
        end.isoformat() if end is not None else None,
    )


def bounded_page(limit: int, offset: int) -> tuple[int, int]:
    """Clamp ``limit`` and ``offset`` to the allowed page limit and query offset.

    Returns:
        The ``(limit, offset)`` pair.
    """
    return max(1, min(int(limit), MAX_PAGE_LIMIT)), max(0, min(int(offset), MAX_QUERY_OFFSET))


def current_telemetry_context() -> dict[str, str]:
    """Return a copy of the correlation values set by the active ``telemetry_context`` scopes."""
    return dict(_context.get() or {})


@contextlib.contextmanager
def telemetry_context(**values: object) -> Iterator[None]:
    """Merge correlation values for one scope and restore its parent on exit."""

    unknown = set(values) - _CONTEXT_FIELDS
    if unknown:
        raise ValueError(f"Unknown telemetry context fields: {', '.join(sorted(unknown))}")
    normalized = {
        key: truncate_utf8(value, ATTRIBUTE_VALUE_LIMIT)
        for key, value in values.items()
        if value is not None and str(value)
    }
    token = _context.set({**(_context.get() or {}), **normalized})
    try:
        yield
    finally:
        _context.reset(token)


@dataclass(frozen=True)
class CapturedTelemetryContext:
    """A snapshot of the current context variables that can run a function later, such as in another
    thread.
    """

    _captured: contextvars.Context = field(repr=False, compare=False)

    def run(self, function: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        """Call ``function(*args, **kwargs)`` inside a copy of the captured context and return its
        result.
        """
        return self._captured.copy().run(function, *args, **kwargs)

    def wrap(self, function: Callable[..., T], /, *args: Any, **kwargs: Any) -> Callable[[], T]:
        """Return a no-argument callable that runs ``function(*args, **kwargs)`` in the captured
        context.
        """
        return lambda: self.run(function, *args, **kwargs)


def capture_telemetry_context() -> CapturedTelemetryContext:
    """Capture the current context variables, including the telemetry correlation values."""
    return CapturedTelemetryContext(contextvars.copy_context())


def copy_context_callable(
    function: Callable[..., T], /, *args: Any, **kwargs: Any
) -> Callable[[], T]:
    """Bind ``function`` and its arguments to the current context; the returned callable runs it
    there.
    """
    return capture_telemetry_context().wrap(function, *args, **kwargs)


def _active_trace_ids() -> tuple[str | None, str | None]:
    try:
        from opentelemetry import trace

        span_context = trace.get_current_span().get_span_context()
        if not span_context.is_valid:
            return None, None
        return f"{span_context.trace_id:032x}", f"{span_context.span_id:016x}"
    except Exception:  # noqa: BLE001 - OpenTelemetry is optional
        return None, None


def _nonnegative_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _nonnegative_int(value: Any) -> int | None:
    number = _nonnegative_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


class Severity(StrEnum):
    """Severity of an error record: ``warning``, ``error`` or ``critical``."""

    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ErrorRecord:
    """A redacted error with its causal chain and correlation IDs.

    Text fields are sanitized and truncated when the record is created.
    """

    id: str
    timestamp: str
    severity: str
    component: str
    operation: str
    exception_type: str
    message: str
    causal_chain: tuple[dict[str, str], ...] = ()
    stack_trace: str = ""
    project_id: str = "default"
    request_id: str | None = None
    run_id: str | None = None
    session_id: str | None = None
    service_id: str | None = None
    job_id: str | None = None
    trace_id: str | None = None
    span_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", truncate_utf8(self.id or f"err_{uuid4().hex}", 128))
        object.__setattr__(self, "timestamp", normalize_timestamp(self.timestamp))
        if self.severity not in {item.value for item in Severity}:
            raise ValueError("error severity must be warning, error, or critical")
        for name, limit, fallback in (
            ("component", 128, "unknown"),
            ("operation", 256, "unknown"),
            ("exception_type", 256, "Exception"),
        ):
            object.__setattr__(self, name, truncate_utf8(getattr(self, name) or fallback, limit))
        object.__setattr__(self, "message", sanitize_text(self.message))
        chain: list[dict[str, str]] = []
        for item in tuple(self.causal_chain)[:16]:
            if not isinstance(item, Mapping):
                continue
            chain.append(
                {
                    "exception_type": sanitize_text(
                        item.get("exception_type", "Exception"), limit=256
                    ),
                    "module": sanitize_text(item.get("module", ""), limit=256),
                    "message": sanitize_text(item.get("message", "")),
                }
            )
        object.__setattr__(self, "causal_chain", tuple(chain))
        object.__setattr__(self, "stack_trace", sanitize_multiline_text(self.stack_trace))
        object.__setattr__(
            self,
            "project_id",
            truncate_utf8(self.project_id or "default", 128),
        )
        for name in (
            "request_id",
            "run_id",
            "session_id",
            "service_id",
            "job_id",
            "trace_id",
            "span_id",
        ):
            value = getattr(self, name)
            object.__setattr__(
                self,
                name,
                truncate_utf8(value, ATTRIBUTE_VALUE_LIMIT) if value else None,
            )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> ErrorRecord:
        """Build a record from a mapping, filling missing fields with defaults (new ID, current
        time,
        severity ``error``).
        """
        values = dict(payload)
        values.setdefault("id", f"err_{uuid4().hex}")
        values.setdefault("timestamp", utc_now())
        values.setdefault("severity", Severity.ERROR.value)
        values.setdefault("component", "unknown")
        values.setdefault("operation", "unknown")
        values.setdefault("exception_type", "Exception")
        values.setdefault("message", "")
        values["causal_chain"] = tuple(values.get("causal_chain") or ())
        values.setdefault("stack_trace", "")
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in allowed})

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        component: str,
        operation: str,
        severity: Severity = Severity.ERROR,
        **correlation: str | None,
    ) -> ErrorRecord:
        """Build a record from an exception and its ``__cause__``/``__context__`` chain.

        Args:
            exc: The exception.
            component: Component that raised it.
            operation: Operation that failed.
            severity: Record severity.
            **correlation: Correlation IDs (``project_id``, ``request_id``, ``run_id``,
            ``session_id``, ``service_id``, ``job_id``, ``trace_id``, ``span_id``). Missing ones
            come from ``telemetry_context`` and the active trace.

        Returns:
            The new record.
        """
        context = current_telemetry_context()
        trace_id, span_id = _active_trace_ids()
        chain: list[dict[str, str]] = []
        current: BaseException | None = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            chain.append(
                {
                    "exception_type": type(current).__name__,
                    "module": type(current).__module__,
                    "message": str(current),
                }
            )
            if current.__cause__ is not None:
                current = current.__cause__
            elif current.__suppress_context__:
                current = None
            else:
                current = current.__context__
        correlated = {
            name: correlation.get(name) or context.get(name)
            for name in (
                "project_id",
                "request_id",
                "run_id",
                "session_id",
                "service_id",
                "job_id",
            )
        }
        return cls(
            id=f"err_{uuid4().hex}",
            timestamp=utc_now(),
            severity=severity.value,
            component=component,
            operation=operation,
            exception_type=type(exc).__name__,
            message=str(exc),
            causal_chain=tuple(chain),
            stack_trace="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            trace_id=correlation.get("trace_id") or context.get("trace_id") or trace_id,
            span_id=correlation.get("span_id") or context.get("span_id") or span_id,
            **correlated,
        )

    def to_dict(self, *, detail: bool = True) -> dict[str, Any]:
        """Return the record as a dict; with ``detail=False`` the causal chain and stack trace are
        left
        out.
        """
        result = asdict(self)
        if not detail:
            result.pop("causal_chain")
            result.pop("stack_trace")
        return result


@dataclass(frozen=True)
class OperationalEvent:
    """A redacted operational event: what happened in which service, component and operation, with
    its
    outcome and correlation IDs.
    """

    id: str
    timestamp: str
    event_type: str
    severity: str
    service_id: str
    component: str
    operation: str
    outcome: str
    message: str
    project_id: str = "default"
    request_id: str | None = None
    run_id: str | None = None
    session_id: str | None = None
    job_id: str | None = None
    error_id: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    duration_ms: float | None = None
    retry_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, limit, fallback in (
            ("id", 128, f"evt_{uuid4().hex}"),
            ("event_type", 128, "unknown"),
            ("severity", 32, "info"),
            ("service_id", 128, "geonemo-services"),
            ("component", 128, "unknown"),
            ("operation", 256, "unknown"),
            ("outcome", 64, "unknown"),
        ):
            object.__setattr__(self, name, truncate_utf8(getattr(self, name) or fallback, limit))
        object.__setattr__(self, "timestamp", normalize_timestamp(self.timestamp))
        object.__setattr__(self, "message", sanitize_text(self.message))
        object.__setattr__(
            self,
            "project_id",
            truncate_utf8(self.project_id or "default", 128),
        )
        for name in (
            "request_id",
            "run_id",
            "session_id",
            "job_id",
            "error_id",
            "trace_id",
            "span_id",
        ):
            value = getattr(self, name)
            object.__setattr__(
                self,
                name,
                truncate_utf8(value, ATTRIBUTE_VALUE_LIMIT) if value else None,
            )
        object.__setattr__(self, "duration_ms", _nonnegative_float(self.duration_ms))
        for name in ("retry_count", "input_tokens", "output_tokens"):
            object.__setattr__(self, name, _nonnegative_int(getattr(self, name)))
        object.__setattr__(self, "cost_usd", _nonnegative_float(self.cost_usd))
        object.__setattr__(self, "attributes", sanitize_attributes(self.attributes))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> OperationalEvent:
        """Build an event from a mapping, filling missing fields with defaults (new ID, current
        time,
        severity ``info``).
        """
        values = dict(payload)
        values.setdefault("id", f"evt_{uuid4().hex}")
        values.setdefault("timestamp", utc_now())
        values.setdefault("event_type", "unknown")
        values.setdefault("severity", "info")
        values.setdefault("service_id", "geonemo-services")
        values.setdefault("component", "unknown")
        values.setdefault("operation", "unknown")
        values.setdefault("outcome", "unknown")
        values.setdefault("message", "")
        values.setdefault("attributes", {})
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in allowed})

    @classmethod
    def create(
        cls,
        *,
        event_type: str,
        severity: str,
        service_id: str,
        component: str,
        operation: str,
        outcome: str,
        message: str,
        timestamp: str | datetime | None = None,
        attributes: Mapping[str, Any] | None = None,
        **values: Any,
    ) -> OperationalEvent:
        """Build an event, taking missing correlation IDs from ``telemetry_context`` and the active
        trace.

        Args:
            event_type: Kind of event.
            severity: Event severity.
            service_id: Service that produced the event.
            component: Component that produced it.
            operation: Operation it belongs to.
            outcome: Result of the operation.
            message: Human-readable message.
            timestamp: Event time; defaults to now.
            attributes: Extra attributes, sanitized and size-bounded.
            **values: Correlation IDs and metrics such as ``request_id``, ``run_id``,
            ``duration_ms`` or ``input_tokens``.

        Returns:
            The new event.
        """
        context = current_telemetry_context()
        trace_id, span_id = _active_trace_ids()
        correlated = {
            key: values.get(key) or context.get(key)
            for key in (
                "project_id",
                "request_id",
                "run_id",
                "session_id",
                "job_id",
                "error_id",
            )
        }
        return cls(
            id=f"evt_{uuid4().hex}",
            timestamp=normalize_timestamp(timestamp),
            event_type=event_type,
            severity=severity,
            service_id=service_id or context.get("service_id") or "geonemo-services",
            component=component or context.get("component") or "unknown",
            operation=operation or context.get("operation") or "unknown",
            outcome=outcome or context.get("outcome") or "unknown",
            message=message,
            trace_id=values.get("trace_id") or context.get("trace_id") or trace_id,
            span_id=values.get("span_id") or context.get("span_id") or span_id,
            duration_ms=values.get("duration_ms"),
            retry_count=values.get("retry_count"),
            input_tokens=values.get("input_tokens"),
            output_tokens=values.get("output_tokens"),
            cost_usd=values.get("cost_usd"),
            attributes=dict(attributes or {}),
            **correlated,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the event as a dict."""
        return asdict(self)
