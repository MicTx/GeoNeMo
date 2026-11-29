# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracing helpers retained by migrated GKB operations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any


def set_span_attributes(span: Any, attributes: Mapping[str, Any]) -> None:
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


@contextmanager
def operation_span(
    tracer: Any,
    name: str,
    *,
    attributes: Mapping[str, Any] | None = None,
    success_outcome: str | None = "success",
) -> Iterator[Any]:
    with tracer.start_as_current_span(name) as span:
        set_span_attributes(span, attributes or {})
        try:
            yield span
        except Exception as exc:
            set_span_attributes(
                span,
                {
                    "geonemo.outcome": "error",
                    "error.type": type(exc).__name__,
                },
            )
            raise
        else:
            if success_outcome is not None:
                set_span_attributes(span, {"geonemo.outcome": success_outcome})
