# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Errors shared by every part that keeps durable state."""


class ConflictError(RuntimeError):
    """A request conflicts with existing durable state or with the caller's authority.

    APIs answer it with 409. Parts may subclass it, as the agent store does.
    """


class RecordNotFoundError(RuntimeError):
    """A durable record does not exist. Parts may subclass it, as the agent store does."""
