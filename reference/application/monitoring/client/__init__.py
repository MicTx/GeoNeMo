# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's API area clients, on the toolkit client's transport (#99).

``telemetry`` reads and writes telemetry, ``telemetry_fakes`` is its in-memory fake and
``agent_traces`` reads run traces. The old names ``geonemo.client.<module>`` resolve to
these modules for one release.
"""
