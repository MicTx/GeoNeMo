# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's API area clients, on the toolkit client's transport (#99).

``agent_execution`` (durable tasks), ``agent_scope`` (deployment scopes), ``inference``
(inference connections and agents, with the ``geonemo`` CLI's connection commands) and
``event_wakes`` (wake policies). The old names ``geonemo.client.<module>`` resolve to these
modules for one release.
"""
