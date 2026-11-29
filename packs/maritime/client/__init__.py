# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's API area clients, on the toolkit client's transport (#99).

``vessel_detection`` calls the vessel-detection tool runs and ``ship`` the GKB's Ship
visualizations; ``ship`` also gives the Ship v4 extensions their own metadata budget
(entry point ``geonemo.client.gkb_extensions``). The old names
``geonemo.client.vessel_detection`` and ``geonemo.client.ship`` resolve to these modules for
one release.
"""
