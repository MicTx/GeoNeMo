# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What PostgreSQL recovery may drop when it rolls back a GKB restore.

This lives outside gkb/catalog.py on purpose: the live rollout fingerprints that module's
constants and migration functions, so adding a constant there would read as a schema change.
"""

from .catalog import GKB_TABLES, RETIRED_GKB_TABLES

# The GKB owns these public-schema tables rather than a schema of its own.
RECOVERY_TABLES = ("gkb_schema_migrations", *GKB_TABLES, *RETIRED_GKB_TABLES)
