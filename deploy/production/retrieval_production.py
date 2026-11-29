# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed additive retrieval activation; no host operations or credential loading."""

import os

CONFIG_PATH = "/var/lib/geonemo/state/retrieval/production.json"
OBSERVER_ROLES = {"agent-controller", "agent-monitor", "health-monitor"}


def protected_rollout():
    """Require this project's protected main under the supervisor lease."""
    return (
        os.environ.get("CI_PROJECT_ID") == "629224"
        and os.environ.get("CI_COMMIT_BRANCH") == os.environ.get("CI_DEFAULT_BRANCH") == "main"
        and os.environ.get("CI_COMMIT_REF_PROTECTED") == "true"
        and os.environ.get("GEONEMO_DEPLOYMENT_LOCKED") == "1"
    )


def activation_changes(role, old, proposed, *, roles):
    """Admit only the reviewed initial retrieval config on existing private storage."""
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    approved = (
        os.environ.get("GEONEMO_RETRIEVAL_ACTIVATION_APPROVED") == "1" and protected_rollout()
    )
    if approved and role in roles and not old.get(key) and proposed.get(key) == CONFIG_PATH:
        return {key}
    return set()


def observer_changes(role, old, proposed):
    """Remove only the unused reviewed file from existing observer/controller roles."""
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    if (
        protected_rollout()
        and role in OBSERVER_ROLES
        and old.get(key) == CONFIG_PATH
        and proposed.get(key, "") == ""
    ):
        return {key}
    return set()


def shared_cutover_approved():
    return (
        protected_rollout() and os.environ.get("GEONEMO_SHARED_RETRIEVAL_CUTOVER_APPROVED") == "1"
    )


def worker_requirement_changes(role, old, proposed, *, roles):
    """Activate required shared retrieval only under the reviewed protected cutover."""
    if role not in roles or not shared_cutover_approved():
        return set()
    allowed = set()
    key = "GEONEMO_RETRIEVAL_WORKER_REQUIRED"
    if old.get(key, "0") == "0" and proposed.get(key) == "1":
        allowed.add(key)
    return allowed


if __name__ == "__main__":
    print(CONFIG_PATH)
