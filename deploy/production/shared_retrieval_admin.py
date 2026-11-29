# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private host-local drain probes; never remote user operations or lease waivers.

production_gpu_controls.py and clay_production.py run this source inside the live API
container, which during a deploy is still the previous release. Its imports keep the old
geonemo_services names, which both releases have, until the alias is removed (P63).
"""


def owned_clay(store, request):
    if request.get("kind") == "external-vectors":
        return False
    grant = store.get("retrieval_execution", request.get("grant_id"))
    if (
        not grant
        or grant.get("owner_id") != request.get("owner_id")
        or (grant.get("space_id") != request.get("space_id"))
    ):
        raise RuntimeError("shared execution ownership cannot be verified")
    return grant.get("binding", {}).get("profile_id") == "clay-s2"


def shared_clay_jobs(settings, *, pause=False):
    import time

    import psycopg

    from geonemo_services.access.store import PostgresAccessStore
    from geonemo_services.embedding_retrieval.registry import PostgresRegistry

    with psycopg.connect(
        settings.resolve_tools_database_url(),
        connect_timeout=5,
        options="-c default_transaction_read_only=on -c statement_timeout=5000",
    ) as c:
        if c.execute("SELECT to_regclass('geonemo_retrieval.records')").fetchone()[0] is None:
            return 0
    registry = PostgresRegistry(settings.resolve_tools_database_url())
    grants = PostgresAccessStore(settings.resolve_agents_database_url())
    after, busy = "", 0
    while True:
        corpora = registry.corpora(after=after, limit=100)
        for corpus in corpora:
            corpus_id = corpus["id"]
            with registry.transaction(corpus_id) as tx:
                policy = tx.get(corpus_id, "maintenance", "policy")
                if (
                    pause
                    and policy
                    and not policy["paused"]
                    and any(
                        owned_clay(
                            grants,
                            {
                                "grant_id": branch["grant_id"],
                                "owner_id": policy["owner_id"],
                                "space_id": branch["space_id"],
                            },
                        )
                        for branch in policy["bindings"]
                    )
                ):
                    policy.update(paused=True, version=policy["version"] + 1)
                    tx.put(corpus_id, "maintenance", "policy", policy)
                    tx.put(corpus_id, "maintenance", "scan", {"phase": "idle", "next_scan_at": 0})
                    corpus["source_watermark"] = None
                    tx.put(corpus_id, "corpus", corpus_id, corpus)
            job_after = ""
            while True:
                with registry.transaction(corpus_id) as tx:
                    jobs = tx.page(corpus_id, "job", after=job_after, limit=256)
                    for key, job in jobs:
                        active_lease = job.get("lease_until", 0) > time.time()
                        if job["state"] not in {"queued", "running"} and not active_lease:
                            continue
                        if not owned_clay(grants, job["request"]):
                            continue
                        if pause and job["state"] in {"queued", "running"}:
                            # Fence checkpoints but retain the actual active lease
                            # until it expires; GPU admissions are checked separately.
                            job.update(
                                state="paused", error="POLICY_PAUSED", epoch=job["epoch"] + 1
                            )
                            tx.put(corpus_id, "job", key, job)
                        if active_lease or (not pause and job["state"] in {"queued", "running"}):
                            busy += 1
                if len(jobs) < 256:
                    break
                job_after = jobs[-1][0]
        if len(corpora) < 100:
            return busy
        after = corpora[-1]["id"]


def clay_inference_busy(settings):
    import time

    from geonemo_services.gpu_control import GpuControlClient

    snapshot = GpuControlClient(settings.agent_platform_endpoint).snapshot()
    if (
        snapshot.get("revision") != snapshot.get("applied_revision")
        or not 0 <= time.time() - snapshot.get("observed_at", 0) <= 45
        or not isinstance(snapshot.get("gpus"), list)
    ):
        raise RuntimeError("GPU admission authority is unavailable")
    busy = 0
    for gpu in snapshot["gpus"]:
        selected = gpu.get("uuid") == settings.clay_gpu_uuid
        for request in gpu.get("requests", []):
            if selected or request.get("metadata", {}).get("model") == "clay-v1.5":
                busy += 1
        if selected and any(owner.get("kind") == "unknown" for owner in gpu.get("owners", [])):
            busy += 1
    return busy
