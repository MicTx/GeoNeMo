# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional encoder acceptance command uses the deployed shared retrieval bridge."""

import asyncio
import copy
import hashlib
import struct
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from ci.smoke_retrieval_tools import REQUIRED_TOOLS, SmokeRequest, verify_session

SOURCE = {
    "authority": "catalog",
    "source_id": '["imagery","scene"]',
    "revision": "a" * 64,
    "media_type": "image/png",
    "metadata_json": "{}",
}
REQUEST = {
    "corpus_id": "smoke",
    "source": {
        "authority": "catalog",
        "collection": "imagery",
        "source_id": "scene",
    },
    "space_id": "space",
    "request_id": "one-submission",
}
ARTIFACT = {
    "artifact_id": "vector",
    "representation_id": "representation",
    "source": SOURCE,
    "recipe_id": "recipe",
    "space_id": "space",
    "locator": {},
    "dtype": "float32",
    "vector_digest": hashlib.sha256(struct.pack("<ff", 1.0, 2.0)).hexdigest(),
    "values": [1.0, 2.0],
}


class Session:
    def __init__(self, *, artifacts=True):
        self.calls = []
        self.tools = REQUIRED_TOOLS
        self.responses = {
            "retrieval_contracts": {
                "spaces": [
                    {
                        "id": "space",
                        "dimension": 2,
                        "dtype": "float32",
                        "preparation_id": "recipe",
                    }
                ]
            },
            "retrieval_resolve_source": {"source_key": "source", "source": SOURCE},
            "retrieval_create_corpus": {"id": "smoke"},
            "retrieval_submit": {"id": "job"},
            "retrieval_job": {
                "id": "job",
                "corpus_id": "smoke",
                "state": "queued",
                "stage": "persisted" if artifacts else "queued",
                "artifact_ids": ["vector"] if artifacts else [],
            },
            "retrieval_artifact": copy.deepcopy(ARTIFACT),
        }

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(name=name) for name in self.tools])

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return SimpleNamespace(isError=False, structuredContent=self.responses[name])


def run(session, **updates):
    return asyncio.run(verify_session(session, SmokeRequest.model_validate(REQUEST | updates)))


def test_encoder_smoke_uses_shared_job_and_original_without_old_tools_or_vector_output():
    session = Session()
    result = run(session)
    assert result["originals_verified"]
    assert result["stage"] == "persisted"  # This does not claim index readiness.
    assert result["artifacts"] == [
        {
            "artifact_id": "vector",
            "space_id": "space",
            "dimension": 2,
            "vector_digest": ARTIFACT["vector_digest"],
        }
    ]
    assert [name for name, _ in session.calls] == [
        "retrieval_contracts",
        "retrieval_resolve_source",
        "retrieval_create_corpus",
        "retrieval_submit",
        "retrieval_job",
        "retrieval_artifact",
        "retrieval_artifact",
    ]
    assert session.calls[3][1]["source_key"] == "source"
    assert session.calls[-1][1]["require_current"] is True


def test_pending_smoke_reads_once_and_resume_never_resubmits_or_recreates_corpus():
    pending = Session(artifacts=False)
    result = run(pending)
    assert result["originals_verified"] is False and result["artifacts"] == []
    assert sum(name == "retrieval_job" for name, _ in pending.calls) == 1
    resumed = Session()
    assert run(resumed, job_id=result["job_id"])["originals_verified"]
    assert {name for name, _ in resumed.calls}.isdisjoint(
        {"retrieval_submit", "retrieval_create_corpus"}
    )


@pytest.mark.parametrize("change", ["source", "dimension", "checksum", "job", "failed"])
def test_smoke_rejects_mismatched_original_or_job(change):
    session = Session()
    if change == "source":
        session.responses["retrieval_artifact"]["source"] = SOURCE | {"revision": "b" * 64}
    elif change == "dimension":
        session.responses["retrieval_artifact"]["values"] = [1.0]
    elif change == "checksum":
        session.responses["retrieval_artifact"]["vector_digest"] = "f" * 64
    elif change == "job":
        session.responses["retrieval_job"]["corpus_id"] = "other"
    else:
        session.responses["retrieval_job"]["state"] = "failed"
    with pytest.raises(ValueError):
        run(session)


def test_smoke_requires_role_approved_tools_and_rejects_provider_bindings():
    session = Session()
    session.tools = REQUIRED_TOOLS - {"retrieval_submit"}
    with pytest.raises(ValueError, match="scope"):
        run(session)
    assert not session.calls
    with pytest.raises(ValidationError):
        SmokeRequest.model_validate(REQUEST | {"execution_setup_id": "another-model"})
