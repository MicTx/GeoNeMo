# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvcr.io/nvidia/nemo-platform/nmp-api:0.5.0@sha256:691d1b27eb5d31284c38c7bc9b736dd92cceb38ec53287265fefa98f7ea88864

# Docker-executor CI talks to the host daemon, so checkout-relative bind mounts
# are not reliably host-visible. Bake the reviewed, release-coupled Platform
# configuration and compatibility patch into the commit-addressed image.
COPY --chmod=0444 deploy/images/nemo-platform/nemo-platform.yaml /etc/geonemo/nemo-platform.yaml
COPY --chmod=0444 deploy/images/nemo-platform/nemo-platform-job-capabilities.json /etc/geonemo/platform-job-capabilities.json
COPY --chmod=0444 deploy/images/nemo-platform/sitecustomize.py /opt/geonemo-platform-patches/sitecustomize.py
COPY --chmod=0444 deploy/images/nemo-platform/management_guard.py /opt/geonemo-platform-patches/management_guard.py
COPY --chmod=0444 deploy/images/nemo-platform/gpu_policy.py /opt/geonemo-platform-patches/gpu_policy.py
COPY --chmod=0444 LICENSE NOTICE /usr/share/doc/geonemo-platform/
COPY --chmod=0444 tools/gpu_admission.py /opt/geonemo-platform-patches/gpu_admission.py
COPY --chmod=0444 deploy/images/nemo-platform/gpu_control.py /opt/geonemo-platform-patches/gpu_control.py
COPY --chmod=0555 deploy/images/nemo-platform/verify_registry_access.py /opt/geonemo-platform-patches/verify_registry_access.py
COPY --chmod=0444 deploy/images/nemo-platform/gpu_leases.py /opt/geonemo-platform-patches/gpu_leases.py
COPY --chmod=0555 deploy/images/nemo-platform/verify_agent_environment_compatibility.py /opt/geonemo-platform-patches/verify_agent_environment_compatibility.py
COPY --chmod=0444 deploy/images/nemo-platform/job_policy.py /opt/geonemo-platform-patches/job_policy.py
COPY --chmod=0444 deploy/images/nemo-platform/resource_snapshot.py /opt/geonemo-platform-patches/resource_snapshot.py
COPY --chmod=0444 deploy/images/nemo-platform/reconciliation_progress.py /opt/geonemo-platform-patches/reconciliation_progress.py
COPY --chmod=0555 deploy/images/nemo-platform/verify_jobs_compatibility.py /opt/geonemo-platform-patches/verify_jobs_compatibility.py

# Both native environment composition and the Jobs execution plane are coupled
# to the exact pinned Platform image and must fail closed if either contract moves.
RUN python /opt/geonemo-platform-patches/verify_agent_environment_compatibility.py

# The private image must not start a jobs controller against an unreviewed
# backend or mutable task image. The check also bakes a capability document;
# the capability document records whether native Agent invocation is available.
RUN PYTHONPATH=/opt/geonemo-platform-patches \
    python /opt/geonemo-platform-patches/verify_jobs_compatibility.py
