#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
test "$(cat skills.commit)" = "$GEONEMO_SKILLS_COMMIT"
mkdir -p .build/skills-source .build/releases .build/package .build/exports
# Every agent root's catalog is validated; definitions are listed in agent-key order.
python ci/validate_agent_catalog.py --paths > .build/agent-paths.txt
test -s .build/agent-paths.txt
while IFS= read -r config; do
  agent_dir=${config%/agent.yaml}
  key=$(basename "$agent_dir")
  python -m geonemo_agents.native validate "$agent_dir"
  python ci/materialize_release_bundle.py \
    --agent-dir "$agent_dir" \
    --source-revision "$CI_COMMIT_SHA" \
    --skills-root .build/skills-source \
    --services-client-wheel .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl \
    --output-root ".build/releases/$key"
  python -m geonemo_agents.native export ".build/releases/$key" ".build/exports/$key-runtime.tar.gz"
  python ci/render_package_context.py \
    --release-root ".build/releases/$key" \
    --output-root ".build/package/$key"
  python -m geonemo_agents.native export "$agent_dir" ".build/exports/$key.tar.gz" \
    --skills-root .build/skills-source
done < .build/agent-paths.txt
test -z "$(grep -RIlE 'https?://|sk-[A-Za-z0-9]' .build/releases/*/agent.yaml || true)"
test -z "$(find .build/releases -name geonemo-scope.json -print -quit)"

python -m ci.publish_releases prepare
