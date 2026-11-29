# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the locked Platform compatibility and private inference transport hooks."""

from geonemo_agents.deepagents_compat import install as install_deepagents
from geonemo_agents.direct_inference import install as install_direct_inference
from geonemo_agents.fabric_compat import install as install_fabric
from geonemo_agents.mcp_credentials import install as install_mcp_credentials
from geonemo_agents.mcp_sessions import install as install_mcp_sessions
from geonemo_agents.native_entrypoint import install as install_native_entrypoint
from geonemo_agents.package_compat import install as install_packaging
from geonemo_agents.trace_context import install as install_trace_context

install_packaging()
install_fabric()
install_deepagents()
install_direct_inference()
install_mcp_credentials()
install_native_entrypoint()
install_mcp_sessions()

install_trace_context()
