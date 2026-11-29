# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public inference connection and hosted-agent control client."""

from urllib.parse import quote


class InferenceClient:
    def __init__(self, transport):
        self.transport = transport

    def _call(self, method, path, body=None):
        return self.transport.request_json(method, path, dict, operation="inference", json=body)

    def gateways(self):
        return self._call("GET", "/v1/inference-gateways")["items"]

    def connections(self):
        return self._call("GET", "/v1/inference-connections")["items"]

    def create_connection(self, *, gateway_id=None, name, api_key, custom_gateway=None):
        """Create a private credential for a registered or user-defined gateway."""
        if (gateway_id is None) == (custom_gateway is None):
            raise ValueError("choose exactly one registered or private gateway")
        destination = (
            {"gateway_id": gateway_id}
            if gateway_id is not None
            else {"custom_gateway": custom_gateway}
        )
        return self._call(
            "POST",
            "/v1/inference-connections",
            {**destination, "name": name, "api_key": api_key},
        )

    def rotate(self, connection_id, api_key):
        return self._call(
            "POST",
            "/v1/inference-connections/" + quote(connection_id, safe="") + "/rotate",
            {"api_key": api_key},
        )

    def models(self, connection_id):
        return self._call(
            "GET", "/v1/inference-connections/" + quote(connection_id, safe="") + "/models"
        )["items"]

    def disable(self, connection_id):
        return self._call(
            "POST", "/v1/inference-connections/" + quote(connection_id, safe="") + "/disable"
        )

    def verify(self, connection_id):
        return self._call(
            "POST", "/v1/inference-connections/" + quote(connection_id, safe="") + "/verify"
        )


class AgentsClient:
    def __init__(self, transport):
        self.transport = transport

    def launch(self, request, *, idempotency_key):
        return self.transport.request_json(
            "POST",
            "/v1/agent-instances",
            dict,
            operation="agent launch",
            json=request,
            headers={"Idempotency-Key": idempotency_key},
        )

    def wake_policy(self, instance_id, policy):
        from .event_wakes import WakePolicy

        body = WakePolicy.model_validate(policy).model_dump(mode="json")
        return self.transport.request_json(
            "PUT",
            "/v1/agent-instances/" + quote(instance_id, safe="") + "/wake-policy",
            dict,
            operation="agent wake policy",
            json=body,
        )

    def wake(self, instance_id, *, idempotency_key):
        return self.transport.request_json(
            "POST",
            "/v1/agent-instances/" + quote(instance_id, safe="") + "/wake",
            dict,
            operation="agent wake",
            headers={"Idempotency-Key": idempotency_key},
        )

    def wake_history(self, instance_id, *, limit=50, offset=0):
        from .event_wakes import WakeHistoryPage

        return self.transport.request_json(
            "GET",
            "/v1/agent-instances/" + quote(instance_id, safe="") + "/wakes",
            WakeHistoryPage,
            operation="agent wake history",
            params={"limit": limit, "offset": offset},
        )

    def wake_deliveries(self, instance_id, *, limit=50, offset=0):
        from .event_wakes import WakeDeliveryPage

        return self.transport.request_json(
            "GET",
            "/v1/agent-instances/" + quote(instance_id, safe="") + "/wake-deliveries",
            WakeDeliveryPage,
            operation="agent wake deliveries",
            params={"limit": limit, "offset": offset},
        )

    def deploy(self, agent_id, request):
        return self.transport.request_json(
            "POST",
            "/v1/agents/" + quote(agent_id, safe="") + "/deployments",
            dict,
            operation="agent deployment",
            json=request,
        )

    def stop(self, deployment_id):
        return self.transport.request_json(
            "POST",
            "/v1/deployments/" + quote(deployment_id, safe="") + "/stop",
            dict,
            operation="agent stop",
        )


# The geonemo CLI's inference connection commands (see cli.py, COMMAND_AREAS).
COMMANDS = frozenset({"gateways", "connections", "models"})


def add_commands(commands) -> None:
    commands.add_parser("gateways")
    connections = commands.add_parser("connections")
    connections.add_argument("--gateway")
    connections.add_argument("--name", default="My connection")
    models = commands.add_parser("models")
    models.add_argument("connection_id")


def run_command(args, transport):
    import getpass

    inference = InferenceClient(transport)
    if args.command == "gateways":
        return inference.gateways()
    if args.command == "models":
        return inference.models(args.connection_id)
    if args.gateway:
        return inference.create_connection(
            gateway_id=args.gateway,
            name=args.name,
            api_key=getpass.getpass("Gateway API key: "),
        )
    return inference.connections()
