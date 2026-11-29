#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manually exercise a deployment; never imported or invoked by live CI jobs."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import stat
import sys
from pathlib import Path

from deployment_test.config import PROFILES, load_manifest
from deployment_test.reporting import report
from deployment_test.runner import Runner, create_run, restore_run
from deployment_test.state import Incomplete
from deployment_test.transport import is_incomplete, public_error


def credential_environment(path, manifest):
    if path is None:
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor) as source:
        status = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(status.st_mode)
            or status.st_uid != os.getuid()
            or status.st_mode & 0o077
        ):
            raise ValueError("credential env file must be owned by you with mode 0600")
        if status.st_size > 1024 * 1024:
            raise ValueError("credential env file exceeds 1 MiB")
        allowed = {manifest.target.token_env, manifest.target.mcp_token_env}
        for line in source:
            line = line.strip().removeprefix("export ")
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key in allowed:
                parts = shlex.split(value, comments=True)
                if len(parts) != 1:
                    raise ValueError("credential must contain one literal value")
                os.environ[key] = parts[0]


def interrupted(_number, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "preflight", "run"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--manifest", required=True, type=Path)
        sub.add_argument("--profile", choices=PROFILES, default="read-only")
        if command != "plan":
            sub.add_argument("--output", required=True, type=Path)
            sub.add_argument("--env-file", type=Path)
    for command in ("resume", "stop", "report"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--run-dir", required=True, type=Path)
        if command != "report":
            sub.add_argument("--env-file", type=Path)
    args = parser.parse_args(argv)
    ledger, runner = None, None
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.command in {"plan", "preflight", "run"}:
            manifest = load_manifest(args.manifest)
            selected = manifest.planned(args.profile)
            if args.command == "plan":
                print(
                    json.dumps(
                        {
                            "profile": args.profile,
                            "scenarios": selected,
                            "allowed_effects": sorted(manifest.allowed_effects),
                            "manifest_digest": manifest.digest(),
                            "limits": manifest.limits.model_dump(),
                            "workload": manifest.workload.model_dump(),
                            "network_requests": 0,
                            "project_id_is_isolation": False,
                        },
                        indent=2,
                    )
                )
                return 0
            credential_environment(args.env_file, manifest)
            ledger = create_run(manifest, args.output)
        else:
            manifest, ledger = restore_run(args.run_dir)
            if args.command == "report":
                snapshot = report(ledger, manifest)
                print(
                    json.dumps(
                        {"status": snapshot["status"], "report": str(ledger.root / "report.md")}
                    )
                )
                return 0
            credential_environment(args.env_file, manifest)
        runner = Runner(manifest, ledger)
        if args.command == "preflight":
            runner.preflight(args.profile)
            ledger.save("status", "preflight_passed")
            ledger.save("profile", args.profile)
        elif args.command == "stop":
            with runner.api.budget.cleanup():
                runner.preflight_stop()
            runner.drain()
            if not ledger.meta("remaining_work") and not ledger.meta("unresolved_operations"):
                ledger.save("status", "stopped")
        elif args.command == "resume":
            if ledger.meta("status") != "passed":
                runner.run(ledger.meta("profile"))
        else:
            runner.run(args.profile)
        snapshot = report(ledger, manifest)
        print(json.dumps({"status": snapshot["status"], "report": str(ledger.root / "report.md")}))
        return {"passed": 0, "preflight_passed": 0, "stopped": 0, "failed": 1}.get(
            snapshot["status"], 3
        )
    except (KeyboardInterrupt, Incomplete) as exc:
        code = "interrupted" if isinstance(exc, KeyboardInterrupt) else public_error(exc)
        if ledger:
            ledger.save("status", "incomplete")
            ledger.save("failure_code", code)
            report(ledger, manifest)
        print(json.dumps({"status": "incomplete", "code": code}), file=sys.stderr)
        return 3
    except Exception as exc:
        code = public_error(exc)
        incomplete = is_incomplete(exc)
        if ledger:
            ledger.save("status", "incomplete" if incomplete else "failed")
            ledger.save("failure_code", code)
            report(ledger, manifest)
        print(
            json.dumps({"status": "incomplete" if incomplete else "failed", "code": code}),
            file=sys.stderr,
        )
        if incomplete:
            return 3
        return 2 if runner is None or not ledger.meta("preflight") else 1
    finally:
        if runner:
            runner.close()
        if ledger:
            ledger.close()


if __name__ == "__main__":
    raise SystemExit(main())
