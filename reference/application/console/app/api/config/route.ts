// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from "next/server";
import { ENVIRONMENTS, environmentIdentity, serviceGitSha } from "@/lib/runtime";

export const dynamic = "force-dynamic";

export function GET() {
  const environment = environmentIdentity();
  return NextResponse.json({
    environment,
    label: ENVIRONMENTS[environment],
    git_sha: serviceGitSha(),
  });
}
