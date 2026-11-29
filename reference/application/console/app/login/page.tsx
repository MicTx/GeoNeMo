// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export default function LoginPage() {
  return <main className="mx-auto max-w-lg p-8"><h1 className="text-2xl font-semibold">Sign in to GeoNeMo</h1><p className="my-4 text-muted-foreground">Use your organization account to access shared services and your private inference connections.</p><a className="rounded bg-primary px-4 py-2 text-primary-foreground" href="/api/services/v1/auth/login">Sign in</a></main>;
}
