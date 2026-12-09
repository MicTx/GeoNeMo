// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { randomUUID } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";
import { serviceBaseUrl } from "@/lib/runtime";
import { withoutLocaleCookie } from "@/lib/i18n/locale";
import {
  FORWARDED_RESPONSE_HEADERS,
  isAllowed,
  proxyTimeoutMs,
} from "@/lib/service-proxy-policy";

const FORWARDED_HEADERS = [
  "cookie",
  "authorization",
  "origin",
  "content-type",
  "idempotency-key",
  "x-geonemo-project-id",
  "range",
  "if-none-match",
  "last-event-id",
  "x-geonemo-media-asset",
];
const MAX_REQUEST_BYTES = 8 * 1024 * 1024;

async function readBoundedBody(request: NextRequest): Promise<ArrayBuffer | undefined> {
  if (!["POST", "PUT", "PATCH"].includes(request.method) || !request.body) return undefined;
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > MAX_REQUEST_BYTES) {
      await reader.cancel();
      throw new RangeError("Console request exceeds the body limit");
    }
    chunks.push(value);
  }
  const buffer = new ArrayBuffer(total);
  const body = new Uint8Array(buffer);
  let offset = 0;
  for (const chunk of chunks) {
    body.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return buffer;
}

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const path = (await context.params).path.join("/");
  if (!isAllowed(request.method, path)) {
    return NextResponse.json({ detail: "Console route is not allowed" }, { status: 404 });
  }
  const upstream = new URL(path, `${serviceBaseUrl().toString().replace(/\/$/, "")}/`);
  upstream.search = request.nextUrl.search;
  const headers = new Headers();
  for (const name of FORWARDED_HEADERS) {
    const value = name === "cookie" ? withoutLocaleCookie(request.headers.get(name)) : request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const correlationId = request.headers.get("x-correlation-id") || randomUUID();
  headers.set("x-correlation-id", correlationId);
  const contentLength = Number(request.headers.get("content-length") ?? "0");
  if (!Number.isFinite(contentLength) || contentLength < 0 || contentLength > MAX_REQUEST_BYTES) {
    return NextResponse.json({ detail: "Console request exceeds the body limit" }, { status: 413 });
  }
  let body: ArrayBuffer | undefined;
  try {
    body = await readBoundedBody(request);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return NextResponse.json({ detail: "Console request exceeds the body limit" }, { status: 413 });
  }
  try {
    const response = await fetch(upstream, {
      method: request.method,
      headers,
      body,
      redirect: "manual",
      // Stop proxying when the browser detaches. The durable Services run is not
      // cancelled by transport loss and can be recovered from conversation history.
      signal: AbortSignal.any([
        request.signal,
        AbortSignal.timeout(proxyTimeoutMs(path)),
      ]),
      cache: "no-store",
    });
    const resultHeaders = new Headers();
    for (const name of FORWARDED_RESPONSE_HEADERS) {
      const value = response.headers.get(name);
      if (value) resultHeaders.set(name, value);
    }
    const immutableTile = request.method === "GET" &&
      /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization\/tiles\/[a-f0-9]{64}\/\d+\/\d+\/\d+$/.test(path) &&
      (response.status === 200 || response.status === 304) &&
      response.headers.get("cache-control") === "private, max-age=86400, immutable";
    if (!immutableTile) resultHeaders.set("cache-control", "no-store");
    if (path.startsWith("v1/auth/")) {
      for (const cookie of response.headers.getSetCookie()) resultHeaders.append("set-cookie", cookie);
      const location = response.headers.get("location");
      if (location) resultHeaders.set("location", location);
    }
    resultHeaders.set("x-correlation-id", correlationId);
    console.info(JSON.stringify({
      event: "console_bff_operation",
      method: request.method,
      path,
      status: response.status,
      correlation_id: correlationId,
    }));
    return new NextResponse(response.body, { status: response.status, headers: resultHeaders });
  } catch {
    console.info(JSON.stringify({
      event: "console_bff_operation",
      method: request.method,
      path,
      status: 503,
      correlation_id: correlationId,
    }));
    return NextResponse.json(
      { detail: "Services API is unavailable" },
      { status: 503, headers: { "x-correlation-id": correlationId } },
    );
  }
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;

export const PATCH = proxy;

export const DELETE = proxy;
