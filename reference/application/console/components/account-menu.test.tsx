// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useAccount } from "./account-menu";

afterEach(() => vi.restoreAllMocks());

describe("console account identity", () => {
  it("clears the displayed identity when a session expires", async () => {
    const fetch = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify({ name: "Sample User" })))
      .mockResolvedValueOnce(new Response(null, { status: 401 }));
    const { result } = renderHook(() => useAccount("/status"));
    await waitFor(() => expect(result.current.account).toEqual({ status: "authenticated", name: "Sample User" }));
    act(() => window.dispatchEvent(new Event("focus")));
    await waitFor(() => expect(result.current.account).toEqual({ status: "anonymous" }));
    expect(fetch).toHaveBeenCalledWith("/api/services/v1/auth/me", expect.objectContaining({
      cache: "no-store", credentials: "same-origin",
    }));
  });

  it("distinguishes an identity-service outage from logout and allows retry", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ name: "Sample User" })));
    const { result } = renderHook(() => useAccount("/status"));
    await waitFor(() => expect(result.current.account.status).toBe("unavailable"));
    act(() => result.current.retry());
    await waitFor(() => expect(result.current.account).toEqual({ status: "authenticated", name: "Sample User" }));
  });

  it("ignores a previous page's late identity response", async () => {
    let complete!: (response: Response) => void;
    vi.spyOn(globalThis, "fetch")
      .mockImplementationOnce(() => new Promise((resolve) => { complete = resolve; }))
      .mockResolvedValueOnce(new Response(null, { status: 401 }));
    const { result, rerender } = renderHook(({ path }) => useAccount(path), { initialProps: { path: "/status" } });
    rerender({ path: "/catalog" });
    await waitFor(() => expect(result.current.account.status).toBe("anonymous"));
    await act(async () => complete(new Response(JSON.stringify({ name: "Stale identity" }))));
    expect(result.current.account.status).toBe("anonymous");
  });

  it("does not retain authenticated identity on the login page", async () => {
    const fetch = vi.spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(JSON.stringify({ name: "Sample User" })));
    const { result, rerender } = renderHook(({ path }) => useAccount(path), { initialProps: { path: "/status" } });
    await waitFor(() => expect(result.current.account.status).toBe("authenticated"));
    rerender({ path: "/login" });
    await waitFor(() => expect(result.current.account.status).toBe("anonymous"));
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
