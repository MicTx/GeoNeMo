// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, vi } from "vitest";
import AgentsPage from "./page";

const redirect = vi.hoisted(() => vi.fn(() => { throw new Error("NEXT_REDIRECT"); }));
vi.mock("next/navigation", () => ({ redirect }));

describe("legacy agent console route", () => {
  it("redirects to the definitions surface", () => {
    expect(() => AgentsPage()).toThrow("NEXT_REDIRECT");
    expect(redirect).toHaveBeenCalledWith("/agents/definitions");
  });
});
