// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, render, screen, waitFor } from "@testing-library/react";
import { useQueryClient } from "@tanstack/react-query";
import { expect, it } from "vitest";
import { QueryProvider, useGkbSession } from "./query-provider";

it("gates initial GKB reads and clears cached private records on session changes", async () => {
  let client: ReturnType<typeof useQueryClient>;
  function Consumer() {
    client = useQueryClient();
    return <span>{useGkbSession()}</span>;
  }
  const view = render(<QueryProvider><Consumer /></QueryProvider>);
  expect(screen.getByText("pending")).toBeVisible();
  act(() => window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "session-one"})));
  await waitFor(() => expect(screen.queryByText("pending")).toBeNull());
  const session = screen.getByText(/./).textContent;
  client!.setQueryData(["gkb", session, "detail-v1", "private"], {markdown: "private content"});
  client!.setQueryData(["unrelated"], {value: true});
  client!.setQueryData(["embedding-preview", session, "source", "private"], {record: "private image"});
  act(() => window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "session-one"})));
  expect(screen.getByText(/./).textContent).toBe(session);
  expect(client!.getQueryData(["gkb", session, "detail-v1", "private"])).toBeDefined();
  act(() => window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "session-two"})));
  await waitFor(() => expect(screen.getByText(/./).textContent).not.toBe(session));
  expect(client!.getQueryCache().findAll({queryKey: ["gkb"]})).toHaveLength(0);
  expect(client!.getQueryCache().findAll({queryKey: ["embedding-preview"]})).toHaveLength(0);
  expect(client!.getQueryData(["unrelated"])).toEqual({value: true});
  client!.clear(); view.unmount();
});
