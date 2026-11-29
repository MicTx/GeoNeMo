// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MaintenancePanel } from "./MaintenancePanel";
import { retrievalApi, type Maintenance } from "@/lib/retrieval-api";
import { embeddingApi } from "@/lib/embedding-api";
import { ServiceApiError } from "@/lib/api";

vi.mock("@/lib/retrieval-api", () => ({ retrievalApi: { maintenance: vi.fn(), configureMaintenance: vi.fn(), maintenanceAction: vi.fn() } }));
vi.mock("@/lib/embedding-api", () => ({ embeddingApi: { setups: vi.fn() } }));
const contracts = { spaces: [{ id: "space", model: "Fixture", dimension: 8, output: "pooled", encoding_enabled: true, execution_profile_id: "model" }], profiles: [] };
const policy: Maintenance = { selection: { authority: "gkb", scope: "coast", filters: [] }, bindings: [{ space_id: "space", execution_setup_id: "mine" }], interval_seconds: 300, owner_id: "alice", version: 1, paused: false, phase: "scan", unavailable: 0, completed_at: null, completed_watermark: null, error: null };

describe("Maintained corpus configuration", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(retrievalApi.maintenance).mockResolvedValue(policy);
    vi.mocked(retrievalApi.configureMaintenance).mockResolvedValue(policy);
    vi.mocked(retrievalApi.maintenanceAction).mockImplementation(async (_, action) => ({ ...policy, paused: action === "pause" }));
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [{ id: "mine", name: "My setup", embedding: { profile_id: "model", connection_id: null }, embedding_space_id: null, profile_name: "Model", dimension: 8, input_types: ["text"], connection_name: null, gateway_name: null, available: true, unavailable_reason: null, editable: true }], default_setup_id: null });
  });
  it("loads a durable selection and pauses or resumes without rewriting grants", async () => {
    render(<MaintenancePanel corpusId="selected" contracts={contracts} />);
    expect(await screen.findByText("Maintenance active · scan")).toBeVisible();
    expect(screen.getByLabelText("Maintenance scope")).toHaveValue("coast");
    fireEvent.click(screen.getByRole("button", { name: "Pause maintenance" }));
    await screen.findByText("Maintenance paused · scan");
    fireEvent.click(screen.getByRole("button", { name: "Resume maintenance" }));
    await screen.findByText("Maintenance active · scan");
    expect(retrievalApi.maintenanceAction).toHaveBeenLastCalledWith("selected", "resume");
    expect(retrievalApi.configureMaintenance).not.toHaveBeenCalled();
  });
  it("configures an empty maintained corpus with one selected setup", async () => {
    vi.mocked(retrievalApi.maintenance).mockRejectedValue(new ServiceApiError("Not configured", 404));
    render(<MaintenancePanel corpusId="selected" contracts={contracts} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Save maintenance" })).toBeEnabled());
    fireEvent.change(screen.getByLabelText("Maintenance scope"), { target: { value: "imagery" } });
    fireEvent.change(screen.getByLabelText("Maintenance setup for space"), { target: { value: "mine" } });
    fireEvent.click(screen.getByRole("button", { name: "Save maintenance" }));
    await screen.findByText("Maintenance configuration saved.");
    expect(retrievalApi.configureMaintenance).toHaveBeenCalledWith("selected", { selection: { authority: "catalog", scope: "imagery", filters: [] }, bindings: [{ space_id: "space", execution_setup_id: "mine" }], interval_seconds: 300 });
  });
  it("preserves advanced API filters when saving unrelated settings", async () => {
    vi.mocked(retrievalApi.maintenance).mockResolvedValue({ ...policy, selection: { ...policy.selection, filters: [{ field: "metadata.score", op: "gte", value: 0.8 }, { field: "media_type", op: "in", value: ["text/plain"] }] } });
    render(<MaintenancePanel corpusId="selected" contracts={contracts} />);
    await screen.findByText("Maintenance active · scan");
    fireEvent.change(screen.getByLabelText("Maintenance interval"), { target: { value: "60" } });
    fireEvent.click(screen.getByRole("button", { name: "Save maintenance" }));
    await screen.findByText("Maintenance configuration saved.");
    expect(vi.mocked(retrievalApi.configureMaintenance).mock.calls[0][1].selection.filters).toEqual([{ field: "metadata.score", op: "gte", value: 0.8 }, { field: "media_type", op: "in", value: ["text/plain"] }]);
  });
});
