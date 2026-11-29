// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { embeddingApi, type EmbeddingSetup } from "@/lib/embedding-api";
import { EmbeddingSetupSettings } from "./EmbeddingSetupSettings";

vi.mock("@/lib/embedding-api", () => ({ embeddingApi: { models: vi.fn(), setups: vi.fn(), saveSetup: vi.fn(), defaultSetup: vi.fn(), deleteSetup: vi.fn() } }));
const connection = { id: "existing-private-id", name: "My Build", gateway_id: "nvidia-build", gateway_name: "NVIDIA Build", revision: 1, verified_at: null, disabled: false, requires_reconnection: false };
const setup: EmbeddingSetup = { id: "setup-id", name: "My saved Nemotron", embedding: { profile_id: "nemotron", connection_id: connection.id }, embedding_space_id: "space", profile_name: "Nemotron", dimension: 3, input_types: ["text", "image"], connection_name: connection.name, gateway_name: connection.gateway_name, available: true, unavailable_reason: null, editable: true };

describe("Embedding setup configuration", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(embeddingApi.models).mockResolvedValue({ items: [{ id: "nemotron", name: "Nemotron", model_id: "nvidia/model", model_revision: "v2", preprocessing_revision: "1", dimension: 3, input_types: ["text", "image"], adapter: "nemotron-vl", embedding_space_id: "space", requires_connection: true }] });
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [], default_setup_id: null });
    vi.mocked(embeddingApi.saveSetup).mockResolvedValue(setup);
  });
  it("configures a model and existing connection once without requesting another key", async () => {
    render(<EmbeddingSetupSettings connections={[connection]} />);
    await screen.findByRole("option", { name: "Nemotron · 3 dimensions" });
    fireEvent.change(screen.getByLabelText("Setup name"), { target: { value: setup.name } });
    fireEvent.change(screen.getByLabelText("Embedding model"), { target: { value: "nemotron" } });
    fireEvent.change(screen.getByLabelText("My embedding connection"), { target: { value: connection.id } });
    fireEvent.click(screen.getByRole("button", { name: "Save embedding setup" }));
    await waitFor(() => expect(embeddingApi.saveSetup).toHaveBeenCalledWith({ name: setup.name, embedding: setup.embedding }, undefined));
    expect(await screen.findByRole("status")).toHaveTextContent("Embedding setup saved.");
    expect(screen.queryByLabelText("API key")).not.toBeInTheDocument();
  });
  it("saves hosted Clay without a personal connection and explains operator availability", async () => {
    const clay = { id: "clay-s2", name: "Clay", model_id: "clay_s2", model_revision: "1.5", preprocessing_revision: "10band", dimension: 1024, input_types: ["sentinel2"], adapter: "clay-triton", embedding_space_id: "clay-space", requires_connection: false, available: true };
    vi.mocked(embeddingApi.models).mockResolvedValue({ items: [clay] });
    render(<EmbeddingSetupSettings connections={[]} />);
    await screen.findByRole("option", { name: "Clay · 1024 dimensions" });
    fireEvent.change(screen.getByLabelText("Setup name"), { target: { value: "Hosted Clay" } });
    fireEvent.change(screen.getByLabelText("Embedding model"), { target: { value: "clay-s2" } });
    expect(screen.queryByLabelText("My embedding connection")).not.toBeInTheDocument();
    expect(screen.getByText(/No personal API key/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Save embedding setup" }));
    await waitFor(() => expect(embeddingApi.saveSetup).toHaveBeenCalledWith({ name: "Hosted Clay", embedding: { profile_id: "clay-s2", connection_id: null } }, undefined));
  });
  it("blocks setup creation for a disabled hosted worker with a useful explanation", async () => {
    vi.mocked(embeddingApi.models).mockResolvedValue({ items: [{ id: "clay-s2", name: "Clay", model_id: "clay_s2", model_revision: "1.5", preprocessing_revision: "10band", dimension: 1024, input_types: ["sentinel2"], adapter: "clay-triton", embedding_space_id: "clay-space", requires_connection: false, available: false, unavailable_reason: "Clay is not enabled by the service operator." }] });
    render(<EmbeddingSetupSettings connections={[]} />);
    await screen.findByRole("option", { name: "Clay · 1024 dimensions" });
    fireEvent.change(screen.getByLabelText("Setup name"), { target: { value: "Hosted Clay" } });
    fireEvent.change(screen.getByLabelText("Embedding model"), { target: { value: "clay-s2" } });
    expect(screen.getByRole("button", { name: "Save embedding setup" })).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent("not enabled by the service operator");
  });
  it("imports an old default without losing its existing connection", async () => {
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [{ ...setup, id: "saved-default", editable: false }], default_setup_id: "saved-default" });
    render(<EmbeddingSetupSettings connections={[connection]} />);
    fireEvent.click(await screen.findByRole("button", { name: "Save as named setup" }));
    expect(screen.getByLabelText("My embedding connection")).toHaveValue(connection.id);
    fireEvent.click(screen.getByRole("button", { name: "Save embedding setup" }));
    await waitFor(() => expect(embeddingApi.saveSetup).toHaveBeenCalledWith({ name: setup.name, embedding: setup.embedding }, undefined));
  });
  it("edits a named configuration and removes only configuration metadata", async () => {
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [setup], default_setup_id: null });
    vi.mocked(embeddingApi.deleteSetup).mockResolvedValue({ items: [], default_setup_id: null });
    render(<EmbeddingSetupSettings connections={[connection]} />);
    fireEvent.click(await screen.findByRole("button", { name: "Edit setup" }));
    expect(screen.getByLabelText("My embedding connection")).toHaveValue(connection.id);
    fireEvent.change(screen.getByLabelText("Setup name"), { target: { value: "Renamed" } });
    fireEvent.click(screen.getByRole("button", { name: "Save embedding setup" }));
    await waitFor(() => expect(embeddingApi.saveSetup).toHaveBeenCalledWith({ name: "Renamed", embedding: setup.embedding }, setup.id));
    await waitFor(() => expect(screen.getByRole("button", { name: "Remove setup" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Remove setup" }));
    await waitFor(() => expect(embeddingApi.deleteSetup).toHaveBeenCalledWith(setup.id));
    expect(await screen.findByRole("status")).toHaveTextContent("Stored vectors remain available.");
  });
});
