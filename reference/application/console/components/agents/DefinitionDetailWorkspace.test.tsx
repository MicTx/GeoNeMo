// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { inferenceRequest } from "@/lib/inference-api";
import { embeddingApi } from "@/lib/embedding-api";
import { retrievalApi } from "@/lib/retrieval-api";
import { api } from "@/lib/api";
import { agentsApi, type AgentDefinition, type AgentInstance, type AgentRelease } from "@/lib/agents-api";
import { withCapabilities } from "@/test-utils";
import { DefinitionDetailWorkspace } from "./DefinitionDetailWorkspace";

vi.mock("@/lib/inference-api", () => ({ inferenceRequest: vi.fn() }));
vi.mock("@/lib/embedding-api", () => ({ embeddingApi: { models: vi.fn() } }));
vi.mock("@/lib/retrieval-api", () => ({ retrievalApi: { contracts: vi.fn() } }));
vi.mock("@/lib/api", () => ({ api: vi.fn() }));
vi.mock("@/lib/agents-api", () => ({
  agentsApi: {
    getDefinition: vi.fn(),
    definitionOptions: vi.fn(),
    launchRequirements: vi.fn(),
    listReleases: vi.fn(),
    listInstances: vi.fn(),
    copyDefinition: vi.fn(),
    updateDefinitionProfile: vi.fn(),
    saveCustomDefinition: vi.fn(),
    downloadCustomDefinition: vi.fn(),
    launchInstance: vi.fn(),
    stopInstance: vi.fn(),
  },
}));

const digest = `sha256:${"a".repeat(64)}`;
const definition = {
  agent: {
    id: "agent-1",
    name: "Imagery guide",
    description: "Guide",
    created_at: "2026-09-23T00:00:00Z",
    channels: { candidate: "release-1" },
    latest_release_id: "release-1",
    skill_paths: ["skills/imagery"],
    allowed_tools: ["catalog_search"],
    lifecycle: "active",
    interaction_modes: ["chat"],
    source_revision: "abcdef1",
    source_synchronized_at: "2026-09-23T00:00:00Z",
  },
  description: "Guide",
  system_instructions: "Help the user.",
  task_instructions: "Inspect imagery.",
  model_id: "nvidia/llama",
  temperature: 0.2,
  skills: ["skills/imagery"],
  allowed_tools: ["catalog_search"],
  timeout_seconds: 300,
  max_turns: 24,
  lifecycle: "active",
  interaction_modes: ["chat"],
  native_fields: { harness: "deepagents" },
  release_id: "release-1",
  definition_digest: digest,
  custom: false,
} as AgentDefinition;

const release = {
  id: "release-1",
  agent_id: "agent-1",
  sequence: 1,
  definition_digest: digest,
  image_ref: `registry.example/agent@sha256:${"b".repeat(64)}`,
  image_digest: `sha256:${"b".repeat(64)}`,
  source_repository: "https://gitlab.example/geonemo-agents",
  source_revision: "abcdef1",
  ci_provenance: {},
  config: {},
  skills_revision: "c".repeat(40),
  skill_paths: ["skills/imagery"],
  allowed_tools: ["catalog_search"],
  files: ["agent.yaml"],
  created_at: "2026-09-23T00:00:00Z",
} as AgentRelease;

async function renderWorkspace() {
  render(<DefinitionDetailWorkspace agentId="agent-1" />);
  await screen.findByRole("option", { name: "Build" });
  fireEvent.change(screen.getByLabelText("Gateway"), { target: { value: "build" } });
  fireEvent.change(screen.getByLabelText("My connection"), { target: { value: "my-connection" } });
  await screen.findByRole("option", { name: "nvidia/llama" });
  fireEvent.change(await screen.findByLabelText("Agent name"), { target: { value: "Named agent" } });
  fireEvent.change(screen.getByLabelText("Task prompt"), { target: { value: "Inspect evidence" } });
  fireEvent.change(screen.getByLabelText("New reusable definition name"), { target: { value: "custom-guide" } });
}

describe("Definition detail workspace", () => {
  afterEach(() => vi.unstubAllGlobals());
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(embeddingApi.models).mockResolvedValue({ items: [{ id: "remote-model", name: "Remote embedder", model_id: "provider/embedder", model_revision: "1", preprocessing_revision: "1", dimension: 3, input_types: ["text"], adapter: "openai-text", embedding_space_id: "space-1", requires_connection: true }] });
    vi.mocked(inferenceRequest).mockImplementation(async (path) => {
      if (path === "inference-gateways") return { items: [{ id: "build", name: "Build", capabilities: {}, model_discovery: true }] } as never;
      if (path === "inference-connections") return { items: [{ id: "my-connection", name: "My key", gateway_id: "build", disabled: false, requires_reconnection: false }] } as never;
      return { items: [{ id: "nvidia/llama" }] } as never;
    });
    vi.mocked(api).mockResolvedValue({ items: [
      { name: "collection-a", status: "ready", record_count: 4 },
      { name: "collection-b", status: "ready", record_count: 0, vector_dimension: null },
      { name: "unavailable", status: "degraded", record_count: 0 },
    ] });
    vi.mocked(agentsApi.getDefinition).mockResolvedValue(definition);
    vi.mocked(agentsApi.launchRequirements).mockResolvedValue({ collection_required_tools: ["catalog_search", "catalog_extent"] });
    vi.mocked(agentsApi.definitionOptions).mockResolvedValue({ model_ids: ["nvidia/llama"], skills: ["skills/imagery", "./workspace/skills/geonemo-report-generation"], tools: ["catalog_search", "catalog_extent", "render_report", "gkb_read"], tool_skill_requirements: { render_report: "./workspace/skills/geonemo-report-generation" } });
    vi.mocked(agentsApi.listReleases).mockResolvedValue({ items: [release] });
    vi.mocked(agentsApi.listInstances).mockResolvedValue({ items: [], total: 0, limit: 25, offset: 0, generated_at: "now" });
    vi.mocked(agentsApi.launchInstance).mockResolvedValue({ instance: { id: "instance-1", name: "Named agent", status: "starting" } as AgentInstance, detail_url: "/v1/agent-instances/instance-1" });
    vi.mocked(agentsApi.updateDefinitionProfile).mockImplementation(async (_id, lifecycle) => ({ ...definition.agent, lifecycle }));
    vi.mocked(agentsApi.downloadCustomDefinition).mockResolvedValue({ blob: new Blob(["name: imagery-guide\n"]), filename: "imagery-guide-agent.yaml" });
    vi.mocked(agentsApi.copyDefinition).mockImplementation(async (_agentId, _name, update) => ({
      ...definition,
      ...update,
      release_id: "release-2",
      definition_digest: `sha256:${"d".repeat(64)}`,
      custom: true,
    }));
  });

  it("saves an immediately usable custom definition without repository controls", async () => {
    await renderWorkspace();

    const description = await screen.findByLabelText("Description");
    expect(screen.getByText(/Saving a reusable definition is optional/)).toBeVisible();
    fireEvent.change(description, { target: { value: "Custom guide" } });
    expect(screen.getByText(/download includes these unsaved edits/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Save as reusable definition" }));

    await waitFor(() => expect(agentsApi.copyDefinition).toHaveBeenCalledWith("agent-1", "custom-guide", expect.objectContaining({
      description: "Custom guide",
      expected_definition_digest: digest,
    }), undefined));
    expect(await screen.findByText(/starting definition and launched agents are unchanged/)).toBeVisible();
  });

  it("downloads the current edits without activating them", async () => {
    const createObjectUrl = vi.fn(() => "blob:definition");
    const revokeObjectUrl = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectUrl });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revokeObjectUrl });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    await renderWorkspace();

    fireEvent.change(await screen.findByLabelText("Description"), { target: { value: "Download only" } });
    fireEvent.click(screen.getByRole("button", { name: "Download YAML" }));

    await waitFor(() => expect(agentsApi.downloadCustomDefinition).toHaveBeenCalledWith("agent-1", expect.objectContaining({
      description: "Download only",
      expected_definition_digest: digest,
    }), undefined));
    expect(agentsApi.saveCustomDefinition).not.toHaveBeenCalled();
    expect(createObjectUrl).toHaveBeenCalled();
    expect(click).toHaveBeenCalled();
    expect(revokeObjectUrl).toHaveBeenCalledWith("blob:definition");
  });

  it("links to My connections only when the deployment has inference connections", async () => {
    const { unmount } = render(<DefinitionDetailWorkspace agentId="agent-1" />, { wrapper: withCapabilities() });
    await screen.findByRole("option", { name: "Build" });
    expect(screen.getByRole("link", { name: "Manage my connections" })).toHaveAttribute("href", "/settings/connections");
    expect(screen.getByRole("link", { name: /Monitoring/ })).toBeVisible();
    unmount();
    render(<DefinitionDetailWorkspace agentId="agent-1" />, { wrapper: withCapabilities(["agent_service"]) });
    await screen.findByRole("option", { name: "Build" });
    expect(screen.queryByRole("link", { name: "Manage my connections" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Monitoring/ })).not.toBeInTheDocument();
  });

  it("binds the chosen embedding profile and the user's private connection at launch", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    fireEvent.change(screen.getByLabelText("Embedding model"), { target: { value: "remote-model" } });
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("My embedding connection"), { target: { value: "my-connection" } });
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      embedding: { profile_id: "remote-model", connection_id: "my-connection" },
    }), expect.any(String)));
  });

  it("offers collections from every page of the listing", async () => {
    vi.mocked(api).mockImplementation(async (path) => (String(path).includes("after=collection-b")
      ? { items: [{ name: "collection-z", status: "ready", record_count: 1 }] }
      : { items: [{ name: "collection-a", status: "ready", record_count: 4 }, { name: "collection-b", status: "ready", record_count: 0 }], next_after: "collection-b" }) as never);
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-z" });
    expect(screen.getByRole("option", { name: "collection-a" })).toBeInTheDocument();
    expect(api).toHaveBeenCalledWith("/v1/catalog/collections?limit=64&after=collection-b", expect.objectContaining({ signal: expect.any(AbortSignal) }));
  });

  it("deploys with multiple collections selected from the service", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    expect(api).toHaveBeenCalledWith("/v1/catalog/collections?limit=64", expect.objectContaining({ signal: expect.any(AbortSignal) }));
    const start = screen.getByRole("button", { name: "Launch agent" });
    expect(start).toBeDisabled();
    expect(screen.queryByRole("option", { name: "unavailable" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    expect(screen.queryByRole("option", { name: "collection-a" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-b" } });
    fireEvent.click(start);
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      name: "Named agent", initial_prompt: "Inspect evidence",
      release_id: "release-1",
      channel: "instance",
      project_id: "default",
      collections: ["collection-a", "collection-b"],
      ttl_seconds: 28_800,
    }), expect.any(String)));
  });

  it("captures explicitly selected vector datasets for a retrieval-only launch", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, allowed_tools: ["retrieval_contracts"] });
    vi.mocked(agentsApi.definitionOptions).mockResolvedValue({ model_ids: ["nvidia/llama"], skills: ["skills/imagery"], tools: ["retrieval_contracts"], tool_skill_requirements: {} });
    vi.mocked(retrievalApi.contracts).mockResolvedValue({ datasets: ["conus"], spaces: [], profiles: [] });
    await renderWorkspace();
    fireEvent.click(await screen.findByRole("checkbox", { name: /^conus$/ }));
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      datasets: ["conus"], collections: [],
    }), expect.any(String)));
    expect(agentsApi.launchInstance).toHaveBeenCalledTimes(1);
  });

  it("launches without randomUUID and retains the same key when retrying", async () => {
    vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues.bind(crypto) });
    vi.mocked(agentsApi.launchInstance).mockRejectedValueOnce(new Error("Temporary failure"));
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    expect(await screen.findByText("Temporary failure")).toBeVisible();
    const firstKey = vi.mocked(agentsApi.launchInstance).mock.calls[0][1];
    expect(firstKey).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    expect(await screen.findByRole("button", { name: "Prepare another agent" })).toBeVisible();
    expect(vi.mocked(agentsApi.launchInstance).mock.calls[1][1]).toBe(firstKey);
    expect(vi.mocked(agentsApi.launchInstance).mock.calls[1][0]).toEqual(
      vi.mocked(agentsApi.launchInstance).mock.calls[0][0],
    );
  });

  it("requires a collection for imagery tools and disables launch again when it is removed", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    expect(screen.getByText(/Select at least one imagery collection/)).toBeVisible();
    const picker = screen.getByLabelText("Collections");
    fireEvent.change(picker, { target: { value: "collection-a" } });
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Remove collection-a" }));
    expect(screen.getByRole("option", { name: "collection-a" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    expect(agentsApi.launchInstance).not.toHaveBeenCalled();
  });

  it("starts an unlimited deployment with an explicit null lifetime", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    fireEvent.change(screen.getByLabelText("Deployment lifetime"), { target: { value: "unlimited" } });
    expect(screen.queryByLabelText("Deployment lifetime in hours")).not.toBeInTheDocument();
    expect(screen.getByText("No expiration. Runs until you stop it.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({
      collections: ["collection-a"],
      ttl_seconds: null,
    }), expect.any(String)));
  });

  it("preserves the chosen duration when switching back from unlimited", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    fireEvent.change(screen.getByLabelText("Deployment lifetime in hours"), { target: { value: "6" } });
    fireEvent.change(screen.getByLabelText("Deployment lifetime"), { target: { value: "unlimited" } });
    fireEvent.change(screen.getByLabelText("Deployment lifetime"), { target: { value: "fixed" } });
    expect(screen.getByLabelText("Deployment lifetime in hours")).toHaveValue(6);
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({ ttl_seconds: 21_600 }), expect.any(String)));
  });

  it("labels unlimited deployments and keeps Stop available", async () => {
    vi.mocked(agentsApi.listInstances).mockResolvedValue({ total: 1, limit: 25, offset: 0, generated_at: "now", items: [{
      can_control: true,
      id: "unlimited-deployment",
      project_id: "default",
      status: "idle",
      ttl_seconds: null, name: "Existing", definition_name: "Guide", collections: ["collection-a"], specialization: {},
      agent_id: "agent-1", deployment_id: "unlimited-deployment", release_id: "release-1",
      conversation_id: null, initial_prompt: "", definition_digest: digest, error: null,
      active_run: null, last_run: null, current_prompt: null, swarm_name: null,
      resources: { available: false }, last_activity: null,
      created_at: "2026-10-01T00:00:00Z", updated_at: "2026-10-01T00:00:00Z",
    } as AgentInstance] });
    await renderWorkspace();
    expect(await screen.findByText(/Lifetime: Unlimited/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(agentsApi.stopInstance).toHaveBeenCalledWith("unlimited-deployment"));
  });

  it("keeps definition editing usable and retries failed collection discovery", async () => {
    vi.mocked(api).mockRejectedValueOnce(new Error("service unavailable"));
    await renderWorkspace();
    expect(await screen.findByText("Could not load collections.")).toBeVisible();
    expect(await screen.findByLabelText("Description")).toBeEnabled();
    expect(screen.getByLabelText("Collections")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Retry collections" }));
    expect(await screen.findByRole("option", { name: "collection-a" })).toBeVisible();
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeEnabled();
  });

  it("launches tools without collection requirements against an empty catalog", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, allowed_tools: ["gkb_read"] });
    vi.mocked(api).mockResolvedValue({ items: [] });
    await renderWorkspace();
    expect(await screen.findByText("No collections are available on the service.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Launch agent" }));
    await waitFor(() => expect(agentsApi.launchInstance).toHaveBeenCalledWith(expect.objectContaining({ collections: [], run_immediately: true, publication_requested: false, wake_policy: expect.objectContaining({ catalog_changes: false, gkb_project_changes: false }) }), expect.any(String)));
    expect(screen.getByLabelText("Collections")).toBeDisabled();
  });

  it("blocks deployment when a selected collection becomes unavailable", async () => {
    await renderWorkspace();
    await screen.findByRole("option", { name: "collection-a" });
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-a" } });
    vi.mocked(api).mockResolvedValue({ items: [{ name: "collection-b", status: "ready" }] });
    fireEvent.click(screen.getByRole("button", { name: "Refresh collections" }));
    expect(await screen.findByText("collection-a (unavailable)")).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Remove collection-a" }));
    fireEvent.change(screen.getByLabelText("Collections"), { target: { value: "collection-b" } });
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeEnabled();
  });

  it("disables collection selection while discovery is loading", async () => {
    vi.mocked(api).mockReturnValue(new Promise(() => {}));
    await renderWorkspace();
    await screen.findByLabelText("Collections");
    expect(screen.getByRole("option", { name: "Loading collections…" })).toBeVisible();
    expect(screen.getByLabelText("Collections")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
  });

  it("searches, selects, and removes tools and skills before saving their exact IDs", async () => {
    await renderWorkspace();
    await screen.findByLabelText("Description");
    await waitFor(() => expect(screen.getByRole("button", { name: "Skills" })).toBeEnabled());
    expect(agentsApi.definitionOptions).toHaveBeenCalledWith("agent-1");
    fireEvent.click(screen.getByRole("button", { name: "Skills" }));
    fireEvent.change(screen.getByLabelText("Search skills"), { target: { value: "REPORT" } });
    expect(screen.queryByRole("checkbox", { name: "skills/imagery" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: "geonemo-report-generation" }));
    fireEvent.keyDown(screen.getByLabelText("Search skills"), { key: "Escape" });
    expect(screen.queryByLabelText("Search skills")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Skills" })).toHaveFocus();

    fireEvent.click(screen.getByRole("button", { name: "Allowed tools" }));
    const search = screen.getByLabelText("Search allowed tools");
    fireEvent.change(search, { target: { value: "extent" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "catalog_extent" }));
    fireEvent.keyDown(search, { key: "Enter" });
    expect(agentsApi.saveCustomDefinition).not.toHaveBeenCalled();
    fireEvent.change(search, { target: { value: "no-such-tool" } });
    expect(screen.getByText("No matching options.")).toBeVisible();
    fireEvent.change(search, { target: { value: "" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "render_report" }));
    fireEvent.keyDown(search, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Remove catalog_search" }));
    fireEvent.click(screen.getByRole("button", { name: "Save as reusable definition" }));
    await waitFor(() => expect(agentsApi.copyDefinition).toHaveBeenCalledWith("agent-1", "custom-guide", expect.objectContaining({
      skills: ["skills/imagery", "./workspace/skills/geonemo-report-generation"],
      allowed_tools: ["catalog_extent", "render_report"],
    }), undefined));
  });

  it("explains missing tool skill dependencies and prevents saving until repaired", async () => {
    await renderWorkspace();
    await screen.findByLabelText("Description");
    fireEvent.click(screen.getByRole("button", { name: "Allowed tools" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "render_report" }));
    expect(screen.getByText("Select geonemo-report-generation to use render_report.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Download YAML" })).toBeDisabled();
    fireEvent.keyDown(screen.getByLabelText("Search allowed tools"), { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Skills" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "geonemo-report-generation" }));
    expect(screen.queryByText("Select geonemo-report-generation to use render_report.")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeEnabled();
  });

  it("preserves explicit model IDs when discovery does not list them", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, model_id: "explicit-model" });
    await renderWorkspace();
    expect(screen.getByLabelText("Model ID")).toHaveValue("");
    expect(screen.getByRole("button", { name: "Download YAML" })).toBeDisabled();
    fireEvent.click(screen.getByLabelText("Enter model ID manually"));
    expect(screen.getByLabelText("Model ID")).toHaveValue("explicit-model");
    expect(screen.getByRole("button", { name: "Download YAML" })).toBeEnabled();
  });

  it("refreshes the dropdown from the selected connection and invalidates a removed model", async () => {
    await renderWorkspace();
    vi.mocked(inferenceRequest).mockResolvedValueOnce({ items: [{ id: "Exact/new-model" }] } as never);
    fireEvent.click(screen.getByRole("button", { name: "Refresh models" }));
    await screen.findByRole("option", { name: "Exact/new-model" });
    expect(inferenceRequest).toHaveBeenLastCalledWith("inference-connections/my-connection/model-catalog?refresh=true");
    expect(screen.getByLabelText("Model ID")).toHaveValue("");
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Model ID"), { target: { value: "Exact/new-model" } });
    expect(screen.getByRole("button", { name: "Download YAML" })).toBeEnabled();
  });

  it("loads a gateway's only active connection automatically and ignores the previous gateway's late response", async () => {
    let finishBuild!: (value: unknown) => void;
    vi.mocked(inferenceRequest).mockImplementation(async (path) => {
      if (path === "inference-gateways") return { items: [
        { id: "build", name: "Build", model_discovery: true },
        { id: "inference", name: "Second gateway", model_discovery: true },
      ] } as never;
      if (path === "inference-connections") return { items: [
        { id: "build-key", name: "Build key", gateway_id: "build" },
        { id: "inference-key", name: "Inference key", gateway_id: "inference" },
      ] } as never;
      if (path.includes("build-key/model-catalog")) return new Promise((resolve) => { finishBuild = resolve; }) as never;
      return { items: [{ id: "Exact/inference" }] } as never;
    });
    render(<DefinitionDetailWorkspace agentId="agent-1" />);
    await screen.findByRole("option", { name: "Build" });
    fireEvent.change(screen.getByLabelText("Gateway"), { target: { value: "build" } });
    expect(screen.getByLabelText("My connection")).toHaveValue("build-key");
    await waitFor(() => expect(inferenceRequest).toHaveBeenCalledWith("inference-connections/build-key/model-catalog?refresh=true"));
    fireEvent.change(screen.getByLabelText("Gateway"), { target: { value: "inference" } });
    expect(screen.getByLabelText("My connection")).toHaveValue("inference-key");
    await screen.findByRole("option", { name: "Exact/inference" });
    finishBuild({ items: [{ id: "Old/build" }] });
    await waitFor(() => expect(screen.getByLabelText("Model ID")).not.toBeDisabled());
    expect(screen.queryByRole("option", { name: "Old/build" })).not.toBeInTheDocument();
  });

  it("offers manual entry on discovery failure and restores the dropdown after refresh", async () => {
    const original = vi.mocked(inferenceRequest).getMockImplementation()!;
    vi.mocked(inferenceRequest).mockImplementation(async (path) => {
      if (path.includes("/model-catalog")) throw new Error("Discovery unavailable");
      return original(path) as never;
    });
    render(<DefinitionDetailWorkspace agentId="agent-1" />);
    await screen.findByRole("option", { name: "Build" });
    fireEvent.change(screen.getByLabelText("Gateway"), { target: { value: "build" } });
    await screen.findByText(/Model discovery is unavailable/);
    expect(screen.getByRole("textbox", { name: "Model ID" })).toBeEnabled();
    vi.mocked(inferenceRequest).mockResolvedValueOnce({ items: [{ id: "nvidia/llama" }] } as never);
    fireEvent.click(screen.getByRole("button", { name: "Refresh models" }));
    await screen.findByRole("option", { name: "nvidia/llama" });
    expect(screen.getByRole("combobox", { name: "Model ID" })).toBeEnabled();
  });

  it("filters incompatible capabilities and prevents manual entry from bypassing them", async () => {
    const original = vi.mocked(inferenceRequest).getMockImplementation()!;
    vi.mocked(inferenceRequest).mockImplementation(async (path) => {
      if (!path.includes("/model-catalog")) return original(path) as never;
      return { items: [
        { id: "nvidia/llama", capabilities: { chat: true, tools: true, images: false, streaming: true, temperature: true } },
        { id: "Exact/embedding", capabilities: { chat: false } },
        { id: "Exact/no-tools", capabilities: { chat: true, tools: false } },
        { id: "Exact/unknown" },
      ] } as never;
    });
    await renderWorkspace();
    expect(screen.queryByRole("option", { name: "Exact/embedding" })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "Exact/no-tools" })).not.toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Exact/unknown" })).toBeVisible();
    expect(screen.getByRole("group", { name: "Required capabilities confirmed" })).toBeVisible();
    expect(screen.getByText(/2 models hidden/)).toBeVisible();
    expect(screen.queryByText(/Capabilities not confirmed for this model/)).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Model ID"), { target: { value: "Exact/unknown" } });
    expect(screen.getByText(/Capabilities not confirmed for this model/)).toBeVisible();
    fireEvent.click(screen.getByLabelText("Enter model ID manually"));
    fireEvent.change(screen.getByLabelText("Model ID"), { target: { value: "Exact/embedding" } });
    expect(screen.getByText(/This model cannot run this agent: unsupported chat/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
  });

  it("requires image support when a tool the launch requirements name is selected", async () => {
    vi.mocked(agentsApi.launchRequirements).mockResolvedValue({ collection_required_tools: [], image_input_required_tools: ["ship_analyze"] });
    const original = vi.mocked(inferenceRequest).getMockImplementation()!;
    vi.mocked(inferenceRequest).mockImplementation(async (path) => {
      if (!path.includes("/model-catalog")) return original(path) as never;
      return { items: [{ id: "nvidia/llama", capabilities: { chat: true, tools: true, images: false } }] } as never;
    });
    vi.mocked(agentsApi.definitionOptions).mockResolvedValue({ model_ids: [], skills: ["skills/imagery"], tools: ["catalog_search", "ship_analyze"] });
    await renderWorkspace();
    fireEvent.click(screen.getByRole("button", { name: "Allowed tools" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "ship_analyze" }));
    expect(screen.getByText(/This model cannot run this agent: unsupported images/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Launch agent" })).toBeDisabled();
    expect(screen.queryByRole("option", { name: "nvidia/llama" })).not.toBeInTheDocument();
  });

  it("starts a zero-temperature built-in template at 0.3 and submits the user-selected value", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, temperature: 0 });
    await renderWorkspace();
    expect(screen.getByLabelText("Temperature")).toHaveValue(0.3);
    fireEvent.change(screen.getByLabelText("Temperature"), { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: "Save as reusable definition" }));
    await waitFor(() => expect(agentsApi.copyDefinition).toHaveBeenCalledWith("agent-1", "custom-guide", expect.objectContaining({ temperature: 0 }), undefined));
  });

  it("preserves a saved custom definition's zero temperature", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, custom: true, temperature: 0 });
    await renderWorkspace();
    expect(screen.getByLabelText("Temperature")).toHaveValue(0);
  });

  it("retries option discovery without discarding unsaved edits", async () => {
    vi.mocked(agentsApi.definitionOptions).mockRejectedValueOnce(new Error("unavailable"));
    await renderWorkspace();
    expect(await screen.findByText("Could not load models, tools, and skills.")).toBeVisible();
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "Keep these edits" } });
    expect(screen.getByRole("button", { name: "Skills" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Download YAML" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Retry editor options" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Skills" })).toBeEnabled());
    expect(screen.getByLabelText("Description")).toHaveValue("Keep these edits");
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeEnabled();
  });

  it("requires nonempty tool and skill selections", async () => {
    await renderWorkspace();
    await screen.findByLabelText("Description");
    fireEvent.click(screen.getByRole("button", { name: "Remove skills/imagery" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove catalog_search" }));
    expect(screen.getByText("Select at least one skill.")).toBeVisible();
    expect(screen.getByText("Select at least one tool.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeDisabled();
  });

  it.each(["active", "deprecated", "archived"])("saves the %s lifecycle selected from the dropdown", async (lifecycle) => {
    await renderWorkspace();
    await screen.findByLabelText("Lifecycle");
    expect(screen.getByRole("option", { name: "Active" })).toBeVisible();
    expect(screen.getByRole("option", { name: "Deprecated" })).toBeVisible();
    expect(screen.getByRole("option", { name: "Archived" })).toBeVisible();
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "Lifecycle edit" } });
    fireEvent.change(screen.getByLabelText("Lifecycle"), { target: { value: lifecycle } });
    fireEvent.click(screen.getByRole("button", { name: "Update definition lifecycle" }));
    await waitFor(() => expect(agentsApi.updateDefinitionProfile).toHaveBeenCalledWith("agent-1", lifecycle));
    expect(agentsApi.copyDefinition).not.toHaveBeenCalled();
  });

  it("keeps unavailable selections removable so an older definition can be repaired", async () => {
    vi.mocked(agentsApi.getDefinition).mockResolvedValue({ ...definition, skills: ["skills/imagery", "old-skill"], allowed_tools: ["catalog_search", "old-tool"] });
    await renderWorkspace();
    expect(await screen.findByText("old-skill (unavailable)")).toBeVisible();
    expect(screen.getByText("old-tool (unavailable)")).toBeVisible();
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Remove old-skill" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove old-tool" }));
    expect(screen.getByRole("button", { name: "Save as reusable definition" })).toBeEnabled();
  });
});
