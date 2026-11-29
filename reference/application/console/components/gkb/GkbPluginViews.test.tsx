// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DeploymentProvider } from "@/components/capability-gate";
import { ALL_CAPABILITIES } from "@/lib/capability-fixtures";
import type { ConsolePlugin, GkbArtifactViewProps } from "@/plugins/registry";
import { withCapabilities } from "@/test-utils";
import { GkbPluginViews, gkbArtifactViews } from "./GkbPluginViews";

function FixtureView({ artifactId }: GkbArtifactViewProps) {
  return <section aria-label="Fixture view">{artifactId}</section>;
}

function plugin(load: () => Promise<typeof FixtureView>): ConsolePlugin {
  return {
    id: "fixture", title: "Fixture", requires: ["fixture_pack"], paths: [],
    gkbArtifactViews: [{ id: "fixture-view", title: "Fixture view", extension: "example.test/fixture/v1", load }],
  };
}

const withFixture = { project_id: "coast", extensions: { "example.test/fixture/v1": {} } };
const props = { artifactId: "gkb_fixture", contentHash: "a".repeat(64), metadata: withFixture };

describe("GKB artifact plugin views", () => {
  it("chooses enabled plugins' views for the extensions an artifact carries", () => {
    const fixture = plugin(async () => FixtureView);
    const enabled = new Set(["fixture_pack"]);
    expect(gkbArtifactViews(enabled, withFixture, [fixture]).map((view) => view.key)).toEqual(["fixture/fixture-view"]);
    expect(gkbArtifactViews(new Set(), withFixture, [fixture])).toEqual([]);
    expect(gkbArtifactViews(enabled, { extensions: { "example.test/other/v1": {} } }, [fixture])).toEqual([]);
    expect(gkbArtifactViews(enabled, { extensions: ["example.test/fixture/v1"] }, [fixture])).toEqual([]);
    expect(gkbArtifactViews(enabled, {}, [fixture])).toEqual([]);
  });

  it("registers the maritime Ship view for the Ship extension", () => {
    const views = gkbArtifactViews(new Set(ALL_CAPABILITIES), { extensions: { "geonemo.ship-detection/v4": {} } });
    expect(views.map((view) => view.key)).toEqual(["ship-findings/ship-findings"]);
  });

  it("loads an enabled plugin's view and renders nothing without plugins", async () => {
    const load = vi.fn(async () => FixtureView);
    const { unmount } = render(<GkbPluginViews {...props} plugins={[plugin(load)]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(await screen.findByRole("region", { name: "Fixture view" })).toHaveTextContent("gkb_fixture");
    expect(load).toHaveBeenCalledTimes(1);
    unmount();

    const { container } = render(<GkbPluginViews {...props} plugins={[]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(container).toBeEmptyDOMElement();
  });

  it("loads nothing until discovery is read", () => {
    const load = vi.fn(async () => FixtureView);
    const { container } = render(
      <DeploymentProvider value={{ status: "loading" }}><GkbPluginViews {...props} plugins={[plugin(load)]} /></DeploymentProvider>,
    );
    expect(container).toBeEmptyDOMElement();
    expect(load).not.toHaveBeenCalled();
  });

  it("contains a view that fails to load", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const load = vi.fn(async (): Promise<typeof FixtureView> => { throw new Error("chunk failed"); });
    render(<GkbPluginViews {...props} plugins={[plugin(load)]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Fixture view could not be shown.");
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(load).toHaveBeenCalledTimes(1);
    quiet.mockRestore();
  });

  it("tries a view that failed to load again on the same artifact when asked", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const load = vi.fn<() => Promise<typeof FixtureView>>()
      .mockRejectedValueOnce(new Error("chunk failed"))
      .mockResolvedValue(FixtureView);
    render(<GkbPluginViews {...props} plugins={[plugin(load)]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Fixture view could not be shown.");

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("region", { name: "Fixture view" })).toHaveTextContent("gkb_fixture");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(load).toHaveBeenCalledTimes(2);
    quiet.mockRestore();
  });

  it("tries a view that failed to load again for the next artifact", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const load = vi.fn<() => Promise<typeof FixtureView>>()
      .mockRejectedValueOnce(new Error("chunk failed"))
      .mockResolvedValue(FixtureView);
    const fixture = plugin(load);
    const { rerender } = render(<GkbPluginViews {...props} plugins={[fixture]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Fixture view could not be shown.");

    rerender(<GkbPluginViews {...props} artifactId="gkb_next" plugins={[fixture]} />);
    expect(await screen.findByRole("region", { name: "Fixture view" })).toHaveTextContent("gkb_next");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(load).toHaveBeenCalledTimes(2);
    quiet.mockRestore();
  });

  it("tries a view that failed to load again when the artifact's content changes", async () => {
    const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
    const load = vi.fn<() => Promise<typeof FixtureView>>()
      .mockRejectedValueOnce(new Error("chunk failed"))
      .mockResolvedValue(FixtureView);
    const fixture = plugin(load);
    const { rerender } = render(<GkbPluginViews {...props} plugins={[fixture]} />, {
      wrapper: withCapabilities(["fixture_pack"]),
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Fixture view could not be shown.");

    rerender(<GkbPluginViews {...props} contentHash={"b".repeat(64)} plugins={[fixture]} />);
    expect(await screen.findByRole("region", { name: "Fixture view" })).toHaveTextContent("gkb_fixture");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    quiet.mockRestore();
  });
});
