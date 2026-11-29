// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { RunConditions, defaultWakePolicy } from "./RunConditions";

it("starts with opt-in events and emits a bounded interval independently", () => {
  const changed = vi.fn();
  render(<RunConditions value={defaultWakePolicy} onChange={changed} canReadKnowledge={false} />);
  expect(screen.getByLabelText("Changes in selected collections")).not.toBeChecked();
  expect(screen.getByLabelText("Changes in selected knowledge project")).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Repeat every seconds"), { target: { value: "300" } });
  expect(changed).toHaveBeenCalledWith({ ...defaultWakePolicy, interval_seconds: 300 });
  expect(screen.getByLabelText("Repeat every seconds")).toHaveAttribute("min", "60");
});
