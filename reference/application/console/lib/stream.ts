// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

function dispatchSseFrames<T>(
  rawBuffer: string,
  onEvent: (event: T) => void,
  flush = false,
): string {
  const buffer = rawBuffer.replace(/\r\n/g, "\n");
  const frames = buffer.split("\n\n");
  const tail = flush ? "" : (frames.pop() ?? "");
  for (const frame of frames) {
    const data = frame
      .split("\n")
      .filter((line) => line.trimStart().startsWith("data:"))
      .map((line) => line.trimStart().slice(5).trimStart())
      .join("\n")
      .trim();
    if (!data) continue;
    try {
      onEvent(JSON.parse(data) as T);
    } catch {
      // Ignore malformed frames and SSE keepalive comments.
    }
  }
  return tail;
}

export async function streamJson<T>(
  url: string,
  body: unknown,
  onEvent: (event: T) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const detail = await response.text().catch(() => response.statusText);
    throw new Error(`${response.status}: ${detail}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    buffer = dispatchSseFrames(buffer, onEvent);
  }
  buffer += decoder.decode();
  dispatchSseFrames(buffer, onEvent, true);
}
