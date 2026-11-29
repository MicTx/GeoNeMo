// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Keep the browser's loopback origin while exercising the packaged Console.
import { createServer, request } from "node:http";

const target = new URL(process.env.GEONEMO_TEST_CONSOLE_UPSTREAM);
if (target.protocol !== "http:") throw new Error("The CI Console upstream must use private HTTP");

createServer((incoming, response) => {
  const upstream = request({
    hostname: target.hostname,
    port: target.port,
    method: incoming.method,
    path: incoming.url,
    // Preserve the browser origin for the real BFF's same-origin checks.
    headers: incoming.headers,
  }, (result) => {
    response.writeHead(result.statusCode, result.headers);
    result.pipe(response);
    response.on("close", () => result.destroy());
  });
  upstream.on("error", () => {
    if (!response.headersSent) response.writeHead(502);
    response.end("The packaged CI Console is unavailable");
  });
  incoming.on("aborted", () => upstream.destroy());
  incoming.pipe(upstream);
}).listen(3199, "127.0.0.1");
