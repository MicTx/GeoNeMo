// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { newRequestId } from "@/lib/request-id";
import { createContext, useContext, useEffect, useState } from "react";

const GkbSession = createContext("initial");
export const useGkbSession = () => useContext(GkbSession);
export const useServiceSession = useGkbSession;

export function QueryProvider({ children }: { children: React.ReactNode }) {
  const [client] = useState(() => new QueryClient({
    defaultOptions: {
      queries: { staleTime: 10_000, retry: 1, refetchOnWindowFocus: false },
    },
  }));
  const [session, setSession] = useState("pending");
  useEffect(() => {
    let identity: string | null = null;
    function change(event: Event) {
      const next = (event as CustomEvent<string>).detail;
      if (next === identity) return;
      identity = next;
      window.dispatchEvent(new Event("geonemo-gkb-reset"));
      void client.cancelQueries({queryKey: ["gkb"]});
      client.removeQueries({queryKey: ["gkb"]});
      void client.cancelQueries({queryKey: ["embedding-preview"]});
      client.removeQueries({queryKey: ["embedding-preview"]});
      setSession(newRequestId());
    }
    const unsubscribe = client.getQueryCache().subscribe(event => {
      if (event.type === "added" && event.query.queryKey[0] === "embedding-preview") {
        const previews = client.getQueryCache().findAll({queryKey: ["embedding-preview"]})
          .filter(query => query !== event.query && query.getObserversCount() === 0)
          .sort((a, b) => a.state.dataUpdatedAt - b.state.dataUpdatedAt);
        for (const query of previews.slice(0, Math.max(0, previews.length - 127))) client.getQueryCache().remove(query);
      }
      if (event.type !== "added" || event.query.queryKey[0] !== "gkb") return;
      const queries = client.getQueryCache().findAll({queryKey: ["gkb"]})
        .filter(query => query !== event.query && query.getObserversCount() === 0)
        .sort((a, b) => a.state.dataUpdatedAt - b.state.dataUpdatedAt);
      const details = queries.filter(query => query.queryKey[2] === "detail-v1");
      for (const query of details.slice(0, Math.max(0, details.length - 2))) client.getQueryCache().remove(query);
      for (const query of queries.slice(0, Math.max(0, queries.length - 10))) client.getQueryCache().remove(query);
    });
    window.addEventListener("geonemo-account", change);
    return () => { window.removeEventListener("geonemo-account", change); unsubscribe(); };
  }, [client]);
  return <QueryClientProvider client={client}><GkbSession.Provider value={session}>{children}</GkbSession.Provider></QueryClientProvider>;
}
