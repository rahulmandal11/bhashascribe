"use client";

import { useQuery } from "@tanstack/react-query";

import { getHealth } from "@/lib/api/client";
import type { HealthResponse } from "@/lib/api/types";

export type ServerState = "checking" | "online" | "waking" | "offline";

export function useServerStatus(): { state: ServerState; health: HealthResponse | undefined } {
  const query = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => getHealth(signal),
    // Poll quickly while the free server is starting, slowly once it is up.
    refetchInterval: (q) => (q.state.data?.model_loaded ? 30_000 : 4_000),
    retry: false,
  });
  if (query.isPending) return { state: "checking", health: undefined };
  if (query.isError) return { state: "offline", health: undefined };
  return { state: query.data.model_loaded ? "online" : "waking", health: query.data };
}
