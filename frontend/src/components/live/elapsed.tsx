"use client";

import { useEffect, useState } from "react";

import { clock } from "@/lib/format";

export function Elapsed({ from, until }: { from: number | null; until: number | null }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (from === null || until !== null) return;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [from, until]);
  const seconds = from === null ? 0 : ((until ?? now) - from) / 1000;
  return <span className="tabular font-mono text-sm">{clock(seconds)}</span>;
}
