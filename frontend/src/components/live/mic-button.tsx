"use client";

import { Loader2, Mic, Square } from "lucide-react";

import { cn } from "@/lib/utils";

export function MicButton({
  active,
  busy,
  onClick,
  label,
}: {
  active: boolean;
  busy: boolean;
  onClick: () => void;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      aria-pressed={active}
      className={cn(
        "relative grid size-14 shrink-0 place-items-center rounded-full transition-colors outline-none focus-visible:ring-4 focus-visible:ring-ring/50",
        active
          ? "bg-live text-white hover:bg-live/90"
          : "bg-primary text-primary-foreground hover:bg-primary/90",
      )}
    >
      {active && (
        <span className="absolute inset-0 animate-ping rounded-full bg-live/30 [animation-duration:2s]" />
      )}
      {busy ? (
        <Loader2 className="relative size-6 animate-spin" />
      ) : active ? (
        <Square className="relative size-5 fill-current" />
      ) : (
        <Mic className="relative size-6" />
      )}
    </button>
  );
}
