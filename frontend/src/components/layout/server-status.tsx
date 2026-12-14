"use client";

import { useTranslations } from "next-intl";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useServerStatus } from "@/hooks/use-server-status";
import { cn } from "@/lib/utils";

const DOT = {
  checking: "bg-muted-foreground/40",
  online: "bg-success",
  waking: "bg-warning animate-pulse",
  offline: "bg-destructive",
} as const;

export function ServerStatus() {
  const t = useTranslations("server");
  const { state } = useServerStatus();
  const label = t(state);
  const detail =
    state === "waking" ? t("wakingDetail") : state === "offline" ? t("offlineDetail") : null;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          role="status"
          className="inline-flex items-center gap-2 rounded-md px-2 py-1 text-xs text-muted-foreground"
        >
          <span className={cn("size-2 rounded-full", DOT[state])} aria-hidden />
          <span className="hidden lg:inline">{label}</span>
          <span className="sr-only lg:hidden">{label}</span>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-64">{detail ?? label}</TooltipContent>
    </Tooltip>
  );
}
