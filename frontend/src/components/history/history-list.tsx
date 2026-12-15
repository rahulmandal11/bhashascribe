"use client";

import { FileAudio, Mic, MoreHorizontal, Trash2 } from "lucide-react";
import { useFormatter, useTranslations } from "next-intl";
import Link from "next/link";
import { useEffect, useState } from "react";

import { languageName } from "@/components/language-select";
import { PageHero } from "@/components/layout/page-hero";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { clock } from "@/lib/format";
import {
  HISTORY_CHANGED,
  clearHistory,
  deleteEntry,
  listEntries,
  type HistoryEntry,
} from "@/lib/history";

import { RenameDialog } from "./rename-dialog";

export function useHistory(): HistoryEntry[] | null {
  const [entries, setEntries] = useState<HistoryEntry[] | null>(null);
  useEffect(() => {
    const load = () => void listEntries().then(setEntries, () => setEntries([]));
    load();
    window.addEventListener(HISTORY_CHANGED, load);
    return () => window.removeEventListener(HISTORY_CHANGED, load);
  }, []);
  return entries;
}

export function HistoryList() {
  const t = useTranslations("history");
  const tLang = useTranslations("languages");
  const format = useFormatter();
  const entries = useHistory();
  const [renaming, setRenaming] = useState<HistoryEntry | null>(null);

  return (
    <>
      <PageHero title={t("title")} subtitle={t("subtitle")} width="max-w-4xl" />
      <div className="mx-auto max-w-4xl px-4 py-6 sm:px-6 md:py-10">
        <div className="mb-4 flex justify-end empty:hidden">
          {entries && entries.length > 0 && (
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" size="sm" className="text-destructive">
                  <Trash2 />
                  {t("deleteAll")}
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>{t("deleteAll")}</AlertDialogTitle>
                  <AlertDialogDescription>{t("confirmDeleteAll")}</AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>{t("cancel")}</AlertDialogCancel>
                  <AlertDialogAction variant="destructive" onClick={() => void clearHistory()}>
                    {t("delete")}
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
        </div>

        {entries === null ? (
          <div className="space-y-2">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} className="h-16 w-full" />
            ))}
          </div>
        ) : entries.length === 0 ? (
          <p className="rounded-lg border border-dashed px-4 py-12 text-center text-muted-foreground">
            {t("empty")}
          </p>
        ) : (
          <ul className="divide-y rounded-lg border">
            {entries.map((entry) => {
              const Icon = entry.mode === "live" ? Mic : FileAudio;
              const { language, durationSec } = entry.transcript;
              return (
                <li
                  key={entry.id}
                  className="relative flex items-center gap-3 px-4 py-3 hover:bg-muted/40"
                >
                  <Icon className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                  <div className="min-w-0 flex-1">
                    <Link
                      href={`/history/${entry.id}`}
                      lang={language ?? undefined}
                      className="script-text block truncate font-medium after:absolute after:inset-0"
                    >
                      {entry.title}
                    </Link>
                    <p className="text-xs text-muted-foreground">
                      {t(entry.mode)} · {languageName(tLang, language)}
                      {durationSec ? ` · ${clock(durationSec)}` : ""} ·{" "}
                      {format.dateTime(entry.createdAt, {
                        dateStyle: "medium",
                        timeStyle: "short",
                      })}
                    </p>
                  </div>
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        className="relative z-10"
                        aria-label={entry.title}
                      >
                        <MoreHorizontal />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem asChild>
                        <Link href={`/history/${entry.id}`}>{t("open")}</Link>
                      </DropdownMenuItem>
                      <DropdownMenuItem onSelect={() => setRenaming(entry)}>
                        {t("rename")}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        variant="destructive"
                        onSelect={() => void deleteEntry(entry.id)}
                      >
                        {t("delete")}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </li>
              );
            })}
          </ul>
        )}
        <RenameDialog entry={renaming} onClose={() => setRenaming(null)} />
      </div>
    </>
  );
}
