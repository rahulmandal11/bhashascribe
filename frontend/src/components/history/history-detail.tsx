"use client";

import { ArrowLeft, Pencil, Trash2 } from "lucide-react";
import { useFormatter, useTranslations } from "next-intl";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { languageName } from "@/components/language-select";
import { TranscriptToolbar } from "@/components/transcript/transcript-toolbar";
import { TranscriptView, type ViewOptions } from "@/components/transcript/transcript-view";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { slug } from "@/lib/format";
import {
  HISTORY_CHANGED,
  deleteEntry,
  getEntry,
  updateTranscript,
  type HistoryEntry,
} from "@/lib/history";
import type { TranscriptSegment } from "@/lib/transcript";

import { RenameDialog } from "./rename-dialog";

export function HistoryDetail({ id }: { id: string }) {
  const t = useTranslations("history");
  const tLang = useTranslations("languages");
  const format = useFormatter();
  const router = useRouter();
  const [entry, setEntry] = useState<HistoryEntry | null | undefined>(undefined);
  const [renaming, setRenaming] = useState(false);
  const [view, setView] = useState<ViewOptions>({ roman: false, highlightLow: true });

  useEffect(() => {
    const load = () => void getEntry(id).then((found) => setEntry(found ?? null));
    load();
    window.addEventListener(HISTORY_CHANGED, load);
    return () => window.removeEventListener(HISTORY_CHANGED, load);
  }, [id]);

  const edit = (segment: TranscriptSegment) => {
    if (!entry) return;
    const transcript = {
      ...entry.transcript,
      segments: entry.transcript.segments.map((s) => (s.key === segment.key ? segment : s)),
    };
    setEntry({ ...entry, transcript });
    void updateTranscript(entry.id, transcript);
  };

  return (
    <div className="mx-auto max-w-4xl px-4 py-6 sm:px-6 md:py-10">
      <Button variant="ghost" size="sm" asChild className="mb-4 -ml-2 text-muted-foreground">
        <Link href="/history">
          <ArrowLeft />
          {t("back")}
        </Link>
      </Button>

      {entry === undefined ? (
        <Skeleton className="h-40 w-full" />
      ) : entry === null ? (
        <p className="text-muted-foreground">{t("notFound")}</p>
      ) : (
        <div className="space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <h1
                lang={entry.transcript.language ?? undefined}
                className="script-text text-xl font-semibold tracking-tight"
              >
                {entry.title}
              </h1>
              <div className="mt-1 flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
                <Badge variant="secondary" className="font-normal">
                  {languageName(tLang, entry.transcript.language)}
                </Badge>
                <span>{t(entry.mode)}</span>
                {entry.source && <span className="truncate">· {entry.source}</span>}
                <span>
                  · {format.dateTime(entry.createdAt, { dateStyle: "medium", timeStyle: "short" })}
                </span>
              </div>
            </div>
            <div className="flex gap-1">
              <Button variant="ghost" size="sm" onClick={() => setRenaming(true)}>
                <Pencil />
                {t("rename")}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                className="text-destructive"
                onClick={() => {
                  if (window.confirm(t("confirmDelete"))) {
                    void deleteEntry(entry.id).then(() => router.push("/history"));
                  }
                }}
              >
                <Trash2 />
                {t("delete")}
              </Button>
            </div>
          </div>

          <TranscriptToolbar
            transcript={entry.transcript}
            options={view}
            onOptions={setView}
            fileName={slug(entry.title)}
          />
          <div className="rounded-lg border px-4 py-5 sm:px-6">
            <TranscriptView transcript={entry.transcript} options={view} onEdit={edit} />
          </div>
          <RenameDialog entry={renaming ? entry : null} onClose={() => setRenaming(false)} />
        </div>
      )}
    </div>
  );
}
