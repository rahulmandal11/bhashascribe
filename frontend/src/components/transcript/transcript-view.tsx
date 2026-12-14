"use client";

import { useTranslations } from "next-intl";
import { useEffect, useRef } from "react";

import type { LivePartial } from "@/hooks/use-live-transcription";
import { clock } from "@/lib/format";
import type { Transcript, TranscriptSegment } from "@/lib/transcript";
import { cn } from "@/lib/utils";

import { ListenButton } from "./listen-button";
import { SegmentText } from "./segment-text";

export interface ViewOptions {
  roman: boolean;
  highlightLow: boolean;
}

interface Props {
  transcript: Transcript;
  options: ViewOptions;
  onEdit?: (segment: TranscriptSegment) => void;
  /** Live: the sentence in progress, shown after the finals. */
  partial?: LivePartial | null;
  /** File: current playback time, to highlight and to seek. */
  currentTime?: number;
  onSeek?: (seconds: number) => void;
  empty?: string;
  className?: string;
}

function isActive(time: number | undefined, start: number, end: number): boolean {
  return time !== undefined && time >= start && time < end;
}

export function TranscriptView({
  transcript,
  options,
  onEdit,
  partial,
  currentTime,
  onSeek,
  empty,
  className,
}: Props) {
  const t = useTranslations("result");
  const { segments, translationSegments, language } = transcript;
  const hasInline = segments.some((s) => s.translation);
  const hasColumn = translationSegments.length > 0;

  if (!segments.length && !hasColumn && !partial) {
    return <p className={cn("text-muted-foreground", className)}>{empty}</p>;
  }

  const timestamp = (start: number) =>
    onSeek ? (
      <button
        type="button"
        onClick={() => onSeek(start)}
        aria-label={t("playFrom", { time: clock(start) })}
        className="tabular mt-1 w-11 shrink-0 self-start text-left font-mono text-xs text-muted-foreground hover:text-foreground"
      >
        {clock(start)}
      </button>
    ) : (
      <span className="tabular mt-1 w-11 shrink-0 self-start font-mono text-xs text-muted-foreground">
        {clock(start)}
      </span>
    );

  const transcriptColumn = (
    <ol className="space-y-3">
      {segments.map((segment) => (
        <li
          key={segment.key}
          data-active={isActive(currentTime, segment.start, segment.end) || undefined}
          className={cn(
            "-mx-2 rounded-md px-2 py-1 transition-colors data-[active]:bg-primary/8",
            hasInline && "grid grid-cols-1 gap-x-6 gap-y-1 md:grid-cols-2",
          )}
        >
          <div className="flex gap-3">
            {timestamp(segment.start)}
            <div className="min-w-0 flex-1 text-[1.0625rem]">
              <SegmentText
                segment={segment}
                language={language}
                roman={options.roman}
                highlightLow={options.highlightLow}
                onEdit={onEdit}
              />
            </div>
          </div>
          {hasInline && (
            <div className="flex items-start gap-1 pl-14 text-muted-foreground md:pl-0" lang="en">
              {segment.translation ? (
                <>
                  <p className="flex-1 leading-relaxed">{segment.translation}</p>
                  <ListenButton text={segment.translation} />
                </>
              ) : (
                <span className="mt-2 h-3 w-2/3 animate-pulse rounded bg-muted" aria-hidden />
              )}
            </div>
          )}
        </li>
      ))}
      {partial && (
        <li className="-mx-2 flex gap-3 px-2 py-1" aria-live="off">
          <span className="w-11 shrink-0" />
          <p lang={language ?? undefined} className="script-text flex-1 text-[1.0625rem]">
            {partial.committed && <span className="text-foreground/75">{partial.committed} </span>}
            <span className="text-muted-foreground">{partial.text}</span>
          </p>
        </li>
      )}
    </ol>
  );

  if (!hasColumn) return <div className={className}>{transcriptColumn}</div>;

  const translationColumn = (
    <ol className="space-y-3" lang="en">
      {translationSegments.map((segment, i) => (
        <li
          key={i}
          data-active={isActive(currentTime, segment.start, segment.end) || undefined}
          className="-mx-2 flex gap-3 rounded-md px-2 py-1 transition-colors data-[active]:bg-primary/8"
        >
          {timestamp(segment.start)}
          <p className="flex-1 leading-relaxed">{segment.text}</p>
          <ListenButton text={segment.text} />
        </li>
      ))}
    </ol>
  );

  if (!segments.length) return <div className={className}>{translationColumn}</div>;
  return (
    <div className={cn("grid grid-cols-1 gap-8 lg:grid-cols-2", className)}>
      <section aria-label={t("transcript")}>
        <h3 className="mb-3 text-xs font-medium tracking-wide text-muted-foreground uppercase">
          {t("transcript")}
        </h3>
        {transcriptColumn}
      </section>
      <section aria-label={t("translation")}>
        <h3 className="mb-3 text-xs font-medium tracking-wide text-muted-foreground uppercase">
          {t("translation")}
        </h3>
        {translationColumn}
      </section>
    </div>
  );
}

/** Keeps a scroll container pinned to the bottom while the user is near it. */
export function useStickToBottom<T extends HTMLElement>(dependency: unknown) {
  const ref = useRef<T>(null);
  const pinned = useRef(true);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onScroll = () => {
      pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, []);
  useEffect(() => {
    const el = ref.current;
    if (el && pinned.current) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [dependency]);
  return ref;
}
