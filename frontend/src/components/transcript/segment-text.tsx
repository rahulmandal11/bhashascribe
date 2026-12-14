"use client";

import { useTranslations } from "next-intl";
import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";

import { editSegmentText, type TranscriptSegment } from "@/lib/transcript";
import { cn } from "@/lib/utils";

export const LOW_CONFIDENCE = 0.5;

interface Props {
  segment: TranscriptSegment;
  language: string | null;
  roman: boolean;
  highlightLow: boolean;
  onEdit?: (segment: TranscriptSegment) => void;
}

/**
 * One segment's text. Clicking a word opens the segment for editing with that
 * word selected; the edit keeps the segment's timestamps.
 */
export function SegmentText({ segment, language, roman, highlightLow, onEdit }: Props) {
  const t = useTranslations("result");
  const [editing, setEditing] = useState<{ start: number; end: number } | null>(null);
  const area = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = area.current;
    if (!editing || !el) return;
    el.focus();
    el.setSelectionRange(editing.start, editing.end);
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [editing]);

  const showRoman = roman && !segment.edited && segment.textRoman;
  if (showRoman) {
    return <p className="leading-relaxed">{segment.textRoman}</p>;
  }

  if (editing && onEdit) {
    const commit = () => {
      const value = area.current?.value ?? segment.text;
      setEditing(null);
      if (value.trim() !== segment.text) onEdit(editSegmentText(segment, value));
    };
    const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        commit();
      } else if (event.key === "Escape") {
        event.preventDefault();
        setEditing(null);
      }
    };
    return (
      <textarea
        ref={area}
        defaultValue={segment.text}
        lang={language ?? undefined}
        aria-label={t("editHint")}
        onBlur={commit}
        onKeyDown={onKey}
        onInput={(e) => {
          e.currentTarget.style.height = "auto";
          e.currentTarget.style.height = `${e.currentTarget.scrollHeight}px`;
        }}
        rows={1}
        className="script-text -mx-1.5 block w-[calc(100%+0.75rem)] resize-none rounded-md border bg-background px-1.5 py-0.5 ring-ring/40 outline-none focus:ring-2"
      />
    );
  }

  // Character offsets of each word in segment.text, to select the clicked one.
  const offsets: { start: number; end: number }[] = [];
  let cursor = 0;
  for (const word of segment.words) {
    const at = segment.text.indexOf(word.word, cursor);
    const start = at >= 0 ? at : cursor;
    offsets.push({ start, end: start + word.word.length });
    cursor = start + word.word.length;
  }

  const open = (range: { start: number; end: number }) => (event: MouseEvent) => {
    if (!onEdit || window.getSelection()?.toString()) return;
    event.stopPropagation();
    setEditing(range);
  };

  const editable = Boolean(onEdit);
  return (
    <p
      lang={language ?? undefined}
      className={cn(
        "script-text",
        editable && "-mx-1.5 cursor-text rounded-md px-1.5 transition-colors hover:bg-muted/60",
      )}
      tabIndex={editable ? 0 : undefined}
      role={editable ? "button" : undefined}
      aria-label={editable ? `${t("editHint")} ${segment.text}` : undefined}
      onClick={
        editable ? open({ start: segment.text.length, end: segment.text.length }) : undefined
      }
      onKeyDown={
        editable
          ? (event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                setEditing({ start: segment.text.length, end: segment.text.length });
              }
            }
          : undefined
      }
    >
      {segment.words.length
        ? segment.words.map((word, i) => {
            const unsure = highlightLow && word.probability < LOW_CONFIDENCE;
            return (
              <span key={i}>
                <span
                  onClick={editable ? open(offsets[i]) : undefined}
                  title={unsure ? `${Math.round(word.probability * 100)}%` : undefined}
                  className={cn(
                    unsure &&
                      "underline decoration-warning decoration-dotted decoration-2 underline-offset-[5px]",
                  )}
                >
                  {word.word}
                </span>{" "}
              </span>
            );
          })
        : segment.text}
    </p>
  );
}
