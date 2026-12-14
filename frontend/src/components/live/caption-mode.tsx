"use client";

import { Minus, Plus, X } from "lucide-react";
import { useTranslations } from "next-intl";
import { useEffect, useRef, useState } from "react";

import type { LivePartial } from "@/hooks/use-live-transcription";
import type { Transcript } from "@/lib/transcript";

const SIZES = [28, 36, 44, 56, 72];

/** Full-screen, high-contrast captions of the latest few sentences. */
export function CaptionMode({
  transcript,
  partial,
  roman,
  onClose,
}: {
  transcript: Transcript;
  partial: LivePartial | null;
  roman: boolean;
  onClose: () => void;
}) {
  const t = useTranslations("caption");
  const root = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState(2);

  useEffect(() => {
    const el = root.current;
    el?.requestFullscreen?.().catch(() => undefined);
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    const onFullscreen = () => {
      if (!document.fullscreenElement) onClose();
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("fullscreenchange", onFullscreen);
      if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined);
    };
  }, [onClose]);

  const lines = transcript.segments.slice(-3).map((s) => ({
    key: s.key,
    text: roman && !s.edited && s.textRoman ? s.textRoman : s.text,
    translation: s.translation,
  }));

  return (
    <div
      ref={root}
      role="dialog"
      aria-modal="true"
      aria-label={t("waiting")}
      className="fixed inset-0 z-50 flex flex-col bg-black text-white"
    >
      <div className="flex items-center justify-end gap-2 p-4">
        <button
          type="button"
          onClick={() => setSize((s) => Math.max(0, s - 1))}
          aria-label={t("smaller")}
          className="grid size-11 place-items-center rounded-full border border-white/25 hover:bg-white/10"
        >
          <Minus className="size-5" />
        </button>
        <button
          type="button"
          onClick={() => setSize((s) => Math.min(SIZES.length - 1, s + 1))}
          aria-label={t("larger")}
          className="grid size-11 place-items-center rounded-full border border-white/25 hover:bg-white/10"
        >
          <Plus className="size-5" />
        </button>
        <button
          type="button"
          onClick={onClose}
          aria-label={t("exit")}
          className="grid size-11 place-items-center rounded-full border border-white/25 hover:bg-white/10"
        >
          <X className="size-5" />
        </button>
      </div>
      <div
        aria-live="polite"
        lang={transcript.language ?? undefined}
        className="script-text flex flex-1 flex-col justify-end gap-4 overflow-hidden px-6 pb-12 sm:px-16"
        style={{ fontSize: SIZES[size], lineHeight: 1.35 }}
      >
        {lines.length === 0 && !partial && <p className="text-white/50">{t("waiting")}</p>}
        {lines.map((line) => (
          <div key={line.key}>
            <p className="font-medium">{line.text}</p>
            {line.translation && (
              <p lang="en" className="mt-1 text-[0.6em] text-yellow-200">
                {line.translation}
              </p>
            )}
          </div>
        ))}
        {partial && (
          <p className="text-white/70">
            {partial.committed} <span className="text-white/50">{partial.text}</span>
          </p>
        )}
      </div>
    </div>
  );
}
