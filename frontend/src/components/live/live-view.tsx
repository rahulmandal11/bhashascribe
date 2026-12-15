"use client";

import { AlertCircle, Info, Maximize2, RotateCcw } from "lucide-react";
import { useTranslations } from "next-intl";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { LanguageSelect, languageName } from "@/components/language-select";
import { PageHero } from "@/components/layout/page-hero";
import { Feedback } from "@/components/transcript/feedback";
import {
  TranscriptToolbar,
  transcriptForClipboard,
} from "@/components/transcript/transcript-toolbar";
import {
  TranscriptView,
  useStickToBottom,
  type ViewOptions,
} from "@/components/transcript/transcript-view";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { useLiveTranscription } from "@/hooks/use-live-transcription";
import { useShortcuts } from "@/hooks/use-shortcuts";
import type { LanguageChoice } from "@/lib/api/types";
import { copyText } from "@/lib/download";
import { percent, slug } from "@/lib/format";
import { newId, saveEntry, titleFor, updateTranscript } from "@/lib/history";
import type { LiveFailure } from "@/lib/live/session";
import { cn } from "@/lib/utils";

import { CaptionMode } from "./caption-mode";
import { Elapsed } from "./elapsed";
import { LevelMeter } from "./level-meter";
import { MicButton } from "./mic-button";

const ACTIVE = new Set(["starting-mic", "waking-server", "connecting", "live", "reconnecting"]);

export function LiveView() {
  const t = useTranslations("live");
  const tLang = useTranslations("languages");
  const tHistory = useTranslations("history");
  const tResult = useTranslations("result");
  const live = useLiveTranscription();
  const [language, setLanguage] = useState<LanguageChoice>("auto");
  const [translate, setTranslate] = useState(true);
  const [view, setView] = useState<ViewOptions>({ roman: false, highlightLow: true });
  const [captions, setCaptions] = useState(false);
  const savedId = useRef<string | null>(null);

  const { status, transcript, partial } = live;
  const active = ACTIVE.has(status);
  const finishing = status === "finishing";
  const done = status === "stopped" && transcript.segments.length > 0;
  const scroller = useStickToBottom<HTMLDivElement>(
    `${transcript.segments.length}-${partial?.text}-${partial?.committed}`,
  );

  const toggle = useCallback(() => {
    if (active) {
      live.stop();
    } else if (!finishing) {
      savedId.current = null;
      void live.start({ language, translate });
    }
  }, [active, finishing, live, language, translate]);

  const copy = useCallback(async () => {
    if (!transcript.segments.length) return;
    if (await copyText(transcriptForClipboard(transcript))) toast.success(tResult("copied"));
  }, [transcript, tResult]);

  useShortcuts({ toggle, copy });

  // Save each finished session to local history, and keep later edits in step.
  useEffect(() => {
    if (!done) return;
    if (savedId.current) {
      void updateTranscript(savedId.current, transcript);
      return;
    }
    const id = newId();
    savedId.current = id;
    void saveEntry({
      id,
      title: titleFor(transcript, tHistory("untitled")),
      mode: "live",
      createdAt: Date.now(),
      transcript,
    });
  }, [done, transcript, tHistory]);

  const statusLabel = t(`status.${status}`);
  const detected = transcript.language;

  return (
    <>
      <PageHero title={t("title")} subtitle={t("subtitle")} />
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 md:py-10">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_17rem]">
          <aside className="space-y-5 lg:order-last">
            <div className="grid grid-cols-1 items-end gap-4 sm:grid-cols-[minmax(0,1fr)_auto] lg:grid-cols-1">
              <div className="space-y-2">
                <Label htmlFor="live-language">{t("spokenLanguage")}</Label>
                <LanguageSelect
                  id="live-language"
                  value={language}
                  onChange={setLanguage}
                  disabled={active || finishing}
                />
              </div>
              <div className="flex h-9 items-center gap-2">
                <Switch
                  id="live-translate"
                  checked={translate}
                  onCheckedChange={setTranslate}
                  disabled={active || finishing}
                />
                <Label htmlFor="live-translate" className="font-normal">
                  {t("translate")}
                </Label>
              </div>
            </div>

            {live.failure && <FailureMessage failure={live.failure} onRetry={toggle} />}
            {live.notice && (
              <Message icon={<Info />} tone="muted">
                {t("limitReached")}
              </Message>
            )}
            {live.hint && status === "live" && (
              <Message icon={<AlertCircle />} tone="warning">
                {t(`hints.${live.hint}`)}
              </Message>
            )}

            {done && <Feedback key={live.startedAt ?? 0} transcript={transcript} />}

            <div className="hidden space-y-3 text-xs text-muted-foreground lg:block">
              <p>{t("privacy")}</p>
              <Shortcuts />
            </div>
          </aside>

          <section
            aria-label={t("title")}
            className="flex min-h-[55dvh] flex-col rounded-lg border bg-card lg:h-[calc(100dvh-13rem)] lg:min-h-[28rem]"
          >
            <div className="flex min-h-12 flex-wrap items-center gap-x-3 gap-y-2 border-b px-4 py-2">
              {detected ? (
                <Badge variant="secondary" className="font-normal">
                  {languageName(tLang, detected)}
                  {transcript.languageConfidence !== null && language === "auto" && (
                    <span className="text-muted-foreground">
                      · {t("confidence", { value: percent(transcript.languageConfidence) })}
                    </span>
                  )}
                </Badge>
              ) : (
                <span className="text-sm text-muted-foreground">{t("title")}</span>
              )}
              {done ? (
                <TranscriptToolbar
                  transcript={transcript}
                  options={view}
                  onOptions={setView}
                  fileName={slug(titleFor(transcript, "live"), "live")}
                  className="flex-1"
                >
                  <Button variant="ghost" size="sm" onClick={live.reset}>
                    <RotateCcw />
                    <span className="hidden sm:inline">{t("newSession")}</span>
                  </Button>
                </TranscriptToolbar>
              ) : (
                <Button
                  variant="ghost"
                  size="sm"
                  className="ml-auto"
                  onClick={() => setCaptions(true)}
                  disabled={!active && !transcript.segments.length}
                >
                  <Maximize2 />
                  {t("captionMode")}
                </Button>
              )}
            </div>

            <div
              ref={scroller}
              className="flex-1 overflow-y-auto px-4 py-5 sm:px-6"
              aria-live="polite"
              aria-busy={active}
            >
              {transcript.segments.length || partial ? (
                <TranscriptView
                  transcript={transcript}
                  partial={partial}
                  options={view}
                  onEdit={done ? live.edit : undefined}
                />
              ) : (
                <div className="grid h-full place-items-center text-center text-muted-foreground">
                  <p className="max-w-xs">{status === "live" ? t("listening") : t("empty")}</p>
                </div>
              )}
            </div>

            <div className="sticky bottom-0 flex items-center gap-4 rounded-b-lg border-t bg-card px-4 py-3">
              <MicButton
                active={active}
                busy={finishing || status === "connecting" || status === "waking-server"}
                onClick={toggle}
                label={active ? t("stop") : t("start")}
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-sm font-medium">
                  {status === "live" && (
                    <span className="size-2 rounded-full bg-live" aria-hidden />
                  )}
                  <span className="line-clamp-2" role="status">
                    {status === "idle" ? t("startHint") : statusLabel}
                  </span>
                </div>
                <div className="mt-0.5 flex items-center gap-3 text-muted-foreground">
                  <Elapsed from={live.startedAt} until={live.stoppedAt} />
                  {status === "waking-server" && (
                    <span className="truncate text-xs">{t("status.waking-server")}…</span>
                  )}
                </div>
              </div>
              <LevelMeter rms={live.level} active={status === "live"} label={t("level")} />
            </div>
          </section>
        </div>

        {captions && (
          <CaptionMode
            transcript={transcript}
            partial={partial}
            roman={view.roman}
            onClose={() => setCaptions(false)}
          />
        )}
      </div>
    </>
  );
}

function Message({
  icon,
  tone,
  children,
}: {
  icon: React.ReactNode;
  tone: "warning" | "error" | "muted";
  children: React.ReactNode;
}) {
  return (
    <div
      role={tone === "muted" ? "status" : "alert"}
      className={cn(
        "flex gap-2.5 rounded-md border px-3 py-2.5 text-sm [&_svg]:mt-0.5 [&_svg]:size-4 [&_svg]:shrink-0",
        tone === "warning" && "border-warning/40 bg-warning/8",
        tone === "error" && "border-destructive/30 bg-destructive/6",
        tone === "muted" && "bg-muted/50",
      )}
    >
      {icon}
      <div className="space-y-2">{children}</div>
    </div>
  );
}

function FailureMessage({ failure, onRetry }: { failure: LiveFailure; onRetry: () => void }) {
  const t = useTranslations("live");
  const text =
    failure.kind === "server"
      ? t("errors.server", { message: failure.message })
      : t(`errors.${failure.kind}`);
  return (
    <Message icon={<AlertCircle />} tone="error">
      <p>{text}</p>
      <div className="flex gap-2">
        {failure.kind !== "unsupported" && failure.kind !== "mic-unavailable" && (
          <Button size="xs" variant="outline" onClick={onRetry}>
            {t("retry")}
          </Button>
        )}
        {(failure.kind === "busy" || failure.kind === "network") && (
          <Button size="xs" variant="outline" asChild>
            <Link href="/file">{t("useFile")}</Link>
          </Button>
        )}
      </div>
    </Message>
  );
}

function Shortcuts() {
  const t = useTranslations("shortcuts");
  const rows = [
    ["Space", t("space")],
    ["Ctrl C", t("copy")],
    ["Esc", t("escape")],
  ];
  return (
    <dl className="space-y-1.5">
      <dt className="font-medium text-foreground/80">{t("title")}</dt>
      {rows.map(([key, label]) => (
        <dd key={key} className="flex items-center gap-2">
          <kbd className="rounded border bg-muted px-1.5 py-0.5 font-mono text-[11px]">{key}</kbd>
          <span>{label}</span>
        </dd>
      ))}
    </dl>
  );
}
