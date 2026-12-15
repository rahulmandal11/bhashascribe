"use client";

import { useMutation } from "@tanstack/react-query";
import { AlertCircle, Loader2, Play } from "lucide-react";
import { useTranslations } from "next-intl";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";

import { LanguageSelect, languageName } from "@/components/language-select";
import { PageHero } from "@/components/layout/page-hero";
import { Feedback } from "@/components/transcript/feedback";
import {
  TranscriptToolbar,
  transcriptForClipboard,
} from "@/components/transcript/transcript-toolbar";
import { TranscriptView, type ViewOptions } from "@/components/transcript/transcript-view";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useShortcuts } from "@/hooks/use-shortcuts";
import { ApiError, transcribe, waitForServer } from "@/lib/api/client";
import type { LanguageChoice, Task } from "@/lib/api/types";
import { copyText } from "@/lib/download";
import { clock, percent, slug } from "@/lib/format";
import { newId, saveEntry, titleFor, updateTranscript } from "@/lib/history";
import samples from "@/lib/samples.json";
import { fromResponse, type Transcript, type TranscriptSegment } from "@/lib/transcript";

import { FileDrop, isVideo } from "./file-drop";
import { Recorder } from "./recorder";
import { WaveformPlayer, type PlayerHandle } from "./waveform-player";

interface Result {
  transcript: Transcript;
  file: File;
  url: string;
  processingSec: number;
  historyId: string;
}

export function FileView() {
  const t = useTranslations("file");
  const tLang = useTranslations("languages");
  const tResult = useTranslations("result");
  const tHistory = useTranslations("history");
  const [tab, setTab] = useState("upload");
  const [file, setFile] = useState<File | null>(null);
  const [language, setLanguage] = useState<LanguageChoice>("auto");
  const [task, setTask] = useState<Task>("both");
  const [waking, setWaking] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [view, setView] = useState<ViewOptions>({ roman: false, highlightLow: true });
  const [time, setTime] = useState(0);
  const player = useRef<PlayerHandle>(null);
  const resultsRef = useRef<HTMLElement>(null);

  const mutation = useMutation({
    mutationFn: async (input: { file: File; language: LanguageChoice; task: Task }) => {
      setWaking(false);
      await waitForServer(() => setWaking(true));
      setWaking(false);
      return transcribe(input.file, { language: input.language, task: input.task });
    },
    onSuccess: (response, input) => {
      const transcript = fromResponse(response);
      const historyId = newId();
      setResult((previous) => {
        if (previous) URL.revokeObjectURL(previous.url);
        return {
          transcript,
          file: input.file,
          url: URL.createObjectURL(input.file),
          processingSec: response.processing_time_sec,
          historyId,
        };
      });
      setTime(0);
      void saveEntry({
        id: historyId,
        title: titleFor(transcript, input.file.name),
        mode: "file",
        createdAt: Date.now(),
        transcript,
        source: input.file.name,
      });
      requestAnimationFrame(() =>
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
      );
    },
    onSettled: () => setWaking(false),
  });

  useEffect(() => () => (result ? URL.revokeObjectURL(result.url) : undefined), [result]);

  const edit = useCallback((segment: TranscriptSegment) => {
    setResult((current) => {
      if (!current) return current;
      const transcript = {
        ...current.transcript,
        segments: current.transcript.segments.map((s) => (s.key === segment.key ? segment : s)),
      };
      void updateTranscript(current.historyId, transcript);
      return { ...current, transcript };
    });
  }, []);

  useShortcuts({
    copy: async () => {
      if (result && (await copyText(transcriptForClipboard(result.transcript)))) {
        toast.success(tResult("copied"));
      }
    },
  });

  async function runSample(path: string) {
    const response = await fetch(path);
    const blob = await response.blob();
    const sample = new File([blob], path.split("/").pop() ?? "sample.mp3", { type: "audio/mpeg" });
    setFile(sample);
    setLanguage("auto");
    mutation.mutate({ file: sample, language: "auto", task });
  }

  const errorText = useMemo(() => {
    const error = mutation.error;
    if (!error) return null;
    if (error instanceof ApiError && error.status === 429) return t("errors.rateLimited");
    return t("errors.failed", { message: error.message });
  }, [mutation.error, t]);

  const transcript = result?.transcript;
  return (
    <>
      <PageHero title={t("title")} subtitle={t("subtitle")} />
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 md:py-10">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_17rem]">
          <Tabs value={tab} onValueChange={setTab} className="min-w-0">
            <TabsList>
              <TabsTrigger value="upload">{t("upload")}</TabsTrigger>
              <TabsTrigger value="record">{t("record")}</TabsTrigger>
              <TabsTrigger value="samples">{t("samples")}</TabsTrigger>
            </TabsList>
            <TabsContent value="upload" className="mt-3">
              <FileDrop file={tab === "upload" ? file : null} onFile={setFile} />
            </TabsContent>
            <TabsContent value="record" className="mt-3">
              <Recorder onRecorded={setFile} />
            </TabsContent>
            <TabsContent value="samples" className="mt-3">
              <ul className="divide-y rounded-lg border">
                {samples.map((sample) => (
                  <li key={sample.file} className="flex items-center gap-3 px-4 py-3">
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium">
                        {tLang(sample.language as "hi")}{" "}
                        <span className="font-normal text-muted-foreground">
                          · {clock(sample.seconds)}
                        </span>
                      </p>
                      <p
                        lang={sample.language}
                        className="script-text truncate text-sm text-muted-foreground"
                      >
                        {sample.reference}
                      </p>
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={mutation.isPending}
                      onClick={() => void runSample(sample.file)}
                    >
                      <Play />
                      {t("submit")}
                    </Button>
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-xs text-muted-foreground">{t("sampleCredit")}</p>
            </TabsContent>
          </Tabs>

          <aside className="space-y-5">
            <div className="space-y-2">
              <Label htmlFor="file-language">{t("language")}</Label>
              <LanguageSelect id="file-language" value={language} onChange={setLanguage} />
            </div>
            <div className="space-y-2">
              <Label id="file-output">{t("output")}</Label>
              <ToggleGroup
                type="single"
                variant="outline"
                value={task}
                onValueChange={(value) => value && setTask(value as Task)}
                aria-labelledby="file-output"
                className="w-full"
              >
                {(["transcribe", "translate", "both"] as Task[]).map((option) => (
                  <ToggleGroupItem key={option} value={option} className="flex-1 text-xs">
                    {t(`outputs.${option}`)}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </div>
            {tab !== "samples" && (
              <Button
                className="h-10 w-full"
                disabled={!file || mutation.isPending}
                onClick={() => file && mutation.mutate({ file, language, task })}
              >
                {mutation.isPending && <Loader2 className="animate-spin" />}
                {t("submit")}
              </Button>
            )}
            {mutation.isPending && (
              <p role="status" className="text-sm text-muted-foreground">
                {waking ? t("waking") : t("processing")}
              </p>
            )}
            {errorText && (
              <p role="alert" className="flex gap-2 text-sm text-destructive">
                <AlertCircle className="mt-0.5 size-4 shrink-0" />
                {errorText}
              </p>
            )}
          </aside>
        </div>

        {result && transcript && (
          <section
            ref={resultsRef}
            aria-label={tResult("transcript")}
            className="mt-10 scroll-mt-20 space-y-5 border-t pt-8"
          >
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <Badge variant="secondary" className="font-normal">
                {languageName(tLang, transcript.language)}
                {transcript.languageConfidence !== null && (
                  <span className="text-muted-foreground">
                    · {tResult("confidence", { value: percent(transcript.languageConfidence) })}
                  </span>
                )}
              </Badge>
              {transcript.durationSec !== null && (
                <span className="text-muted-foreground">
                  {tResult("duration", { value: clock(transcript.durationSec) })}
                </span>
              )}
              <span className="text-muted-foreground">
                · {tResult("processed", { value: `${result.processingSec.toFixed(1)} s` })}
              </span>
            </div>

            <WaveformPlayer
              ref={player}
              src={result.url}
              video={isVideo(result.file)}
              onTime={setTime}
            />

            <TranscriptToolbar
              transcript={transcript}
              options={view}
              onOptions={setView}
              fileName={slug(result.file.name.replace(/\.[^.]+$/, ""), "transcript")}
            />
            {transcript.segments.some((s) => s.words.length) && (
              <p className="text-xs text-muted-foreground">{tResult("lowConfidenceHint")}</p>
            )}

            <TranscriptView
              transcript={transcript}
              options={view}
              onEdit={edit}
              currentTime={time}
              onSeek={(seconds) => player.current?.seek(seconds)}
              empty={tResult("noSpeech")}
            />

            <div className="border-t pt-4">
              <Feedback key={result.historyId} transcript={transcript} />
            </div>
            <p className="text-xs text-muted-foreground">{tHistory("subtitle")}</p>
          </section>
        )}
      </div>
    </>
  );
}
