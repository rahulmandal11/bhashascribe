"use client";

import { FileAudio, FileVideo, Upload, X } from "lucide-react";
import { useTranslations } from "next-intl";
import { useRef, useState, type DragEvent } from "react";

import { Button } from "@/components/ui/button";
import { fileSize } from "@/lib/format";
import { cn } from "@/lib/utils";

// Same lists and limits as the backend (backend/app/services/audio.py, settings).
const AUDIO = ["wav", "mp3", "m4a", "ogg", "oga", "opus", "flac", "aac", "webm"];
const VIDEO = ["mp4", "mkv", "mov"];
export const MAX_AUDIO_MB = 25;
export const MAX_VIDEO_MB = 100;
const ACCEPT = [...AUDIO, ...VIDEO].map((ext) => `.${ext}`).join(",") + ",audio/*,video/*";

export function extension(name: string): string {
  return name.split(".").pop()?.toLowerCase() ?? "";
}

export function isVideo(file: File): boolean {
  return VIDEO.includes(extension(file.name)) || file.type.startsWith("video/");
}

type Problem = "type" | "audioSize" | "videoSize";

export function checkFile(file: File): Problem | null {
  const ext = extension(file.name);
  if (!AUDIO.includes(ext) && !VIDEO.includes(ext)) return "type";
  const mb = file.size / 1024 / 1024;
  if (VIDEO.includes(ext)) return mb > MAX_VIDEO_MB ? "videoSize" : null;
  // webm may hold video; the backend allows the larger limit for it.
  if (ext === "webm") return mb > MAX_VIDEO_MB ? "videoSize" : null;
  return mb > MAX_AUDIO_MB ? "audioSize" : null;
}

export function FileDrop({
  file,
  onFile,
}: {
  file: File | null;
  onFile: (file: File | null) => void;
}) {
  const t = useTranslations("file");
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [problem, setProblem] = useState<Problem | null>(null);

  function choose(next: File | undefined) {
    if (!next) return;
    const issue = checkFile(next);
    setProblem(issue);
    onFile(issue ? null : next);
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    choose(event.dataTransfer.files[0]);
  };

  if (file) {
    const Icon = isVideo(file) ? FileVideo : FileAudio;
    return (
      <div className="flex items-center gap-3 rounded-lg border px-4 py-3">
        <Icon className="size-5 shrink-0 text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium">{file.name}</p>
          <p className="text-xs text-muted-foreground">{fileSize(file.size)}</p>
        </div>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("remove")}
          onClick={() => onFile(null)}
        >
          <X />
        </Button>
      </div>
    );
  }

  return (
    <div>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "flex flex-col items-center gap-3 rounded-lg border border-dashed px-4 py-10 text-center transition-colors",
          dragging && "border-primary bg-primary/5",
        )}
      >
        <Upload className="size-6 text-muted-foreground" />
        <div>
          <p className="font-medium">{t("dropTitle")}</p>
          <p className="mx-auto mt-1 max-w-md text-sm text-muted-foreground">{t("dropDetail")}</p>
        </div>
        <Button variant="outline" onClick={() => input.current?.click()}>
          {t("browse")}
        </Button>
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          className="sr-only"
          tabIndex={-1}
          onChange={(e) => {
            choose(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
      {problem && (
        <p role="alert" className="mt-2 text-sm text-destructive">
          {t(`errors.${problem}`)}
        </p>
      )}
    </div>
  );
}
