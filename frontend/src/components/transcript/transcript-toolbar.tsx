"use client";

import { Check, Copy, Download } from "lucide-react";
import { useTranslations } from "next-intl";
import { useState, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { copyText, downloadTranscript, type ExportFormat } from "@/lib/download";
import { joinText, translationText, type Transcript } from "@/lib/transcript";
import { cn } from "@/lib/utils";

import type { ViewOptions } from "./transcript-view";

interface Props {
  transcript: Transcript;
  options: ViewOptions;
  onOptions: (options: ViewOptions) => void;
  fileName: string;
  disabled?: boolean;
  children?: ReactNode;
  className?: string;
}

export function transcriptForClipboard(transcript: Transcript): string {
  const text = joinText(transcript.segments);
  const translation = translationText(transcript);
  return [text, translation].filter(Boolean).join("\n\n");
}

export function TranscriptToolbar({
  transcript,
  options,
  onOptions,
  fileName,
  disabled,
  children,
  className,
}: Props) {
  const t = useTranslations("result");
  const [copied, setCopied] = useState(false);
  const hasRoman = transcript.segments.some((s) => s.textRoman);
  const hasWords = transcript.segments.some((s) => s.words.length);

  return (
    <div className={cn("flex flex-wrap items-center gap-x-5 gap-y-3", className)}>
      {hasRoman && (
        <div className="flex items-center gap-2">
          <Switch
            id="roman"
            checked={options.roman}
            onCheckedChange={(roman) => onOptions({ ...options, roman })}
          />
          <Label htmlFor="roman" className="font-normal">
            {t("roman")}
          </Label>
        </div>
      )}
      {hasWords && (
        <div className="flex items-center gap-2">
          <Switch
            id="low-confidence"
            checked={options.highlightLow}
            onCheckedChange={(highlightLow) => onOptions({ ...options, highlightLow })}
          />
          <Label htmlFor="low-confidence" className="font-normal">
            {t("lowConfidence")}
          </Label>
        </div>
      )}
      <div className="ml-auto flex items-center gap-1.5">
        {children}
        <Button
          variant="outline"
          size="sm"
          disabled={disabled}
          onClick={async () => {
            if (await copyText(transcriptForClipboard(transcript))) {
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            }
          }}
        >
          {copied ? <Check /> : <Copy />}
          {copied ? t("copied") : t("copy")}
        </Button>
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="outline" size="sm" disabled={disabled}>
              <Download />
              {t("download")}
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {(["txt", "srt", "json"] as ExportFormat[]).map((format) => (
              <DropdownMenuItem
                key={format}
                onSelect={() => downloadTranscript(transcript, format, fileName)}
              >
                <span className="font-mono text-xs">.{format}</span>
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </div>
  );
}
