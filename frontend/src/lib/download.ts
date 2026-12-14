import { toJson, toSrt, toTxt, type Transcript } from "@/lib/transcript";

export type ExportFormat = "txt" | "srt" | "json";

const MIME: Record<ExportFormat, string> = {
  txt: "text/plain;charset=utf-8",
  srt: "application/x-subrip;charset=utf-8",
  json: "application/json;charset=utf-8",
};

export function exportTranscript(transcript: Transcript, format: ExportFormat): string {
  if (format === "srt") return toSrt(transcript);
  if (format === "json") return toJson(transcript);
  return toTxt(transcript);
}

export function downloadTranscript(
  transcript: Transcript,
  format: ExportFormat,
  name: string,
): void {
  const blob = new Blob([exportTranscript(transcript, format)], { type: MIME[format] });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${name}.${format}`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}
