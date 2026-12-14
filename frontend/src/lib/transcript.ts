import type { TranscriptionResponse, Word } from "@/lib/api/types";

/** One transcript segment as the UI keeps it, from a live final or a file result. */
export interface TranscriptSegment {
  key: string;
  start: number;
  end: number;
  text: string;
  textRoman: string | null;
  words: Word[];
  translation: string | null;
  /** Set once the user edits a word; the romanised text no longer matches then. */
  edited: boolean;
}

export interface Transcript {
  language: string | null;
  languageConfidence: number | null;
  segments: TranscriptSegment[];
  /** Translation that is not tied to transcript segments (file mode, translate only). */
  translationSegments: { start: number; end: number; text: string }[];
  modelVersion: string | null;
  durationSec: number | null;
}

export function joinText(segments: TranscriptSegment[]): string {
  return segments
    .map((s) => s.text)
    .filter(Boolean)
    .join(" ")
    .trim();
}

export function translationText(transcript: Transcript): string {
  const fromSegments = transcript.segments.map((s) => s.translation).filter(Boolean);
  const parts = fromSegments.length
    ? fromSegments
    : transcript.translationSegments.map((s) => s.text);
  return parts.join(" ").trim();
}

export function editWord(
  segment: TranscriptSegment,
  index: number,
  value: string,
): TranscriptSegment {
  const trimmed = value.trim();
  const words = segment.words
    .map((w, i) => (i === index ? { ...w, word: trimmed, probability: 1 } : w))
    .filter((w) => w.word.length > 0);
  return {
    ...segment,
    words,
    text: words.map((w) => w.word).join(" "),
    edited: true,
  };
}

export function editSegmentText(segment: TranscriptSegment, value: string): TranscriptSegment {
  return { ...segment, text: value.trim(), words: [], edited: true };
}

function srtTime(seconds: number): string {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const h = Math.floor(ms / 3_600_000);
  const m = Math.floor((ms % 3_600_000) / 60_000);
  const s = Math.floor((ms % 60_000) / 1000);
  const pad = (n: number, width = 2) => String(n).padStart(width, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms % 1000, 3)}`;
}

export function toSrt(transcript: Transcript): string {
  const rows = transcript.segments.length
    ? transcript.segments.map((s) => ({ start: s.start, end: s.end, text: s.text }))
    : transcript.translationSegments;
  return rows
    .filter((r) => r.text)
    .map((r, i) => `${i + 1}\n${srtTime(r.start)} --> ${srtTime(r.end)}\n${r.text}\n`)
    .join("\n");
}

export function toTxt(transcript: Transcript): string {
  const text = joinText(transcript.segments);
  const translation = translationText(transcript);
  if (!translation) return `${text}\n`;
  if (!text) return `${translation}\n`;
  return `${text}\n\n--- English translation ---\n${translation}\n`;
}

export function toJson(transcript: Transcript): string {
  const body = {
    language: transcript.language,
    language_confidence: transcript.languageConfidence,
    duration_sec: transcript.durationSec,
    model_version: transcript.modelVersion,
    text: joinText(transcript.segments),
    segments: transcript.segments.map((s) => ({
      start: s.start,
      end: s.end,
      text: s.text,
      text_roman: s.edited ? null : s.textRoman,
      words: s.words,
      translation: s.translation,
    })),
    translation: translationText(transcript) || null,
    translation_segments: transcript.translationSegments.length
      ? transcript.translationSegments
      : undefined,
  };
  return `${JSON.stringify(body, null, 2)}\n`;
}

export function fromResponse(response: TranscriptionResponse): Transcript {
  return {
    language: response.language,
    languageConfidence: response.language_confidence,
    durationSec: response.duration_sec,
    modelVersion: response.model_version,
    segments: response.segments.map((s, i) => ({
      key: String(i),
      start: s.start,
      end: s.end,
      text: s.text,
      textRoman: s.text_roman,
      words: s.words,
      translation: null,
      edited: false,
    })),
    translationSegments: response.translation_segments ?? [],
  };
}
