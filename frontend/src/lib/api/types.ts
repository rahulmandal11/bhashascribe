// Mirrors the backend's Pydantic schemas (backend/app/schemas).

export const LANGUAGE_CODES = ["hi", "bn", "mr", "gu", "ta"] as const;
export type LanguageCode = (typeof LANGUAGE_CODES)[number];
export type LanguageChoice = LanguageCode | "auto";
export type Task = "transcribe" | "translate" | "both";

export interface Word {
  word: string;
  start: number;
  end: number;
  probability: number;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
  text_roman: string | null;
  words: Word[];
}

export interface TranslationSegment {
  start: number;
  end: number;
  text: string;
}

export interface TranscriptionResponse {
  language: string;
  language_confidence: number;
  duration_sec: number;
  segments: Segment[];
  text: string;
  translation: string | null;
  translation_segments: TranslationSegment[] | null;
  processing_time_sec: number;
  rtf: number;
  model_version: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  model_loaded: boolean;
  model_version: string;
  live_sessions: number;
  live_sessions_limit: number;
}

export interface FeedbackRequest {
  language: string;
  model_version: string;
  rating: "up" | "down";
  original_text: string;
  corrected_text?: string | null;
}

export interface ApiErrorBody {
  error: { code: string; message: string };
}

// Live WebSocket messages (backend/app/schemas/streaming.py).
export type ServerMessage =
  | { type: "ready"; sample_rate: number; max_session_sec: number }
  | { type: "language"; code: string; confidence: number }
  | { type: "partial"; id: number; committed: string; text: string }
  | {
      type: "final";
      id: number;
      start: number;
      end: number;
      text: string;
      text_roman: string | null;
      words: Word[];
    }
  | { type: "translation"; id: number; text: string }
  | { type: "error"; code: string; message: string }
  | { type: "pong" }
  | { type: "done" };
