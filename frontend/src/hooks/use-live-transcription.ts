"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { STREAM_URL, waitForServer } from "@/lib/api/client";
import type { LanguageChoice, ServerMessage } from "@/lib/api/types";
import { LiveSession, type LiveFailure, type LiveStatus } from "@/lib/live/session";
import type { Transcript, TranscriptSegment } from "@/lib/transcript";

export type MicHint = "quiet" | "clipping" | "noise";

export interface LivePartial {
  key: string;
  committed: string;
  text: string;
}

interface State {
  transcript: Transcript;
  partial: LivePartial | null;
}

type Action =
  | { type: "reset" }
  | { type: "message"; message: ServerMessage }
  | { type: "edit"; segment: TranscriptSegment }
  | { type: "model"; version: string };

const EMPTY: State = {
  transcript: {
    language: null,
    languageConfidence: null,
    segments: [],
    translationSegments: [],
    modelVersion: null,
    durationSec: null,
  },
  partial: null,
};

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "reset":
      return EMPTY;
    case "model":
      return { ...state, transcript: { ...state.transcript, modelVersion: action.version } };
    case "edit":
      return {
        ...state,
        transcript: {
          ...state.transcript,
          segments: state.transcript.segments.map((s) =>
            s.key === action.segment.key ? action.segment : s,
          ),
        },
      };
    case "message":
      return applyMessage(state, action.message);
  }
}

function applyMessage(state: State, message: ServerMessage): State {
  const { transcript } = state;
  switch (message.type) {
    case "language":
      return {
        ...state,
        transcript: {
          ...transcript,
          language: message.code,
          languageConfidence: message.confidence,
        },
      };
    case "partial":
      if (!message.committed && !message.text) return { ...state, partial: null };
      return {
        ...state,
        partial: { key: String(message.id), committed: message.committed, text: message.text },
      };
    case "final": {
      const segment: TranscriptSegment = {
        key: String(message.id),
        start: message.start,
        end: message.end,
        text: message.text,
        textRoman: message.text_roman,
        words: message.words,
        translation: null,
        edited: false,
      };
      return {
        transcript: {
          ...transcript,
          segments: [...transcript.segments, segment],
          durationSec: message.end,
        },
        // A final replaces the partial it grew from.
        partial: null,
      };
    }
    case "translation":
      return {
        ...state,
        transcript: {
          ...transcript,
          segments: transcript.segments.map((s) =>
            s.key === String(message.id) ? { ...s, translation: message.text } : s,
          ),
        },
      };
    default:
      return state;
  }
}

// Mic hints from the per-frame (250 ms) levels of the last few seconds.
const WINDOW_FRAMES = 16;
const QUIET_RMS = 0.006;
const NOISE_FLOOR_RMS = 0.04;
const CLIP_PEAK = 0.985;

function hintFor(levels: { rms: number; peak: number }[], heardSpeech: boolean): MicHint | null {
  if (levels.length < WINDOW_FRAMES) return null;
  const recent = levels.slice(-WINDOW_FRAMES);
  if (recent.filter((l) => l.peak >= CLIP_PEAK).length >= 2) return "clipping";
  // A pause after speech is normal; only a session that has heard nothing points at the mic.
  if (!heardSpeech && recent.every((l) => l.rms < QUIET_RMS)) return "quiet";
  const sorted = recent.map((l) => l.rms).sort((a, b) => a - b);
  // Speech has pauses; if even the quietest frames are loud, the room is noisy.
  if (sorted[Math.floor(sorted.length * 0.2)] > NOISE_FLOOR_RMS) return "noise";
  return null;
}

export interface LiveOptions {
  language: LanguageChoice;
  translate: boolean;
}

export function useLiveTranscription() {
  const [state, dispatch] = useReducer(reducer, EMPTY);
  const [status, setStatus] = useState<LiveStatus>("idle");
  const [failure, setFailure] = useState<LiveFailure | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [level, setLevel] = useState(0);
  const [hint, setHint] = useState<MicHint | null>(null);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [stoppedAt, setStoppedAt] = useState<number | null>(null);
  const session = useRef<LiveSession | null>(null);
  const levels = useRef<{ rms: number; peak: number }[]>([]);
  const heardSpeech = useRef(false);
  const abort = useRef<AbortController | null>(null);

  const start = useCallback(async (options: LiveOptions) => {
    session.current?.dispose();
    abort.current?.abort();
    dispatch({ type: "reset" });
    setFailure(null);
    setNotice(null);
    setHint(null);
    setStartedAt(null);
    setStoppedAt(null);
    levels.current = [];
    heardSpeech.current = false;

    if (!navigator.mediaDevices?.getUserMedia || typeof AudioWorkletNode === "undefined") {
      setFailure({ kind: "unsupported" });
      return;
    }

    const controller = new AbortController();
    abort.current = controller;
    setStatus("connecting");
    try {
      const health = await waitForServer(() => setStatus("waking-server"), controller.signal);
      dispatch({ type: "model", version: health.model_version });
    } catch {
      if (controller.signal.aborted) return;
      setFailure({ kind: "network" });
      setStatus("idle");
      return;
    }
    if (controller.signal.aborted) return;

    const live = new LiveSession(
      { url: STREAM_URL, language: options.language, translate: options.translate },
      {
        status: (next) => {
          setStatus(next);
          if (next === "live") setStartedAt((t) => t ?? Date.now());
          if (next === "stopped" || next === "finishing") setStoppedAt((t) => t ?? Date.now());
          if (next !== "live") setLevel(0);
        },
        message: (message) => {
          if (message.type === "partial" || message.type === "final") heardSpeech.current = true;
          dispatch({ type: "message", message });
        },
        level: (rms, peak) => {
          setLevel(rms);
          levels.current.push({ rms, peak });
          if (levels.current.length > WINDOW_FRAMES * 2) levels.current.shift();
          setHint(hintFor(levels.current, heardSpeech.current));
        },
        failure: setFailure,
        notice: (_code, message) => setNotice(message),
      },
    );
    session.current = live;
    await live.start();
  }, []);

  const stop = useCallback(() => {
    abort.current?.abort();
    setHint(null);
    if (session.current) session.current.stop();
    else setStatus("idle");
  }, []);

  const reset = useCallback(() => {
    session.current?.dispose();
    session.current = null;
    dispatch({ type: "reset" });
    setStatus("idle");
    setFailure(null);
    setNotice(null);
    setStartedAt(null);
    setStoppedAt(null);
  }, []);

  const edit = useCallback((segment: TranscriptSegment) => dispatch({ type: "edit", segment }), []);

  useEffect(
    () => () => {
      abort.current?.abort();
      session.current?.dispose();
    },
    [],
  );

  return {
    transcript: state.transcript,
    partial: state.partial,
    status,
    failure,
    notice,
    level,
    hint,
    startedAt,
    stoppedAt,
    start,
    stop,
    reset,
    edit,
  };
}
