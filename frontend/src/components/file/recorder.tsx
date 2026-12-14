"use client";

import { Mic, RotateCcw, Square } from "lucide-react";
import { useTranslations } from "next-intl";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { clock } from "@/lib/format";
import { cn } from "@/lib/utils";

const MAX_SECONDS = 300;

function recorderType(): { mime: string; extension: string } {
  for (const [mime, extension] of [
    ["audio/webm;codecs=opus", "webm"],
    ["audio/webm", "webm"],
    ["audio/mp4", "m4a"],
    ["audio/ogg;codecs=opus", "ogg"],
  ] as const) {
    if (MediaRecorder.isTypeSupported(mime)) return { mime, extension };
  }
  return { mime: "", extension: "webm" };
}

/** Records from the microphone with a live waveform; hands back a file. */
export function Recorder({ onRecorded }: { onRecorded: (file: File | null) => void }) {
  const t = useTranslations("file");
  const tLive = useTranslations("live");
  const [state, setState] = useState<"idle" | "recording" | "done">("idle");
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const cleanup = useRef<() => void>(() => undefined);
  const recorder = useRef<MediaRecorder | null>(null);

  useEffect(() => () => cleanup.current(), []);

  async function start() {
    setError(null);
    onRecorded(null);
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      setError(denied ? tLive("errors.mic-denied") : tLive("errors.mic-unavailable"));
      return;
    }

    const { mime, extension } = recorderType();
    const media = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks: Blob[] = [];
    media.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    media.onstop = () => {
      const type = media.mimeType || mime || "audio/webm";
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
      onRecorded(new File(chunks, `recording-${stamp}.${extension}`, { type }));
      setState("done");
    };

    const context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Uint8Array(analyser.fftSize);
    const started = Date.now();
    let frame = 0;

    const draw = () => {
      const el = canvas.current;
      const ctx = el?.getContext("2d");
      if (el && ctx) {
        const { width, height } = el;
        analyser.getByteTimeDomainData(samples);
        ctx.clearRect(0, 0, width, height);
        ctx.strokeStyle = getComputedStyle(el).color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < samples.length; i++) {
          const x = (i / (samples.length - 1)) * width;
          const y = (samples[i] / 255) * height;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      const elapsed = (Date.now() - started) / 1000;
      setSeconds(elapsed);
      if (elapsed >= MAX_SECONDS) stop();
      frame = requestAnimationFrame(draw);
    };

    cleanup.current = () => {
      cancelAnimationFrame(frame);
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
    };
    recorder.current = media;
    media.start(1000);
    setState("recording");
    frame = requestAnimationFrame(draw);
  }

  function stop() {
    if (recorder.current?.state === "recording") recorder.current.stop();
    cleanup.current();
    cleanup.current = () => undefined;
  }

  return (
    <div className="flex flex-col items-center gap-4 rounded-lg border border-dashed px-4 py-8 text-center">
      <canvas
        ref={canvas}
        width={480}
        height={64}
        aria-hidden
        className={cn("h-16 w-full max-w-md text-primary", state !== "recording" && "hidden")}
      />
      <div className="tabular font-mono text-2xl" aria-live="off">
        {clock(seconds)}
        <span className="text-sm text-muted-foreground"> / {clock(MAX_SECONDS)}</span>
      </div>
      {state === "recording" ? (
        <Button variant="destructive" size="lg" onClick={stop} className="h-11 px-5">
          <Square className="fill-current" />
          {t("stopRecording")}
        </Button>
      ) : (
        <Button size="lg" onClick={start} className="h-11 px-5">
          {state === "done" ? <RotateCcw /> : <Mic />}
          {state === "done" ? t("recordAgain") : t("startRecording")}
        </Button>
      )}
      <p className="text-sm text-muted-foreground" role="status">
        {state === "recording" ? t("recording") : state === "done" ? t("recorded") : ""}
      </p>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
    </div>
  );
}
