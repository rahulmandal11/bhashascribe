"use client";

import { Pause, Play } from "lucide-react";
import { useTranslations } from "next-intl";
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import type WaveSurfer from "wavesurfer.js";

import { Button } from "@/components/ui/button";
import { clock } from "@/lib/format";

export interface PlayerHandle {
  seek(seconds: number): void;
}

function cssColor(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  document.body.append(probe);
  const color = getComputedStyle(probe).color;
  probe.remove();
  return color || fallback;
}

/** Audio (or video) with a waveform; reports playback time for transcript highlighting. */
export const WaveformPlayer = forwardRef<
  PlayerHandle,
  { src: string; video: boolean; onTime: (seconds: number) => void }
>(function WaveformPlayer({ src, video, onTime }, ref) {
  const t = useTranslations("player");
  const container = useRef<HTMLDivElement>(null);
  const media = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const surfer = useRef<WaveSurfer | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const onTimeRef = useRef(onTime);
  onTimeRef.current = onTime;

  useImperativeHandle(ref, () => ({
    seek(seconds: number) {
      const el = media.current;
      if (!el) return;
      el.currentTime = seconds;
      void el.play().catch(() => undefined);
    },
  }));

  useEffect(() => {
    let cancelled = false;
    const el = media.current;
    if (!container.current || !el) return;
    void import("wavesurfer.js").then(({ default: WaveSurferLib }) => {
      if (cancelled || !container.current) return;
      surfer.current = WaveSurferLib.create({
        container: container.current,
        media: el,
        url: src,
        height: 56,
        barWidth: 2,
        barGap: 1,
        barRadius: 2,
        normalize: true,
        cursorWidth: 1,
        waveColor: cssColor("--border", "#ddd"),
        progressColor: cssColor("--primary", "#2b5fa6"),
        cursorColor: cssColor("--foreground", "#222"),
      });
    });
    const update = () => {
      setTime(el.currentTime);
      onTimeRef.current(el.currentTime);
    };
    const meta = () => setDuration(el.duration || 0);
    const play = () => setPlaying(true);
    const pause = () => setPlaying(false);
    el.addEventListener("timeupdate", update);
    el.addEventListener("loadedmetadata", meta);
    el.addEventListener("play", play);
    el.addEventListener("pause", pause);
    return () => {
      cancelled = true;
      el.removeEventListener("timeupdate", update);
      el.removeEventListener("loadedmetadata", meta);
      el.removeEventListener("play", play);
      el.removeEventListener("pause", pause);
      surfer.current?.destroy();
      surfer.current = null;
    };
  }, [src]);

  return (
    <div className="space-y-3">
      {video ? (
        <video
          ref={media}
          src={src}
          playsInline
          preload="metadata"
          className="max-h-72 w-full rounded-md bg-muted object-contain"
        />
      ) : (
        <audio ref={media} src={src} preload="metadata" className="hidden" />
      )}
      <div className="flex items-center gap-3">
        <Button
          variant="outline"
          size="icon"
          className="size-10 rounded-full"
          aria-label={playing ? t("pause") : t("play")}
          onClick={() => {
            const el = media.current;
            if (!el) return;
            if (el.paused) void el.play();
            else el.pause();
          }}
        >
          {playing ? <Pause /> : <Play className="translate-x-px" />}
        </Button>
        <div ref={container} className="min-w-0 flex-1" aria-hidden />
        <span className="tabular w-20 text-right font-mono text-xs text-muted-foreground">
          {clock(time)} / {clock(duration)}
        </span>
      </div>
    </div>
  );
});
