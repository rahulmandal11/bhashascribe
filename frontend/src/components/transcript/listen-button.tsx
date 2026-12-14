"use client";

import { Square, Volume2 } from "lucide-react";
import { useTranslations } from "next-intl";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { canSpeak, speak, stopSpeaking } from "@/lib/speech";

export function ListenButton({ text }: { text: string }) {
  const t = useTranslations("result");
  const [speaking, setSpeaking] = useState(false);
  const [supported, setSupported] = useState(false);

  useEffect(() => setSupported(canSpeak()), []);
  useEffect(() => () => (speaking ? stopSpeaking() : undefined), [speaking]);

  if (!supported || !text) return null;
  return (
    <Button
      variant="ghost"
      size="icon-xs"
      className="shrink-0 text-muted-foreground"
      aria-label={speaking ? t("stopListening") : t("listen")}
      aria-pressed={speaking}
      onClick={() => {
        if (speaking) {
          stopSpeaking();
          setSpeaking(false);
        } else {
          setSpeaking(true);
          speak(text, () => setSpeaking(false));
        }
      }}
    >
      {speaking ? <Square /> : <Volume2 />}
    </Button>
  );
}
