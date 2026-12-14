"use client";

import { useMutation } from "@tanstack/react-query";
import { ThumbsDown, ThumbsUp } from "lucide-react";
import { useTranslations } from "next-intl";
import { useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { sendFeedback } from "@/lib/api/client";
import { joinText, type Transcript } from "@/lib/transcript";

/** Opt-in rating; a thumbs down can carry the corrected text, never audio. */
export function Feedback({ transcript }: { transcript: Transcript }) {
  const t = useTranslations("feedback");
  const [sent, setSent] = useState(false);
  const [open, setOpen] = useState(false);
  const original = joinText(transcript.segments);
  const [corrected, setCorrected] = useState(original);

  const mutation = useMutation({
    mutationFn: (rating: "up" | "down") =>
      sendFeedback({
        language: transcript.language ?? "unknown",
        model_version: transcript.modelVersion ?? "unknown",
        rating,
        original_text: original.slice(0, 20_000),
        corrected_text:
          rating === "down" && corrected !== original ? corrected.slice(0, 20_000) : null,
      }),
    onSuccess: () => {
      setSent(true);
      setOpen(false);
      toast.success(t("thanks"));
    },
    onError: () => toast.error(t("failed")),
  });

  if (!original || !transcript.language) return null;
  if (sent) return <p className="text-sm text-muted-foreground">{t("thanks")}</p>;

  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
      <span className="text-muted-foreground">{t("question")}</span>
      <div className="flex gap-1">
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("up")}
          disabled={mutation.isPending}
          onClick={() => mutation.mutate("up")}
        >
          <ThumbsUp />
        </Button>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("down")}
          disabled={mutation.isPending}
          onClick={() => {
            setCorrected(original);
            setOpen(true);
          }}
        >
          <ThumbsDown />
        </Button>
      </div>
      <span className="text-xs text-muted-foreground">{t("privacy")}</span>

      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="sm:max-w-xl">
          <DialogHeader>
            <DialogTitle>{t("correctTitle")}</DialogTitle>
            <DialogDescription>{t("correctDetail")}</DialogDescription>
          </DialogHeader>
          <Textarea
            value={corrected}
            onChange={(e) => setCorrected(e.target.value)}
            lang={transcript.language}
            rows={8}
            className="script-text max-h-[50vh]"
          />
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)}>
              {t("cancel")}
            </Button>
            <Button disabled={mutation.isPending} onClick={() => mutation.mutate("down")}>
              {t("send")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
