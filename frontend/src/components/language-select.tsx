"use client";

import { useTranslations } from "next-intl";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { LANGUAGE_CODES, type LanguageChoice, type LanguageCode } from "@/lib/api/types";

const NATIVE: Record<string, string> = {
  hi: "हिन्दी",
  bn: "বাংলা",
  mr: "मराठी",
  gu: "ગુજરાતી",
  ta: "தமிழ்",
};

export function LanguageSelect({
  id,
  value,
  onChange,
  disabled,
}: {
  id: string;
  value: LanguageChoice;
  onChange: (value: LanguageChoice) => void;
  disabled?: boolean;
}) {
  const t = useTranslations("languages");
  return (
    <Select value={value} onValueChange={(v) => onChange(v as LanguageChoice)} disabled={disabled}>
      <SelectTrigger id={id} className="w-full">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="auto">{t("auto")}</SelectItem>
        {LANGUAGE_CODES.map((code) => (
          <SelectItem key={code} value={code}>
            <span>{t(code)}</span>
            <span lang={code} className="script-text text-muted-foreground">
              {NATIVE[code]}
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function languageName(t: (key: LanguageCode) => string, code: string | null): string {
  if (!code) return "";
  return isLanguageCode(code) ? t(code) : code;
}

function isLanguageCode(code: string): code is LanguageCode {
  return (LANGUAGE_CODES as readonly string[]).includes(code);
}
