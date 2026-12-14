import type { Metadata } from "next";
import { getTranslations } from "next-intl/server";

import { HistoryDetail } from "@/components/history/history-detail";

export async function generateMetadata(): Promise<Metadata> {
  const t = await getTranslations("history");
  return { title: t("title"), robots: { index: false } };
}

export default async function HistoryEntryPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <HistoryDetail id={id} />;
}
