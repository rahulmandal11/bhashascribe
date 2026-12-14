import type { Metadata } from "next";
import { getTranslations } from "next-intl/server";

import { FileView } from "@/components/file/file-view";

export async function generateMetadata(): Promise<Metadata> {
  const t = await getTranslations("file");
  return { title: t("title") };
}

export default function FilePage() {
  return <FileView />;
}
