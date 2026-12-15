import { getTranslations } from "next-intl/server";
import Link from "next/link";

import { SITE } from "@/lib/site";

export async function SiteFooter() {
  const t = await getTranslations("footer");
  return (
    <footer className="dark bg-band text-sm text-muted-foreground">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>{t("privacy")}</p>
        <nav aria-label="Footer" className="flex gap-4">
          <Link href={SITE.repo} className="hover:text-foreground">
            GitHub
          </Link>
          <Link href={SITE.model} className="hover:text-foreground">
            {t("model")}
          </Link>
          <Link href="/about" className="hover:text-foreground">
            {t("about")}
          </Link>
        </nav>
      </div>
    </footer>
  );
}
