import type { Metadata } from "next";
import { getFormatter, getTranslations } from "next-intl/server";
import type { ReactNode } from "react";

import { ConfusionMatrix, GroupedBars, NoiseChart, WerChart } from "@/components/benchmarks/charts";
import { PageHero } from "@/components/layout/page-hero";
import {
  LANGUAGES,
  SYSTEMS,
  bleuByLanguage,
  generatedAt,
  largeSubsetSize,
  lidConfusion,
  liveMode,
  noiseSystems,
  speed,
  werByLanguage,
  werVsNoise,
} from "@/lib/benchmarks";
import { SITE } from "@/lib/site";

export async function generateMetadata(): Promise<Metadata> {
  const t = await getTranslations("benchmarks");
  return { title: t("title"), description: t("subtitle") };
}

function Section({
  id,
  title,
  body,
  note,
  children,
}: {
  id: string;
  title: string;
  body: string;
  note?: string;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      aria-labelledby={`${id}-title`}
      className="scroll-mt-20 border-t py-10 first:border-t-0 first:pt-0"
    >
      <div className="mb-6 max-w-2xl">
        <h2 id={`${id}-title`} className="text-lg font-semibold tracking-tight">
          {title}
        </h2>
        <p className="mt-1 text-sm leading-relaxed text-muted-foreground">{body}</p>
        {note && <p className="mt-2 text-xs text-muted-foreground/80">{note}</p>}
      </div>
      {children}
    </section>
  );
}

function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="rounded-lg border px-4 py-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="tabular mt-1 text-xl font-semibold">{value}</p>
      {detail && <p className="mt-0.5 text-xs text-muted-foreground">{detail}</p>}
    </div>
  );
}

export default async function BenchmarksPage() {
  const t = await getTranslations("benchmarks");
  const tLang = await getTranslations("languages");
  const format = await getFormatter();

  const systemLabels = Object.fromEntries(SYSTEMS.map((s) => [s, t(`systems.${s}`)]));
  const languageLabels: Record<string, string> = {
    ...Object.fromEntries(LANGUAGES.map((code) => [code, tLang(code)])),
    macro: t("average"),
    other: t("other"),
  };
  const setLabels = {
    fleurs_test: "FLEURS",
    kathbath_clean: "Kathbath",
    kathbath_noisy: t("kathbathNoisy"),
  };
  const confusion = lidConfusion();
  const live = liveMode();
  const pctLabel = (value: number) =>
    format.number(value, { style: "percent", maximumFractionDigits: 1 });
  const sec = (value: number | null) =>
    value === null ? "–" : t("seconds", { value: value.toFixed(1) });

  return (
    <>
      <PageHero title={t("title")} subtitle={t("subtitle")} width="max-w-5xl">
        <p className="mt-3 text-xs text-foreground/70">
          {t("generated", {
            date: format.dateTime(new Date(generatedAt), { dateStyle: "medium" }),
          })}{" "}
          ·{" "}
          <a
            href={`${SITE.repo}/tree/main/evaluation`}
            className="underline underline-offset-4 hover:text-foreground"
          >
            {t("method")}
          </a>
        </p>
      </PageHero>
      <div className="mx-auto max-w-5xl px-4 py-6 sm:px-6 md:py-10">
        <Section
          id="wer"
          title={t("wer.title")}
          body={t("wer.body")}
          note={`${t("lowerBetter")} · ${t("largeSubset", { n: largeSubsetSize() })}`}
        >
          <WerChart
            sets={werByLanguage()}
            setLabels={setLabels}
            systemLabels={systemLabels}
            languageLabels={languageLabels}
          />
        </Section>

        <Section id="noise" title={t("noise.title")} body={t("noise.body")} note={t("lowerBetter")}>
          <NoiseChart
            data={werVsNoise()}
            series={noiseSystems()}
            labels={systemLabels}
            cleanLabel={t("clean")}
          />
        </Section>

        <Section
          id="lid"
          title={t("lid.title")}
          body={t("lid.body", {
            n: format.number(confusion.clips),
            ours: pctLabel(confusion.accuracy),
            small: pctLabel(confusion.baselines.small),
            large: pctLabel(confusion.baselines.large),
          })}
        >
          <ConfusionMatrix
            labels={confusion.labels}
            matrix={confusion.matrix}
            names={languageLabels}
            actual={t("actual")}
            detected={t("detected")}
          />
        </Section>

        <Section
          id="translation"
          title={t("translation.title")}
          body={t("translation.body")}
          note={t("higherBetter")}
        >
          <GroupedBars
            data={bleuByLanguage()}
            series={[...SYSTEMS]}
            labels={systemLabels}
            categories={languageLabels}
          />
        </Section>

        <Section id="live" title={t("streaming.title")} body={t("streaming.body")} note={live.note}>
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_18rem]">
            <GroupedBars
              data={live.wer}
              series={["live", "file"]}
              labels={{ live: t("streamingWer"), file: t("offlineWer") }}
              categories={languageLabels}
              unit="%"
              height={260}
            />
            <div className="grid grid-cols-2 content-start gap-3 lg:grid-cols-1">
              <Stat
                label={t("firstWord")}
                value={sec(live.latency.first_word_latency_sec.p50)}
                detail={`${t("p95")} ${sec(live.latency.first_word_latency_sec.p95)}`}
              />
              <Stat
                label={t("finalised")}
                value={sec(live.latency.finalisation_latency_sec.p50)}
                detail={`${t("p95")} ${sec(live.latency.finalisation_latency_sec.p95)}`}
              />
              <Stat
                label={t("flicker")}
                value={format.number(live.latency.flicker, {
                  style: "percent",
                  maximumFractionDigits: 0,
                })}
                detail={t("flickerDetail")}
              />
            </div>
          </div>
          <div className="mt-8 overflow-x-auto">
            <table className="w-full max-w-lg text-sm">
              <caption className="mb-2 text-left text-xs text-muted-foreground">
                {t("capacity", { budget: live.budget })}
              </caption>
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th scope="col" className="py-2 font-medium">
                    {t("sessions")}
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    {t("p50")}
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    {t("p95")}
                  </th>
                </tr>
              </thead>
              <tbody className="tabular">
                {live.capacity.map((row) => (
                  <tr key={row.sessions} className="border-b last:border-0">
                    <td className="py-2">{row.sessions}</td>
                    <td className="py-2 text-right">{sec(row.p50)}</td>
                    <td className="py-2 text-right">{sec(row.p95)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        <Section id="speed" title={t("speed.title")} body={t("speed.body")}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th scope="col" className="py-2 font-medium" />
                  <th scope="col" className="py-2 text-right font-medium">
                    {t("cpu")}
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    {t("gpu")}
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    {t("modelSize")}
                  </th>
                </tr>
              </thead>
              <tbody className="tabular">
                {speed().map((row) => (
                  <tr key={row.system} className="border-b last:border-0">
                    <th scope="row" className="py-2.5 text-left font-medium">
                      {systemLabels[row.system] ?? row.system}
                    </th>
                    <td className="py-2.5 text-right">{sec(row.cpu)}</td>
                    <td className="py-2.5 text-right">{sec(row.gpu)}</td>
                    <td className="py-2.5 text-right">
                      {format.number(row.sizeMb, { maximumFractionDigits: 0 })} MB
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-3 text-xs text-muted-foreground">{t("speedNote")}</p>
          </div>
        </Section>
      </div>
    </>
  );
}
