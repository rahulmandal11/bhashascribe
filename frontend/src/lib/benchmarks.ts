// Evaluation results, read at build time from the committed JSON in evaluation/results.
import asr from "../../../evaluation/results/asr.json";
import latency from "../../../evaluation/results/latency.json";
import lid from "../../../evaluation/results/lid.json";
import noise from "../../../evaluation/results/noise.json";
import streaming from "../../../evaluation/results/streaming.json";
import translation from "../../../evaluation/results/translation.json";

export const SYSTEMS = ["whisper-small", "whisper-large-v3", "bhashascribe"] as const;
export type System = (typeof SYSTEMS)[number];
export const LANGUAGES = ["hi", "bn", "mr", "gu", "ta"] as const;
export const TEST_SETS = ["fleurs_test", "kathbath_clean", "kathbath_noisy"] as const;
export type TestSet = (typeof TEST_SETS)[number];

type Row = Record<string, string | number | null>;

interface WerBlock {
  languages: Record<string, { wer: number; n: number }>;
  macro_wer: number;
}

const pct = (value: number) => Math.round(value * 1000) / 10;

export function werByLanguage(): Record<TestSet, Row[]> {
  const systems = asr.systems as Record<System, Record<TestSet, WerBlock>>;
  const out = {} as Record<TestSet, Row[]>;
  for (const set of TEST_SETS) {
    out[set] = [...LANGUAGES, "macro"].map((language) => {
      const row: Row = { language };
      for (const system of SYSTEMS) {
        const block = systems[system]?.[set];
        const value = language === "macro" ? block?.macro_wer : block?.languages[language]?.wer;
        row[system] = value === undefined ? null : pct(value);
      }
      return row;
    });
  }
  return out;
}

export function largeSubsetSize(): number {
  const systems = asr.systems as Record<System, Record<TestSet, WerBlock>>;
  return systems["whisper-large-v3"].fleurs_test.languages.hi.n;
}

export function werVsNoise(): Row[] {
  const systems = noise.systems as Record<string, Record<string, { macro_wer: number }>>;
  return noise.snr_order.map((snr) => {
    const row: Row = { snr };
    for (const system of Object.keys(systems)) row[system] = pct(systems[system][snr].macro_wer);
    return row;
  });
}

export function noiseSystems(): System[] {
  return Object.keys(noise.systems) as System[];
}

export function lidConfusion() {
  const all = lid.systems.bhashascribe.all;
  return {
    labels: all.confusion.labels,
    matrix: all.confusion.matrix,
    accuracy: all.accuracy_closed,
    clips: all.n,
    baselines: {
      small: lid.systems["whisper-small"].all.accuracy_closed,
      large: lid.systems["whisper-large-v3"].all.accuracy_closed,
    },
  };
}

export function bleuByLanguage(): Row[] {
  const systems = translation.systems as Record<
    System,
    { languages: Record<string, { bleu: number }>; macro_bleu: number }
  >;
  return [...LANGUAGES, "macro"].map((language) => {
    const row: Row = { language };
    for (const system of SYSTEMS) {
      const block = systems[system];
      row[system] =
        language === "macro" ? block.macro_bleu : (block.languages[language]?.bleu ?? null);
    }
    return row;
  });
}

interface Percentiles {
  p50: number | null;
  p95: number | null;
}

export function liveMode() {
  const languages = streaming.languages as Record<
    string,
    {
      streaming: { wer: number };
      offline: { wer: number };
      first_word_latency_sec: Percentiles;
      finalisation_latency_sec: Percentiles;
    }
  >;
  return {
    wer: [...LANGUAGES, "macro"].map((language) => ({
      language,
      live:
        language === "macro"
          ? pct(streaming.macro.streaming_wer)
          : pct(languages[language].streaming.wer),
      file:
        language === "macro"
          ? pct(streaming.macro.offline_wer)
          : pct(languages[language].offline.wer),
    })),
    latency: streaming.latency as {
      first_word_latency_sec: Percentiles;
      finalisation_latency_sec: Percentiles;
      flicker: number;
    },
    capacity: (
      streaming.capacity.levels as { sessions: number; finalisation_latency_sec?: Percentiles }[]
    ).map((level) => ({
      sessions: level.sessions,
      p50: level.finalisation_latency_sec?.p50 ?? null,
      p95: level.finalisation_latency_sec?.p95 ?? null,
    })),
    budget: streaming.capacity.budget_sec,
    note: streaming.server.note,
  };
}

export function speed() {
  const systems = latency.systems as Record<
    string,
    {
      model_size_mb: number;
      runs: { device: string; compute_type: string; latency_p50_s: number }[];
    }
  >;
  return Object.entries(systems).map(([system, data]) => ({
    system: system as System,
    sizeMb: data.model_size_mb,
    cpu: data.runs.find((r) => r.device === "cpu")?.latency_p50_s ?? null,
    gpu: data.runs.find((r) => r.device === "cuda")?.latency_p50_s ?? null,
  }));
}

export const generatedAt = asr.meta.generated_at;
