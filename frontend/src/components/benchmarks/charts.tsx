"use client";

import { useTranslations } from "next-intl";
import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/utils";

type Row = Record<string, string | number | null>;

const COLORS: Record<string, string> = {
  "whisper-small": "var(--chart-2)",
  "whisper-large-v3": "var(--chart-3)",
  bhashascribe: "var(--chart-1)",
  live: "var(--chart-1)",
  file: "var(--chart-2)",
};

const axis = { fontSize: 12, fill: "var(--muted-foreground)" };

function ChartTooltip({ unit }: { unit: string }) {
  return (
    <Tooltip
      cursor={{ fill: "var(--muted)", opacity: 0.6 }}
      contentStyle={{
        background: "var(--popover)",
        border: "1px solid var(--border)",
        borderRadius: 6,
        fontSize: 12,
        color: "var(--popover-foreground)",
      }}
      formatter={(value) => (value === null || value === undefined ? "–" : `${value}${unit}`)}
    />
  );
}

export function GroupedBars({
  data,
  series,
  labels,
  categories,
  unit = "",
  height = 300,
}: {
  data: Row[];
  series: string[];
  labels: Record<string, string>;
  categories: Record<string, string>;
  unit?: string;
  height?: number;
}) {
  const rows = data.map((row) => ({
    ...row,
    label: categories[String(row.language)] ?? String(row.language),
  }));
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: -12 }} barGap={2}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis dataKey="label" tickLine={false} axisLine={false} tick={axis} interval={0} />
          <YAxis tickLine={false} axisLine={false} tick={axis} unit={unit} width={52} />
          <ChartTooltip unit={unit} />
          <Legend
            itemSorter={null}
            iconType="circle"
            iconSize={8}
            wrapperStyle={{ fontSize: 12, paddingTop: 8 }}
            formatter={(value) => (
              <span className="text-muted-foreground">{labels[value] ?? value}</span>
            )}
          />
          {series.map((key) => (
            <Bar key={key} dataKey={key} fill={COLORS[key]} radius={[3, 3, 0, 0]} maxBarSize={28} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function WerChart({
  sets,
  setLabels,
  systemLabels,
  languageLabels,
}: {
  sets: Record<string, Row[]>;
  setLabels: Record<string, string>;
  systemLabels: Record<string, string>;
  languageLabels: Record<string, string>;
}) {
  const [set, setSet] = useState(Object.keys(sets)[0]);
  return (
    <div className="space-y-4">
      <ToggleGroup
        type="single"
        variant="outline"
        size="sm"
        value={set}
        onValueChange={(value) => value && setSet(value)}
        className="flex-wrap"
      >
        {Object.keys(sets).map((key) => (
          <ToggleGroupItem key={key} value={key} className="px-3 text-xs">
            {setLabels[key]}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
      <GroupedBars
        data={sets[set]}
        series={["whisper-small", "whisper-large-v3", "bhashascribe"]}
        labels={systemLabels}
        categories={languageLabels}
        unit="%"
      />
    </div>
  );
}

export function NoiseChart({
  data,
  series,
  labels,
  cleanLabel,
}: {
  data: Row[];
  series: string[];
  labels: Record<string, string>;
  cleanLabel: string;
}) {
  const rows = data.map((row) => ({
    ...row,
    label: row.snr === "clean" ? cleanLabel : `${row.snr} dB`,
  }));
  return (
    <div className="h-72 w-full">
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: -12 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis dataKey="label" tickLine={false} axisLine={false} tick={axis} />
          <YAxis
            tickLine={false}
            axisLine={false}
            tick={axis}
            unit="%"
            width={52}
            domain={[0, 100]}
          />
          <ChartTooltip unit="%" />
          <Legend
            itemSorter={null}
            iconType="circle"
            iconSize={8}
            wrapperStyle={{ fontSize: 12, paddingTop: 8 }}
            formatter={(value) => (
              <span className="text-muted-foreground">{labels[value] ?? value}</span>
            )}
          />
          {series.map((key) => (
            <Line
              key={key}
              dataKey={key}
              stroke={COLORS[key]}
              strokeWidth={2}
              dot={{ r: 3, fill: COLORS[key] }}
              type="monotone"
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ConfusionMatrix({
  labels,
  matrix,
  names,
  actual,
  detected,
}: {
  labels: string[];
  matrix: number[][];
  names: Record<string, string>;
  actual: string;
  detected: string;
}) {
  const t = useTranslations("benchmarks");
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[28rem] border-separate border-spacing-1 text-sm">
        <caption className="sr-only">{t("lid.title")}</caption>
        <thead>
          <tr>
            <th scope="col" className="text-left text-xs font-normal text-muted-foreground">
              {actual} ↓ / {detected} →
            </th>
            {labels.map((label) => (
              <th key={label} scope="col" className="text-xs font-medium text-muted-foreground">
                {names[label] ?? label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={labels[i]}>
                <th
                  scope="row"
                  className="pr-2 text-left text-xs font-medium text-muted-foreground"
                >
                  {names[labels[i]] ?? labels[i]}
                </th>
                {row.map((count, j) => {
                  const share = count / total;
                  return (
                    <td
                      key={j}
                      title={`${count} / ${total}`}
                      style={{
                        background: `color-mix(in oklch, var(--primary) ${Math.round(Math.sqrt(share) * 85)}%, transparent)`,
                      }}
                      className={cn(
                        "tabular h-10 rounded text-center text-xs",
                        share > 0.5 ? "font-medium text-primary-foreground" : "text-foreground",
                      )}
                    >
                      {count > 0 ? `${(share * 100).toFixed(share < 0.01 ? 1 : 0)}%` : ""}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
