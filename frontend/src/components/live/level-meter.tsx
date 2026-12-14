import { cn } from "@/lib/utils";

const SEGMENTS = 12;

/** Input level from frame RMS, on a -60..0 dBFS scale. */
export function LevelMeter({
  rms,
  active,
  label,
  className,
}: {
  rms: number;
  active: boolean;
  label: string;
  className?: string;
}) {
  const db = rms > 0 ? 20 * Math.log10(rms) : -60;
  const lit = active ? Math.round(Math.min(1, Math.max(0, (db + 60) / 60)) * SEGMENTS) : 0;
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={-60}
      aria-valuemax={0}
      aria-valuenow={Math.round(Math.max(-60, db))}
      className={cn("flex h-5 items-end gap-[3px]", className)}
    >
      {Array.from({ length: SEGMENTS }, (_, i) => (
        <span
          key={i}
          style={{ height: `${30 + (i / (SEGMENTS - 1)) * 70}%` }}
          className={cn(
            "w-[3px] rounded-full transition-colors duration-75",
            i < lit
              ? i >= SEGMENTS - 2
                ? "bg-live"
                : i >= SEGMENTS - 4
                  ? "bg-warning"
                  : "bg-success"
              : "bg-border",
          )}
        />
      ))}
    </div>
  );
}
