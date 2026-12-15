import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/** Page title band: sky, hills and a river whose ripples double as a waveform. */
export function PageHero({
  title,
  subtitle,
  children,
  width = "max-w-6xl",
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  children?: ReactNode;
  width?: string;
}) {
  return (
    <section className="relative overflow-hidden bg-[var(--art-sky)]">
      <Landscape className="pointer-events-none absolute right-0 bottom-0 h-40 w-full sm:h-44 md:h-full" />
      <div
        className={cn("relative mx-auto px-4 pt-8 pb-44 sm:px-6 sm:pb-48 md:pt-14 md:pb-24", width)}
      >
        <div className="max-w-md lg:max-w-lg">
          <h1 className="text-4xl leading-[1.1] font-semibold tracking-tight text-[var(--hero-title)] md:text-5xl">
            {title}
          </h1>
          {subtitle && <p className="mt-3 text-base text-foreground/80 md:text-lg">{subtitle}</p>}
          {children}
        </div>
      </div>
      <svg
        viewBox="0 0 1200 24"
        preserveAspectRatio="none"
        aria-hidden
        className="absolute bottom-0 left-0 h-4 w-full fill-background md:h-5"
      >
        <path d="M0 24V12C100 4 200 4 300 10S500 22 600 14 800 2 900 8s200 14 300 6v10Z" />
      </svg>
    </section>
  );
}

function Cloud({ x, y, s = 1 }: { x: number; y: number; s?: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`} fill="var(--art-cloud)">
      <ellipse cx="0" cy="0" rx="46" ry="16" />
      <circle cx="-16" cy="-12" r="16" />
      <circle cx="12" cy="-18" r="21" />
      <circle cx="34" cy="-6" r="13" />
    </g>
  );
}

function Boat({ x, y, s = 1 }: { x: number; y: number; s?: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <path d="M-28 0h56l-9 11h-38z" fill="var(--art-hull)" />
      <path d="M-2 -2V-54" stroke="var(--art-hull)" strokeWidth="2.5" />
      <path d="M0 -52 26 -6H0z" fill="var(--art-sail)" />
      <path d="M-4 -44-22 -6h18z" fill="var(--art-sail)" opacity="0.75" />
    </g>
  );
}

function Cypress({ x, y, h = 48 }: { x: number; y: number; h?: number }) {
  return (
    <path
      d={`M${x} ${y}c-9 0-10-${h * 0.35}-6-${h * 0.6}s5-${h * 0.4} 6-${h * 0.4} 6 ${h * 0.12} 6 ${h * 0.4} 3 ${h * 0.6}-6 ${h * 0.6}z`}
      fill="var(--art-tree)"
    />
  );
}

function Landscape({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 1200 300"
      preserveAspectRatio="xMaxYMax slice"
      aria-hidden
      className={className}
    >
      <circle cx="930" cy="92" r="40" fill="var(--art-sun)" />
      <Cloud x={760} y={70} s={0.9} />
      <Cloud x={1120} y={58} s={1.1} />
      <Cloud x={560} y={120} s={0.6} />

      {/* far ranges */}
      <path
        d="M420 262 520 196q14-10 26-2l34 24 92-88q14-12 28 0l66 58 52-40q12-9 24 0l74 56 70-62q12-10 24 0l90 76v40H420z"
        fill="var(--art-far)"
      />
      <path
        d="m700 142-36 34 26-6 14 18 10-28 24 12zm236 60-30 28 22-4 12 14 8-22 20 10z"
        fill="var(--art-cloud)"
        opacity="0.35"
      />
      {/* near hills */}
      <path d="M360 270q90-58 190-34t170-10q80-36 170-6t130 8 80-8v80H360z" fill="var(--art-mid)" />
      <path d="M0 268q160-30 330-6t250 4v34H0z" fill="var(--art-hill)" opacity="0.55" />

      {/* island with the temple */}
      <path d="M700 276q60-48 170-52t210 20q70 12 120 34v22H700z" fill="var(--art-hill)" />
      <g fill="var(--art-near)">
        <path d="M948 232v-34q2-46 30-76 28 30 30 76v34z" />
        <path d="M914 232v-22q0-20 17-28 17 8 17 28v22z" />
        <path d="M1008 232v-16q0-14 12-20 12 6 12 20v16z" />
      </g>
      <g stroke="var(--art-hull)" strokeWidth="2" opacity="0.35" fill="none">
        <path d="M952 176h52M950 196h56M954 156h48M960 138h36" />
      </g>
      <ellipse cx="978" cy="121" rx="11" ry="4.5" fill="var(--art-stone)" />
      <circle cx="978" cy="113" r="3.5" fill="var(--art-sun)" />
      <path d="M978 112V90" stroke="var(--art-hull)" strokeWidth="2" />
      <path d="m979 90 18 5-18 6z" fill="var(--live)" />
      <rect x="908" y="230" width="132" height="8" rx="2" fill="var(--art-stone)" />
      <Cypress x={872} y={240} h={58} />
      <Cypress x={890} y={238} h={44} />
      <Cypress x={1062} y={240} h={52} />
      <circle cx="1100" cy="226" r="20" fill="var(--art-tree)" />
      <circle cx="1124" cy="234" r="14" fill="var(--art-tree)" />

      {/* river */}
      <path d="M0 262q300-10 600 0t600 4v34H0z" fill="var(--art-water)" />
      <g fill="var(--art-stone)">
        <rect x="738" y="258" width="34" height="12" rx="6" />
        <rect x="770" y="262" width="26" height="10" rx="5" />
        <rect x="1150" y="258" width="40" height="12" rx="6" />
      </g>
      <g stroke="var(--art-ripple)" strokeWidth="2.5" strokeLinecap="round" fill="none">
        <path d="M40 280q8-6 16 0t16 0 16 0M210 290q6-4 12 0t12 0m180-8q8-7 16 0t16 0 16 0 16 0" />
        <path d="M560 284h10m6-6v12m6-18v24m6-14v4m6-12v20m6-8h12" />
        <path d="M860 292q8-6 16 0t16 0 16 0m150-10q6-4 12 0t12 0" />
      </g>
      <Boat x={660} y={270} />
      <Boat x={480} y={268} s={0.6} />
    </svg>
  );
}
