export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden className={className}>
      <rect width="24" height="24" rx="6" className="fill-primary" />
      <g className="fill-primary-foreground">
        <rect x="5" y="10" width="2.4" height="4" rx="1.2" />
        <rect x="9" y="6.5" width="2.4" height="11" rx="1.2" />
        <rect x="13" y="8.5" width="2.4" height="7" rx="1.2" />
        <rect x="17" y="11" width="2.4" height="2" rx="1" />
      </g>
    </svg>
  );
}
