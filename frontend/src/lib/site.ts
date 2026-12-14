export const SITE = {
  name: "BhashaScribe",
  repo: "https://github.com/rahulmandal11/bhashascribe",
  model: "https://huggingface.co/rahulmandal11/bhashascribe-whisper-small-ct2",
  url: process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000",
} as const;
