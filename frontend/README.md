# BhashaScribe web app

Next.js front end for the BhashaScribe API: live transcription over a WebSocket, file
transcription with a synced player, local history, and the evaluation results.

## Running locally

Start the backend first (`make dev` in the repository root serves it on port 7860), then:

```bash
npm install
npm run dev        # http://localhost:3000
```

Copy `.env.example` to `.env.local` to point the app at another API.

| Variable               | Default                 | Purpose                          |
| ---------------------- | ----------------------- | -------------------------------- |
| `NEXT_PUBLIC_API_URL`  | `http://localhost:7860` | Base URL of the BhashaScribe API |
| `NEXT_PUBLIC_SITE_URL` | `http://localhost:3000` | Public URL, used for metadata    |

## Checks

```bash
npm run lint
npm run typecheck
npm run format:check
npm run build
```

## Notes

- The interface is in English and Hindi. The choice is kept in a cookie, so URLs do not change.
- Transcripts use Noto Sans for Bengali, Gujarati and Tamil and IBM Plex Sans Devanagari for
  Hindi and Marathi, picked per element with `:lang()`.
- Microphone audio is resampled to 16 kHz PCM in an AudioWorklet
  (`public/worklets/pcm-capture.js`) and streamed in 250 ms frames.
- History is stored in IndexedDB in the browser; nothing about a session is kept on the server.
- The Benchmarks page reads `../evaluation/results/*.json` at build time.
- Sample clips in `public/samples` are from the FLEURS test set (CC BY 4.0).
