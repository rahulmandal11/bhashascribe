import type { ServerMessage } from "@/lib/api/types";

export type LiveStatus =
  | "idle"
  | "starting-mic"
  | "waking-server"
  | "connecting"
  | "live"
  | "reconnecting"
  | "finishing"
  | "stopped";

export type LiveFailure =
  | { kind: "mic-denied" }
  | { kind: "mic-unavailable" }
  | { kind: "unsupported" }
  | { kind: "busy"; message: string }
  | { kind: "server"; code: string; message: string }
  | { kind: "network" };

export interface LiveCallbacks {
  status(status: LiveStatus): void;
  /** Server messages with ids and times already offset across reconnects. */
  message(message: ServerMessage): void;
  level(rms: number, peak: number): void;
  failure(failure: LiveFailure): void;
  /** Non-fatal notice from the server, such as the session length limit. */
  notice(code: string, message: string): void;
}

export interface LiveOptions {
  url: string;
  language: string;
  translate: boolean;
}

interface CaptureFrame {
  pcm: ArrayBuffer;
  rms: number;
  peak: number;
}

const FRAME_MS = 250;
const SAMPLE_RATE = 16000;
const BYTES_PER_SEC = SAMPLE_RATE * 2;
const RECONNECT_DELAYS_MS = [1000, 2000, 4000, 8000, 8000];
// Audio kept while reconnecting; older audio is dropped rather than replayed late.
const MAX_BACKLOG_FRAMES = (10 * 1000) / FRAME_MS;
const PING_MS = 15000;
// After stop, give the server this long to finalise before closing anyway.
const STOP_TIMEOUT_MS = 20000;
// Close codes the server uses for a refusal that retrying will not fix.
const NO_RETRY_CODES = new Set([1008, 1009]);

/**
 * One live transcription run: microphone capture plus as many WebSocket
 * connections as it takes. The server restarts segment ids and times with each
 * connection, so they are offset here to keep one continuous transcript.
 */
export class LiveSession {
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private socket: WebSocket | null = null;
  private backlog: ArrayBuffer[] = [];
  private ready = false;
  private stopping = false;
  private finished = false;
  private attempt = 0;
  private pingTimer: ReturnType<typeof setInterval> | undefined;
  private retryTimer: ReturnType<typeof setTimeout> | undefined;
  /** Seconds of audio sent on earlier connections. */
  private timeBase = 0;
  private connectionBytes = 0;
  /** First segment id of the current connection. */
  private idBase = 0;
  private nextId = 0;
  private languageSent = false;

  constructor(
    private readonly options: LiveOptions,
    private readonly on: LiveCallbacks,
  ) {}

  async start(): Promise<void> {
    this.on.status("starting-mic");
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (error) {
      const denied = error instanceof DOMException && error.name === "NotAllowedError";
      this.on.failure({ kind: denied ? "mic-denied" : "mic-unavailable" });
      this.on.status("idle");
      return;
    }

    this.context = new AudioContext({ latencyHint: "interactive" });
    await this.context.audioWorklet.addModule("/worklets/pcm-capture.js");
    const source = this.context.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.context, "pcm-capture", {
      processorOptions: { frameMs: FRAME_MS },
    });
    this.node.port.onmessage = (event: MessageEvent<CaptureFrame>) => {
      this.on.level(event.data.rms, event.data.peak);
      this.send(event.data.pcm);
    };
    // A silent sink keeps the graph pulling audio through the worklet.
    const sink = this.context.createGain();
    sink.gain.value = 0;
    source.connect(this.node).connect(sink).connect(this.context.destination);
    this.connect();
  }

  /** Stop the microphone and let the server finalise what it has. */
  stop(): void {
    if (this.stopping) return;
    this.stopping = true;
    this.releaseMic();
    clearTimeout(this.retryTimer);
    if (this.socket && this.ready && this.socket.readyState === WebSocket.OPEN) {
      this.on.status("finishing");
      this.socket.send(JSON.stringify({ type: "stop" }));
      this.retryTimer = setTimeout(() => this.finish(), STOP_TIMEOUT_MS);
    } else {
      this.close();
    }
  }

  /** Drop everything immediately (page change, unmount). */
  dispose(): void {
    this.stopping = true;
    this.releaseMic();
    this.close();
  }

  private connect(): void {
    this.on.status(this.attempt === 0 ? "connecting" : "reconnecting");
    this.ready = false;
    this.connectionBytes = 0;
    const socket = new WebSocket(this.options.url);
    socket.binaryType = "arraybuffer";
    this.socket = socket;

    socket.onopen = () => {
      socket.send(
        JSON.stringify({
          type: "start",
          // A language detected earlier in the run stays fixed after a reconnect.
          language: this.options.language,
          translate: this.options.translate,
          sample_rate: SAMPLE_RATE,
        }),
      );
    };
    socket.onmessage = (event: MessageEvent<string>) => this.receive(JSON.parse(event.data));
    socket.onclose = (event) => this.closed(event);
  }

  private receive(message: ServerMessage): void {
    switch (message.type) {
      case "ready":
        this.ready = true;
        this.attempt = 0;
        this.on.status("live");
        for (const frame of this.backlog.splice(0)) this.send(frame);
        clearInterval(this.pingTimer);
        this.pingTimer = setInterval(() => {
          if (this.socket?.readyState === WebSocket.OPEN) {
            this.socket.send(JSON.stringify({ type: "ping" }));
          }
        }, PING_MS);
        return;
      case "language":
        if (!this.languageSent) {
          this.languageSent = true;
          this.options.language = message.code;
          this.on.message(message);
        }
        return;
      case "partial":
        this.on.message({ ...message, id: this.idBase + message.id });
        return;
      case "final": {
        const id = this.idBase + message.id;
        this.nextId = Math.max(this.nextId, id + 1);
        this.on.message({
          ...message,
          id,
          start: this.timeBase + message.start,
          end: this.timeBase + message.end,
          words: message.words.map((w) => ({
            ...w,
            start: this.timeBase + w.start,
            end: this.timeBase + w.end,
          })),
        });
        return;
      }
      case "translation":
        this.on.message({ ...message, id: this.idBase + message.id });
        return;
      case "error":
        if (message.code === "session_limit") {
          this.on.notice(message.code, message.message);
          this.stop();
        } else if (message.code === "busy") {
          this.finish({ kind: "busy", message: message.message });
        } else if (message.code !== "model_loading") {
          this.finish({ kind: "server", code: message.code, message: message.message });
        } else {
          this.on.status("waking-server");
        }
        return;
      case "done":
        this.finish();
        return;
      case "pong":
        return;
    }
  }

  private send(frame: ArrayBuffer): void {
    if (this.stopping) return;
    if (this.socket && this.ready && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(frame);
      this.connectionBytes += frame.byteLength;
      return;
    }
    this.backlog.push(frame);
    if (this.backlog.length > MAX_BACKLOG_FRAMES) this.backlog.shift();
  }

  private closed(event: CloseEvent): void {
    clearInterval(this.pingTimer);
    if (this.finished) return;
    if (this.stopping) {
      this.finish();
      return;
    }
    if (NO_RETRY_CODES.has(event.code) || this.attempt >= RECONNECT_DELAYS_MS.length) {
      this.finish({ kind: "network" });
      return;
    }
    // Carry ids and times over to the next connection.
    this.timeBase += this.connectionBytes / BYTES_PER_SEC;
    this.idBase = this.nextId;
    const delay = RECONNECT_DELAYS_MS[this.attempt++];
    this.on.status("reconnecting");
    this.retryTimer = setTimeout(() => this.connect(), delay);
  }

  private finish(failure?: LiveFailure): void {
    if (this.finished) return;
    this.finished = true;
    this.stopping = true;
    this.releaseMic();
    this.close();
    if (failure) this.on.failure(failure);
    this.on.status("stopped");
  }

  private close(): void {
    clearInterval(this.pingTimer);
    clearTimeout(this.retryTimer);
    const socket = this.socket;
    this.socket = null;
    if (socket && socket.readyState <= WebSocket.OPEN) socket.close(1000);
  }

  private releaseMic(): void {
    this.node?.port.close();
    this.node?.disconnect();
    this.node = null;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    void this.context?.close();
    this.context = null;
  }
}
