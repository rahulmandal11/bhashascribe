import { openDB, type DBSchema, type IDBPDatabase } from "idb";

import type { Transcript } from "@/lib/transcript";

/** A saved session. Everything stays in this browser's IndexedDB. */
export interface HistoryEntry {
  id: string;
  title: string;
  mode: "live" | "file";
  createdAt: number;
  transcript: Transcript;
  /** Original file name in file mode. */
  source?: string;
}

interface Schema extends DBSchema {
  sessions: {
    key: string;
    value: HistoryEntry;
    indexes: { createdAt: number };
  };
}

let database: Promise<IDBPDatabase<Schema>> | null = null;

function db(): Promise<IDBPDatabase<Schema>> {
  database ??= openDB<Schema>("bhashascribe", 1, {
    upgrade(store) {
      store.createObjectStore("sessions", { keyPath: "id" }).createIndex("createdAt", "createdAt");
    },
  });
  return database;
}

export const HISTORY_CHANGED = "bhashascribe:history";

function changed(): void {
  window.dispatchEvent(new Event(HISTORY_CHANGED));
}

export function titleFor(transcript: Transcript, fallback: string): string {
  const text = transcript.segments
    .map((s) => s.text)
    .join(" ")
    .trim();
  if (!text) return fallback;
  const words = text.split(/\s+/).slice(0, 8).join(" ");
  return words.length < text.length ? `${words}…` : words;
}

export async function saveEntry(entry: HistoryEntry): Promise<void> {
  await (await db()).put("sessions", entry);
  changed();
}

export async function listEntries(): Promise<HistoryEntry[]> {
  const entries = await (await db()).getAllFromIndex("sessions", "createdAt");
  return entries.reverse();
}

export async function getEntry(id: string): Promise<HistoryEntry | undefined> {
  return (await db()).get("sessions", id);
}

export async function renameEntry(id: string, title: string): Promise<void> {
  const store = await db();
  const entry = await store.get("sessions", id);
  if (!entry) return;
  await store.put("sessions", { ...entry, title });
  changed();
}

export async function updateTranscript(id: string, transcript: Transcript): Promise<void> {
  const store = await db();
  const entry = await store.get("sessions", id);
  if (!entry) return;
  await store.put("sessions", { ...entry, transcript });
  changed();
}

export async function deleteEntry(id: string): Promise<void> {
  await (await db()).delete("sessions", id);
  changed();
}

export async function clearHistory(): Promise<void> {
  await (await db()).clear("sessions");
  changed();
}

export function newId(): string {
  return crypto.randomUUID();
}
