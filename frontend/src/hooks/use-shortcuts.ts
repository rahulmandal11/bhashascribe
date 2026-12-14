"use client";

import { useEffect, useRef } from "react";

function typingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(target.tagName) ||
    target.getAttribute("role") === "button" ||
    target.getAttribute("role") === "switch" ||
    target.getAttribute("role") === "combobox"
  );
}

/** Space toggles live mode and Ctrl/Cmd+C copies the transcript when nothing is selected. */
export function useShortcuts(handlers: { toggle?: () => void; copy?: () => void }) {
  const ref = useRef(handlers);
  ref.current = handlers;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || typingTarget(event.target)) return;
      if (document.querySelector("[role=dialog]")) return;
      if (event.code === "Space" && !event.repeat && ref.current.toggle) {
        event.preventDefault();
        ref.current.toggle();
      } else if (
        (event.ctrlKey || event.metaKey) &&
        event.key.toLowerCase() === "c" &&
        !window.getSelection()?.toString() &&
        ref.current.copy
      ) {
        event.preventDefault();
        ref.current.copy();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}
