/**
 * content.js - Cyberbullying Shield page-side helper
 *
 * With the all-tabs scanner living in background.js, this script's only job
 * is page-side presentation:
 *
 *   1. Renders the red-alert "toast" overlay when the background coordinator
 *      broadcasts a SHOW_TOAST message (detection found on ANY tab).
 *   2. Dismisses toasts on user click or auto-timeout.
 *
 * The actual text extraction and server analysis run from background.js via
 * chrome.scripting.executeScript, so this file stays small and focused.
 */

(() => {
  "use strict";

  // ── Configuration ────────────────────────────────────────────────────────
  const CONFIG = {
    TOAST_DURATION_MS: 9000,   // Auto-dismiss toast after this long
    MAX_TOASTS_IN_VIEW: 5,     // Max stacked toasts visible at once
  };

  let toastEl = null;

  // ── Message listener from background ─────────────────────────────────────
  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!message) return false;

    switch (message.type) {
      case "SHOW_TOAST":
        if (message.verdict) showRedAlert(message.verdict);
        sendResponse({ ok: true });
        break;
      case "CLEAR_TOAST":
        if (toastEl) toastEl.remove();
        sendResponse({ ok: true });
        break;
      default:
        return false;
    }
    return false;
  });

  // ── Red alert toast UI ──────────────────────────────────────────────────
  /**
   * Build and show the red-alert toast at the top-right of the page.
   * Toasts stack (max MAX_TOASTS_IN_VIEW) so every flagged line stays visible.
   */
  function showRedAlert(result) {
    const stack = Array.from(document.querySelectorAll(".cb-shield-toast"));
    while (stack.length >= CONFIG.MAX_TOASTS_IN_VIEW) stack[0].remove();
    const index = stack.length;
    if (toastEl) toastEl.remove();

    const action = result.action || "BLOCK";
    const cls = result.class || "unknown";
    // `toxicity` is what the server's policy acted on; fall back for older
    // backends that only send `confidence`.
    const score = result.toxicity != null ? result.toxicity : result.confidence;
    const pct = Math.round((score || 0) * 100);
    const text = String(result.text || "").replace(/\s+/g, " ").trim();

    toastEl = document.createElement("div");
    toastEl.className = "cb-shield-toast";
    toastEl.style.cssText = `
      position: fixed;
      top: ${20 + index * 22}px;
      right: 20px;
      z-index: 2147483647;
      background: linear-gradient(135deg, #c62828 0%, #8e0000 100%);
      color: #fff;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px;
      line-height: 1.45;
      padding: 16px 18px;
      border-radius: 10px;
      box-shadow: 0 8px 26px rgba(0,0,0,0.4);
      max-width: 380px;
      word-wrap: break-word;
      cursor: pointer;
      border: 1px solid rgba(255,255,255,0.25);
    `;

    const title =
      action === "BAN" ? "🚫 BAN-level cyberbullying detected"
      : action === "BLOCK" ? "🚫 Harmful content detected"
      : "⚠️ Possible harmful content";

    toastEl.innerHTML = `
      <div style="font-weight:700; font-size:15px; margin-bottom:6px;">${title}</div>
      <div>Type: <strong>${cls}</strong> (${pct}% confidence)</div>
      <div style="margin-top:6px; font-size:13px; opacity:0.95;">"${truncate(text, 110)}"</div>
      <div style="margin-top:8px; font-size:12px; opacity:0.85;">Click to dismiss</div>
    `;

    const remove = () => {
      toastEl.remove();
      toastEl = null;
    };
    toastEl.addEventListener("click", remove);
    document.documentElement.appendChild(toastEl);

    // Auto-dismiss
    setTimeout(remove, CONFIG.TOAST_DURATION_MS);
  }

  /** Truncate long snippets for the toast. */
  function truncate(text, maxLen) {
    if (!text) return "";
    return text.length > maxLen ? text.slice(0, maxLen) + "…" : text;
  }
})();