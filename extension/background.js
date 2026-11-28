/**
 * background.js - Cyberbullying Shield service worker (all-tab coordinator)
 *
 * Responsibilities:
 *   1. Scan ALL open Chrome tabs (active + background) for messages/comments.
 *   2. Send detected snippets to the local moderation server.
 *   3. Raise both a desktop notification AND an in-page red toast when the
 *      server returns a WARN / BLOCK / BAN verdict.
 *      NOTE: trust the server's `action`. Do not re-gate on `confidence` —
 *      the backend policy runs on `toxicity` (1 - P(not_cyberbullying)), which
 *      is a different and better-ranked number. See handleVerdict().
 *   4. Show a live detection counter badge on the extension icon.
 *   5. Provide popup messaging (manual "Scan all tabs now", stats, counter reset)
 *   6. Retain the context-menu "Check selected text" feature.
 *
 * Design decisions:
 *   - Scanning is COORDINATED FROM THE SERVICE WORKER so all tabs are covered,
 *     not just the page the user is looking at.
 *   - Extraction runs via chrome.scripting.executeScript with a self-contained
 *     function that PREFERS comment/message containers (YouTube, Reddit,
 *     Twitter/X, forums, blogs) and only falls back to generic visible text
 *     when few comments exist on the page.
 *   - Dedup per scan pass; a 60-second per-snippet cooldown prevents server
 *     spam while still letting repeat scans re-check pages; manual scans
 *     force re-analysis immediately. Badge counter and rate-limited alerts,
 *     plus graceful degradation when the local server is offline (automatic
 *     back-off and retry).
 */

"use strict";

// ── Configuration ──────────────────────────────────────────────────────────
const CONFIG = {
  SERVER_URL: "http://127.0.0.1:5000/analyze",
  MAX_TABS: 25,             // Upper bound of tabs scanned per pass (perf guard)
  MAX_ITEMS_TOTAL: 120,     // Global cap of snippets analyzed per pass
  MIN_ITEM_LEN: 12,         // Ignore text shorter than this
  MAX_ITEM_LEN: 300,        // Truncate long snippets before hashing/sending
  BATCH_SIZE: 4,            // How many server calls are in flight per pass
  DEDUP_CAPACITY: 8000,     // Per-pass fingerprint set size before reset
  ALERT_REFRESH_MS: 60000,  // Min gap before the SAME snippet is re-checked
  ALERT_GAP_MS: 1200,       // Min gap between queued user-visible alerts
  SERVER_FAIL_LIMIT: 3,     // Consecutive failures before backing off
  SERVER_BACKOFF_MS: 15000, // Pause after too many consecutive failures
  INTER_TAB_DELAY_MS: 120,  // Gentle pacing between tab injections
  WARN_ALERT_MIN_CONF: 0.75 // Mirror backend warn_threshold: any WARN+ alerts
};

// ── State ──────────────────────────────────────────────────────────────────
let enabled = true;                 // Master on/off from popup toggle
let scanning = false;               // Guard against overlapping scan passes
let serverFailures = 0;             // Consecutive server failures
let alertQueue = [];                // Pending strong verdicts awaiting alerts
let alertQueueBusy = false;         // True while the alert queue is draining
let detectionCount = 0;             // Session detection counter (badge)
let passSeen = new Set();           // Fingerprints seen IN THIS scan pass only
const lastCheckedAt = new Map();    // Snippet fingerprint -> last server check
const alertedFingerprints = new Map(); // Snippet fingerprint -> last alert time
let lastScanStats = {               // Stats returned to the popup
  at: 0, tabs: 0, items: 0, detections: 0, server: null, busy: false,
  version: chrome.runtime.getManifest().version,
};
let debounceTimer = null;

// Extra per-pass diagnostics (surfaced in the popup to make failures visible)
let lastDiag = {
  candidates: 0, injected: 0, failed: [], serverFailures: 0,
  rawFound: 0, skippedCooldown: 0, alertsShown: 0, toastsShown: 0,
  notifyError: "", tabSnips: [],
};

// ═══════════════════════════════════════════════════════════════════════════
// 0. SERVICE WORKER VERSION MARKER
// ═══════════════════════════════════════════════════════════════════════════
// Logged on every wake-up so it is trivial to confirm which build is running
// in the service-worker console (chrome://extensions → "service worker" link).
console.log("[CB-Shield] service worker v1.3.2 loaded");

// ═══════════════════════════════════════════════════════════════════════════
// 1. EXTRACTION FUNCTION — injected into every page
// ═══════════════════════════════════════════════════════════════════════════
// NOTE: This function is serialized by chrome.scripting.executeScript and
// executed inside the target page. It must be FULLY SELF-CONTAINED (no
// references to outer variables). Returns an array of plain strings.
function extractPageText() {
  // Comment / message container selectors used by popular sites.
  // Order matters: candidates are tried top-down until we have enough text.
  const SELECTORS = [
    // YouTube
    "ytd-comment-thread-renderer",
    // Reddit
    "[data-testid='comment']",
    "shreddit-comment",
    // Twitter / X
    "[data-testid='UserTweet']",
    "[data-testid='tweetText']",
    // Facebook / Instagram / TikTok
    "[data-e2e='comment-item']",
    "[data-testid='comment']",
    // Generic comment bodies (blogs, forums, Disqus, WordPress)
    ".comment-body",
    ".comment__body",
    ".comment__text",
    "[data-comment-body]",
    "[data-comment-content]",
    // Chat / message bubbles
    ".msg",
    ".message-content",
    "[data-message-body]",
    ".chat-message",
    // Post bodies (if comment selectors miss)
    ".post-content",
    ".entry-content",
  ];
  const MAX = 40; // Max snippets returned per page

  const collect = (node) => {
    const raw = (node.innerText || node.textContent || "").replace(/\s+/g, " ").trim();
    if (raw.length > 11) out.add(raw);
  };

  const out = new Set();

  // ── Pass 1: comment/message containers ──────────────────────────────
  for (const selector of SELECTORS) {
    let elements = [];
    try { elements = document.querySelectorAll(selector); } catch (err) { /* ignore */ }
    for (const el of elements) {
      collect(el);
      if (out.size >= MAX) return [...out];
    }
    if (out.size >= MAX) return [...out];
  }

  // ── Pass 2: fallback to visible text nodes (few/no comments found) ──
  // Collect every long visible text node, then return the LONGEST ones.
  // This matters: short DOM-order snippets (titles, "2h ago" metas) must not
  // crowd out long messages/comments, which are what we analyze.
  if (out.size < 3) {
    try {
      const walker = document.createTreeWalker(
        document.body,
        NodeFilter.SHOW_TEXT,
        {
          acceptNode(node) {
            const parent = node.parentElement;
            if (!parent || parent.offsetParent === null) {
              return NodeFilter.FILTER_REJECT;
            }
            const style = window.getComputedStyle(parent);
            if (style.display === "none" ||
                style.visibility === "hidden" ||
                style.opacity === "0") {
              return NodeFilter.FILTER_REJECT;
            }
            return (node.textContent || "").trim().length > 11
              ? NodeFilter.FILTER_ACCEPT
              : NodeFilter.FILTER_REJECT;
          },
        }
      );
      let node;
      let walked = 0;
      const candidates = [];
      while ((node = walker.nextNode()) && walked < 1500) {
        walked += 1;
        const raw = (node.innerText || node.textContent || "").replace(/\s+/g, " ").trim();
        if (raw.length > 11 && candidates.length < 1500) {
          candidates.push(raw);
        }
      }
      // Longest first — comments (the likely cyberbullying text) are long.
      candidates.sort((a, b) => b.length - a.length);
      for (const candidate of candidates.slice(0, MAX)) {
        out.add(candidate);
      }
      if (out.size >= 3) return [...out];
    } catch (err) { /* ignore */ }
  }

  return [...out];
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. CORE SCAN LOOP
// ═══════════════════════════════════════════════════════════════════════════

/** Utility: promise-based sleep */
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Simple deterministic fingerprint for deduplication. */
function fingerprint(text) {
  let hash = 0;
  for (let i = 0; i < text.length; i++) {
    hash = ((hash << 5) - hash + text.charCodeAt(i)) | 0;
  }
  return hash.toString(36);
}

/** List http(s) tabs, excluding internal chrome:// and disabled pages. */
async function getCandidateTabs() {
  const tabs = await chrome.tabs.query({});
  const candidates = [];
  let noUrlTabs = 0;
  for (const tab of tabs) {
    if (candidates.length >= CONFIG.MAX_TABS) break;
    if (!tab.url) {
      noUrlTabs += 1;
      continue;
    }
    if (!/^https?:/i.test(tab.url)) continue;
    candidates.push(tab);
  }
  lastDiag.candidates = candidates.length;
  if (noUrlTabs > 0) {
    console.warn(
      `[CB-Shield] ${noUrlTabs} tab(s) had no readable URL — ` +
      `the "tabs" permission may be missing (extension not reloaded).`
    );
  }
  return candidates;
}

/** Wake a memory-saved (discarded) tab so it can be injected into. */
async function ensureAwake(tab) {
  try {
    if (tab.discarded && chrome.tabs.wake) await chrome.tabs.wake(tab.id);
  } catch (err) { /* page may be un-injectable; treat as scan miss */ }
}

/**
 * Inject the extractor into one tab, dedupe WITHIN THIS PASS, and return
 * new snippets (the outside world keeps fingerprint state for cooldowns).
 */
async function extractTab(tab) {
  try {
    const frames = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: extractPageText,
    });

    lastDiag.injected += 1;

    const snippets = [];
    for (const frame of frames || []) {
      for (const raw of frame.result || []) {
        if (!raw) continue;
        lastDiag.rawFound += 1;
        const snippet = String(raw).slice(0, CONFIG.MAX_ITEM_LEN);
        const fp = fingerprint(snippet);
        if (passSeen.has(fp)) continue;
        if (passSeen.size > CONFIG.DEDUP_CAPACITY) passSeen.clear();
        passSeen.add(fp);
        snippets.push(snippet);
      }
    }
    lastDiag.tabSnips.push({ tab: tab.url || tab.id, count: snippets.length });
    return snippets;
  } catch (err) {
    // Un-injectable page (chrome://, PDF, web store, incognito without
    // permission, or missing "scripting"/host permissions) — record WHY.
    const reason = String((err && err.message) || err).slice(0, 120);
    lastDiag.failed.push({ tab: (tab.url || tab.id), reason });
    console.warn(`[CB-Shield] inject fail (${tab.url || tab.id}): ${reason}`);
    return []; // skip this tab, keep scanning the others
  }
}

/**
 * Full scan pass over every candidate tab.
 * force=true (popup "scan now") clears the per-snippet cooldowns first so a
 * manual click ALWAYS re-analyzes the page right away (no waiting 60s).
 */
async function scanAllTabs(force = false) {
  if (!enabled || scanning) return { ...lastScanStats, busy: scanning };

  scanning = true;
  // Reset per-pass diagnostics AND the per-pass dedup set so the manual
  // "scan now" click always extracts the page again (no global starvation).
  if (force) {
    lastCheckedAt.clear();
    alertedFingerprints.clear();
  }
  passSeen = new Set();
  lastDiag = {
    candidates: 0, injected: 0, failed: [], serverFailures,
    rawFound: 0, skippedCooldown: 0, alertsShown: 0, toastsShown: 0,
    notifyError: "", tabSnips: [],
  };
  const stats = {
    at: Date.now(), tabs: 0, items: 0, detections: detectionCount,
    server: null, busy: true, diag: lastDiag, rawFound: 0,
    version: chrome.runtime.getManifest().version,
  };

  try {
    const tabs = await getCandidateTabs();
    let allItems = [];

    for (const tab of tabs) {
      await ensureAwake(tab);
      const got = await extractTab(tab);
      stats.tabs += 1;
      allItems.push(...got);
      if (allItems.length >= CONFIG.MAX_ITEMS_TOTAL) break;
      await sleep(CONFIG.INTER_TAB_DELAY_MS);
    }

    stats.rawFound = lastDiag.rawFound;
    if (allItems.length > 0) {
      const outcome = await evaluateItems(allItems);
      // "sent" counts only the snippets actually POSTed (cooldown-skipped ones
      // were already analysed moments ago, so they don't count as a server hit).
      stats.items = outcome.sent;
      stats.server = outcome.sent > 0 ? outcome.ok : null;
    } else {
      stats.server = null;
    }
  } catch (err) {
    console.warn("[CB-Shield] Scan pass error:", err);
  } finally {
    scanning = false;
    stats.busy = false;
    stats.detections = detectionCount;
    lastScanStats = stats;
  }

  // Compact console summary for the service-worker console
  console.log(
    `[CB-Shield] scan pass: tabs=${stats.tabs} items=${stats.items} ` +
    `rawFound=${lastDiag.rawFound} skippedCooldown=${lastDiag.skippedCooldown} ` +
    `detections=${stats.detections} injectFails=${lastDiag.failed.length}`
  );

  return stats;
}

/** Send snippets to the local server and handle verdicts. */
async function evaluateItems(items) {
  let serverOk = false;
  let sent = 0;
  const now = Date.now();

  for (let i = 0; i < items.length; i += CONFIG.BATCH_SIZE) {
    const batch = items.slice(i, i + CONFIG.BATCH_SIZE);

    for (const text of batch) {
      // Per-snippet cooldown: don't spam the server re-checking text that was
      // just analyzed moments ago (previous alarm or manual pass).
      const fp = fingerprint(text);
      const prev = lastCheckedAt.get(fp) || 0;
      if (now - prev < CONFIG.ALERT_REFRESH_MS) {
        lastDiag.skippedCooldown += 1;
        continue;
      }
      try {
        const result = await callServer(text);
        if (!result) {
          serverFailures += 1;
          if (serverFailures >= CONFIG.SERVER_FAIL_LIMIT) {
            console.warn("[CB-Shield] Server unreachable — backing off");
            await sleep(CONFIG.SERVER_BACKOFF_MS);
          }
          continue;
        }
        serverFailures = 0;
        serverOk = true;
        sent += 1;
        lastCheckedAt.set(fp, Date.now());
        if (lastCheckedAt.size > CONFIG.DEDUP_CAPACITY) lastCheckedAt.clear();
        handleVerdict(result);
      } catch (err) {
        serverFailures += 1;
      }
    }
  }

  return { ok: serverOk, sent };
}

/** POST a single snippet to the local moderation server. */
async function callServer(text) {
  const response = await fetch(CONFIG.SERVER_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, user_id: "extension-alltabs" }),
  });
  if (!response.ok) return null;
  return response.json();
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. ALERT HANDLING
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Decide if a server verdict deserves a user-visible alert.
 *
 * The server already applies the moderation policy and returns an `action`,
 * so trust it. Do NOT re-gate on `confidence`: the backend decides using
 * `toxicity` (1 - P(not_cyberbullying)), which is a different, better-ranked
 * number than max class probability. Re-checking `confidence` here silently
 * dropped WARN verdicts — e.g. "You are so stupid" comes back as
 * action=WARN / toxicity=0.76 but confidence=0.66, and a confidence >= 0.75
 * gate threw the alert away.
 */
function handleVerdict(result) {
  const action = String(result.action || "").toUpperCase();
  if (action !== "BLOCK" && action !== "BAN" && action !== "WARN") return;

  // Don't re-alert the exact SAME snippet text within the refresh window.
  // Distinct harmful lines each still get their own alert via the queue below.
  const now = Date.now();
  const fp = fingerprint(String(result.text || ""));
  const prevAlert = alertedFingerprints.get(fp) || 0;
  if (now - prevAlert < CONFIG.ALERT_REFRESH_MS) return;
  alertedFingerprints.set(fp, now);
  if (alertedFingerprints.size > CONFIG.DEDUP_CAPACITY) {
    alertedFingerprints.clear();
  }

  detectionCount += 1;
  updateBadge();

  // Queue every strong verdict instead of dropping the rest on a global
  // cooldown — all detected lines surface, just spaced slightly apart.
  alertQueue.push(result);
  processAlertQueue();
}

/**
 * Drain the pending-alert queue one verdict at a time, with a short gap so
 * several detections from the same scan pass each get their own desktop
 * notification and toast rather than the first swallowing the others.
 */
async function processAlertQueue() {
  if (alertQueueBusy) return;
  alertQueueBusy = true;
  try {
    while (alertQueue.length > 0) {
      const result = alertQueue.shift();
      notifyDesktop(result);
      await toastAllTabs(result);
      await sleep(CONFIG.ALERT_GAP_MS);
    }
  } finally {
    alertQueueBusy = false;
  }
}

/**
 * Synthesize a local BAN verdict (no server needed) and run it through the
 * EXACT same alert pipeline as a real detection — lets the user verify that
 * notifications + toasts work end-to-end.
 */
function testAlert() {
  const fake = {
    action: "BAN",
    class: "religion",
    confidence: 0.99,
    toxicity: 0.99,
    text: "[SELF-TEST] The test alert fired — your alerts are working (synthesized demo)",
  };
  handleVerdict(fake);
  return Promise.resolve(true);
}

/** Chrome desktop notification (works even when the user is on another tab). */
function notifyDesktop(result) {
  // Report `toxicity` (what the policy acted on) rather than raw confidence.
  const score = result.toxicity != null ? result.toxicity : result.confidence;
  const pct = Math.round((score || 0) * 100);
  const snippet = String(result.text || "").replace(/\s+/g, " ").slice(0, 100);

  try {
    chrome.notifications.create(
      `cb-shield-${Date.now()}`,
      {
        type: "basic",
        iconUrl: chrome.runtime.getURL("icons/icon128.png"),
        title: `🚫 Cyberbullying detected — ${result.class}`,
        message:
          `Action: ${result.action} (${pct}%)\n` +
          `"${snippet}"`,
        priority: 2,
      },
      (id) => {
        if (chrome.runtime.lastError) {
          lastDiag.notifyError = String(chrome.runtime.lastError.message).slice(0, 160);
          console.warn("[CB-Shield] Notification blocked:", lastDiag.notifyError);
        } else {
          lastDiag.alertsShown += 1;
        }
      }
    );
  } catch (err) {
    lastDiag.notifyError = String((err && err.message) || err).slice(0, 160);
    console.warn("[CB-Shield] Notification failed:", lastDiag.notifyError);
  }
}

/**
 * Show an in-page red toast on EVERY open tab.
 * Injects the renderer on demand via chrome.scripting, so tabs that were open
 * BEFORE the extension loaded (and never got content.js) still show the alert.
 */
async function toastAllTabs(result) {
  let tabs = [];
  try {
    tabs = await chrome.tabs.query({});
  } catch (err) {
    return; // tabs API unavailable — desktop notification covers the alert
  }
  for (const tab of tabs) {
    // Skip our own popup/options pages and un-injectable chrome:// pages.
    if (!tab.id || !/^(https?|file):/.test(tab.url || "")) continue;
    try {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: renderToastInPage,
        args: [result],
      });
      lastDiag.toastsShown += 1;
    } catch (err) {
      // Not injectable (web store, edge://, …) — desktop notification covers it.
    }
  }
}

/**
 * Self-contained in-page red-alert overlay, injected on demand.
 * No closure references — everything arrives via `verdict`.
 * Multiple verdicts stack (max 5) so every flagged line stays visible.
 */
function renderToastInPage(verdict) {
  const MAX_VISIBLE = 5;
  const stack = Array.from(document.getElementsByClassName("cb-shield-toast"));
  while (stack.length >= MAX_VISIBLE) stack[0].remove();
  const index = stack.length;

  const action = String(verdict.action || "BLOCK").toUpperCase();
  const cls = String(verdict.class || "unknown");
  // Show `toxicity` when present: that is the number the policy acted on.
  const score = verdict.toxicity != null ? verdict.toxicity : verdict.confidence;
  const pct = Math.round((score || 0) * 100);
  const text = String(verdict.text || "").replace(/\s+/g, " ").trim();
  const truncated =
    text.length > 110 ? text.slice(0, 110) + "…" : text;

  const el = document.createElement("div");
  el.className = "cb-shield-toast";
  el.style.cssText = `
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

  el.innerHTML =
    `<div style="font-weight:700; font-size:15px; margin-bottom:6px;">${title}</div>` +
    `<div>Type: <strong>${cls}</strong> (${pct}% confidence)</div>` +
    `<div style="margin-top:6px; font-size:13px; opacity:0.95;">"${truncated}"</div>` +
    `<div style="margin-top:8px; font-size:12px; opacity:0.85;">Click to dismiss</div>`;

  const remove = () => { if (el.parentNode) el.remove(); };
  el.addEventListener("click", remove);
  document.documentElement.appendChild(el);

  setTimeout(remove, 9000);
}

/** Live detection counter on the extension icon. */
function updateBadge(clearAfterMs = 4000) {
  try {
    chrome.action.setBadgeBackgroundColor({ color: "#c62828" });
    chrome.action.setBadgeText({ text: String(detectionCount) });
    if (clearAfterMs > 0) {
      setTimeout(() => {
        // Only clear if the count hasn't grown meanwhile.
        chrome.action.setBadgeText({ text: String(detectionCount) });
      }, clearAfterMs);
    }
  } catch (err) { /* badge not available */ }
}

function clearDetections() {
  detectionCount = 0;
  try { chrome.action.setBadgeText({ text: "" }); } catch (err) { /* ignore */ }
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. SCHEDULING & EVENTS
// ═══════════════════════════════════════════════════════════════════════════

/** Debounced scan soon after navigation/activation events. */
function scheduleScanSoon() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(scanAllTabs, 2500);
}

/** Persistent alarm — service workers sleep, so alarms guarantee a heartbeat. */
function setScanAlarm() {
  try {
    chrome.alarms.get("scan-all-tabs", (alarm) => {
      if (!alarm) {
        chrome.alarms.create("scan-all-tabs", {
          delayInMinutes: 0.05,
          periodInMinutes: 0.5, // every 30 s (minimum for Chrome 120+)
        });
      }
    });
  } catch (err) { /* alarms unavailable */ }
}

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === "scan-all-tabs" && enabled) scanAllTabs();
});

// First scan after browser startup (service worker may have slept).
chrome.runtime.onStartup.addListener(() => {
  if (enabled) scheduleScanSoon();
});

// Trigger a scan when a tab finishes loading or becomes active — this catches
// new messages/comments appearing in real time between alarm ticks.
chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (enabled && changeInfo.status === "complete") scheduleScanSoon();
});
chrome.tabs.onActivated.addListener(() => {
  if (enabled) scheduleScanSoon();
});

// ═══════════════════════════════════════════════════════════════════════════
// 5. PERSISTED TOGGLE
// ═══════════════════════════════════════════════════════════════════════════

// Read the persisted on/off toggle at startup.
chrome.storage.sync.get({ enabled: true }, (data) => {
  enabled = data.enabled;
  if (enabled) {
    setScanAlarm();
    setTimeout(scanAllTabs, 1500); // initial pass shortly after install
  }
});

// React to popup toggle changes without needing a reload.
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== "sync" || !changes.enabled) return;
  enabled = changes.enabled.newValue;
  if (enabled) {
    setScanAlarm();
    scheduleScanSoon();
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// 6. POPUP MESSAGING
// ═══════════════════════════════════════════════════════════════════════════

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message) return false;

  switch (message.type) {
    case "START_SCAN": {
      scanAllTabs(true).then((stats) => sendResponse(stats));
      return true; // async response
    }
    case "TEST_ALERT": {
      testAlert().then(() => sendResponse({ ok: true }));
      return true; // async response
    }
    case "GET_STATS": {
      sendResponse({ ...lastScanStats, busy: scanning });
      break;
    }
    case "CLEAR_DETECTIONS": {
      clearDetections();
      sendResponse({ cleared: true });
      break;
    }
    case "CHECK_TEXT": {
      // Manual check from the popup textarea
      checkText(message.text).then((result) => sendResponse(result));
      return true; // async response
    }
    default:
      break;
  }
  return false;
});

/** Manual check helper reused by the popup. */
async function checkText(text) {
  if (!text || !text.trim()) return { error: "Empty text" };
  try {
    const result = await callServer(text.trim());
    if (result) {
      handleVerdict(result); // still alert on strong result
      return result;
    }
    return { error: "Server unreachable" };
  } catch (err) {
    return { error: "Server unreachable" };
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. CONTEXT MENU (check highlighted text on any page)
// ═══════════════════════════════════════════════════════════════════════════

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "cb-shield-check",
    title: "Check selected text for cyberbullying",
    contexts: ["selection"],
  });
});

chrome.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId === "cb-shield-check") {
    checkText(info.selectionText).then((result) => {
      if (result && result.action) {
        notifyDesktop(result);
      }
    });
  }
});