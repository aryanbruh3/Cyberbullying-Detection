/**
 * popup.js - Cyberbullying Shield popup logic
 *
 * - Persists the master on/off toggle via chrome.storage.sync.
 * - Triggers an immediate "scan all tabs" pass and renders live stats.
 * - Pings the local moderation server for an online/offline indicator.
 * - Provides a manual text-check box wired to the background coordinator.
 */

"use strict";

// ── DOM references ─────────────────────────────────────────────────────────
const toggle       = document.getElementById("toggle");
const scanBtn      = document.getElementById("scanBtn");
const testBtn      = document.getElementById("testBtn");
const clearBtn     = document.getElementById("clearBtn");
const checkBtn     = document.getElementById("checkBtn");
const input        = document.getElementById("input");
const statusEl     = document.getElementById("status");
const statusText   = document.getElementById("statusText");
const serverDot    = document.getElementById("serverDot");
const serverText   = document.getElementById("serverText");
const tabCount     = document.getElementById("tabCount");
const itemCount    = document.getElementById("itemCount");
const rawCount     = document.getElementById("rawCount");
const detectCount  = document.getElementById("detectCount");
const lastScan     = document.getElementById("lastScan");
const diagEl       = document.getElementById("diag");
const copyDiagBtn  = document.getElementById("copyDiag");
const refreshDiagBtn = document.getElementById("refreshDiag");
const versionEl    = document.getElementById("version");

const SERVER_URL = "http://127.0.0.1:5000/analyze";

// ── Load persisted toggle state ────────────────────────────────────────────
chrome.storage.sync.get({ enabled: true }, (data) => {
  toggle.checked = data.enabled;
});

// Persist toggle changes (background.js listens for this and starts/stops).
toggle.addEventListener("change", () => {
  chrome.storage.sync.set({ enabled: toggle.checked });
});

// ── Full scan + stats refresh ──────────────────────────────────────────────
scanBtn.addEventListener("click", async () => {
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning…";
  try {
    const stats = await chrome.runtime.sendMessage({ type: "START_SCAN" });
    renderStats(stats);
    if (stats && stats.server === false) {
      showStatus("Server offline — start: python serve_agent.py", "bad");
    }
  } catch (err) {
    showStatus("Background worker unavailable", "bad");
  } finally {
    scanBtn.disabled = false;
    scanBtn.textContent = "🔍 Scan all tabs now";
  }
});

clearBtn.addEventListener("click", async () => {
  await chrome.runtime.sendMessage({ type: "CLEAR_DETECTIONS" });
  detectCount.textContent = "0";
});

// Fire the full alert pipeline with a synthesized BAN verdict (no server).
testBtn.addEventListener("click", async () => {
  testBtn.disabled = true;
  try {
    const resp = await chrome.runtime.sendMessage({ type: "TEST_ALERT" });
    showStatus(
      "Test alert fired — desktop notification + red toasts on your tabs.",
      "ok"
    );
    const stats = await chrome.runtime.sendMessage({ type: "GET_STATS" });
    renderStats(stats);
  } catch (err) {
    showStatus("Background worker unavailable", "bad");
  } finally {
    testBtn.disabled = false;
  }
});

// Diagnostics helpers -------------------------------------------------------
function renderDiag(stats) {
  if (!stats) return;
  diagEl.textContent = JSON.stringify(
    {
      version: 1,
      tabs_scanned: stats.tabs ?? 0,
      items_sent: stats.items ?? 0,
      raw_found: stats.rawFound ?? 0,
      detections: stats.detections ?? 0,
      server: stats.server ?? null,
      skipped_cooldown: stats.diag?.skippedCooldown ?? 0,
      inject_fails: stats.diag?.failed ?? [],
      candidates: stats.diag?.candidates ?? 0,
      injected: stats.diag?.injected ?? 0,
      toasts_shown: stats.diag?.toastsShown ?? 0,
      notifications_shown: stats.diag?.alertsShown ?? 0,
      notify_error: stats.diag?.notifyError || "",
      tab_snips: stats.diag?.tabSnips ?? [],
    },
    null, 2
  );
}
refreshDiagBtn.addEventListener("click", async () => {
  const stats = await chrome.runtime.sendMessage({ type: "GET_STATS" });
  renderDiag(stats);
  renderStats(stats);
});
copyDiagBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(diagEl.textContent);
    showStatus("Diagnostics copied to clipboard", "ok");
  } catch (err) {
    showStatus("Copy failed — select text manually", "warn");
  }
});

// ── Manual text check ──────────────────────────────────────────────────────
checkBtn.addEventListener("click", async () => {
  const text = input.value.trim();
  if (!text) {
    showStatus("Enter some text first.", "warn");
    return;
  }
  checkBtn.disabled = true;
  checkBtn.textContent = "Checking…";
  try {
    const result = await chrome.runtime.sendMessage({
      type: "CHECK_TEXT", text,
    });
    if (!result || result.error) {
      showStatus(result?.error || "Check failed", "bad");
    } else {
      // Show `toxicity` when available: it is the score the policy acted on.
      const score = result.toxicity != null ? result.toxicity : result.confidence;
      const pct = Math.round((score || 0) * 100);
      const emoji = result.action === "ALLOW" ? "✅" : result.action === "WARN" ? "⚠️" : "🚫";
      showStatus(
        `${emoji} ${result.action} · ${result.class} (${pct}%)`,
        result.action === "ALLOW" ? "ok" : "warn"
      );
    }
  } catch (err) {
    showStatus("Connection failed", "bad");
  } finally {
    checkBtn.disabled = false;
    checkBtn.textContent = "Check this text";
  }
});

// ── Server reachability ping (lightweight) ─────────────────────────────────
async function pingServer() {
  try {
    const response = await fetch(SERVER_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: "_ping_", user_id: "popup-ping" }),
    });
    if (!response.ok) throw new Error("bad status");
    setServerStatus(true);
  } catch (err) {
    setServerStatus(false);
  }
}

function setServerStatus(online) {
  serverDot.className = online ? "dot on" : "dot off";
  serverText.textContent = online ? "Online" : "Offline";
}

// ── Stats rendering ────────────────────────────────────────────────────────
function renderStats(stats) {
  if (!stats) return;
  tabCount.textContent = stats.tabs ?? 0;
  itemCount.textContent = stats.items ?? 0;
  rawCount.textContent = stats.rawFound ?? 0;
  detectCount.textContent = stats.detections ?? 0;
  if (stats.version) versionEl.textContent = "extension v" + stats.version;
  if (stats.server === true) setServerStatus(true);
  else if (stats.server === false) setServerStatus(false);
  if (stats.at) {
    const d = new Date(stats.at);
    lastScan.textContent = `${d.getHours().toString().padStart(2, "0")}:${d.getMinutes().toString().padStart(2, "0")}:${d.getSeconds().toString().padStart(2, "0")}`;
  }
  renderDiag(stats);
  explainIssue(stats);
}

/**
 * Turn a scan result into an actionable message so failures are never silent.
 * Prioritises the most likely causes:
 *   1. Extension still on old manifest  → 0 readable tabs (no "tabs" perm)
 *   2. Local server offline             → server:false
 *   3. Injection blocked by Chrome      → diag.failed list
 *   4. No text found on pages           → 0 items, 0 fails
 */
function explainIssue(stats) {
  if (!stats) return;
  const diag = stats.diag || {};

  if (stats.tabs === 0 && diag.candidates === 0) {
    showStatus(
      "0 tabs readable — the extension is running an OLD version. " +
      "Go to chrome://extensions, toggle Developer mode, and click the " +
      "refresh button on this extension, then try again.",
      "bad"
    );
    return;
  }
  if (stats.server === false) {
    showStatus(
      "Server offline — start it with: python serve_agent.py",
      "bad"
    );
    return;
  }
  if (diag.failed && diag.failed.length > 0 && stats.items === 0) {
    const first = diag.failed[0];
    showStatus(
      `Injection was blocked on ${diag.failed.length} tab(s). ` +
      `e.g. "${first.reason}". Ensure Chrome allows this extension on ` +
      `regular sites (http/https) and not only chrome:// pages.`,
      "warn"
    );
    return;
  }
  if (stats.server === null && stats.items === 0 && stats.tabs > 0) {
    if (diag.rawFound > 0) {
      showStatus(
        `Found ${diag.rawFound} snippet(s), but all were already analysed ` +
        "within the last 60 s — any alert for them was already shown. " +
        "Reload the page (or open new comments), wait a moment, and scan " +
        "again to re-trigger.",
        "warn"
      );
    } else {
      showStatus(
        "Scanned " + stats.tabs + " tab(s) but found no comment/message text " +
        "to check. Open a page with comments (e.g. the self-test page, " +
        "YouTube, Reddit) and scan again.",
        "warn"
      );
    }
    return;
  }
  if (stats.server === true && stats.items > 0 && stats.detections === 0) {
    showStatus(
      `Checked ${stats.items} snippet(s) across ${stats.tabs} tab(s) — ` +
      "nothing crossed the alert threshold. Stronger attack language " +
      "raises the red alert.",
      "ok"
    );
  }
}

// ── Status box helper ──────────────────────────────────────────────────────
function showStatus(text, state) {
  statusText.textContent = text;
  statusEl.className = `status show ${state || "ok"}`;
  setTimeout(() => { statusEl.classList.remove("show"); }, 5000);
}

// ── On open: show latest stats + ping server ──────────────────────────────
chrome.runtime.sendMessage({ type: "GET_STATS" }, (stats) => renderStats(stats));
pingServer();