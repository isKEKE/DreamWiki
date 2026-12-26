import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir, hostname, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const CLIENT_VERSION = "4.4.0";
const VERSION_DRIFT_COOLDOWN_SEC = 86400;
const DRIFT_STATE_FILE = join(tmpdir(), "memory-hub-pi-drift.json");

type RecallFormat = "pointer" | "excerpt";
type IncludeRawMode = "auto" | "always" | "never";

interface ClientConfig {
  urls: string[];
  minScore: number;
  token: string;
  recallFormat: RecallFormat;
  includeRecent: boolean;
  device: string;
  pulseDeltaCooldownSec: number;
  pulseDeltaEnabled: boolean;
  disabledWorkspaces: string[];
  pointerIncludeRaw: IncludeRawMode;
}

interface L0Package {
  content: string;
  recentPulse: string;
  recentPulseCursor: string;
  driftNotice: string;
}

function parseSemver(ver: string): number[] | null {
  const cleaned = String(ver || "").trim().replace(/^[vV]/, "");
  const m = cleaned.match(/^(\d+(?:\.\d+)*)/);
  if (!m) return null;
  const parts = m[1].split(".").map((n) => Number.parseInt(n, 10));
  while (parts.length < 3) parts.push(0);
  return parts;
}

function isServerNewer(serverVer: string, clientVer: string): boolean {
  const sv = parseSemver(serverVer);
  const cv = parseSemver(clientVer);
  if (!sv || !cv) return false;
  const len = Math.max(sv.length, cv.length);
  for (let i = 0; i < len; i++) {
    const a = sv[i] ?? 0;
    const b = cv[i] ?? 0;
    if (a > b) return true;
    if (a < b) return false;
  }
  return false;
}

function maybeBuildDriftNotice(serverVersion: string, baseUrl: string): string {
  const cleanVer = String(serverVersion || "").trim();
  if (!cleanVer || !isServerNewer(cleanVer, CLIENT_VERSION)) {
    return "";
  }
  const nowSec = Math.floor(Date.now() / 1000);
  let state: { last_warn_ts?: number; last_server_version?: string } = {};
  try {
    if (existsSync(DRIFT_STATE_FILE)) {
      const parsed = JSON.parse(readFileSync(DRIFT_STATE_FILE, "utf8"));
      if (parsed && typeof parsed === "object") {
        state = parsed as { last_warn_ts?: number; last_server_version?: string };
      }
    }
  } catch {
    state = {};
  }
  if (
    state.last_server_version === cleanVer &&
    typeof state.last_warn_ts === "number" &&
    nowSec - state.last_warn_ts < VERSION_DRIFT_COOLDOWN_SEC
  ) {
    return "";
  }
  try {
    writeFileSync(
      DRIFT_STATE_FILE,
      JSON.stringify({
        last_warn_ts: nowSec,
        last_server_version: cleanVer,
        client_version: CLIENT_VERSION,
      }),
      "utf8",
    );
  } catch {
    // Fail-open if temp directory is read-only
  }
  const hub = (baseUrl || "http://127.0.0.1:8788").replace(/\/+$/, "");
  return `[DreamWiki Client Update] Local Pi memory-hub.ts (${CLIENT_VERSION}) lags server (${cleanVer}); upgrade: curl -fsSL ${hub}/client/install.sh | bash -s -- --hub-url ${hub} --harnesses pi`;
}

function parseBool(val: unknown, fallback: boolean): boolean {
  if (typeof val === "boolean") return val;
  if (typeof val === "string") {
    const s = val.trim().toLowerCase();
    if (["1", "true", "yes", "on"].includes(s)) return true;
    if (["0", "false", "no", "off"].includes(s)) return false;
  }
  return fallback;
}

function detectDevice(): string {
  const envDev = (process.env.MEMORY_HUB_DEVICE || "").trim();
  if (envDev) return envDev.slice(0, 48);
  const host = hostname().trim().toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "");
  return (host || "unknown").slice(0, 48);
}

function loadConfig(): ClientConfig {
  let urls: string[] = [];
  let minScore = 0.62;
  let token = "";
  let recallFormat: RecallFormat = "pointer";
  let includeRecent = true;
  let device = "";
  let pulseDeltaCooldownSec = 900;
  let pulseDeltaEnabled = false;
  let disabledWorkspaces: string[] = [];
  let pointerIncludeRaw: IncludeRawMode = "never";

  const cfgPath = join(homedir(), ".memory-hub.json");
  if (existsSync(cfgPath)) {
    try {
      const parsed = JSON.parse(readFileSync(cfgPath, "utf8")) as {
        urls?: unknown;
        min_score?: unknown;
        token?: unknown;
        recall_format?: unknown;
        include_recent?: unknown;
        device?: unknown;
        pulse_delta_cooldown_sec?: unknown;
        pulse_delta_enabled?: unknown;
        disabled_workspaces?: unknown;
        include_raw?: unknown;
      };
      if (Array.isArray(parsed.urls)) {
        urls = parsed.urls
          .map((u) => String(u).trim().replace(/\/+$/, ""))
          .filter(Boolean);
      }
      if (typeof parsed.min_score === "number") {
        minScore = parsed.min_score;
      }
      if (typeof parsed.token === "string" && parsed.token.trim()) {
        token = parsed.token.trim();
      }
      if (typeof parsed.recall_format === "string") {
        const rf = parsed.recall_format.trim().toLowerCase();
        if (rf === "pointer" || rf === "excerpt") {
          recallFormat = rf;
        }
      }
      if (parsed.include_recent !== undefined) {
        includeRecent = parseBool(parsed.include_recent, true);
      }
      if (typeof parsed.device === "string" && parsed.device.trim()) {
        device = parsed.device.trim().slice(0, 48);
      }
      if (typeof parsed.pulse_delta_cooldown_sec === "number" && !Number.isNaN(parsed.pulse_delta_cooldown_sec)) {
        pulseDeltaCooldownSec = Math.max(30, Math.floor(parsed.pulse_delta_cooldown_sec));
      }
      if (parsed.pulse_delta_enabled !== undefined) {
        pulseDeltaEnabled = parseBool(parsed.pulse_delta_enabled, false);
      }
      if (Array.isArray(parsed.disabled_workspaces)) {
        disabledWorkspaces = parsed.disabled_workspaces.map((w) => String(w).trim()).filter(Boolean);
      }
      if (typeof parsed.include_raw === "string") {
        const ir = parsed.include_raw.trim().toLowerCase();
        if (ir === "auto" || ir === "always" || ir === "never") {
          pointerIncludeRaw = ir;
        }
      }
    } catch {
      // Fall through to env/defaults
    }
  }

  if (process.env.MEMORY_HUB_URLS) {
    urls = process.env.MEMORY_HUB_URLS.split(",")
      .map((u) => u.trim().replace(/\/+$/, ""))
      .filter(Boolean);
  }
  if (process.env.MEMORY_HUB_MIN_SCORE) {
    const n = Number(process.env.MEMORY_HUB_MIN_SCORE);
    if (!Number.isNaN(n)) minScore = n;
  }
  if (process.env.MEMORY_API_TOKEN && process.env.MEMORY_API_TOKEN.trim()) {
    token = process.env.MEMORY_API_TOKEN.trim();
  }
  if (process.env.MEMORY_HUB_RECALL_FORMAT) {
    const rf = process.env.MEMORY_HUB_RECALL_FORMAT.trim().toLowerCase();
    if (rf === "pointer" || rf === "excerpt") {
      recallFormat = rf;
    }
  }
  if (process.env.MEMORY_HUB_INCLUDE_RECENT !== undefined) {
    includeRecent = parseBool(process.env.MEMORY_HUB_INCLUDE_RECENT, includeRecent);
  }
  if (process.env.MEMORY_HUB_DEVICE && process.env.MEMORY_HUB_DEVICE.trim()) {
    device = process.env.MEMORY_HUB_DEVICE.trim().slice(0, 48);
  }
  if (process.env.MEMORY_HUB_PULSE_DELTA_COOLDOWN_SEC) {
    const n = Number(process.env.MEMORY_HUB_PULSE_DELTA_COOLDOWN_SEC);
    if (!Number.isNaN(n)) pulseDeltaCooldownSec = Math.max(30, Math.floor(n));
  }
  if (process.env.MEMORY_HUB_PULSE_DELTA !== undefined) {
    pulseDeltaEnabled = parseBool(process.env.MEMORY_HUB_PULSE_DELTA, pulseDeltaEnabled);
  }
  if (process.env.MEMORY_HUB_DISABLED_WORKSPACES) {
    disabledWorkspaces = process.env.MEMORY_HUB_DISABLED_WORKSPACES.split(",")
      .map((w) => w.trim())
      .filter(Boolean);
  }
  if (process.env.MEMORY_HUB_INCLUDE_RAW) {
    const ir = process.env.MEMORY_HUB_INCLUDE_RAW.trim().toLowerCase();
    if (ir === "auto" || ir === "always" || ir === "never") {
      pointerIncludeRaw = ir;
    }
  }
  if (urls.length === 0) {
    urls = ["http://127.0.0.1:8788"];
  }
  if (!device) {
    device = detectDevice();
  }
  return {
    urls,
    minScore,
    token,
    recallFormat,
    includeRecent,
    device,
    pulseDeltaCooldownSec,
    pulseDeltaEnabled,
    disabledWorkspaces,
    pointerIncludeRaw,
  };
}

const CLIENT_CFG = loadConfig();

function isWorkspaceMuted(workspace: string): boolean {
  if (parseBool(process.env.DREAMWIKI_HOOK_SILENT, false)) {
    return true;
  }
  const wsRaw = String(workspace || "").trim();
  if (!wsRaw) return false;
  const wsNorm = wsRaw.replace(/\\/g, "/").replace(/\/+$/, "");
  const wsLow = wsNorm.toLowerCase();
  const wsBase = (wsNorm.split("/").pop() || "").toLowerCase();

  for (const pat of CLIENT_CFG.disabledWorkspaces) {
    const pNorm = String(pat || "").trim().replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();
    if (!pNorm) continue;
    if (pNorm === wsLow || pNorm === wsBase || wsLow.startsWith(`${pNorm}/`)) {
      return true;
    }
  }

  try {
    let cur = wsRaw;
    for (let depth = 0; depth < 4; depth++) {
      if (existsSync(join(cur, ".dreamwiki-ignore"))) {
        return true;
      }
      const parent = dirname(cur);
      if (existsSync(join(cur, ".git")) || parent === cur) {
        break;
      }
      cur = parent;
    }
  } catch {
    // Ignore filesystem errors
  }
  return false;
}

async function requestJson<T>(
  method: "GET" | "POST",
  path: string,
  body?: unknown,
  timeoutMs = 700,
  retryOnReadTimeout?: boolean,
): Promise<T | null> {
  const shouldRetryTimeout =
    retryOnReadTimeout !== undefined
      ? retryOnReadTimeout
      : !(method === "POST" && path.startsWith("/recall"));
  for (const base of CLIENT_CFG.urls) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const headers: Record<string, string> = body
        ? { "Content-Type": "application/json", Accept: "application/json" }
        : { Accept: "application/json" };
      if (CLIENT_CFG.token) {
        headers.Authorization = `Bearer ${CLIENT_CFG.token}`;
      }
      const res = await fetch(`${base}${path}`, {
        method,
        headers,
        body: body ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      if (!res.ok) continue;
      return (await res.json()) as T;
    } catch (err) {
      const isAbort = Boolean(
        err && typeof err === "object" && (err as { name?: string }).name === "AbortError",
      );
      if (isAbort && !shouldRetryTimeout) {
        return null;
      }
      // Connection failure: try next fallback URL or degrade silently
    } finally {
      clearTimeout(timer);
    }
  }
  return null;
}

const hubFetch = requestJson;

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") return part;
        if (part && typeof part === "object" && "text" in part && typeof (part as { text?: unknown }).text === "string") {
          return (part as { text: string }).text;
        }
        return "";
      })
      .filter(Boolean)
      .join("\n");
  }
  return "";
}

export default function (pi: ExtensionAPI) {
  let cachedL0: L0Package = { content: "", recentPulse: "", recentPulseCursor: "", driftNotice: "" };
  let cachedL0At = 0;
  let pulseCursor = "";
  let lastPulseCheckAt = 0;
  let lastPrompt = "";
  let lastAssistant = "";
  let driftNoticeDelivered = false;
  const seenSlugs = new Set<string>();
  const seenRawRefs = new Set<string>();

  let cachedL0Workspace = "";

  async function fetchL0Package(workspace = ""): Promise<L0Package> {
    const now = Date.now();
    const wsClean = String(workspace || "").trim();
    if (cachedL0.content && cachedL0Workspace === wsClean && now - cachedL0At < 5 * 60 * 1000) {
      return cachedL0;
    }
    let path = CLIENT_CFG.includeRecent ? "/l0-index?include_recent=true" : "/l0-index";
    if (wsClean) {
      path += `${path.includes("?") ? "&" : "?"}workspace=${encodeURIComponent(wsClean)}`;
    }
    const res = await hubFetch<{
      content?: string;
      recent_pulse?: string;
      recent_pulse_cursor?: string;
      client_version?: string;
    }>(
      "GET",
      path,
      undefined,
      600,
    );
    if (res?.content?.trim()) {
      const nextCursor = CLIENT_CFG.includeRecent ? (res.recent_pulse_cursor || "").trim() : "";
      const driftNotice = res.client_version
        ? maybeBuildDriftNotice(res.client_version, CLIENT_CFG.urls[0] || "http://127.0.0.1:8788")
        : "";
      cachedL0 = {
        content: res.content.trim(),
        recentPulse: CLIENT_CFG.includeRecent ? (res.recent_pulse || "").trim() : "",
        recentPulseCursor: nextCursor,
        driftNotice,
      };
      cachedL0Workspace = wsClean;
      if (driftNotice) {
        driftNoticeDelivered = false;
      }
      cachedL0At = now;
      if (!pulseCursor && nextCursor) {
        pulseCursor = nextCursor;
        lastPulseCheckAt = now;
      }
    }
    return cachedL0;
  }

  pi.on("session_start", async (_event, ctx) => {
    if (isWorkspaceMuted(ctx.cwd || "")) return;
    seenSlugs.clear();
    seenRawRefs.clear();
    pulseCursor = "";
    lastPulseCheckAt = 0;
    const pkg = await fetchL0Package(ctx.cwd || "");
    if (pkg.recentPulseCursor) {
      pulseCursor = pkg.recentPulseCursor;
      lastPulseCheckAt = Date.now();
    }
    if (pkg.content && ctx.hasUI) {
      ctx.ui.setStatus("memory-hub", "Memory: ready");
    }
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (isWorkspaceMuted(ctx.cwd || "")) return;
    if (event.messageType !== "user") return;
    const prompt = (event.prompt || "").trim();
    if (!prompt) return;
    lastPrompt = prompt;
    lastAssistant = "";

    const sessionId = ctx.sessionManager.getSessionFile() || "";
    const now = Date.now();
    const shouldCheckDelta =
      CLIENT_CFG.pulseDeltaEnabled &&
      CLIENT_CFG.includeRecent &&
      Boolean(pulseCursor) &&
      now - lastPulseCheckAt >= CLIENT_CFG.pulseDeltaCooldownSec * 1000;
    if (shouldCheckDelta) {
      lastPulseCheckAt = now;
    }

    const [pkg, recall] = await Promise.all([
      fetchL0Package(ctx.cwd || ""),
      hubFetch<{
        skipped?: boolean;
        formatted_hint?: string;
        pulse_delta?: string;
        pulse_cursor?: string;
        items?: Array<{ slug?: string }>;
        raw_items?: Array<{ turn_uid?: string; chunk_id?: string }>;
      }>(
        "POST",
        "/recall",
        {
          query: prompt,
          top_k: CLIENT_CFG.recallFormat === "pointer" ? 2 : 3,
          min_score: CLIENT_CFG.minScore,
          harness: "pi",
          workspace: ctx.cwd,
          device: CLIENT_CFG.device,
          session_id: sessionId,
          exclude_session_id: sessionId || undefined,
          exclude_slugs: Array.from(seenSlugs).slice(-40),
          exclude_raw_refs: Array.from(seenRawRefs).slice(-40),
          recall_format: CLIENT_CFG.recallFormat,
          include_raw: CLIENT_CFG.recallFormat === "pointer" ? CLIENT_CFG.pointerIncludeRaw : "auto",
          pulse_since: shouldCheckDelta ? pulseCursor : undefined,
        },
        800,
      ),
    ]);

    if (shouldCheckDelta && recall?.pulse_cursor?.trim()) {
      pulseCursor = recall.pulse_cursor.trim();
    }

    for (const it of recall?.items || []) {
      if (it?.slug) seenSlugs.add(it.slug);
    }
    for (const rit of recall?.raw_items || []) {
      const ref = rit?.turn_uid || rit?.chunk_id;
      if (ref) seenRawRefs.add(ref);
    }

    const blocks: string[] = [];
    if (pkg.content) {
      blocks.push(`<personal_memory_l0_index>\n${pkg.content}\n</personal_memory_l0_index>`);
      if (pkg.recentPulse) {
        blocks.push(`<personal_memory_recent_pulse>\n${pkg.recentPulse}\n</personal_memory_recent_pulse>`);
      }
      if (pkg.driftNotice && !driftNoticeDelivered) {
        blocks.push(pkg.driftNotice);
        driftNoticeDelivered = true;
      }
    }
    const hint = recall?.formatted_hint?.trim() || "";
    const delta = shouldCheckDelta ? (recall?.pulse_delta || "").trim().split("\n")[0]?.trim() || "" : "";
    const combinedHint = [hint, delta].filter(Boolean).join("\n");
    if (combinedHint) {
      blocks.push(combinedHint);
      if (ctx.hasUI) {
        const count = (recall?.items?.length || 0) + (recall?.raw_items?.length || 0);
        ctx.ui.setStatus("memory-hub", `Memory: +${count || 1} recalled`);
      }
    } else if (pkg.content && ctx.hasUI) {
      ctx.ui.setStatus("memory-hub", "Memory: L0");
    }

    if (blocks.length === 0) return;
    return {
      systemPrompt: `${event.systemPrompt}\n\n${blocks.join("\n\n")}`,
    };
  });

  pi.on("agent_end", async (event) => {
    const msgs = event.messages || [];
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i] as { role?: string; content?: unknown };
      if (m?.role === "assistant") {
        const text = extractText(m.content).trim();
        if (text) {
          lastAssistant = text.slice(0, 8000);
          break;
        }
      }
    }
  });

  pi.on("agent_settled", async (event, ctx) => {
    if (event.aborted || isWorkspaceMuted(ctx.cwd || "")) return;
    if (!lastPrompt && !lastAssistant) return;
    const promptToSend = lastPrompt;
    const assistantToSend = lastAssistant;
    lastPrompt = "";
    lastAssistant = "";

    void hubFetch(
      "POST",
      "/ingest",
      {
        harness: "pi",
        session_id: ctx.sessionManager.getSessionFile() || "",
        workspace: ctx.cwd,
        device: CLIENT_CFG.device,
        user_input: promptToSend,
        assistant_output: assistantToSend,
        metadata: { model: ctx.model?.id || "", device: CLIENT_CFG.device },
      },
      500,
    );
  });
}
