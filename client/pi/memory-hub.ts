import { existsSync, readFileSync } from "node:fs";
import { homedir, hostname } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

type RecallFormat = "pointer" | "excerpt";

interface ClientConfig {
  urls: string[];
  minScore: number;
  token: string;
  recallFormat: RecallFormat;
  includeRecent: boolean;
  device: string;
  pulseDeltaCooldownSec: number;
}

interface L0Package {
  content: string;
  recentPulse: string;
  recentPulseCursor: string;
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
  if (urls.length === 0) {
    urls = ["http://127.0.0.1:8788"];
  }
  if (!device) {
    device = detectDevice();
  }
  return { urls, minScore, token, recallFormat, includeRecent, device, pulseDeltaCooldownSec };
}

const CLIENT_CFG = loadConfig();

async function hubFetch<T>(
  method: "GET" | "POST",
  path: string,
  body?: unknown,
  timeoutMs = 700,
): Promise<T | null> {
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
    } catch {
      // Try next fallback URL or degrade silently
    } finally {
      clearTimeout(timer);
    }
  }
  return null;
}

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
  let cachedL0: L0Package = { content: "", recentPulse: "", recentPulseCursor: "" };
  let cachedL0At = 0;
  let pulseCursor = "";
  let lastPulseCheckAt = 0;
  let lastPrompt = "";
  let lastAssistant = "";
  const seenSlugs = new Set<string>();
  const seenRawRefs = new Set<string>();

  async function getL0Index(): Promise<L0Package> {
    const now = Date.now();
    if (cachedL0.content && now - cachedL0At < 5 * 60 * 1000) {
      return cachedL0;
    }
    const path = CLIENT_CFG.includeRecent ? "/l0-index?include_recent=true" : "/l0-index";
    const res = await hubFetch<{ content?: string; recent_pulse?: string; recent_pulse_cursor?: string }>(
      "GET",
      path,
      undefined,
      600,
    );
    if (res?.content?.trim()) {
      const nextCursor = CLIENT_CFG.includeRecent ? (res.recent_pulse_cursor || "").trim() : "";
      cachedL0 = {
        content: res.content.trim(),
        recentPulse: CLIENT_CFG.includeRecent ? (res.recent_pulse || "").trim() : "",
        recentPulseCursor: nextCursor,
      };
      cachedL0At = now;
      if (!pulseCursor && nextCursor) {
        pulseCursor = nextCursor;
        lastPulseCheckAt = now;
      }
    }
    return cachedL0;
  }

  pi.on("session_start", async (_event, ctx) => {
    seenSlugs.clear();
    seenRawRefs.clear();
    pulseCursor = "";
    lastPulseCheckAt = 0;
    const pkg = await getL0Index();
    if (pkg.recentPulseCursor) {
      pulseCursor = pkg.recentPulseCursor;
      lastPulseCheckAt = Date.now();
    }
    if (pkg.content && ctx.hasUI) {
      ctx.ui.setStatus("memory-hub", "Memory: ready");
    }
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (event.messageType !== "user") return;
    const prompt = (event.prompt || "").trim();
    if (!prompt) return;
    lastPrompt = prompt;
    lastAssistant = "";

    const sessionId = ctx.sessionManager.getSessionFile() || "";
    const now = Date.now();
    const shouldCheckDelta =
      CLIENT_CFG.includeRecent &&
      Boolean(pulseCursor) &&
      now - lastPulseCheckAt >= CLIENT_CFG.pulseDeltaCooldownSec * 1000;
    if (shouldCheckDelta) {
      lastPulseCheckAt = now;
    }

    const [pkg, recall] = await Promise.all([
      getL0Index(),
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
    if (event.aborted) return;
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
