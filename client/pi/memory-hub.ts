import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

interface ClientConfig {
  urls: string[];
  minScore: number;
  token: string;
}

function loadConfig(): ClientConfig {
  let urls: string[] = [];
  let minScore = 0.52;
  let token = "";

  const cfgPath = join(homedir(), ".memory-hub.json");
  if (existsSync(cfgPath)) {
    try {
      const parsed = JSON.parse(readFileSync(cfgPath, "utf8")) as {
        urls?: unknown;
        min_score?: unknown;
        token?: unknown;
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
  if (urls.length === 0) {
    urls = ["http://127.0.0.1:8788"];
  }
  return { urls, minScore, token };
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
  let cachedL0 = "";
  let cachedL0At = 0;
  let lastPrompt = "";
  let lastAssistant = "";

  async function getL0Index(): Promise<string> {
    const now = Date.now();
    if (cachedL0 && now - cachedL0At < 5 * 60 * 1000) {
      return cachedL0;
    }
    const res = await hubFetch<{ content?: string }>("GET", "/l0-index", undefined, 600);
    if (res?.content?.trim()) {
      cachedL0 = res.content.trim();
      cachedL0At = now;
    }
    return cachedL0;
  }

  pi.on("session_start", async (_event, ctx) => {
    const l0 = await getL0Index();
    if (l0 && ctx.hasUI) {
      ctx.ui.setStatus("memory-hub", "Memory: ready");
    }
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (event.messageType !== "user") return;
    const prompt = (event.prompt || "").trim();
    if (!prompt) return;
    lastPrompt = prompt;
    lastAssistant = "";

    const [l0, recall] = await Promise.all([
      getL0Index(),
      hubFetch<{ skipped?: boolean; formatted_hint?: string; items?: unknown[] }>(
        "POST",
        "/recall",
        {
          query: prompt,
          top_k: 3,
          min_score: CLIENT_CFG.minScore,
          harness: "pi",
          workspace: ctx.cwd,
        },
        800,
      ),
    ]);

    const blocks: string[] = [];
    if (l0) {
      blocks.push(`<personal_memory_l0_index>\n${l0}\n</personal_memory_l0_index>`);
    }
    const hint = recall?.formatted_hint?.trim() || "";
    if (hint) {
      blocks.push(hint);
      if (ctx.hasUI) {
        ctx.ui.setStatus("memory-hub", `Memory: +${recall?.items?.length || 1} recalled`);
      }
    } else if (l0 && ctx.hasUI) {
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
        user_input: promptToSend,
        assistant_output: assistantToSend,
        metadata: { model: ctx.model?.id || "" },
      },
      500,
    );
  });
}
