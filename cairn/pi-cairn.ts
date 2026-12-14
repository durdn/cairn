// Pi's extension loader and the isolated Bun host resolve packages differently.
// Both can use these dependency-free modules from the same built Pi checkout.
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { createAssistantMessageEventStream } from "../../pi/packages/ai/dist/utils/event-stream.js";
import { getCurrentSystemPrompt, getCurrentTools } from "../../pi/packages/ai/dist/utils/transcript.js";
import type {
  Api, AssistantMessage, Context, SimpleStreamOptions, StreamFunction, ToolCall,
} from "../../pi/packages/ai/dist/types.js";
import type { ExtensionAPI } from "../../pi/packages/coding-agent/dist/core/extensions/types.js";

const python = String.raw`C:\opt\local-llm\bench\qwen4-basalt-v0.7.1\serve-venv\Scripts\python.exe`;
const worker = fileURLToPath(new URL("./worker.py", import.meta.url));
const maxTokens = 16384;
const lowBudget = 4096;
const modes = new Map([["qwen4-off", "off"], ["qwen4-zap", "confirm"]]);
type Stream = ReturnType<typeof createAssistantMessageEventStream>;
type RawArguments = Map<string, { raw: string; serialized: string }>;

function request(context: Context, cap: number, rawArgs: RawArguments, noTools: boolean, guard: boolean) {
  const messages = context.messages.filter(m => m.role !== "system").map(m => {
    if (typeof m.content !== "string" && m.content.some(block => block.type === "image")) {
      throw new Error("Cairn accepts text only.");
    }
    const content = typeof m.content === "string" ? m.content :
      m.content.filter(block => block.type === "text").map(block => block.text).join("\n");
    if (m.role === "user") return { role: "user", content };
    if (m.role === "toolResult") return {
      role: "tool", tool_call_id: m.toolCallId, content,
      ...(guard && { observation: [m.isError, m.content] }),
    };
    if (m.role !== "assistant") throw new Error("Unsupported Cairn transcript role.");
    const calls = m.content.filter(block => block.type === "toolCall").map(call => {
      // Pi stores parsed objects. Preserve even spelling and whitespace on the return trip.
      const saved = rawArgs.get(call.id);
      const serialized = JSON.stringify(call.arguments);
      const args = saved?.serialized === serialized ? saved.raw : serialized;
      return { type: "function", id: call.id, function: { name: call.name, arguments: args } };
    });
    return { role: "assistant", content, ...(calls.length > 0 && { tool_calls: calls }) };
  });
  const tools = noTools ? [] : (context.tools ?? getCurrentTools(context.messages));
  return {
    system: context.systemPrompt ?? getCurrentSystemPrompt(context.messages),
    messages,
    tools: tools.map(({ name, description, parameters }) => ({ type: "function", function: { name, description, parameters } })),
    max_tokens: cap,
  };
}

interface Done {
  event: "done";
  message: {
    role: "assistant";
    content: string | null;
    tool_calls?: { id: string; type: "function"; function: { name: string; arguments: string } }[];
  };
  finish_reason: "stop" | "tool_calls" | "length";
  usage: { prompt_tokens: number; completion_tokens: number; cached_tokens: number; reasoning_tokens?: number };
}

function response(stream: Stream, partial: AssistantMessage, rawArgs: RawArguments, low: boolean, cap: number) {
  let text = "";
  function append(delta: string) {
    if (typeof delta !== "string") throw new Error("Invalid Cairn text event.");
    if (!delta) return;
    if (!text) {
      partial.content.push({ type: "text", text: "" });
      stream.push({ type: "text_start", contentIndex: 0, partial });
    }
    text += delta;
    partial.content[0] = { type: "text", text };
    stream.push({ type: "text_delta", contentIndex: 0, delta, partial });
  }
  function finish({ message, finish_reason, usage }: Done) {
    const final = message.content ?? "";
    if (message.role !== "assistant" || typeof final !== "string" || !final.startsWith(text)) {
      throw new Error("Cairn final message disagrees with streamed text.");
    }
    const { prompt_tokens: prompt, completion_tokens: output, cached_tokens: cached } = usage;
    if (![prompt, output, cached].every(n => Number.isSafeInteger(n) && n >= 0) || cached > prompt || output > cap) {
      throw new Error("Invalid Cairn usage.");
    }
    const reasoning = usage.reasoning_tokens;
    if (low ? reasoning === undefined || !Number.isSafeInteger(reasoning) ||
        reasoning < 0 || reasoning > lowBudget || reasoning >= output : reasoning !== undefined) {
      throw new Error("Invalid Cairn reasoning receipt.");
    }
    const calls = message.tool_calls ?? [];
    if (!["tool_calls", "length", "stop"].includes(finish_reason) || !Array.isArray(calls) ||
        (finish_reason !== "length" && (finish_reason === "tool_calls") !== Boolean(calls.length))) {
      throw new Error("Invalid Cairn finish reason or tool list.");
    }
    // Validate the entire batch before making any calls visible to Pi.
    const ids = new Set<string>();
    const parsed = calls.map(({ id, type, function: fn }) => {
      if (type !== "function" || typeof id !== "string" || !id || ids.has(id) ||
          typeof fn.name !== "string" || !fn.name || typeof fn.arguments !== "string") {
        throw new Error("Invalid Cairn function call.");
      }
      ids.add(id);
      const args = JSON.parse(fn.arguments);
      if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("Invalid Cairn arguments.");
      return { id, name: fn.name, args, raw: fn.arguments };
    });
    partial.usage = { ...partial.usage, input: prompt - cached, cacheRead: cached, output, totalTokens: prompt + output };
    if (reasoning !== undefined) partial.usage.reasoning = reasoning;
    append(final.slice(text.length));
    if (text) stream.push({ type: "text_end", contentIndex: 0, content: text, partial });
    for (const { id, name, args, raw } of parsed) {
      rawArgs.set(id, { raw, serialized: JSON.stringify(args) });
      const toolCall: ToolCall = { type: "toolCall", id, name, arguments: {} };
      const contentIndex = partial.content.push(toolCall) - 1;
      stream.push({ type: "toolcall_start", contentIndex, partial });
      toolCall.arguments = args;
      stream.push({ type: "toolcall_delta", contentIndex, delta: raw, partial });
      stream.push({ type: "toolcall_end", contentIndex, toolCall, partial });
    }
    const reason = finish_reason === "tool_calls" ? "toolUse" : finish_reason;
    partial.stopReason = reason;
    stream.push({ type: "done", reason, message: partial });
  }
  return { append, finish };
}

function start(path: string, mode: string, env: NodeJS.ProcessEnv, sessionId?: string) {
  const child = spawn(python, ["-B", "-u", path, "--mode", mode], {
    windowsHide: true, stdio: ["pipe", "pipe", "inherit"], env: { ...env, PYTHONIOENCODING: "utf-8" },
  });
  const input = child.stdin;
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const reader = lines[Symbol.asyncIterator]();
  let failure: Error | undefined;
  const lost = (error: Error) => {
    failure ??= error;
    lines.close();
    if (!input.writableEnded) input.end();
  };
  child.on("error", lost);
  input.on("error", lost);
  lines.on("error", lost);
  const closed = new Promise<void>(resolve => child.once("close", code => {
    lost(new Error(`Cairn worker exited (${code}). Cannot replay session.`));
    resolve();
  }));
  return {
    mode, sessionId,
    write(line: string) {
      if (failure) throw failure;
      if (!input.writable) throw new Error("Cairn worker lost. Cannot replay session.");
      input.write(line + "\n");
    },
    async read() {
      const line = await reader.next();
      if (line.done) throw failure ?? new Error("Cairn worker lost. Cannot replay session.");
      return JSON.parse(line.value) as Done | { event: "text"; text: string } | { event: "error"; reason: string };
    },
    stop(cancel: boolean) {
      if (input.writable) input.end(cancel ? '{"cancel":true}\n' : "");
      return closed;
    },
  };
}

// One instance per independent transcript. Only Python owns the lease and ledger.
export function managedCairn(workerPath = worker) {
  let child: ReturnType<typeof start> | undefined;
  let active: Promise<void> | undefined;
  let closed = false;
  const rawArgs: RawArguments = new Map();
  let effort: "off" | "low" | undefined;
  const idle = async () => { await active; };
  const cancel = () => {
    closed = true;
    void child?.stop(true);
  };
  const stream: StreamFunction<Api, SimpleStreamOptions> = (model, context, options = {}) => {
    const events = createAssistantMessageEventStream();
    const partial: AssistantMessage = {
      role: "assistant", content: [], api: model.api, provider: model.provider, model: model.id,
      timestamp: Date.now(), stopReason: "pending",
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    };
    const fail = (error: unknown, aborted = false) => {
      partial.stopReason = aborted ? "aborted" : "error";
      partial.errorMessage = error instanceof Error ? error.message : String(error);
      events.push({ type: "error", reason: partial.stopReason, error: partial });
    };
    if (active || closed) {
      fail(new Error(active ? "Cairn session busy." : "Cairn session closed. Cannot replay session."));
      events.end();
      return events;
    }
    const { signal, sessionId } = options;
    async function run() {
      let pending = false;
      try {
        signal?.throwIfAborted();
        const mode = modes.get(model.id);
        const env = { ...process.env, ...options.env };
        const level = options.reasoning ?? "off";
        if ((level !== "off" && level !== "low") || (effort && level !== effort) ||
            (env.CAIRN_EFFORT !== undefined && level !== env.CAIRN_EFFORT)) {
          throw new Error("Unsupported or changed Cairn thinking level.");
        }
        if (!mode || [process.env.CAIRN_ARM, env.CAIRN_ARM].some(arm => arm !== undefined && arm !== mode)) {
          throw new Error("Cairn model missing or mismatched CAIRN_ARM.");
        }
        if (child && (child.mode !== mode || child.sessionId !== sessionId)) {
          throw new Error("Cannot change Cairn mode or session in place.");
        }
        const cap = Math.min(maxTokens, model.maxTokens, options.maxTokens ?? maxTokens);
        if (!Number.isSafeInteger(cap) || cap <= 0) throw new Error("Invalid Cairn token cap.");
        const body = request(context, cap, rawArgs, options.toolChoice === "none", env.CAIRN_PILOT === "guard");
        const payload = (await options.onPayload?.(body, model) ?? body) as typeof body;
        if (!Number.isSafeInteger(payload.max_tokens) || payload.max_tokens < 1 || payload.max_tokens > cap) {
          throw new Error("Invalid Cairn payload token cap.");
        }
        const { system, messages, tools, max_tokens } = payload;
        const low = level === "low";
        if (low && max_tokens <= lowBudget + 1) throw new Error("Insufficient Cairn reasoning budget.");
        const line = JSON.stringify({ system, messages, tools, max_tokens,
          ...(low && { effort: level, reasoning_budget: lowBudget }) });
        signal?.throwIfAborted();
        if (closed) throw new Error("Cairn session closed.");
        child ??= start(workerPath, mode, env, sessionId);
        effort = level;
        child.write(line);
        pending = true;
        events.push({ type: "start", partial });
        const output = response(events, partial, rawArgs, low, max_tokens);
        let first = true;
        while (true) {
          const event = await child.read();
          if (first) await options.onResponse?.({ status: 200, headers: { "content-type": "application/x-ndjson" } }, model);
          first = false;
          await options.onProviderStreamEvent?.(event, model);
          if (closed) throw new Error("Cairn request cancelled.");
          if (event.event === "text") output.append(event.text);
          else if (event.event === "done") {
            output.finish(event);
            return;
          } else if (event.event === "error") throw new Error(event.reason);
          else throw new Error("Unknown Cairn event.");
        }
      } catch (error) {
        if (pending || closed) await child?.stop(true);
        fail(error, signal?.aborted || closed);
      } finally {
        signal?.removeEventListener("abort", cancel);
        active = undefined;
        events.end();
      }
    }
    signal?.addEventListener("abort", cancel, { once: true });
    active = Promise.resolve().then(run);
    return events;
  };
  return {
    stream, idle,
    async close() {
      closed = true;
      await Promise.all([idle(), child?.stop(!!active)]);
    },
  };
}

export default function install(pi: ExtensionAPI) {
  const session = managedCairn();
  pi.registerProvider("cairn", {
    api: "cairn", baseUrl: "stdio://cairn", apiKey: "local", streamSimple: session.stream,
    models: [...modes.keys()].map(id => ({
      id, name: id, input: ["text"], contextWindow: 262144, maxTokens, reasoning: true,
      thinkingLevelMap: { off: "off", minimal: null, low: "low", medium: null, high: null },
      samplingParams: { temperature: 0, seed: 42 },
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    })),
  });
  pi.on("session_shutdown", () => session.close());
}
