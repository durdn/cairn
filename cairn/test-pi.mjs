// node cairn/test-pi.mjs  (Node 25, built sibling Pi 1.9, no inference)
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { Agent } from "../../pi/packages/agent/dist/agent.js";
import install, { managedCairn } from "./pi-cairn.ts";

const here = import.meta.dirname;
const fake = join(here, "test-pi-worker.py");
const lookup = {
  name: "lookup", description: "Look up a key",
  parameters: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
};
let config, shutdown;
install({
  registerProvider(name, value) { assert.equal(name, "cairn"); config = value; },
  on(name, handler) { assert.equal(name, "session_shutdown"); shutdown = handler; },
});
const [off, zap] = config.models.map(m => ({ ...m, provider: "cairn", api: config.api, baseUrl: config.baseUrl }));
const user = content => ({ role: "user", content, timestamp: 1 });
const prompt = content => ({ messages: [user(content)] });

function directory(t) {
  const dir = mkdtempSync(join(here, "test-pi-"));
  t.after(() => {
    assert.equal(dirname(resolve(dir)), here);
    rmSync(dir, { recursive: true, force: true });
  });
  return dir;
}

function fixture(t, arm = "off") {
  const session = managedCairn(fake);
  t.after(session.close);
  const dir = directory(t);
  const options = { env: { CAIRN_OUT: dir, CAIRN_ARM: arm } };
  const trace = () => readFileSync(join(dir, "trace"), "utf8").trim().split(/\r?\n/);
  const send = command => session.stream(off, prompt(command), options);
  return { ...session, options, trace, send, dir };
}

test("isolated installed Pi CLI discovers both models offline", t => {
  const dir = directory(t);
  const cli = join(dirname(process.execPath), "bin/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js");
  const pi = spawnSync(process.execPath, [
    cli, "--offline", "--no-session", "-ne", "--no-mcp", "-ns", "-np", "--no-themes", "-nc",
    "-e", join(here, "pi-cairn.ts"), "--list-models", "cairn",
  ], {
    windowsHide: true, cwd: dir, encoding: "utf8", timeout: 30000,
    env: { ...process.env, PI_CODING_AGENT_DIR: dir, PI_OFFLINE: "1", NO_COLOR: "1" },
  });
  assert.equal(pi.status, 0, String(pi.error ?? pi.stderr));
  assert.match(pi.stdout, /cairn\s+qwen4-off/);
  assert.match(pi.stdout, /cairn\s+qwen4-zap/);
  t.diagnostic(pi.stdout.trim());
});

test("registration and shutdown are lazy", async () => {
  assert.deepEqual(config.models.map(m => m.id), ["qwen4-off", "qwen4-zap"]);
  for (const model of config.models) {
    assert.equal(model.contextWindow, 262144);
    assert.equal(model.maxTokens, 16384);
    assert.equal(model.reasoning, true);
    assert.equal(model.thinkingLevelMap.low, "low");
    assert.equal(model.thinkingLevelMap.high, null);
    assert.deepEqual(model.input, ["text"]);
    assert.deepEqual(model.samplingParams, { temperature: 0, seed: 42 });
  }
  await shutdown({ reason: "quit" });
});

test("low effort is pinned and accounts for private tokens within output", async t => {
  const { stream, options, trace, send } = fixture(t);
  const low = { ...options, reasoning: "low" };
  assert.match((await stream(off, prompt("x"), { ...low, maxTokens: 4096 }).result()).errorMessage, /budget/);
  const answer = await stream(off, prompt("x"), low).result();
  assert.equal(answer.usage.reasoning, 2);
  assert.equal(answer.usage.output, 5);
  assert.equal(answer.usage.totalTokens, 36);
  assert.equal(JSON.parse(trace()[0]).reasoning_budget, 4096);
  assert.match((await send("x").result()).errorMessage, /thinking level/);
  assert.match((await stream(off, prompt("missing"), low).result()).errorMessage, /reasoning receipt/);
});

test("one confirm worker, transcript replay, observed deltas, reversed results and exact arguments", async t => {
  const { stream, close, options, trace } = fixture(t, "confirm");
  const messages = [
    { role: "system", content: "base", toolsAdded: [lookup], sections: { one: "old" }, timestamp: 0 },
    { role: "system", content: "", sections: { one: "new" }, timestamp: 1 },
    user([{ type: "text", text: "calls" }]),
  ];
  const seen = [];
  const result = stream(zap, { messages }, {
    ...options, maxTokens: 20000,
    onPayload(body) { seen.push(body.max_tokens); return { ...body, max_tokens: 100 }; },
    onResponse(r) { seen.push(r.status); },
    onProviderStreamEvent(event) { seen.push(event.event); },
  });
  const events = await Array.fromAsync(result);
  assert.deepEqual(seen, [16384, 200, "text", "text", "done"]);
  assert.deepEqual(events.map(e => e.type), ["start", "text_start", "text_delta", "text_delta", "text_delta",
    "text_end", ...Array(2).fill(["toolcall_start", "toolcall_delta", "toolcall_end"]).flat(), "done"]);
  assert.equal(events.filter(e => e.type === "text_delta").map(e => e.delta).join(""), "hé🧪!");
  const assistant = await result.result();
  assert.equal(assistant.stopReason, "toolUse");
  assert.deepEqual(assistant.usage, { input: 19, output: 5, cacheRead: 12, cacheWrite: 0, totalTokens: 36,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });
  messages.push(structuredClone(assistant));
  for (const key of ["β", "α"]) {
    messages.push({ role: "toolResult", toolCallId: "id|" + key, toolName: "lookup",
      content: [{ type: "text", text: key }, { type: "text", text: "line" }], details: { omit: true } });
  }
  const reply = await stream(zap, { messages }, options).result();
  assert.deepEqual(reply.content, [{ type: "text", text: "ok" }]);
  await close();
  const [first, second, end] = trace();
  assert.equal(end, "eof");
  assert.deepEqual(JSON.parse(first), {
    system: "base\n\nnew", messages: [{ role: "user", content: "calls" }],
    tools: [{ type: "function", function: lookup }], max_tokens: 100,
  });
  assert.deepEqual(JSON.parse(second).messages, [
    { role: "user", content: "calls" },
    { role: "assistant", content: "hé🧪!", tool_calls: ["α", "β"].map(key => ({
      id: "id|" + key, type: "function", function: { name: "lookup", arguments: '{ "key": "' + key + '" }' },
    })) },
    ...["β", "α"].map(key => ({ role: "tool", tool_call_id: "id|" + key, content: key + "\nline" })),
  ]);
});

test("guard receives exact text blocks and the error bit without tool details", async t => {
  const { stream, options, trace, close } = fixture(t, "confirm");
  const content = [{ type: "text", text: "same" }, { type: "text", text: "output" }];
  const result = { role: "toolResult", toolCallId: "id", toolName: "lookup", isError: true,
    content, details: { omit: true } };
  await stream(zap, { messages: [result] }, {
    reasoning: "low", env: { ...options.env, CAIRN_PILOT: "guard" },
  }).result();
  await close();
  assert.deepEqual(JSON.parse(trace()[0]).messages, [
    { role: "tool", tool_call_id: "id", content: "same\noutput", observation: [true, content] },
  ]);
});

test("isolated Pi Agent executes both tools once and completes the next turn", async t => {
  const { stream, options, idle } = fixture(t);
  const calls = [];
  const agent = new Agent({
    initialState: { model: off, systemPrompt: "synthetic", thinkingLevel: "off", tools: [{
      ...lookup, label: "Lookup", async execute(id, args) {
        calls.push([id, args.key]);
        return { content: [{ type: "text", text: args.key }], details: {} };
      },
    }] },
    streamFn: (model, context, opts) => stream(model, context, { ...opts, ...options }),
    toolExecution: "sequential",
  });
  await agent.prompt("calls");
  await idle();
  assert.deepEqual(calls, [["id|α", "α"], ["id|β", "β"]]);
  assert.equal(agent.state.messages.at(-1).stopReason, "stop");
});

test("mismatch, unsupported input and pre-abort never start the worker", async t => {
  const { stream, options, dir } = fixture(t);
  assert.match((await stream(zap, prompt("x"), options).result()).errorMessage, /CAIRN_ARM/);
  assert.match((await stream(off, prompt([{ type: "image" }]), options).result()).errorMessage, /text only/);
  assert.equal((await stream(off, prompt("x"), { ...options, signal: AbortSignal.abort() }).result()).stopReason, "aborted");
  assert.ok(!existsSync(join(dir, "trace")));
});

for (const action of ["abort", "close"]) {
  test(action + " cancels an active turn and waits for worker shutdown", async t => {
    const { stream, idle, close, send, trace, options } = fixture(t);
    const controller = new AbortController();
    const result = stream(off, prompt("wait"), { ...options, signal: controller.signal });
    const waiting = idle();
    for await (const event of result) {
      if (event.type !== "text_delta") continue;
      assert.match((await send("x").result()).errorMessage, /busy/);
      if (action === "abort") controller.abort();
      else await close();
    }
    await waiting;
    assert.equal((await result.result()).stopReason, "aborted");
    assert.equal(trace().at(-1), "cancel");
    assert.match((await send("x").result()).errorMessage, /closed/);
  });
}

test("worker reports empty length responses", async t => {
  const { send } = fixture(t);
  const msg = await send("limit").result();
  assert.equal(msg.stopReason, "length");
  assert.deepEqual(msg.content, []);
});

test("done-only text and a pinned session", async t => {
  const { stream, send, options, trace } = fixture(t);
  const events = await Array.fromAsync(send("unstreamed"));
  assert.deepEqual(events.filter(e => e.type === "text_delta").map(e => e.delta), ["only on done"]);
  const other = await stream(off, prompt("new"), { ...options, sessionId: "other" }).result();
  assert.match(other.errorMessage, /session/);
  assert.equal(trace().length, 1);
});

test("a malformed second call exposes neither call", async t => {
  const { send } = fixture(t);
  const events = await Array.fromAsync(send("broken batch"));
  assert.equal(events.at(-1).type, "error");
  assert.equal(events.some(e => e.type.startsWith("toolcall")), false);
  assert.equal(events.at(-1).error.content.some(block => block.type === "toolCall"), false);
});

for (const command of ["exit", "bad", "fail"]) {
  test("no replay after worker " + command, async t => {
    const { send, trace } = fixture(t);
    const result = await send(command).result();
    assert.equal(result.stopReason, "error");
    if (command === "fail") assert.equal(result.errorMessage, "synthetic failure");
    assert.equal((await send("next").result()).stopReason, "error");
    assert.equal(trace().filter(line => line.startsWith("{")).length, 1);
  });
}
