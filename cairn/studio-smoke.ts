// GPU qualification only. No Studio connection, pictures, real tools or projects.
import assert from "node:assert/strict";
import { loadCairn } from "../../imagestream/cli/cairn";
import { pinnedModel, studioAgent } from "../../imagestream/cli/pi";
import { imagestreamTool } from "../../imagestream/cli/pi-tool";

if (!process.env.CAIRN_OUT) throw new Error("Provide an empty CAIRN_OUT for this live check.");
const provider = await loadCairn();
const tool = imagestreamTool({
  port: 1, out: "unused", selected: () => ({paths: []}), idle: provider.idle, report() {},
});
const model = pinnedModel("cairn");
const agent = studioAgent(model, provider.stream, {
  ...tool, async execute() { throw new Error("No tool execution in the synthetic chat."); },
});
try {
  for (const prompt of [
    "Remember the test word COBALT. Reply with just OK. No tools.",
    "What was the test word? Return the word alone. No tools.",
  ]) {
    await agent.prompt(prompt);
    const msg = agent.state.messages.at(-1);
    assert(msg?.role === "assistant" && msg.stopReason === "stop", agent.state.errorMessage);
    assert.equal(msg.model, "qwen4-zap");
    const text = msg.content.map(p => p.type === "text" ? p.text : "").join("").trim();
    if (prompt.startsWith("What")) {
      assert(msg.usage.cacheRead > 0);
      assert.equal(text, "COBALT");
    }
  }
  await provider.idle();
  assert(provider.fresh());
  console.log("Verified synthetic is-pi chat, reuse and handoff.");
} finally {
  await provider.close();
}
