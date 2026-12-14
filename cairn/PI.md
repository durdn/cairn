# Cairn for Pi

[pi-cairn.ts](pi-cairn.ts) is an opt-in extension for the benchmark. Load it by absolute path with `-e` in an isolated Pi agent directory. Keep the provider in this checkout so it can resolve the sibling `worker.py` and the built Pi 1.9 utilities in `../pi/packages/ai/dist` relative to the Zap root.

| Pi model | Worker mode and optional `CAIRN_ARM` |
|---|---|
| `cairn/qwen4-off` | `off` |
| `cairn/qwen4-zap` | `confirm` |

Both use a 262,144-token context and up to 16,384 total completion tokens. The model suffix selects the memory policy. Either model accepts Pi thinking `off` or `low`. The worker owns greedy decoding, seed 42, the GPU lease, the token ledger and retry decisions. Set `CAIRN_OUT` to a fresh absolute directory per attempt to collect receipts. Pin the level with `CAIRN_EFFORT` for benchmarks. An effort or policy change requires a new session.

From the Zap root, opt in for a new Pi session without changing the saved provider.

```powershell
pi --offline --no-session -e "$PWD/cairn/pi-cairn.ts" --model cairn/qwen4-zap --thinking low
```

In the sibling Imagestream checkout use `.\bin\is-pi.ps1 --llm cairn`. Its chat and lookup calls share one worker. Before a Studio job or independent planning pass the client closes it. The next chat starts fresh. This keeps the GPU available to the renderer. For live qualification on synthetic text alone, run `bun --no-env-file --no-install cairn/studio-smoke.ts` from Zap with a fresh `CAIRN_OUT`. This calls the same host without connecting to Studio.

## Low thinking

The official Qwen4 encoder places the low-effort instruction once and opens a think block for each public reply. Only IDs after the closing control token reach the tool parser and text stream. The one-token release decision always opens with thinking already closed. No reasoning text is logged or sent back to Pi. Reasoning remains in the same live KV exchange until that exchange retires.

The first APPEND is capped at 4,096. If it hits that cap, a second APPEND carries the pending pick once. It also supplies a closing token if reasoning is still open. The close costs one token within the total cap. If Qwen already closed the block, the answer continues directly. Pi counts reasoning as a subset of output. Physical receipts distinguish the carried pick and forced delimiter from model picks. The verifier checks each physical revision and reuse boundary and reconciles them to one public turn. An unclosed reply or a second thinking block stops the session.

## What the repository policy retains

The worker checks the acknowledged prefix by hashing each normalized public message, including call IDs and parsed arguments. It rejects a changed history, missing or duplicate tool results, changed system prompt or changed tool definitions. A text retry returns the cached answer. A repeated tool response is refused so it cannot cause a second write. After worker loss, compaction, cancellation or branching, open a fresh conversation.

Each completed tool group owns its call, all results in original call order and page padding. The newest group, ordinary user and system instructions, standalone answers, write and edit operations, unknown tools and visibly pending or one-time results stay protected. Older read, grep, find, ls and selected shell observation groups can expire. The exact shell and pending markers are in [bridge.py](bridge.py). A read result may still matter later. The host cannot infer all such dependencies.

Above 32,768 tokens, when older observations are available, the worker asks for a private one-token decision on a specific cut toward 21,845. Only Y accepts. Above 40,960 the host may also release eligible history after a decline. This decision never reaches Pi as a tool or a visible reply. The protected set can grow beyond the target and ultimately fill the window. Control logs pressure without asking or cutting.

## Isolated host

Create one `managedCairn()` per transcript. Pass `stream` to the Pi Agent with provider `cairn`, the bare model ID, text input and the limits above. Keep the session ID, system prompt and tool declarations stable. Independent planning prompts, resets and compactions cannot share the same history. The wire supports text and function calls. A planner's `response_format` does not constrain generation.

Each call sends the whole public history. Python verifies it and processes the new suffix. The provider streams text and releases validated tool calls only on completion. `await idle()` waits for the current turn **while keeping the lease**. Use `await close()` in a `finally` block before handing off the GPU. Closing during generation or aborting cancels the worker. After cancellation or worker loss, start a new trial with a new transcript.

## CPU checks

From the Zap root, run `node cairn/test-pi.mjs` with the local Node 25 and Pi installations. It lists models offline in a temporary agent directory, then exercises a synthetic Pi Agent and the transport using [test-pi-worker.py](test-pi-worker.py) in the same Python environment as the real worker. It never loads a model. These checks do not establish engine cache reuse, GPU teardown or benchmark performance.
