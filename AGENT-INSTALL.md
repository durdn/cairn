# Install Zap for an agent

**Install Zap beside oMLX in a dedicated environment.** The launcher imports a pinned oMLX wheel, runs its own single-worker server and owns the mutable cache. Installing a model alias in an ordinary OpenAI-compatible server cannot provide this access. You can validate the whole path before changing DSH.

[Setup](#1-prepare-the-host) · [Tests](#3-prove-that-it-works) · [DSH](#4-add-the-dsh-picker-if-requested) · [API](#5-connect-another-client) · [Recovery](#6-diagnose-a-failed-turn) · [Other engines](#porting-to-another-engine)

## 1. Prepare the host

**Keep running work safe.** Check free memory and disk, locate the intended DSH profile and ask the owner before interrupting active agents. Use a stable checkout path. Run commands from the repository root in the same shell.

```sh
uname -sm
sw_vers -productVersion
command -v git curl uv
df -h "$HOME"
sysctl -n hw.memsize
lsof -nP -iTCP:18265 -iTCP:18269 -sTCP:LISTEN
```

- Use native `Darwin arm64` on macOS 15 or later. Rosetta and Linux cannot run this wheel. The offline [recording verifier](zap/study/endurance/verify.py) also works without Metal.
- The target and bundled DSpark weights occupy about 20.2 GB. Leave headroom for temporary files, the Python environment, Metal buffers, KV and checkpoints. Long sessions can require substantially more memory than a short probe.
- An ordinary local server on 18265 can coexist while unloaded. The runner checks its health and refuses to load a second resident Inkling there. The research runner also refuses to compete with the DSH worker on 18269. Inspect other model processes yourself.
- Use the current account, no sudo. Keep user requests, bearer capabilities, traces, checkpoints, weight caches and DSH profiles out of Git. A checkpoint can contain information from private tools.
- If you have an existing installation, record its paths and back up the profile and session directory with writers stopped before changing anything. Use a fresh runtime for a different build. Avoid replacing the environment of a live service.

## 2. Install the exact engine and model

**Pick one setup path.** A normal install downloads the [oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) and [Inkling snapshot](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337). The local option still installs the engine and dependencies. It symlinks the existing model read-only in use.

```sh
git clone https://github.com/tkellogg/zap.git
cd zap
export INKLING_RUNTIME="$HOME/Library/Application Support/Zap"
bash scripts/install.sh
```

For an exact existing snapshot, replace the final command above with the following.

```sh
bash scripts/install.sh --model "/absolute/path/to/Inkling-2-Mini"
```

The installer accepts an empty directory or one it previously marked. Paths must be absolute. Keep the same `INKLING_RUNTIME` in the environment that launches DSH, or use the default. A custom path should be private and writable. The base model must remain available. Never place it inside a temporary build directory.

### What the installer changes

1. [install.sh](scripts/install.sh) creates `current/` with uv and CPython 3.12.15. It checks the SHA-256 of the macOS cp312 wheel before install. The wheel declares its MLX Git dependencies. [constraints.txt](scripts/constraints.txt) pins the resolved package versions.
2. [setup_runtime.py](scripts/setup_runtime.py) checks versions, links `candidates/v0.8.6rc1/site` to the new site-packages and verifies the exact stock draft loader. It enables `drafter.context_copy` for Inkling targets in `omlx/speculative/dflash/__init__.py`. It checks the resulting hash and records `receipt.json`. This tiny change matches the measured draft configuration. The deletion algorithm lives in Zap's own modules.
3. The installer verifies the repository adapters and 12 publisher files, including both weight files, tokenizer, template and model config. [runtime.json](scripts/runtime.json) lists the expected hashes. A converted or requantized snapshot is a different build. Never bypass a mismatch by copying or editing a receipt.
4. [performance.sh](zap/study/performance.sh) puts the candidate site and checkout on `PYTHONPATH`, selects the private interpreter and disables online model loading at runtime. [launch.sh](zap/launch.sh) starts [zap.service](zap/service.py). There is no need to restart the ordinary oMLX application.

| Component | Required by this build |
| --- | --- |
| oMLX | `0.8.6rc1` at `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7` |
| MLX and MLX LM | `0.32.5` and `0.32.3.dev8+g0d4d3d04f` |
| MLX VLM and Transformers | `0.8.1` and `5.25.1` |
| Inkling | `thinkingmachines/Inkling-2-Mini` at `1fb4134b9a74f9681054f4ef82e4bf1f458a2337` |
| Native layout | `inkling2_loop`, 48 visits, 8 global KV slots, DSpark taps `[5, 23, 41, 48]` |
| DSH web bridge | Tested with `@deepseek-ai/dsh` 0.2.2-rc.5 and Node 26 |

If the model download requires credentials, use the host's existing Hugging Face login or the local snapshot option. Never put a token in a command, URL, report or config file. The adapter [mirror](https://huggingface.co/kelloggt/Inkling-2-Mini-Zap) is optional.

## 3. Prove that it works

**Run the checks sequentially.** Each live check can load the full model. An HTTP health check only proves that the listener started.

```sh
bash zap/study/performance.sh -m unittest discover -s zap/tests
python3 scripts/smoke.py
mkdir -p work
bash zap/study/performance.sh -m zap.benchmark --count 1 --document-tokens 512 \
  --verify-rows --output work/probe.jsonl
tail -1 work/probe.jsonl
```

| Test | Passing signal | Why it matters |
| --- | --- | --- |
| Python tests | 77 pass on the native installation, with no skips | Covers ledger rules, native surgery, retry, restore, training and adapter boundaries. |
| Smoke | The repeated first request returns the same ID. The second process recovers `87341`. | Checks a protected user turn and response continuity. Zero Zap calls here is normal. |
| Benchmark | Retained-row assertions pass, `greedy_oracle_mismatches` and `speculation_missing_runs` are zero. | Checks actual deletion and the draft path against target-only decoding from the same edited state. A wrong answer to the withheld question is a retrieval miss. |
| [12-job trial](README.md#try-the-larger-adapter) | Verify the job count, follow-ups, repeats, `removed` and `limits`. | Exercises model-chosen deletion and evidence retention with the larger adapter. |

For a deeper native check, use `--document-tokens 32768` with a fresh output file and sufficient memory. Keep raw logs local. Run verification with assertions enabled, without `-O` or `PYTHONOPTIMIZE`.

## 4. Add the DSH picker if requested

**Registration changes the web profile.** Start DSH web once so its profile exists, stop it cleanly, then inspect the destination. Default is `~/.dsh/profiles/web/cordis.patch.yml`. For another root set `DSH_HOME` in both the installer and DSH processes. The CLI needs Node and npm for this part.

```sh
profile="${DSH_HOME:-$HOME/.dsh}/profiles/web/cordis.patch.yml"
test -f "$profile"
npm ci --ignore-scripts
npm test
node register-zap-model.mjs
node register-zap-model.mjs
```

Expect a registration followed by “already installed”. [The installer](register-zap-model.mjs) checks the existing YAML, inserts the provider, the web plugin and a compaction guard in each compatible preset. It verifies the parsed result and writes a timestamped `.before-zap-…` backup beside the file before atomic replacement. A conflicting route, plugin path or unfamiliar profile requires inspection. Preserve other providers and any later edits.

Restart **DSH web** and open a **fresh conversation** with **Local Inkling Zap → Inkling 2 Mini Zap**. Verify the model ID `inkling-2-mini:zap`. A new worker starts on `127.0.0.1:18269` on the first request. Idle sessions release RAM after about 30 minutes. The web profile invokes these pieces.

```mermaid
flowchart TB
    H["DSH web · visible transcript"] --> P["web-agent.mjs · select provider"]
    P --> C["web-responses.mjs · cursor and input suffix"]
    C --> S["127.0.0.1:18269 · private Zap worker"]
    S --> N["Native · Inkling and DSpark"]
    S --> M["WorkingMemory · validate private Zap calls"]
    S --> D["Per-chat SQLite checkpoint"]
    S -->|"Public tool calls and answer"| H
    H --> G["web-compaction.mjs · bypass automatic compaction for Zap only"]
```

The bridge uses a local Responses subset for conversation turns, even though the provider advertises a completions-compatible route. Auxiliary requests such as title generation have a separate path. A one-hour route timeout covers buffered generation. Public tools remain the client's responsibility. The web launcher uses the small `memory-head.npz` plus the optional dispatch adviser. Do not pass `mixed.e10.npz` to `--memory-head`. It requires [a different hook and task policy](zap/study/endurance/README.md).

## 5. Connect another client

**Start a separate private listener and save its cursor after each answer.** Stop the DSH worker first. Use a fresh run directory on every launch and retain the same checkpoint directory. In one terminal run the following.

```sh
export INKLING_RUNTIME="${INKLING_RUNTIME:-$HOME/Library/Application Support/Zap}"
mkdir -p "$INKLING_RUNTIME/state"
bash zap/launch.sh --web-sessions --port 18266 --context-limit 180224 \
  --run-dir "$INKLING_RUNTIME/state/run-$(uuidgen)" \
  --checkpoint-dir "$INKLING_RUNTIME/state/api-sessions" \
  --memory-head zap/study/results/autonomy/memory-head.npz
```

For a complete Python client that starts its own test workers, see [scripts/smoke.py](scripts/smoke.py). The server binds to loopback. The newly created run directory holds `capability`. Read it locally and send it as `Authorization: Bearer <value>`. Keep it out of logs and shell history. A new worker generates a new capability. Never expose the listener through a reverse proxy.

- Use authenticated `GET /v1/models` to check the model ID. For chat operations add a stable, unique `X-Inkling-Chat` header per conversation. This identity stays constant across process restarts. Use a fresh `Idempotency-Key` for each new turn.
- Send `POST /v1/responses` as JSON. Supply instructions once. Text and function tools are supported. The route buffers until commit and requires stored, non-streaming turns. Declare tools in the first request and keep their contract stable.
- Save the returned `id` alongside the client's transcript. On continuation send the same chat identity, the latest `previous_response_id` and only new input. For a tool result use `{"type":"function_call_output","call_id":"…","output":"…"}` as an item in `input`.
- If a response is lost, retry the identical latest body with the same idempotency key. A repeated key with a different request conflicts. Serialize turns per conversation. Protect external writes independently with their own deduplication or status lookup.
- Authenticated `GET /v1/zap/session` with the same chat identity reports `response_id`, `checkpoint_revision`, `policy`, `active_tokens`, `retired_tokens`, `model_zap_commits`, `note_updates` and live blocks. Compare these counters before and after a long tool task. A small DSH meter alone proves little.

Example initial body

```json
{"model":"inkling-2-mini:zap","instructions":"target length: low","input":"Remember that the build is named Iris.","max_output_tokens":512}
```

Example continuation body

```json
{"model":"inkling-2-mini:zap","previous_response_id":"resp_REPLACE_WITH_LATEST_ID","input":"What is the build called?"}
```

## 6. Diagnose a failed turn

**Preserve the last committed checkpoint before trying repairs.** Default DSH storage is `$INKLING_RUNTIME/state/zap-sessions`. A SHA-256 of the conversation key names the SQLite file. Restore the complete directory with the writer stopped, including any SQLite journals. Verify the client cursor and model identity before sending another turn.

| Symptom | What to inspect |
| --- | --- |
| 401 | Read the current worker's capability. It changes on restart. |
| 409 | Inspect the error, chat key, cursor, retry key, checkpoint identity, tool contract and context budget. A stale branch must never overwrite a newer response. |
| 410 or missing live memory | Check the chat identity, runtime path and original database. A transcript alone cannot recreate latent rows. If recovery is impossible, explain the loss and start a fresh conversation explicitly. |
| First turn stalls or fails | Check free memory, the resident 18265 engine, the worker log, permissions and disk capacity. Model loading and first-time weight hashing are lazy. |
| Hash or layout mismatch | Compare the active import path, model hashes and loader with `scripts/runtime.json`. Rebuild in a new directory with the exact versions. Keep the old checkpoint and environment together. |
| History grows indefinitely | Compare live token count with protected turns, recent Zap commits and large pending results. Split large reads. Preserve original user protections. |
| Agent keeps repeating a tool | Inspect the latest progress note and repeat counters. Confirm it knows the next action and where the verified evidence lives. A reminder cannot guarantee progress. |

**To remove the bridge**, stop DSH web, save the current profile and compare it to the timestamped backup. Restore that backup only if it contains all unrelated edits. Otherwise remove the `local-inkling-zap` provider, `inkling-zap-web` plugin and `inkling-zap-compaction` guard entries selectively. Restart DSH web. Archive the private session directory before retiring a runtime. A symlinked publisher snapshot may also be used by other software.

## Porting to another engine

**The first question is whether you can change the actual live state between steps.** An API limited to submitting a string, shortening a prompt or deleting a prefix cannot implement arbitrary latent deletion by itself. Start with a single private sequence, greedy target-only generation and a small middle deletion.

```mermaid
flowchart TD
    A{"Can the engine edit a private live cache?"} -->|"No"| B["Add an in-process backend hook"]
    A -->|"Yes"| C{"Can every state type be accounted for?"}
    C -->|"No"| D["Reject unsupported layouts"]
    C -->|"Yes"| E["Prove a middle deletion and a tail deletion"]
    E --> F["Verify the next position, masks and target logits"]
    F --> G["Restore speculative decoding and compare"]
    G --> H["Test disk recovery and real tool sequences"]
```

| Inspect | Required experiment or invariant |
| --- | --- |
| Ownership and scheduler | Pause at a committed token boundary. Isolate one sequence. Copy shared pages before changing them. Invalidate prefix-cache reuse for edited state. A clean replay with identical token IDs may have different KV. |
| Blocks and tokenizer | Map rendered token spans through chat templates, hidden reasoning and tool delimiters. Keep immutable handles separate from shifting offsets. Test multiple IDs, overlapping ranges, a kept pair, stale IDs and a pending call. |
| Positions | Determine whether keys are stored before or after rotary encoding, whether relative bias or absolute positions are used, and how masks derive their offsets. Choose preserved positions or dense positions explicitly. With post-RoPE keys and dense renumbering, derive and test the position correction for that model. Blind gathering can give the wrong phase. |
| Global and paged KV | Gather survivors in order across every layer, visit and head. Handle partial pages, quantization metadata and allocator ownership. Verify payload equality where the representation allows it, and check that old backing storage is actually released. |
| Hybrid state | Inspect local windows, sinks, convolutions, recurrent summaries and state-space layers separately. Recover only available rows. Reset, restore or reject affected auxiliary state explicitly. A recurrent summary may have no exact inverse. |
| Decode boundary | Identify whether the last token is pending or cached. Invalidate stale logits and outstanding proposals. Advance from a fresh anchor or new input exactly once. Count replayed target tokens. |
| Draft model | Start without speculation. Then rebuild or discard the draft's ring, projected features, positions and pending history. Compare greedy tokens with a target-only clone of the same edited state. Clean text replay is a separate control. |
| Persistence | Commit tensors, token IDs, ledger, note, tools and response receipt together. Bind to model, adapter, tokenizer and format versions. Crash before commit, after commit and before client acknowledgement. Test corruption and stale retry handling. |
| Learned behavior | Locate equivalent residual states and message boundaries. Re-measure token IDs, widths, layer reuse and current-request boundaries. Train a new readout for a different model. Measure task errors, missing evidence, repeated actions and memory trend together. |

Follow [ledger.py](zap/ledger.py) for block planning, [session.py](zap/session.py) for lifecycle, [native.py](zap/native.py) and [surgery.py](zap/surgery.py) for engine operations, [native_checkpoint.py](zap/native_checkpoint.py) for tensor serialization and [checkpoint.py](zap/checkpoint.py) for durability. The portable contract is selective memory plus a verified continuation. Inkling's eight global caches, three passes and learned weights are specific to this port.
