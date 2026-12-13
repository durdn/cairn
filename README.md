# Zap

**Running Qwen4 on Windows?** [Cairn](cairn/README.md) is this fork's experimental Basalt engine and harness. It edits live INT8 KV on a Blackwell GPU. The Inkling instructions and adapters below are for the Mac implementation.

**Zap lets an agent choose which parts of its working memory to release while it keeps working.** It can read a big file, check a detail, leave itself a note and free the file's space. The next step uses the surviving attention cache directly.

[Install](#install) · [Instructions for agents](AGENT-INSTALL.md) · [Trained adapters](https://huggingface.co/kelloggt/Inkling-2-Mini-Zap) · [Training recipe](zap/study/endurance/README.md) · [Results](#how-far-did-it-get)

![Before and after a Zap. The agent releases a build log, keeps a test and saves a note.](docs/zap.svg)

**The most useful habit was knowing when to keep the original.** In a simulated release desk, Inkling completed **660 consecutive jobs** across two process restarts. Its live memory averaged about 5,020 tokens at both ends of the experiment. It answered 186 of 197 surprise questions. Sometimes it kept the right file and still missed the answer.

This is a research implementation for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on [oMLX](https://github.com/jundot/omlx/tree/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7). The experiment gave the agent permission to retire old tickets. Regular chat protects user messages, so it can still fill up. **Unlimited operation on arbitrary tasks is an open question.**

## What does the agent actually do?

**Inkling calls a private tool named `zap`.** Imagine a build failed. You read a huge log, find a useful error and run a focused test. The agent could send this call.

```json
{
  "name": "zap",
  "args": {
    "through": "b0018",
    "keep": ["b0012"],
    "note": "The timeout starts in the retry loop. Test b0012 reproduces it. Next, check the backoff calculation in retry.py."
  }
}
```

This releases eligible blocks through `b0018`, keeping `b0012` and its tool partner. The note replaces the last one and can hold up to 1,200 characters. For scattered blocks, use `{"block_ids":["b0006","b0014"]}`. A note alone works too. A later call can release earlier Zap calls and receipts.

```mermaid
flowchart LR
    A["Read a result"] --> B{"Will I need it again?"}
    B -->|"Only copy"| C["Keep the source"]
    B -->|"Easy to reopen"| D["Save a path and next step"]
    B -->|"Finished"| E["Release the block"]
    D --> E
    C --> F["Continue the task"]
    E --> F
    F --> A
```

This diagram describes a strategy the agent can learn. The runner shows live handles, memory use, recent growth, repeated work and the latest note. **The model decides when and what to release.** The runner enforces the rules. It keeps calls paired with results and protects instructions, ordinary user turns, human answers and unfinished calls. There is no automatic deletion threshold on the web route.

## Why can anything survive deletion?

**A token can carry information about earlier tokens.** During causal attention, a later token can read earlier ones. At deeper layers, its cached keys and values can reflect what it read. Removing a source leaves the already-computed states of surviving tokens in place.

```mermaid
flowchart TB
    subgraph a["While the file is present"]
        direction LR
        A["Task"] --> B["Read file"] --> C["Check a claim"]
        B --> D["Write a note"]
        C --> D
    end
    subgraph b["After Zap"]
        direction LR
        E["Task"] --> F["Check a claim"] --> G["Saved note"] --> H["Next question"]
    end
    A -. "same rows" .-> E
    C -. "same rows" .-> F
    D -. "explicit memory" .-> G
```

A **key** helps attention find a token. A **value** provides information when attention selects it. Keeping those arrays, or **KV**, preserves some of the previous computation. Replaying the surviving text from scratch gives later tokens a different history. Both input and generated tokens can carry context. Generating a useful check can also put the important detail into words.

**Treat that residual influence as unreliable.** In a [paired retrieval experiment](zap/benchmark.py), full context recovered 29 of 30 random codes. After a 2,048-token document was removed, a neutral 200-token passage yielded 0 of 30. Replaying without the document also yielded 0 of 30. Save the value, keep its source or know how to find it again.

### What changes inside oMLX?

**Zap edits a private cache between model steps.** The runner imports oMLX inside its own Python process. It uses Inkling's loader, cache types and speculative verifier. Your normal oMLX server can stay installed.

```mermaid
flowchart TD
    P["Model requests a Zap"] --> V{"Valid IDs, pairs and permissions?"}
    V -->|"No"| X["Reject and preserve live state"]
    V -->|"Yes"| S["Plan the same surviving spans for each cache"]
    S --> G["Global attention<br/>Gather retained K and V rows"]
    S --> L["Local attention<br/>Keep available window rows"]
    S --> C["Convolution<br/>Reset if the tail changed"]
    S --> D["Draft history<br/>Align with the new end or discard"]
    G --> N["Commit the new positions and block ledger"]
    L --> N
    C --> N
    D --> N
    N --> R["Process only the new input"]
```

The implementation checks 48 layer visits and eight global attention caches. It copies retained global rows in order and advances from the shorter length. A local window cannot recover entries it already dropped. The [surgery code](zap/surgery.py) records those gaps. The [native benchmark](zap/benchmark.py) checks retained global rows bit for bit and compares speculative output with target-only decoding from the same edited cache.

## Install

**Use an Apple Silicon Mac running macOS 15 or later with Git, curl and [uv](https://docs.astral.sh/uv/).** The two publisher weight files total about 20.2 GB. Allow extra disk and unified memory for dependencies, cache operations and checkpoints. The default install creates a dedicated environment in `~/Library/Application Support/Zap`. It leaves other oMLX installations alone.

```sh
git clone https://github.com/tkellogg/zap.git
cd zap
bash scripts/install.sh
python3 scripts/smoke.py
```

Already have the exact [publisher snapshot](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337)? Replace the install command with `bash scripts/install.sh --model "/absolute/path/to/Inkling-2-Mini"`. This links the directory and checks its hashes. Keep it in place. To pick another empty runtime folder, export an absolute `INKLING_RUNTIME` before setup and keep it set for every launcher, including DSH.

**The smoke test starts a temporary server twice.** Look for `recovered 87341`. This checks restart and conversation continuity. A short chat may use zero Zaps. For a real deletion and a bitwise cache check, run the following with other Inkling workers idle.

```sh
mkdir -p work
bash zap/study/performance.sh -m zap.benchmark --count 1 \
  --document-tokens 512 --verify-rows --output work/probe.jsonl
tail -1 work/probe.jsonl
```

The [installation guide for agents](AGENT-INSTALL.md) includes pinned dependencies, the standalone API, diagnostics, removal, and the checklist for another inference engine.

### Use it in DeepSeek Harness

**Choose “Local Inkling Zap → Inkling 2 Mini Zap” in a fresh web chat.** The optional bridge was tested against `@deepseek-ai/dsh` 0.2.2-rc.5. Start DSH web once to initialize its profile, then stop the web process before registration. Keep this checkout in a stable location because DSH loads the plugin by absolute path.

```sh
npm ci --ignore-scripts
npm test
node register-zap-model.mjs
```

Restart DSH web with the same environment. The first request launches the private runner on loopback port 18269. The installer backs up the web profile before a change. The plugin bypasses DSH's automatic transcript compaction only on this route. DSH sees ordinary tool calls. The private Zap calls run inside the model server.

| Initial system prompt line | Working memory target |
| --- | ---: |
| `target length: low` | 8,192 tokens |
| `target length: med` (web default) | 32,768 tokens |
| `target length: high` | 131,072 tokens |

These are soft goals. Reasoning effort is a separate setting. The web runner enforces 180,224 live tokens and requests up to 32,768 output tokens per model turn, including reasoning and tool calls. The DSH transcript meter can diverge from live KV use. A huge result or a growing protected history can still exceed the limit.

### Try the larger adapter

**Use the research runner for the 660-job setup.** The checkout already contains both adapters. You can also [download them from Hugging Face](https://huggingface.co/kelloggt/Inkling-2-Mini-Zap). Run this short trial while the DSH Zap worker is stopped.

```sh
mkdir -p work
bash zap/study/performance.sh -m zap.study.endurance.trial \
  --weights zap/study/results/endurance/mixed.e10.npz --out work/demo \
  --days 12 --seed 6280197 --restore 6 --pin --locator --delayed --probe-all
python3 -m zap.study.endurance.verify work/demo
```

Use a fresh output name each time. The verifier checks the resulting jobs against a new local Git repository and SQLite database. For training and the full schedule, see the [endurance guide](zap/study/endurance/README.md).

## Why two adapters?

**The general chat model gets a small nudge. The research adapter can change a much wider range of decisions.** Both work with frozen Inkling weights. They require their own MLX hooks.

| | DSH chat | Endurance experiment |
| --- | --- | --- |
| Weights | [memory-head.npz](zap/study/results/autonomy/memory-head.npz) | [mixed.e10.npz](zap/study/results/endurance/mixed.e10.npz) |
| Reads | Visits 29 and 41 | Visits 5, 17, 29, 41, 47 and final mixture 48 |
| Changes | Score of the `zap` token at a message boundary | Final hidden state before normalization, with 5,216,688 trained parameters |
| Old user requests | Protected | Earlier independent tickets may be retired |
| Source retention | Keep specified block pairs | Also supports one pinned result and a filename reminder |

```mermaid
flowchart LR
    A["Inkling shared core"] --> B["Pass 1 · 17"] --> C["Pass 2 · 29"] --> D["Pass 3 · 41"]
    C --> E["Chat head"]
    D --> E
    E --> F["Adjust Zap score"]
    B --> G["Endurance adapter"]
    C --> G
    D --> G
    H["Visits 5, 47 and final mixture 48"] --> G
    I["Current request · last 80 tokens"] --> G
    J["Memory use relative to target"] --> G
    G --> K["Adjust final representation"]
```

The numbers are zero-based **visits**, since Inkling runs the same core layers three times. The diagram shows two alternative installations. In the experiments, giving the adapter direct attention to the current request mattered more than any single tap. The ablations are in the [offline report](zap/study/results/endurance/report.html).

## How far did it get?

**Across 660 simulated workdays, memory kept rising and falling without a sustained climb.** Each job required a signed regional code, the current route and exactly one submission. Some writes lost their confirmation. Sometimes routing rules changed. The agent had to check what happened before trying again.

![Live tokens by day, from 660 recorded jobs. First hundred average 5,021, last hundred 5,019.](docs/endurance.svg)

| What we checked | Result | What it tells us |
| --- | ---: | --- |
| Correct receipts | 660 / 660 | All jobs finished with zero duplicate submissions. |
| Surprise questions about archived files | 65 / 66 | The agent could reopen the source. |
| Surprise questions about one-time files | 121 / 131 | It needed to preserve evidence four jobs earlier. |
| Tokens released | 919,094 | The final live count was 5,606. |
| Process restarts | 2 | The same work continued after jobs 90 and 600. |

**A telling miss came on day 32.** The agent had pinned the right file from day 28. Asked for its signed East code, it said `UNKNOWN`. The answer was `A1373`. Holding evidence and finding the right line in it are two different skills.

[Open the interactive report locally](zap/study/results/endurance/report.html) after cloning with `open zap/study/results/endurance/report.html`. Click a row to explore an experiment or inspect a particular day. The [recording](zap/study/results/endurance/distance.jsonl), [scores](zap/study/results/endurance/distance.scores.json) and [adapter recipe](zap/study/results/endurance/selected.json) are included. To replay the recorded work without loading a model, use `python3 -m zap.study.endurance.verify distance` with Git installed.

## What survives a restart?

**The private runner saves the live cache, block ledger, note and last response together.** The client saves a response ID. After a restart it sends that ID and only the next input. A stale cursor or incompatible checkpoint fails explicitly.

```mermaid
sequenceDiagram
    participant H as DSH or client
    participant Z as Zap runner
    participant DB as Local checkpoint
    H->>Z: New input and stable chat ID
    Z->>Z: Generate and apply any private Zaps
    Z->>DB: Commit KV, ledger, note and response
    Z-->>H: Answer and response ID
    Note over Z: Process restarts
    H->>Z: Previous response ID and new input
    Z->>DB: Verify identity and restore
    DB-->>Z: Latest committed state
    Z-->>H: Next answer and response ID
```

**A Zap is not secure erasure.** Surviving states can carry information forward. Local checkpoints, transcripts and logs may contain sensitive material. Keep them private. Disk use can still grow even when live memory stays small.

## License

Zap code and included adapter weights are available under [Apache 2.0](LICENSE). Inkling, oMLX, MLX and DSH are separate projects with their own licenses. The installer downloads dependencies and publisher weights separately.
