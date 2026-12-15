# Cairn build and experiment guide

**15 December · [Harlan reviewer measurements](REVIEWER.md) · [Next cycle · ideas across tasks](RERAMP.md) · [Deployment decision](RESULTS.md) · [Low-thinking Zebench](LOW.md) · [Resume on RTX11](RESUME.md)**

Zebench is paused after 13 of 18 planned pairs. Keep the existing provider
as the default. The Pi and Imagestream text integrations remain opt-in.
See the [repetition investigation](STALLS.md) for the ticket and shell loops
and the [earlier results](INTERIM.md) for the thinking-off baseline.

Cairn lets Qwen4 release finished work from its live Basalt cache and continue from the surviving state. A private process owns one text conversation. It runs the Qwen4 35B A3B NVFP4 pack with INT8 KV and greedy decoding. [Pi](PI.md) and cold Zebench edits support low thinking with 4,096 private tokens inside 16,384 total. The desk and synthetic tickets still use thinking off. No adapter is required.

[Project overview](../README.md) · [CPU tests](../docs/history/methodology.md) · [Windows build](#build-on-windows) · [256K experiment](WORKLOG.md#run-the-256k-experiment) · [Engine changes](engine) · [Memory policy](memory.py)

Run the commands below from the repository root. Start with the [CPU checks](../README.md#start-with-the-cpu-tests) for a model-free checkout. The GPU examples assume the staged Windows environment described below. Keep the synthetic ticket settings separate from the [Pi repository protocol](PAIRS.md).

## Choose a memory target

Use `-Memory low` (8,192), `med` (32,768), `high` (131,072), or `-Target N` for a custom token target. The target is independent of the physical `-Context`, which must be larger. A single large read can exceed the target. An append reserves its full answer allowance and fails if it would overrun the physical window.

For the delayed ticket workload, start with **`-Mode confirm -PinOpen -Backstop`**. The first flag lets Qwen accept proposed cuts, the second keeps unresolved evidence and the third explicitly lets the host release older eligible items. Without `-Backstop`, only FIFO can release anything automatically.

| Mode | Who releases finished work |
|---|---|
| `confirm` | The harness proposes a cut. The model can accept that specific cut by returning `"zap":true`. Only the host chooses which items are eligible. |
| `guided` | The harness estimates the next turn's size and suggests a handle when over target. The model issues the call and can keep evidence or update a note. |
| `model` | The model sees the ledger, budget and note before each synthetic ticket. It chooses the timing and range. |
| `fifo` | The harness drops oldest eligible pairs when a reservation exceeds 112.5% of target or available room. It aims to return to target. |
| `off` | Nothing is dropped. This is the control. |

In guided and confirm modes the suggested cut leaves about two thirds of the budget, giving the model space for more turns. In confirm mode an answer such as `{"answer":"381597","zap":true}` accepts only the current offer. If no cut was made and the live cache exceeds 125% of the target after generation, `-Backstop` permits the host to drop the oldest eligible pairs toward the same two-thirds goal. Each such edit is recorded separately as `host_cut`. Protected history, a large new request or a missed call can still exhaust the physical window.

In guided and model modes the ticket workload accepts a private `zap` object in the JSON answer. Any of these calls is valid if the referenced blocks are eligible.

```json
{"answer":"381597","zap":{"through":"b000016","keep":["b000013"],"note":"Resume HOLD 11 using the original receipt."}}
```

```json
{"answer":"381597","zap":{"block_ids":["b000011","b000016"]}}
```

```json
{"answer":"381597","zap":{"note":"HOLD 11 has code 381597."}}
```

The latest note replaces the previous note and is limited to 1,200 characters. The harness keeps system instructions, ordinary user exchanges and the newest exchange protected. Only a caller that marks an exchange `ticket=True` authorizes its later removal. A whole exchange always includes the answer. Handles increase monotonically. A stale ID, duplicate ID or malformed call rejects the entire edit.

## Build on Windows

Use x64 Developer PowerShell 7.4+, MSVC 14.44, CUDA 13.5, CMake 4.1 and Ninja. The build targets Blackwell sm_120. From the Zap checkout, point `-Basalt` to any Git checkout that contains [ac31618](https://github.com/jesdga95/basalt/commit/ac31618ac8fc29d6203b51125f968e45a4c79173). On the benchmark machine the source and toolkit are already staged.

```powershell
$frontier = 'C:\opt\local-llm\bench\qwen4-frontier-20261212'
$runtime = "$HOME\dev\basalt-cairn"
# For a new build, choose a fresh output directory.
.\cairn\build.ps1 -Basalt "$frontier\main" -Cuda "$frontier\cuda" -Output $runtime
```

[prepare.py](prepare.py) exports the pinned commit, checks the integration points and inserts the files from this fork. The original source, installed Preview binary, Pi registration and Studio settings stay untouched. Keep Basalt's MIT license and third-party notices with any distributed build. CPU tests run without loading weights.

```powershell
python -B cairn/test_cairn.py
& "$runtime\build\test_pages.exe"
```

## Run on RTX11

[run.ps1](run.ps1) uses the sibling Imagestream checkout's Local PC lease and managed handoff. It can unload idle managed models. It needs the staged Basalt pack, Python environment and CUDA DLLs under `C:\opt\local-llm`. Override `-Root`, `-Imagestream` or `-Zebench` for other locations. Each invocation verifies the CUDA movers and starts a fresh engine under the same lease. Use a new directory per run. Keep logs, prompts and candidate answers outside the repository.

```powershell
$out = 'C:\opt\local-llm\bench\cairn-' + (Get-Date -Format yyyyMMdd-HHmmss)
.\cairn\run.ps1 -Runtime $runtime -OutDir "$out-smoke" -Smoke
.\cairn\run.ps1 -Runtime $runtime -OutDir "$out-guided" -Mode guided -Memory low -Context 65536 -Tickets 48 -Lines 58
python -B cairn/report.py "$out-smoke" "$out-guided"
```

The smoke checks arbitrary middle and scattered cuts, stale requests, partial pages, a one-token capped answer, protected and moved evidence, exact prefix reuse and fresh reads. The ticket run uses only synthetic text. Each group of four tickets asks for a code, two other codes and the first code again. It reports per-turn reads, live size, retirement, exact matches and rejection counts. This short-delay test cannot establish indefinite recall.

For a harder probe use `-Delay 11 -Tickets 72 -Lines 58`. The source can leave the live cache before the question. Repeat with `-PinOpen` to hold each unresolved ticket until the matching RESUME has generated its answer. The host knows which workflow item is open. It preserves the original exchange without copying its answer into the new question. Each probe reports whether that original was still available at generation time.

```powershell
.\cairn\run.ps1 -Runtime $runtime -OutDir "$out-distance" -Mode guided -Context 32768 -Tickets 128 -Lines 58
foreach ($mode in 'guided','confirm') {
    foreach ($pin in $false,$true) {
        .\cairn\run.ps1 -Runtime $runtime -OutDir "$out-$mode-$pin" -Mode $mode -Memory low -Context 32768 -Tickets 72 -Lines 58 -Delay 11 -PinOpen:$pin
    }
}
.\cairn\run.ps1 -Runtime $runtime -OutDir "$out-guard" -Mode confirm -Memory low -Context 32768 -Tickets 72 -Lines 58 -Delay 11 -PinOpen -Backstop
.\cairn\run.ps1 -Runtime $runtime -OutDir "$out-med" -Mode confirm -Memory med -Context 262144 -Tickets 252 -Lines 58 -Delay 35 -PinOpen -Backstop
python -B cairn/report.py "$out-guard" "$out-med"
# Optional with Matplotlib
python -B cairn/plot.py "$out-guard" "$out-med" "$out-live.png"
```

### Adapting the ledger to a task

The host supplies lifecycle information. A `Session.ask` call is protected unless the host explicitly sets `ticket=True`. A file excerpt, search result or test log and its reply can form such a pair. Call `ledger.pin_latest()` immediately after any pair that another step will need. Keep its returned handle with the outstanding task. Call `ledger.unpin(handle)` only when that dependency is resolved. Unpinning makes the exchange eligible for a later edit. It does not erase it. Never let model output set the protection flags. The example workload in [trial.py](trial.py) knows exactly when each HOLD resolves.

The historical usage check reads only the isolated benchmark fixture and reports aggregate counts. Never point it at personal Pi sessions.

```powershell
python -B cairn/pressure.py C:\opt\local-llm\bench\qwen4-overnight-20261213\pi-fixture\sessions
```

## Compare the coding workload

The [coding adapter](coding.py) sends the eight public S and M questions from the local zebench checkout at `8f429ff3b3b94f5768218671e48ade5983b59ede` in order in one conversation. Both arms reserve 4,096 output tokens per answer. The code-only answer contract rules out inline Zap calls, so the treatment uses FIFO. The harness marks each completed benchmark exchange as eligible for release. These scores are separate from the single-shot gate and the Pi repository suite.

```powershell
Push-Location ../zebench
try {
    python -B -m zebench validate --track bounded --tier S --tier M --report "$out-validate.json"
    if ($LASTEXITCODE) { throw 'Invalid controls' }
} finally { Pop-Location }
foreach ($mode in 'off','fifo') {
    .\cairn\run.ps1 -Runtime $runtime -OutDir "$out-edits-$mode" -Coding -Mode $mode -Context 65536 -Memory low
}
# The offline grader runs candidate code. Use an isolated benchmark environment.
foreach ($mode in 'off','fifo') {
    python -B cairn/coding.py "$out-edits-$mode" > "$out-edits-$mode/grades.json"
}
python -B cairn/report.py "$out-edits-off" "$out-edits-fifo"
```

Only the offline grader uses the [Imagestream checker](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/research/qwen4_edits.py). It sees no live project inputs. Keep the hidden tests and reference answers out of the model's context.

## What survives a release

- The private `CAIRN` handshake disables ordinary generation commands in that process. Each `APPEND` or `ZAP` names the last revision and committed length. Basalt appends only the new IDs. Both ends check the reused length. The last generated pick is pending and is supplied once with the next turn.
- The official pack tokenizer and Qwen4 encoder separate data from control tokens. Newline padding after the turn delimiter aligns exchange boundaries to four-token pages. An edit preserves both ends, including the partial index block and recent convolution inputs. Tail rewinds are rejected.
- At an idle boundary the engine settles outstanding writes and validates all ten attention layers. The CUDA pass moves surviving rows in dependency order, including grouped strides. It preserves values, their scales and the nonrotary parts of keys bit for bit. It rotates the first 64 key dimensions by `R(new) × inverse(R(old))` and requantizes that group. The pooled sparse-index key moves at the block's first position. The spare row and last completed position are restored.
- The 30 recurrent layers keep their final state, including residual influence from released tokens. The PLE history still ends on the same tokens. This operation cannot securely erase information. Repeated re-quantization may affect accuracy.
- A successful edit replaces the ID ledger, clears stale checkpoints, invalidates reusable parked data and asks the elastic allocator to return excess pages. A small edit can release tokens without changing mapped bytes. Any failed device write ends the process.

This is an experimental engine and harness. There is no disk recovery, shared prefix service, vision, streaming KV or draft history repair on this path. An ordinary Basalt launch never enters the private protocol. Keep DFlash2 disabled for edits until a verifier comparison covers its tap history, ring and pending proposals.

## Agent sessions

The [Pi extension](PI.md) and Imagestream's optional `is-pi --llm cairn` use the same text worker. [Paired repositories](PAIRS.md) and the [continuous Git and SQLite desk](DESK.md) have separate results and gates. A cold [bounded run](bounded.py) measures independent single-shot edits without tools or context retirement.

Run the following checks after the operator has released the GPU. Use a fresh external output directory. Each engine runs alone under the managed Local PC handoff. The deadline check deliberately stalls delivery of an actual response until aw stops Pi after 600 seconds.

```powershell
$py = 'C:\opt\local-llm\bench\qwen4-basalt-v0.7.1\serve-venv\Scripts\python.exe'
& $py -B cairn/gate.py "$out/gate"
& $py -B cairn/qualify.py "$out/live" cancel smoke timeout
```

For the desk run both modes on 12 jobs first. Verify both traces before repeating on 120, then 660. Start with `$jobs = 12`.

```powershell
foreach ($mode in 'off','confirm') {
    & $py -B cairn/worker.py --mode $mode --out "$out/desk-$jobs-$mode" --desk $jobs
    if ($LASTEXITCODE) { throw "Inspect $mode" }
}
python -B cairn/desk_verify.py "$out/desk-$jobs-off/desk" "$out/desk-$jobs-confirm/desk"
```

For three cold, no-tools trials, validate both controls for all ten bounded tasks from the zebench checkout. Use `python -B -m zebench validate --track bounded --tier S --tier M --tier H --report "$out/bounded-controls.json"`. Then run `python -B cairn/bounded.py "$out/bounded" --controls "$out/bounded-controls.json"` from Zap. Use the same Python with Polars for both commands and put the staged llama.cpp runtime on PATH. The Basalt server environment on RTX11 lacks Polars. Each trial starts a fresh process for every question, uses the standard prompt, and adds the two hard tasks only after at least two of four medium passes. The saved hosted comparisons can use agent tools. A single cold question has no previous history to edit.

For one low-thinking pass, add `--effort low --repeats 1` and use a fresh output directory. Regrade it with `python -B cairn/bounded_verify.py "$out/bounded" --controls "$out/bounded-controls.json"` in the same isolated benchmark environment. The default off run reserves 8,192 tokens. Compare the two budgets descriptively.

The [historical design notes](../docs/history/README.md) explain the ideas behind Cairn. The [porting checklist](../docs/history/methodology.md#porting-checklist) maps the original invariants to the Qwen4 implementation and tests.
