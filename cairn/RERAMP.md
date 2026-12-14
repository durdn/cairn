# Cairn re-ramp · Does Zap help Qwen4 finish long agent tasks?

13 December 2026 · [Worklog](WORKLOG.md) · [Engine and controls](README.md) · [Measured results](RESULTS.md)

**14 December update.** [Resume the paused study here](RESUME.md). [Interim results](INTERIM.md) cover 11 verified pairs and the complete desk comparison. The original plan below predates the integrations and the runs.

## Original planning prompt (superseded)

> Resume from `C:\Users\durdn\dev\zap\cairn\RERAMP.md`. Determine whether releasing completed work helps Qwen4 solve more real repository tasks within the same time budget. Check for newer work first. Reuse zebench Track B and Zap's continuous release desk. Build the missing opt-in Pi connection in the Zap fork, verify the tool and cache boundaries, then run the paired study when the operator has released the GPU. Keep plain Pi, Imagestream and the parked frontier run untouched. Report patch wins, regressions, timeouts and the evidence that Zap actually ran.

## What already exists

| Evidence | What it can tell us |
|---|---|
| [Pi repository study](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/research/qwen4-agentic.json) | **Reuse these 27 tasks.** Each starts a clean workspace and a new agent session. The agent explores, edits and tests. Zebench grades the patch on disk. |
| [Zap release desk](../zap/study/endurance/README.md) | **Reuse this continuous workload.** The agent reads files and Git history, writes to SQLite, handles uncertain receipts and answers delayed questions. The archived 660-job run used Inkling. Cairn needs its own driver. |
| [Cairn trials](RESULTS.md) | The 32K target inside a 256K window handled 309,819 fresh tokens and 252/252 synthetic questions with host pins and six fallback cuts. The independent coding stream tied at 3/8. Neither measured a Pi agent solving repositories. |

The old Pi result was **10/27**, including two passing patches at timeout. We saw 12 timeouts. Six sessions exceeded 131,072 input tokens and all six failed. Five timed out and `fxtty-abc231c6` hit the aw output limit. Sol also missed all six. Long history may be a symptom of task difficulty. Run a fresh control and keep previously successful tasks in the comparison.

## First moves

1. Work in `$HOME\dev\zap`. Read the applicable working agreements in Zap, the sibling `imagestream` and `zebench` checkouts. Check branches, worktrees, local changes and any newer benchmark records. Keep engine, policy and experimental integration in Zap.
2. Start from Cairn engine commit `9ac83af`, handoff `00e8aaa`, Imagestream `1142a7b73d80fee4e583431b00164674224d6356` and zebench `8f429ff3b3b94f5768218671e48ade5983b59ede`. The built engine is `$HOME\dev\basalt-cairn\bin\basalt.exe`. Compare its SHA-256 with [results.json](results.json) and record every changed revision.
3. Before GPU use, warn the operator and establish the current window. Use one engine, one slot and the managed Local PC handoff on lease 8791. Keep Windows child processes hidden. Use benchmark-only Pi directories and synthetic or isolated source fixtures. Keep live projects, personal sessions, media and deployed LoRAs out of the study.

These CPU commands are for the next session. They check the original pressure counts, enumerate the frozen tasks and validate the parent and reference controls. Keep the output directory outside every candidate workspace.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$zap = "$HOME\dev\zap"
$zb = "$HOME\dev\zebench"
$night = 'C:\opt\local-llm\bench\qwen4-overnight-20261213'
$out = "C:\opt\local-llm\bench\cairn-agentic-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $out | Out-Null
python -B "$zap\cairn\pressure.py" "$night\pi-fixture\sessions"
Push-Location $zb
try {
    python -B -m zebench list --track agentic --tier S --tier M --tier H
    python -B -m zebench validate --track agentic --tier S --tier M --tier H --report "$out\controls.json"
} finally { Pop-Location }
```

Expect 1,141 historical turns, 27 tasks and 54 valid controls. Resolve any discrepancy before inference. Keep hidden checks, reference solutions and historical outcomes outside the model's view.

## Build the missing connection

[engine.py](engine.py) owns a private `CAIRN → APPEND → ZAP` session. [Pi's existing provider](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/ops/local/pi-qwen.ts#L205-L325) streams HTTP completions. Replacing the binary alone leaves the private protocol inactive. The current [ticket runner](trial.py) expects a JSON answer and knows which ticket is open. Real Pi messages require tool-aware handling.

- Register two benchmark-only Pi selections backed by the same bridge. Keep one revision and token ledger per task. Accept only the new suffix of an acknowledged history. A retry must not append twice. Reject a divergent branch or lost engine explicitly. Replaying a full transcript would silently put discarded outputs back.
- Keep the system prompt, ordinary user instructions, active dependencies, newest exchange and pending tool calls protected. Group each assistant call with all matching results, including out-of-order results. Only completed groups explicitly marked disposable may expire. Define that rule from visible task state before scoring. Never use future questions, grader data or task IDs to decide what survives.
- Preserve streaming, cancellation and tool IDs. Keep private memory actions out of visible answers and external tool dispatch. Give one component responsibility for the GPU lease from session open through shutdown. Verify cancellation and the 600-second timeout release the process and lease.
- Before a scored run, use a synthetic fixture with two open dependencies, an intervening large read, reversed tool results, a retry and cancellation. Require a real edit, successful use of both original facts, exact prefix reuse on the next append and no repeated external write. Check that the control makes zero edits. Freeze the bridge and policy after this check.

## Experiment 1 · Grade the repositories

**Primary question.** At the same 600-second budget, how many tasks pass only with Zap, and how many pass only with editing off?

| Setting | A · Control | B · Cairn |
|---|---|---|
| Session | Fresh Cairn process and workspace per task | Same |
| Memory policy | No releases, full history until the ceiling | Model confirms proposed releases, open items pinned, host fallback enabled |
| Soft target | Log crossings only | 32,768 tokens, cut toward 21,845, fallback above 40,960 |
| Hard ceiling | 262,144 tokens | Same |

Use the same Qwen4 35B A3B NVFP4 pack, INT8 KV, greedy decoding, seed 42, tool set, answer allowance, agent prompt and timeout accounting. Start with thinking and DFlash2 off in both arms, as supported by Cairn. Fix Pi's automatic compaction behavior identically and log any compaction. Record the private policy instructions separately. The comparison measures the whole memory policy. The installed 256K low-thinking DFlash2-8 profile remains historical context.

1. **Freeze the pairs.** Sort task IDs within each tier. Alternate A-first and B-first on successive tasks. Finish both arms of a task before advancing. Record order and settings before generating. Use a fresh directory per task and arm. Stop and resume only at a completed task boundary.
2. **Respect the existing gates.** Start with 8 small and 10 medium tasks, digest `f65a601b0877`. Check the local benchmark runbook at `$HOME\dev\zebench\docs\PHASE2-RUNBOOK.md` in the sibling checkout. Each arm must independently pass at least 3/10 medium tasks before extending the pair to the nine hard tasks. If either misses, publish the 18 pairs and stop there. The complete 27-task digest is `decd6470abb0`. Keep all seven frontier tasks parked.
3. **Run through Pi.** Use zebench's `aw` adapter, `--harness pi --effort off --track agentic --jobs 1 --timeout 600`. The HTTP-only adapter skips agentic tasks. Never reuse the previous overnight output or its partial run. At the full budget, 54 attempts allow nine hours of agent time before grading and setup.
4. **Grade independently.** Preserve the patch even on timeout. Regrade from a fresh parent after the agent exits. Investigate grader errors, missing artifacts and grade discrepancies before counting a pair. Keep genuine agent failures, output limits, timeouts and context exhaustion visible. Never drop a task because the treatment did not trigger a cut.

The following is a **future single-attempt template** from the zebench directory. The bridge must supply a verified `$modelId` for the chosen arm and a fresh benchmark-only `PI_CODING_AGENT_DIR`. The scheduler supplies `$taskId` and a new `$runDir`. Verify the selected model and engine receipts before trusting any grade.

```powershell
python -B -m zebench run --adapter aw --harness pi --model $modelId --effort off `
    --track agentic --task $taskId --jobs 1 --timeout 600 --output $runDir
python -B -m zebench grade --run-dir $runDir
```

Join `run.json`, `regrade.json` and the bridge trace by task ID and arm. Each invocation above has a one-task digest. Recompute the aggregate digest over sorted unique IDs joined by a newline, using the first 12 hex characters of SHA-256. Require exactly one verified result per arm per scheduled ID.

### Define long work before seeing the new answers

Use the **historical** `peak_input` from the frozen Pi scores. A task stays in its original group even if Zap makes the new session shorter.

| Group | Prior Pi results | Why report it |
|---|---:|---|
| Above 65,536 tokens | 5/18 | Peak input exceeded twice the proposed target. Includes successes that could regress. |
| At most 65,536 | 5/9 | Check for damage to shorter work. |
| Above 131,072 | 0/6 | Exploratory subset of the long group. Report the individual failures and their causes. |

If the gate stops the study early, intersect each group with the actual paired IDs and report those denominators. The six largest were `fxtty-abc231c6`, `harlan-bf877430`, `imagestream-dafd6acd`, `fxtty-87bbed52`, `imagestream-0ff950c6` and `real-exec-342cfb71`.

## Experiment 2 · Keep one agent working past a window

Use the [release desk](../zap/study/field/office.py) with Cairn's private session. This can be developed independently of Pi. Reuse the [delayed audit schedule](../zap/study/endurance/trial.py) and [offline scoring rules](../zap/study/endurance/verify.py). The original MLX runner, trained Inkling weights and checkpoint restore path do not run Qwen4.

- **Make real choices.** Give the model only the job request and the desk's `read`, `submit` and `status` tools. Let it choose every call. The routing guide changes every 25 jobs. A submission can succeed while returning an apparent timeout. A second submission then creates a duplicate. The host must never supply a missing code, receipt or lane.
- **Preserve continuity.** One fresh Git repository, SQLite database and engine per arm and seed. Never reset between jobs. Pin a visibly one-time read until the next such source replaces it. Keep unfinished work protected. Apply the same visible rules in both arms. Reject writes during audits and count attempted violations.
- **Freeze the workload.** Use a 12-job smoke test on a separate seed. Then run 120 jobs per arm with seed `197421`, scale 2 and delayed audits on all eligible days. Use the same step, time and generation budgets and record them before the pair. Ask about a different region from a one-time report four jobs later and about an older recoverable report every tenth job. The 120-job schedule has 23 one-time probes and 12 archive probes.
- **Test endurance separately.** After verifying both traces, repeat with 660 jobs per arm, seed `6280197`, scale 2. Keep the original 256K ceiling. At exhaustion record the last completed job, fresh tokens, reason and pending work. Give no credit for unattempted scheduled jobs. Report both the common completed prefix and all scheduled jobs. An arm lasting longer can still make worse decisions.
- **Verify independently.** Replay recorded tool calls against a fresh desk. Check Git versions, SQLite rows, exact receipt text and audit answers. Separate closed one-time sources from never-opened sources. Count skipped audits, stale routes, rejected calls, duplicate writes, audit writes, repeated reads and output limits. Reconcile every edit with the next turn's reused length. Preserve failed trials. A restarted process begins a new trial until Cairn supports verified recovery.

## How to decide

Publish paired counts for both pass, A only, B only and both fail. The net change is **B-only wins minus A-only wins**, divided by all valid pairs. Show the task IDs that flipped, the same table for the frozen long group, and timely passes separately from patches that passed after an agent timeout. Use an exact two-sided sign test on discordant task pairs. Do not treat 660 dependent jobs in one session as independent samples. Treat small gains as preliminary and repeat the frozen comparison with reversed order before changing defaults.

For every attempt record elapsed seconds, time to first patch, termination reason, fresh and reused tokens, peak and final live length, model and host cuts, tokens retired, edit time and repeat reads. Compare medians on matched tasks. Check that B actually edited live KV. A smaller cache alone establishes memory savings. Claim a coding improvement only from verified patch gains. A longer desk run establishes endurance, with duplicate writes and lost dependencies reported as failures.

If B looks promising, compare against plain FIFO on the same frozen cases to see whether model choices contribute. Defer LoRA training until the observed failures point to a learnable policy problem. Leave production changes for a separate decision.

**At handoff**, save raw logs and patches outside Git. Record the exact revisions, arm order, completed pairs, next unrun pair, any unresolved discrepancies and GPU release status. Commit the aggregate report and reproducible runner in the Zap fork.
