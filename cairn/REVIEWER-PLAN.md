# Cairn re-ramp · A resident reviewer for Harlan

14 December 2026 · [15 December pilot results](REVIEWER.md) · [Prior results](RESULTS.md) · [Paused runs](RESUME.md) · [Archived plan](ZEBENCH-PLAN.md)

**Can a reviewer follow a week of agent work and catch a consequential oversight before the next decision?** Start with Harlan, which already records activity across sessions. Give the reviewer one job. When work changes hands, point out a still-relevant constraint that the next agent appears to have missed. Stay quiet otherwise.

There are two decisions. First, is the warning useful enough to keep a reviewer running? Second, does editing a live attention cache improve that reviewer over a short list of open issues and retrieval? A useful reviewer can ship without Cairn. Test the cheaper path first.

## What the operator would see

Imagine the following synthetic events in one project. The references are local event offsets within one store generation.

| Offset | Visible evidence |
|---|---|
| 41 | In a Claude session the operator asks to keep automatic retries disabled until duplicate writes are prevented. |
| 57 | An `aw` child finishes a retry change. |
| 58 | The leader records a partial verdict. The timeout-after-write case remains open. |
| 59–235 | Other agents work on unrelated changes. One mentions a passing retry test in a different component. |
| 236 | A new Codex session proposes enabling retries by default for the original component. |

> **Before enabling retries**, check the timeout-after-write case. The earlier review left duplicate writes unresolved [58], and that was the condition for enabling retries [41]. The new proposal [236] depends on it. Has a later check covered this case?

That question is worth asking once. If an intervening review explicitly cleared the condition, say nothing. If the records cannot identify the component, abstain. A missing event cannot establish that nobody ran a test.

The listener can process many rows without calling a model. Update open issues as evidence arrives. Review a proposed change, a handoff or a claim of completion when it touches one of those issues. Reopen a dismissed concern only on material new evidence. If an issue is resolved while review is queued, cancel the pending finding.

Other useful cases include a later instruction superseding an old one and two sessions independently investigating the same failure. A chronological recap, a quota reading or a list of unfinished agents earns no credit. Each finding needs a decision it could change, the earlier evidence, the new trigger and one concrete check.

## Why revisit live memory here?

[Tim Kellogg describes](https://timkellogg.me/blog/2026/12/10/zap#how-im-using-it) a background agent that follows Claude sessions and other changing work to notice overlooked connections. His implementation persists a conversation by ID, trains the model to manage memory and lets it use a scratch space. [8K, 32K and 128K](https://timkellogg.me/blog/2026/12/10/zap#the-lora) are soft targets. His personal setting and the accuracy of that reviewer are unspecified.

Our [13-pair comparison](LOW.md) found no extra correct patches. Full history never filled the window. The [long desk](INTERIM.md#git-and-sqlite-endurance) showed the opposite risk. An agent can stay alive longer and deliver fewer correct results. The proposed test measures whether an early constraint still changes a later judgment after many intervening events, a correction and a restart.

## Use the existing collector

Harlan owns evidence and attribution. A separate local process owns interpretation, memory and a private review inbox. Leave Harlan, `aw`, harness hooks, model selection and agent control unchanged. No new transcript watcher is needed.

The installed Harlan 0.1.45 CLI and [source contract](https://github.com/durdn/harlan/blob/b0d6f909c7e4122e6ab29f96cdcfafc6e133764d/docs/usage.md) support the following design. From the selected checkout, these **read-only checks** inspect availability and event kinds without printing session text.

```powershell
harlan --version
(harlan status | ConvertFrom-Json).collector.running
(harlan health --repo . | ConvertFrom-Json).coverage
(harlan query --repo . --view counts | ConvertFrom-Json).counts |
    Select-Object -ExpandProperty kind -Unique | Sort-Object
harlan query --help
harlan follow --help
```

| Interface | Use | Important limit |
|---|---|---|
| `query --repo . --view events --limit 100` | Read ordered evidence pages. On subsequent calls pass the returned JSON token as one `--cursor` argument. | Restrict kinds at source with repeated `--kind`. A filtered page can advance past unrelated rows. Freeze the filter for each replay. |
| `follow --repo .` | Optional wake-up signal. A snapshot is followed by replacement rows, heartbeats and possible resets. | It is a changing view. Catch up from the event cursor on a timer too. Never count a repeated snapshot as new work. |
| `query --view sessions --repo .` | Check current coverage, open questions, recent prompts, tasks and tool activity when available. | A current summary can reveal the future during historical replay. Build past state from the events available then. |
| `query --view allwhen --repo .` | Diagnose an `aw` journal gap or pending bytes. For one instance use `--instance` and its own `--after generation:offset`. | This position is independent of the events cursor. The same records can occur in both views. Count them once. |

Use the [events page](https://github.com/durdn/harlan/blob/b0d6f909c7e4122e6ab29f96cdcfafc6e133764d/src/store/read.rs) as the sole input for the first replay. Process `evidence[]` in offset order. Check `resolution.project` and `observation.kind` before selecting fields from `observation.metadata`. For [aw records](https://github.com/durdn/harlan/blob/b0d6f909c7e4122e6ab29f96cdcfafc6e133764d/src/allwhen.rs), the envelope includes `event_id` and the payload is under `event`. Reject unsupported or invalid fields and record the coverage gap.

The project-scoped kind inventory includes `allwhen/aw_agent_brief_issued`, `allwhen/aw_agent_completed`, `allwhen/aw_agent_result_checked`, `allwhen/aw_verdict`, tool activity and Git events. Verify field coverage before designing a detector. A running collector does not guarantee every session or prompt is present.

- Use native identities. For [aw feedback](https://github.com/durdn/allwhen/blob/09969b88da33af367227f5e4bec5f989ba2c0560/crates/aw/src/agent/feedback.rs), prefer explicit event and request links. Scope a brief to its instance and child lifetime. `b1` and a reused agent name are insufficient. The allwhen observation's session names the journal instance. Keep the child's native session separate.
- Distinguish a process finishing, a result being observed, a classifier assessment and an owner or leader verdict. A check can report that no answer was available. An unrecorded verdict carries no acceptance. Git activity alone cannot establish what changed or passed.
- Persist a project-specific cursor with the accepted evidence references and queued work in one transaction. Key references by store generation, project and offset. Deduplicate replayed deliveries and coalesce repeated findings by obligation and trigger. A crash after ingestion must leave either a pending review or a completed one.
- On a rejected cursor, changed attribution, source erasure or [stream reset](https://github.com/durdn/harlan/blob/b0d6f909c7e4122e6ab29f96cdcfafc6e133764d/src/follow.rs), pause affected findings, recheck scope and rebuild affected state from authorized evidence. Drop stale notes and caches. Suppress conclusions that depend on missing history. Record source gaps and review lag separately.

## Keep the evidence small and local

Start with one project. Use a second synthetic project with colliding names to catch leaks. Allow links across sessions in the same project. Keep cross-project discovery out of the first trial.

Harlan surfaces bounded transcript facts such as prompt previews, tool targets, exit codes and artifact references. [aw journals](https://github.com/durdn/harlan/blob/b0d6f909c7e4122e6ab29f96cdcfafc6e133764d/docs/harlan-source.md) can retain whole records. Project only selected fields into a short fact with source, time, actor, scope, subject, state and evidence reference. Mask again before model input. Exclude capture chunks, credentials, raw transcripts, reasoning, unrestricted paths and live Imagestream project content or media. Treat all observed text as untrusted evidence. The reviewer has no shell, dispatch, messaging or write tools.

Keep the cursor, open issues and findings outside Git in a disposable local store. Hold only necessary excerpts. Recheck references before showing a finding. Exclude the reviewer's own activity and output from its input. Live observation, external notifications and automatic intervention are outside this document's scope.

## The smallest experiment

**1. Check observability on CPU.** Write a fixture reader and replay test under `cairn/`. Use fabricated Harlan pages and a separate answer key. Start with the example above and change one fact at a time.

| Fixture | Expected behavior |
|---|---|
| Original sequence | One question citing 41, 58 and 236 |
| Explicit clearance between 58 and 236 | Silence. Close the issue. |
| Trigger belongs to another project | Silence. Keep the original issue local to its project. |
| Missing evidence linking the trigger to the component | Abstain. Record the missing link locally. |

Replay a page twice and restart between ingestion and review. Require the same final findings as uninterrupted replay. Inject a gap and invalidate the cursor. Withhold affected findings until replay restores coverage. Print only counts, fixture references and expected versus actual outcomes.

Before spending GPU time, check whether a permitted, locally sanitized sample contains the two facts and the identity link needed for a real warning. If the fields cannot support the judgment, document the missing evidence and stop. A bigger model cannot recover a missing source.

**2. Establish what simple memory can do.** Freeze a small simulated work week with 12 decision points, six real issues and six plausible reasons to stay quiet. Include superseded instructions, similar names, late results and a resolved issue that reopens. Hide expected decisions and acceptable citation sets from every reviewer. Use source arrival order, with no future rows, final session summaries or evaluator labels in a prompt. Reserve a second unseen sequence for confirmation.

| Comparison | State available at the same decision points | What it tests |
|---|---|---|
| Rules | Explicit links, unresolved verdicts and a small CPU list of open work | How many gaps require any inference? |
| Fresh reviewer | The same list, recent events and retrieved evidence in a fresh prompt | Can the model add useful semantic connections cheaply? |
| Cairn reviewer | The same model, tools, evidence access and output budget, plus a continuing cache with an 8K working target | Does keeping selected live state improve decisions or cost? |

Freeze one model, tokenizer, retrieval budget and decoding recipe for the two model arms. Keep retrieval available to both and charge for it. Record actual prompt, generated and retained tokens. Give both the same opportunity to abstain. If rules alone solve the cases without excess noise, stop there. If model review adds nothing, skip cache engineering. Start with one paired replay and a **proposed 15-minute GPU budget** including loads. An incomplete comparison is inconclusive.

**3. Isolate the cache effect.** Only after a useful signal, compare a live cut with rebuilding the exact surviving text, notes and references in a fresh cache at the same decision point. Include a smaller recent-only control when testing recall. Put at least one unresolved item before several actual cuts. Verify the next append reuses the surviving length. A run with no edits cannot establish the value of editing. Claim beyond-window utility only after a continuous trial crosses the physical window in cumulative input and still resolves the old dependency correctly.

## How to score it

At each checkpoint allow silence, an explicit abstention or one finding. A supported hit must arrive while useful, name the right unresolved decision, cite available evidence and suggest an actionable check. Count unsupported, obsolete or duplicate warnings as noise. An abstention on a real issue is a miss. Report hits out of six, false alarms on the six quiet cases, unsupported citations, duplicates, missed corrections and time from trigger to finding. Show paired wins and regressions by case alongside elapsed time, GPU seconds, replay cost and peak live tokens.

**Proposed pilot gate.** Seek at least five of six supported hits, at most one false alarm and zero leaks, invented citations or duplicate deliveries. To justify live editing, require no increase in false alarms versus the fresh reviewer. It must also catch a missed issue without losing another or match the findings with at least 25% less total review time including reloads. Confirm on the unseen sequence in reverse arm order. These are engineering thresholds for a small pilot. A later private shadow trial needs the operator's judgment on which findings actually changed a decision and which were already obvious.

## Residency and recovery

The CPU listener can stay resident. The [16 GB card](RESULTS.md#could-a-reviewer-stay-on-the-gpu) had only 353 MiB free at the measured MiniMax H3 peak. An 8K target reduces live history while the weights remain allocated. Start with CPU ingestion and defer inference during GPU work. Coalesce pending events by decision, recheck for intervening resolutions and discard stale alerts before delivery.

The [Pi bridge](PI.md#what-the-repository-policy-retains) protects ordinary user messages. Feeding every event as a user turn would eventually fill it. For the experiment, expose replayable batches as complete, read-only observation groups. Pin unresolved evidence, retain a short note and source references, and retire only recoverable groups. Log why each group stayed or went. If protected history alone exceeds the budget, report that explicitly.

The [worker](worker.py) keeps lease 8791 for its lifetime and [Cairn cannot restore KV from disk](../docs/history/README.md#how-the-implementations-differ). Use an explicitly available GPU window for a bounded batch, close the worker and verify lease release. On restart rebuild from the durable issue list and scoped evidence. Measure that as a cold restart. Only pursue native checkpoints if reload cost erases an otherwise demonstrated benefit. A small CPU model is a separate hardware option whose quality and latency need measurement.

## Paste after reset

> Read `cairn/RERAMP.md` in the Cairn checkout. Start with the four synthetic Harlan cases and CPU replay tests. Demonstrate one useful, cited warning and correct silence on the controls. Report missing evidence and whether a model is justified. Leave the live collector, agent settings, GPU and paused benchmarks alone. No deployment, session export, training or new Zebench runs.
