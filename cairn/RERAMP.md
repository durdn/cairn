# Cairn re-ramp · Selective editing of live memory

14 December 2026 · [Resume on RTX11](RESUME.md) · [Measured results](INTERIM.md) · [Engine](README.md) · [Original protocol at the checkpoint](https://github.com/durdn/zap/blob/6265db0b57d42b31fad503b24edd69462834ca5c/cairn/RERAMP.md)

**Goal.** Keep one agent useful as work accumulates beyond a physical context window. Remove obsolete parts of its live attention key/value cache (KV), keep the evidence needed for unfinished work and let the agent retrieve recoverable details later. Success means correct actions and recall with a bounded working set. Count those alongside the memory saved.

**Operator update.** The [low-thinking Zebench study](LOW.md) is paused after 9/18 pairs. The operator reclaimed the GPU. Keep the pause in place until the next GPU window. The [deployment decision](RESULTS.md) keeps both [Pi and Imagestream](PI.md) opt-in. Investigate the [turn-5 search loop](STALLS.md#low-thinking-on-the-first-medium-task) separately from the stale ticket receipts. Preserve the 11 thinking-off pairs. Leave the interrupted thinking-off pair 12 and the next 660-job desk parked.

## Paste after reset

> Resume from `C:\Users\durdn\dev\zap\cairn\RESUME.md`. Acknowledge before starting work. Check active jobs, Rex, the lease and GPU availability. Keep the pair-9 pause in place until the operator releases the GPU again. Prioritize low-thinking Zebench and the repetition investigation. Preserve ca14 unchanged and defer the next 660-job desk.

## What the agent must learn to discard

| Evidence visible to the agent | Memory decision | How to test it |
|---|---|---|
| System and user constraints, pending calls, unresolved writes, newest exchange | Protect. Keep each tool call with all its results, including reversed results. | Cancel or retry a call. Require exactly one external write and a valid continuation. |
| A signed read available once, a still-current route or a dependency shared by two tasks | Pin until the last visible dependency closes or a visible revision supersedes it. | Interleave unrelated work and a large read, then ask for the original fact. |
| A completed, recoverable observation | Release the bulky exchange when eligible. Preserve a minimal locator if needed and record its token cost. | Ask for another field later. The agent must find the right Git revision and read it itself. |
| Superseded, closed or redundant work | Prefer these blocks for removal. Keep uncertain blocks until their status is known. | Mix stale and current facts, vary their age and verify the current action. |

The [ledger](memory.py) enforces hard protections. The policy may choose among eligible blocks using only information visible now. Test **which blocks survive** as well as when to cut. At equal memory budgets compare selective retention with oldest-eligible-first eviction. Include cases where the oldest fact still matters and newer distractors can go. Keep future probes, fixture answers, hidden grades and task IDs out of the decision.

For each real edit, log the chosen and protected ranges, initiator, revision, tokens before and after, mapped bytes, latency and the next append's reused length. Reconcile the removed ranges with the length change and require exact reuse of the surviving prefix. Send only fresh IDs. A reset, transcript summary or full replay cannot count as a successful edit. Qwen's recurrent state can retain earlier influences after KV rows move. This test establishes selective KV removal and its behavioral effects, with no claim of erasing all traces of a fact.

## What the long desk exposed

The [660-job run](INTERIM.md#where-the-long-session-broke-down) used one uninterrupted session per arm. Full history scored 547/660 before filling the 262,144-token window. Zap answered through 660 but scored 482/660, with a peak of 41,658 live tokens. **Zero of 654 inline offers were accepted.** All 12 edits came from the host, releasing 235,112 tokens. This run demonstrated host-driven editing. It leaves the model's ability to choose useful releases unproven.

An offer period starts on a turn with an inline release request immediately after a turn without one. The first eight starts produced a read or submission. The last four starts produced a stale receipt. The lengths below are live tokens **after** the reply. The offer uses projected input above 32,768.

| Job | Step | Live tokens | What the agent did instead of completing the job |
|---:|---:|---:|---|
| 363 | 2 | 33,523 | Read the file, skipped submission and returned job 351's `R71422`. |
| 399 | 2 | 33,099 | Repeated the same error with job 351's `R71422`. |
| 440 | 2 | 32,917 | Read the file, skipped submission and returned job 426's `R19464`. |
| 486 | 1 | 32,827 | Immediately returned job 476's `R77357`. The loop persisted through 660. |

No edit occurred on those four turns. The 175 distinct primary requests from 486 onward each received the same answer with zero tool calls. The preceding cut was at 454. Another cut at 571 ended the offers, yet all 90 remaining jobs still failed. The timing implicates the inline prompt as a possible trigger. Earlier edits, accumulated context and repeated answers remain plausible contributors. **Test onset and persistence separately.**

The [next-action comparison at 486](STALLS.md#what-changed-the-first-action-on-ticket-486) reproduced the stale answer with the recorded edit history and original release offer. Both omitting the offer and replacing it with a neutral equal-length suffix restored the read. A cold prefill of the surviving prefix produced a read in all three conditions. Prioritize a separate private decision and a silent host-only comparison when the desk resumes. Recovery after the loop starts remains untested.

A second failure concerns retrieval. Zap answered 20/66 archive probes correctly and returned `UNKNOWN` on the other 46. It made zero archive audit reads. Full history also made zero such reads and scored 52/54 attempted. Zap got 97/97 one-time probes right when it had opened the source, but missed 34 sources entirely. Test the ability to reopen recoverable material and the ability to retain irreplaceable material separately.

These findings describe desk recipe 1. [Pi's bridge](bridge.py) already uses a private one-token decision. In the 11 repository pairs B made nine model-confirmed edits and four host edits. Investigate repeated shell commands separately. The desk trace cannot establish why Pi looped.

## 1 · Isolate the failure

Start with the [offline trace check](INTERIM.md#check-the-offer-timing). Instrument offer transitions, edit execution, current job, tool and normalized arguments, result hashes, first unsupported answer, last useful write and recovery. Flag missing current-job evidence and consecutive repeated actions without progress. Keep detection passive in the scored baseline. Count receipt success only for one matching SQLite row on that job and the exact code.

Keep recipe 1 and thinking off for the first diagnostic comparison. Implement the missing modes in a separate runner revision. Freeze prompts, seeds, eligibility, budgets and versions before measuring. Use a fresh directory per condition. Match the 262,144 ceiling, 32,768 soft target, 21,845 cut goal and 40,960 host threshold where applicable.

| Condition | Release request | Live edits | Question |
|---|---|---|---|
| Full history | None | None | How long is the unedited agent reliable? |
| Host only | None | Host fallback at the same threshold | Can the engine keep working without interrupting the task prompt? |
| Offer only | Recipe 1 inline | None, even on acceptance | Can the prompt trigger a stale answer before an edit? |
| Original treatment | Recipe 1 inline | Confirmation plus fallback | Does the pattern recur? |
| Private decision | Separate turn like Pi, outside task JSON | Confirmation plus fallback | Does separating the decisions help? |

For offer-only runs use a separate ledger to schedule offers as if cuts occurred. Record simulated decisions separately and verify zero physical cuts. Without edits the context can fill before 660. Compare all arms on a common prefix and retain full scheduled denominators. Match eligible spans and cut timing wherever possible. Log divergence as soon as actions differ.

For a focused diagnostic, reconstruct the same history through the turn before each suspect offer, including prior edits. Check whether the original behavior reproduces before varying the inline request. Compare the next action with the offer omitted, a neutral length-matched suffix and a private decision. Use earlier successful boundaries as controls. If exact reconstruction is unavailable, report that limitation and use fresh matched runs. Keep diagnostic replay out of endurance scores.

Use the results to narrow the investigation.

- If offer-only fails and host-only remains reliable, prioritize removing the inline instruction and testing a private decision.
- If silent edits also fail, compare the affected groups with the evidence needed next. Check reuse, relocation and accumulated edits before changing prompts or training.
- If all conditions stall, investigate general long-session behavior. Track repeated tool arguments, unchanged results and unsupported answers in both controls.

Test recovery separately after the first stale answer. Try a current-job reminder, a status check after an uncertain submission and a Git reread cue for audits. Log every intervention and score unassisted and assisted runs separately. The host must never invent a receipt, provide the answer, silently correct an action or retry a write. [Recipe 2](DESK.md) combines reminders and an explicit decision in the same JSON object. It has CPU tests only. Test its changes individually before attributing a gain to either.

## 2 · Restore low thinking and test selectivity

The [earlier direct edits](https://github.com/durdn/imagestream/blob/99f11f93bdd5af12b95cc2acee8edcacc5f6cac9/research/qwen4-frontier-reramp.md) favored low over off at 64K (14/24 vs 9/24) and 128K (12/24 vs 11/24). The [selected 256K profile](https://github.com/durdn/imagestream/blob/99f11f93bdd5af12b95cc2acee8edcacc5f6cac9/research/qwen4-overnight.md) scored 15/24 direct edits and 10/27 repository tasks. There was no matched 256K thinking-off comparison in that sweep. Low thinking is a strong candidate for quality. Its effect on repetition remains unknown.

- [Pi and cold edits](PI.md#low-thinking) now support real low effort. Verify the applied budget and token accounting on the wire, clean tool boundaries and prefix reuse after a cut. Keep private reasoning and release decisions out of visible answers and tool calls. The desk still uses thinking off.
- For Pi use 4,096 reasoning tokens within 16,384 total. Desk v1 caps each turn at 512 tokens. Define a new matched desk budget for low and off before a comparison, reserve room for the action and log reasoning, output and wall time separately. Preserve the original budgets in the replication. Keep DFlash2 off until its history and pending proposals survive edits in independent tests.
- Cross off and low with full history and the strongest untrained editing policy. Include a simple oldest-eligible-first control at comparable live size. Test a policy that can **choose specific eligible groups to keep or remove**. The existing yes/no choice only accepts a host-selected range. Show whether learned or prompted selection adds value over fixed eviction.
- Run the synthetic two-dependency, reversal, retry and cancellation checks first. Require zero unauthorized edits, no split tool groups, verified reuse and a clean lease handoff. Recheck both opt-in clients using synthetic text.

## 3 · Decide what to train

**No Qwen adapter has been trained.** The [original Inkling experiment](../docs/history/README.md#what-the-adapters-learned) used a low-rank residual with current-request attention, pressure conditioning, pins, a locator and restores. It achieved 660/660 jobs, 121/131 closed-source answers and 65/66 archive answers. Its weights and model interface do not transfer directly. Those scores combine multiple changes.

1. Establish the strongest untrained baseline first. If silent host edits fix the loop, investigate prompt interference. If needed evidence disappears, inspect eligibility and pinning. If the agent fails to look up an archived fact, train or improve retrieval behavior. Verify the engine before fitting a model to compensate for an implementation bug.
2. Generate synthetic trajectories with fresh seeds, different repositories and randomized dependencies. Include successful traces and matched failures around stale receipts, pending writes, archive reads, release timing and group selection. Hold out entire task families and seeds before fitting. Reserve the known 660 seed for diagnosis. Exclude zebench evaluation solutions, hidden checks, live sessions, media and deployed adapters.
3. Compare a small Qwen-specific controller that ranks eligible groups with a Qwen LoRA for tool and evidence decisions. Check training and inference compatibility with the actual Basalt pack first. Freeze the base model and test one addition at a time. The ledger always enforces protected ranges. Include non-memory coding tasks to detect regressions.
4. Proceed beyond a pilot only if held-out trials improve correct work or recall at a comparable memory budget, with zero duplicate or audit writes and no loss of coding quality. Report selection errors, release source, intervention rate and wall cost. Retain the untrained option if it performs as well.

## 4 · Score the result

**Continuous desk.** Follow [DESK.md](DESK.md) and its independent Git and SQLite replay. Use matched 12-job smoke, 120-job checks and 660-job runs, then replicate with fresh held-out seeds and reversed order. Extend the runner and verifier to support new seeds explicitly. Keep one uninterrupted engine per arm and seed. Report the common completed prefix, all scheduled jobs, exact receipts, unopened sources, delayed recall by type, rejected and duplicate writes, skipped probes, repetition spans, resets and termination. Each session is one dependent sequence.

**Steady state.** Aim for 660/660 correct jobs, no unsupported receipts, no duplicate writes and no audit writes. Report whether recall meets the full-history control on shared probes. Plot or tabulate live tokens after cuts, peak and final length, protected tokens, cumulative fresh tokens, tokens retired, cuts by initiator and useful jobs per minute over successive intervals. Require sustained correct work across actual edits and cumulative fresh input beyond the physical window before claiming steady state. The scored Zap run received 237,583 fresh tokens. Extend the schedule if needed. A loop that stops reading files can make memory look artificially small.

**Zebench Track B.** Freeze a new study in a separate directory after the synthetic Pi checks. Preserve the [paired protocol](PAIRS.md), validate all 54 controls and run the same Qwen4 35B A3B NVFP4 pack, INT8 KV, greedy seed 42, matched low effort, tools, compaction settings, answer budgets and 600-second cap in both arms. One fresh Pi process per task and arm, alternating order. Regrade each patch independently, including timeouts. Keep no-cut tasks in the comparison.

- Start with 8 small and 10 medium tasks (`f65a601b0877`). Only extend to nine hard tasks (`decd6470abb0` for 27) if each arm passes at least 3/10 medium. Leave seven frontier tasks parked.
- Report both pass, A only, B only, neither, named flips, timely passes and passes at timeout. Use the exact paired sign test. Keep historical Pi groups above 65,536 and above 131,072 fixed. Include matched throughput, time to first patch, repeated shell calls and peak live KV.
- Compare on matching task IDs against the installed 256K low DFlash2-8 profile and archived API grades. Label configuration differences. Only a matched comparison supports attributing a gain to editing. Track A is an optional cold coding check with no prior history to retire.

Keep [the original 11-pair checkpoint](RESUME.md) intact. Publish aggregate results and reproducible settings in Zap. Store raw traces, candidate patches, private logs and training artifacts outside Git. Leave production changes for a separate decision.
