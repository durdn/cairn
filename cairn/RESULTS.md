# Cairn on Qwen4 35B A3B

## 14 December 2026 · Deployment decision

**Keep the installed Pi 256K low profile. Stop the broad benchmark here.**
The cache edits reclaim space. They have yet to turn a failed repository
task into a pass or improve reliable recall on the long tool workload.
The evidence supports keeping the engine available for research. It gives
no reason to deploy an always-on second model.

| Same 13 tasks | Passed | Timely | Timeouts | Median seconds | Median peak tokens |
|---|---:|---:|---:|---:|---:|
| Full history, low | 3/13 | 3 | 6 | 410.9 | 44,547 |
| Cairn Zap, low | 3/13 | 3 | 5 | 470.9 | 54,663 |
| Installed Pi 256K low, historical | 3/13 | 3 | 5 | 363.8 | — |
| Sol 6.2 medium, historical | 5/13 | 5 | 1 | 274.6 | — |

**Capability.** The two matched arms passed exactly the same three tasks.
Both scored 0/5 on medium and 0/7 on the historically long tasks.
The only passing task with a cut, `zb-qual-41f4822`, used 3,963 fewer peak
tokens and took 103 seconds longer with editing. All three common passes
together took 783 seconds with full history and 871 with Zap. Across all
13 tasks, the median *paired* time difference was only +0.038 s. Timeouts
at 600 seconds obscure differences. Zap had one empty-answer agent error.
The historical rows used different harnesses or decoding configurations,
including speculative decoding for installed Pi. No new hosted calls ran.

**Capacity.** The [paired repository study](LOW.md) tested ordinary work
inside the window. Full history peaked at 114,952 of 262,144 tokens.
Zap retired 297,688 tokens across seven separate tasks, with exact prefix
reuse on 44 observable follow-ups. A timeout prevented checking the last
edit on fxtty. The cumulative total does not describe one continuous
session. The [Harlan trace](LOW.md#was-the-physical-window-a-constraint)
needed the space for its reply reservation under the same sequence of
calls, but it produced no patch.

Two earlier experiments show why the distinction matters.

- With known dependencies, [252 synthetic tickets](#32k-target-inside-a-256k-window)
  consumed 309,819 fresh tokens in one session, beyond the physical limit.
  Host pins protected the right sources. All 252 answers were correct,
  including seven delayed recalls. This demonstrates capacity when the
  host can identify what must survive.
- With actual tool actions on the [simulated release desk](INTERIM.md#git-and-sqlite-endurance),
  Zap stayed live through 660 jobs. Full history filled up after 547.
  Zap delivered only 482 correct receipts compared with 547. Among the
  first 547 jobs, archive recall fell from 52/54 to 18/54. Continuing
  longer did not produce more correct work.

### Could a reviewer stay on the GPU?

On the RTX 5060 Ti, the observed whole-card use during Qwen4 generation
was 14,739 of 16,311 MiB. The [default MiniMax H3 measurements](https://github.com/durdn/imagestream/blob/071979f14e10a6befdfb78eda0127f0d6f15423c/research/h3-convrot-rtx11-tuning.md)
peaked at 15,958 MiB. The lightest measured [Inkling 32K configuration](https://github.com/durdn/imagestream/blob/071979f14e10a6befdfb78eda0127f0d6f15423c/research/inkling-2-mini.md)
peaked at 14,682 MiB. These are separate whole-card measurements.
At the H3 peak only 353 MiB remained. An 8K cache target leaves the model
weights in place. Keep the existing exclusive GPU lease. Use a CPU queue
for background work and acquire the GPU for review only when idle.

The [original Zap study](https://github.com/tkellogg/zap) used an 8K
working target for a simulated desk with known job boundaries. Its web
default was 32K. It did not benchmark continuous review of Claude sessions.

### When to revisit

Start with an actual recurring task that loses an early requirement,
compacts or stops at the window limit. A concrete test for a session
reviewer would replay an authorized, sanitized stream of changing
instructions and tool results. Ask which requirements remain active,
which were superseded and what work is still unverified. Keep an
answer key outside the model input. Compare a compact CPU event log
plus retrieval against the same model with live cache edits on identical
checkpoints. Count missed constraints, false alarms, time and peak GPU
memory. A useful win is correct work beyond the baseline's limit or
better decisions within it. No session collection or review was enabled.

The [warning and silent eviction pilot](PILOT.md) qualified both memory
modes on a synthetic fixture. The cold warning probe changed the next
action, but the control also avoided repeating the search. No new scored
pilot, LoRA or 660-job run is planned.

[Per-task grades and timing](LOW.md) · [Failure investigation](STALLS.md) · [Worklog](WORKLOG.md) · [Resume on RTX11](RESUME.md)

## 13 December 2026 · Original synthetic experiments

[Build and run](README.md) · [Synthetic results](results.json)

**Live cache editing works on this model.** A prompt was enough for Qwen to make useful releases. Over longer delays it sometimes stopped calling the tool. For work with a known lifecycle, pin unresolved sources and allow the host to release finished items above a second threshold. This experiment used no adapter. The remaining sections describe the original synthetic and continuous coding trials.

## 32K target inside a 256K window

The longest run read **309,819 fresh tokens** and generated 2,838 tokens across 252 tickets. It answered **252/252** correctly, including all seven recalls after 35 turns. Each recall depended on an original exchange pinned by the host. This used the same 262,144-token ceiling as Pi, with thinking and speculative decoding off.

Qwen accepted 13 suggested cuts. The host made another six when the working set exceeded 40,960 after generation. The 19 edits released 275,644 tokens. The largest working set was 42,084 tokens before a cut and 40,801 after each turn's policy ran. The final length was 36,761. Each edit returned 138–236 MiB of mapped KV to the allocator and took a median of 9.39 ms including trim and the pipe round trip. Memory can be mapped again on the next read.

![Live cache size with the host fallback at 8K and 32K targets. The cache repeatedly falls toward two thirds of its target.](live.png)

The low and medium runs use different delays and window lengths. They demonstrate bounded growth for these trials. They do not measure an optimum target, autonomous evidence selection or indefinite stability.

## Why test it

The [local study](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/research/model-cards/qwen4-35b-a3b.md) selected Basalt Preview at 256K, low thinking, INT8 KV and DFlash2 depth eight for plain Pi. It passed 15/24 direct edits and 10/27 repository tasks. Six repository sessions crossed 128K and none of those passed. The separate 512K thread experiment scored 4/8 with a large index and 3/8 with focused sources. Those small samples do not establish that long context caused the misses. The [vision study](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/research/director-gym/qwen4-cycle-2/README.md) also exposed sensitivity to image order. Cairn is text-only.

### Where would a smaller target matter?

The [historical usage check](pressure.py) matched all 27 isolated Pi benchmark sessions to [the recorded scores](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/research/qwen4-agentic.json) by turn count, peak and total input, cache reads and output. Across 1,141 assistant turns, a 32K target would see pressure by turn 11 in the median affected session. An 8K target applies pressure almost immediately. These are counts from the original history, before any hypothetical edit. Rows overlap.

| Input above | Sessions | Median first turn above | Turns above | Pi passed | Pi timed out | Sol passed on same tasks |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 | 27 | 4 | 1,072 | 10 | 12 | 12 |
| 32,768 | 25 | 11 | 846 | 8 | 12 | 10 |
| 65,536 | 18 | 20 | 571 | 5 | 12 | 4 |
| 131,072 | 6 | 40.5 | 116 | 0 | 5 | 0 |

Five of the six largest runs hit the 600-second limit. Sol also missed all six tasks. Hard problems could drive long histories. A fair next comparison would run all 27 tasks on the same engine, tools, time budget and reasoning settings with editing off and on. Record elapsed time, repeat reads, releases, first patch time and offline patch grades. Include previously passing tasks to catch regressions.

## Does the cache really shrink?

A six-turn smoke run removed a synthetic ledger while keeping a later checkpoint and a protected system fact. The first edit took 17.19 ms, cut **11,095 to 75** live tokens and reduced mapped KV from **132 to 52 MiB**. The next request reused 75 tokens and read 27. The second edit removed two separated spans. It took 1.31 ms, cut 123 to 71 tokens and stayed at the allocator's floor. The next request reused 71 and read 27. Both exact-word probes passed. A stale revision, misaligned cut, tail deletion and ordinary GEN were refused before the valid edit.

The synthetic CUDA test exercised two stride layouts, four tail lengths and two cut patterns across all ten layers. All 16 cases passed. Values, their scales, unchanged key groups and nonrotary index dimensions matched bit for bit. Against a double-precision rotation of the stored INT8 keys, the largest absolute key error was 0.041205. Each component stayed within 0.501 of its new scale plus 0.000002. The largest pooled-index error was 0.000041. The test starts from synthetic cache data. It does not measure cumulative key error or compare logits to an unedited run.

## Can it stay near 8,192 tokens?

One 65,536-token session per policy, 48 synthetic tickets with 58 filler rows each, 12 three-ticket recall probes, seed 4759. All four runs below scored 48/48 including 12/12 recall. The control and FIFO received identical instructions and questions. Both read 56,023 tokens in total. The model modes included different tool instructions, notes and budget information.

| Policy | Releases | Tokens released | Peak before release | Final live | First 16 mean | Last 16 mean |
|---|---:|---:|---:|---:|---:|---:|
| Off | 0 | 0 | 56,503 | 56,503 | 9,754 | 47,596 |
| FIFO | 23 | 49,308 | 8,398 | 7,195 | 6,364 | 7,794 |
| Model, ledger before evidence | 4 | 12,560 | 55,952 | 55,952 | 4,997 | 43,682 |
| Guided, suggestion after evidence | 14 | 51,960 | 9,035 | 7,711 | 5,415 | 6,557 |

The model stopped calling Zap early with the full ledger. Moving the budget reminder after the evidence and suggesting a concrete cut kept the working set much smaller. Guided edits took a median 2.46 ms including the pipe round trip and trim. This compares two prompt designs on one seed. The effect of each individual change is unknown. The controls also had a pilot with no JSON example. Off produced 48 invalid responses, FIFO produced 12. Those pilot scores are excluded from recall comparisons. The revised controls explicitly requested unfenced JSON with one example.

### Beyond one window

The longer guided run used a physical window of 32,768 and an 8,192-token target. Across **128 tickets** it read 158,863 fresh tokens, emitted 2,865 picks and released 154,860 tokens in 41 edits. All 128 answers were exact, including 32 RESUME probes. The peak before editing was 9,399. After edits the high point was 8,044. The first 16 tickets averaged 5,416 live tokens and the last 16 averaged 6,740. Median edit time was 2.18 ms.

The final extent reconciles exactly. Subtract the last pending pick of each turn and the retired cells from the fresh reads and emitted picks. That leaves **6,740**. Each subsequent turn supplied the previous pending pick as part of its fresh input.

The note became stale. The agent repeated the note for HOLD 60 in 22 later responses after ticket 62. The three-turn probe often kept the original available, so correct answers alone tell us little about the note.

### When the source is eleven turns old

Each run requested 72 tickets in a 32,768-token window. Answers had a 128-token cap. The model needed the first code of each group of twelve after ten unrelated lookups. The host can pin an open exchange until its matching question. The model gets no extra copy of that code from the host. A malformed reply counts as wrong even if its first field contains the right digits.

| Policy | Completed | Correct | Recall | Original present at recall | Invalid JSON | Final live |
|---|---:|---:|---:|---:|---:|---:|
| Guided | 57/72 | 41/57 | 3/4 | 2/4 | 16 | 32,175 |
| Guided, pin open | 72/72 | 70/72 | 5/6 | 6/6 | 2 | 17,174 |
| Confirm | 55/72 | 51/55 | 1/4 | 1/4 | 1 | 31,832 |
| Confirm, pin open | 62/72 | 62/62 | 5/5 | 5/5 | 0 | 31,839 |
| Confirm, pin open, host fallback | **72/72** | **72/72** | **6/6** | **6/6** | **0** | **4,931** |

Incomplete runs exhausted their context. Long lists of handles and notes consumed the answer allowance in guided mode. Confirm mode limits the model to accepting an offered cut. Without pins, it missed all three recall probes whose sources had gone. Pinning protected the evidence, but the model stopped accepting releases. Adding a host fallback above 10,240 tokens let this run finish. Qwen accepted 18 cuts and the host made two. The peak before editing was 11,083 and the highest remaining length was 9,861.

These are individual trials on the same synthetic stream. The host knows which item remains open. Real agents need a reliable way to decide that. Repeated trials and a workload with several concurrent dependencies would be stronger tests.

## Coding in one continuing conversation

The local zebench small and medium bounded tasks passed all 16 validation controls. Each arm saw the same eight public prompts in order, reserved up to 4,096 tokens per answer and used a 65,536-token window. The Imagestream checker graded answers offline. The code-only contract precluded tool calls, so the treatment retired only completed task pairs using FIFO.

| Policy | Passed | Edits | Tokens released | Peak live | Final live |
|---|---:|---:|---:|---:|---:|
| Off | 3/8 | 0 | 0 | 23,058 | 23,058 |
| FIFO, 8,192 target | 3/8 | 5 | 17,720 | 11,609 | 7,207 |

Both passed the same three tasks and exhausted the output allowance on the sprite task. Individual checks differed. Adaptive expert placement and generated histories differed even before the first release. This comparison shows a smaller working set on these runs. It cannot establish a quality or speed effect. The original Pi agent benchmark used a different context, thinking and draft configuration.

For a long agent run, the important test will be whether the agent can act on a much earlier constraint after many unrelated file reads and tool calls. Retain the task and unresolved evidence, permit release of disposable outputs and grade the final repository state. The bounded edits here are independent. They cannot answer that question.

## Test environment

RTX 5060 Ti 16 GB at the reported 180 W limit, driver 621.47, Windows, i9-9900K and 64 GB host memory. Basalt `ac31618ac8fc29d6203b51125f968e45a4c79173` plus this fork's Cairn files, CUDA 13.5.37, MSVC 14.44, sm_120 real. One GPU and one slot, 1,200 MiB reserve, adaptive expert placement, no SSD expert tier. Pack `Qwen4-35B-A3B-NVFP4.basalt` from `jesdga/Qwen4-35B-A3B-Basalt` revision `9d50f2fabe6d78389e9ad26c013ac9d2bb45edd0`. All runs used greedy target-only decoding, seed 42, thinking off. Timing observations describe these trials only. No kernel throughput or speedup claim is made.

Use `cairn/report.py` on each raw run to verify the receipt chain. The recorded SHA-256 values bind each summary to its local trace. In [results.json](results.json), the original `-off` and `-fifo` are pilots. The 48-ticket comparisons use `-v2-off` and `-v2-fifo`. Initial pilots and the first model trial predate raw reply recording. All later trials also check each synthetic reply against its expected value. Raw logs and candidate code stay outside Git.
