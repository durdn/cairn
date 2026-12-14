# Cairn on Qwen4 35B A3B

## 14 December 2026 · Deployment decision

**No default deployment. Keep the existing Pi provider and leave Cairn
opt-in for experiments.** At the requested pause, nine of 18 planned
Zebench pairs had independent grades. Both arms passed the same three
tasks (33.3%). Zap exceeded the 32,768-token target on six of nine runs.
On the first medium task, Zap repeated a successful search 227 times and
timed out without a patch.

| Same nine tasks | Correct | Timely passes | Timeouts | Tool cycles | Median seconds | Median peak tokens |
|---|---:|---:|---:|---:|---:|---:|
| Cairn full history, low | 3/9 | 3 | 3 | 0 | 333.0 | 41,084 |
| Cairn Zap, low | 3/9 | 3 | 2 | 1 | 424.0 | 37,832 |
| Installed Pi 256K low, saved grades | 3/9 | 3 | 3 | — | 218.0 | — |
| Sol 6.2 medium, saved grades | 4/9 | 4 | 0 | — | 262.9 | — |

Zap also had one agent error with an empty patch. The sample covers
eight small tasks and one medium task. Only the two Cairn rows share
the experimental setup. Installed Pi used speculative
decoding. The six saved hosted profiles ranged from 2/9 to 4/9. Sol's extra
pass over full history was `ood-s-go-ndjson`. No new hosted calls ran.
The [direct-edit check](LOW.md#direct-edits) scored 3/8 with no prior
history to edit. It has a separate denominator.

### What the evidence supports

1. **The engine can remove live KV and continue.** Zap retired 59,916 tokens
   across nine edits on three tasks. Qwen approved eight and the host made one.
   Every following append reused the exact surviving prefix. On the passing
   `zb-qual-41f4822` run, Zap retired 38,288 tokens and peaked 3,963 tokens
   below full history. Full history also passed and finished 103 seconds sooner.
2. **No consistent memory or speed advantage emerged.** Zap had a lower
   peak on four tasks and a higher peak on five. Subtracting full history
   from Zap on each task and taking the median gives **+137 live tokens**
   and **+11.2 seconds**. The table shows each arm’s median separately.
   The four tasks with the longest historical Pi contexts all failed under
   both policies. Lower peaks can reflect stalled work. The sample is too
   small to establish equal quality or predict the remaining tasks.
3. **Low thinking coincided with fewer loops.** The first eight tasks
   had zero detected cycles in both low arms, compared
   with three full-history and four Zap sessions with cycles when thinking
   was off. On task nine, the Zap agent began repeating a successful search
   on turn 5. The separate [ticket 486 experiment](STALLS.md#what-changed-the-first-action-on-ticket-486)
   implicated an inline release request after earlier cuts. Removing that
   request alone cannot address a Pi loop already underway before any offer.

### Before reconsidering deployment

- Keep the frozen comparison intact. When the GPU becomes available again,
  finish the nine remaining medium pairs. Report both passing and regressing
  tasks, completion time, cycle counts and peak live tokens. Hard tasks
  require at least three medium passes per arm.
- In a separate run test a warning after repeated identical calls and
  results. Measure whether useful writes resume. Diagnose the missing
  final answer on `zb-imagestream-ea0b9b8` independently. Protect pending
  writes and one-time evidence when adjusting observation eligibility.
- Compare private confirmation against silent automatic eviction under
  the same memory budget. Require repeatable savings on **successful** long
  tasks with no loss of correctness or recovery before switching defaults.
  Defer a LoRA until the policy has a measurable advantage on held-out work.
  The 660-job rerun remains deferred.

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
