# A private reviewer for Harlan

15 December 2026 · [Experiment plan](REVIEWER-PLAN.md) · [Trial measurements](review_results.json) · [Machine and engine](RESULTS.md)

**Keep the notes on CPU. Borrow the GPU for a batch when it is free.** On RTX11, the rules process peaked below 29 MiB. A Qwen4 review occupied most of the card for about a minute, including 43–45 seconds to get ready. Keeping weights resident would compete with local rendering even with a very small attention cache.

The strongest synthetic result was 12 supported warnings out of 12, with no false alarms, using a 1,536-token target. That target was an exploratory stress test after the planned 8K run. These trials test which existing note should change a decision. They leave two important questions open. Can we form accurate notes from real traffic? Which alerts would actually change the operator's next action?

This trial had no live subscription, notifications, agent control or deployment. The model runs saw fabricated evidence only. The existing Harlan collector, hooks, settings and paused coding trials stay as they were.

## What the sources support

The [one-shot coverage check](review_probe.py) used Harlan 0.1.45 on Zap, with a fixed set of event kinds and one project-scoped page. It counted five briefs, four completions, three checks with an observed answer, three leader successes and two unrecorded verdicts. For **one** brief a check observed an answer after an unrecorded verdict. The instance, issuance event ID, request ID and child session linked those two facts. That could support a private note to check acceptance before relying on the result. It cannot establish that the work was rejected or that a later decision relied on it.

No brief supplied inline intent. Of 51 message observations, five had a prompt field and 23 had a text head. The probe counted field presence and lifecycle states only. It never used capture chunks, printed session content, copied it into the replay store or passed it to a model. No real pair of contradictory instructions was established. The retry example below is synthetic.

> **Before enabling automatic retries on the writer [236]**, check for a duplicate write when the first attempt commits but its response times out. The original constraint [41] was still open at the partial verdict [58]. Has that case since passed?

The four [replay controls](test_review.py) produced exactly one finding with those three references, silence after an explicit clearance, silence on a colliding project and an internal abstention on a missing component. The disposable SQLite store commits the accepted facts, pending decisions and cursor together. A lost reference, collector gap or rejected cursor invalidates the store. A verified full replay restores it. Tests cover a crash between ingest and review, duplicate pages, late corrections, reused names, dismissal, a new verdict after closure and self-exclusion.

## Two simulated work weeks

Each [sequence](review_fixture.py) contains 1,200 ordered rows and 12 checkpoints. Six need a warning, six call for silence. One missing component in each week causes an abstention before inference. The fixture supplies structured subject and lifecycle tags, including explicit checks. A host projects them to open notes. Each reviewer can choose one note or stay quiet. The host attaches that note's sources, check and decision reference to a private inbox entry. A model cannot invent a citation, run tools or send anything. It does **not** write free-form summaries or discover every trigger on its own.

The [scorer](review_grade.py) sees the answer key only after replay. A hit needs the exact dependency and trigger. A real but irrelevant citation counts as unsupported. Each pair gives supported hits out of six and false alarms on six quiet decisions. Invalid choices are suppressed and counted separately. In the case strings, `H` means hit, `M` miss, `!` wrong finding, `.` quiet and `-` abstention.

| Reviewer | Pilot | Second week | Pilot cases | Second week cases |
|---|---:|---:|---|---|
| Exact subject | 3 / 0 | 3 / 0 | `H..M.M.HH.-M` | `.HM.H-M.H..M` |
| Exact or two shared words | 6 / 1 | 4 / 1 | `H..H.H!HH.-H` | `!HH.H-M.H..M` |
| CPU Qwen3 1.7B Q8_0 | 4 / 1 | 4 / 3 | `!..H.H!HH.-M` | `!HH.!-H!H.!!` |
| Qwen4 fresh retrieval | 6 / 1 | 5 / 0 | `H..H.H!HH.-H` | `.HH.H-H.!..H` |
| Qwen4 continuing, 8,192 | 5 / 0 | 6 / 0 | `H..H.H.HH.-M` | `.HH.H-H.H..H` |
| Qwen4 continuing, 1,536 | 6 / 0 | 6 / 0 | `H..H.H.HH.-H` | `.HH.H-H.H..H` |

- Exact matching missed the external trace disclosure, related broker investigation and old icon licensing condition. A cheap word overlap rule recovered all three. It also treated phone documentation as a phone release, then confused database documentation with migration in week two. The word rule was added after the pilot.
- Fresh Qwen4 made the same phone mistake at 700. At 900 in week two it cited the old database note [12] for a signing decision instead of the failed rotation [828]. There was no false alarm on a quiet case that week, but one real issue received the wrong advice.
- Continuing at 8K avoided both wrong alerts and lost the oldest pilot issue at 1200. A fresh control offering only notes from the last 100 offsets also missed that issue. All Qwen4 runs respected explicit corrections. No duplicate deliveries or fabricated references appeared.
- The 8K sessions reached just 4,277 and 4,180 live tokens. **Zero edits** occurred. Neither the primary comparison nor the small-target follow-up established the proposed repeatable win over fresh retrieval. The latter removed the pilot false alarm but gained no pilot hit and saved little total time. It gained a hit in week two. A new held-out sequence would be needed to confirm that result.

## Cost of keeping it running

| Component | Measured on this machine | Suggested use |
|---|---|---|
| Empty filtered Harlan CLI read | 28 ms median wall, 9.1 ms mean child CPU over 12 calls | A 15-second timer would cost roughly 0.06% of one core for the child, excluding parent and collector. Wake on a signal if needed and catch up by cursor. |
| CPU rules and SQLite | 28.5 MiB peak working set, 0.26 s per 1,200 rows, 292 KiB final file | Budget 64 MiB initially for the Python parent, plus CLI bursts. Track store size and expire recoverable records. No long-run bound was tested. |
| CPU Qwen3 1.7B | 2,292 MiB peak server working set plus 29 MiB host, 5.8 to 6.0 s median decision, about four cores during a review | Skip this model and recipe. The word rule caught more and made fewer errors. |
| GPU Qwen4 35B A3B NVFP4 | About 20.3 GiB engine working set plus 365 MiB Python host, 14,625 MiB whole card ready versus about 1,195 MiB before load | Use the exclusive lease only during an available window. Leave room for the worker's 44 GiB free commit check. |
| Warm Qwen4 selection | Fresh median 569–579 ms, continuing 520–527 ms per eligible decision | Coalesce by decision, drop resolved notes before inference, batch the rest. |

The [prior rendering measurements](RESULTS.md#could-a-reviewer-stay-on-the-gpu) left just 353 MiB at the H3 peak. An 8K or 1.5K history target does little for weight residency. No simultaneous renderer test was attempted. Working sets include mapped memory. Whole-card readings include the desktop. Two-second idle CPU samples are too short to predict overnight power.

The cheapest useful next step is a private, per-project ledger of explicit brief and verdict links. A late checked answer merits an internal note. A subsequent handoff that depends on that brief is a reason to consider showing it. Route semantic connections to a lower-priority ideas list until a person confirms their usefulness. Revalidate each source against the current generation, project and offset before display. Keep stale or unsupported links silent. Never infer acceptance from process exit. Do not start a GPU worker per event.

## What live editing changed

The paired GPU arms used the same staged Qwen4 pack and tokenizer, greedy seed 42, thinking off, one generated choice token after a JSON prefix, up to 16 open notes and the eight most recent background updates. The model sees only the current options as valid. Earlier observation groups can still influence its selection. The fresh arm required zero prefix reuse. The order was fresh then continuing on the pilot, continuing then fresh on week two. Loads include handoff, parity and warmup. Each run includes two seconds idle in total wall time. The replay store gained a page receipt and duplicate-trigger check during the trial, adding 8 KiB to later stores without changing the model inputs. Every GPU worker closed and released port 8791.

| Run | New input tokens | Generated | Peak live | Review seconds | Complete seconds |
|---|---:|---:|---:|---:|---:|
| Pilot fresh | 5,651 | 11 | 542 | 6.63 | 57.57 |
| Pilot 8K | 4,277 | 11 | 4,277 | 5.88 | 56.94 |
| Second 8K | 4,180 | 11 | 4,180 | 5.86 | 55.64 |
| Second fresh | 5,564 | 11 | 527 | 6.41 | 56.03 |
| Pilot 1,536 | 4,277 | 11 | 1,677 | 5.90 | 55.78 |
| Second 1,536 | 4,180 | 11 | 1,611 | 5.93 | 56.46 |

At 1,536 the FIFO policy protected the first batch carrying each unresolved note and the newest exchange. Its 12.5% dead band allows temporary overruns. Six cuts retired 2,676 tokens in the pilot. Four retired 2,944 in week two. In both weeks the earliest pinned group survived. Each append reused exactly the prior length minus the cut. The first six post-edit comparisons matched input hashes and lengths against a cold prefill of the surviving token IDs. Those six decisions took 3.12 seconds live and 5.63 seconds rebuilt, excluding loading. They differed at 700, where the rebuild warned on documentation. The original pilot snapshot saved only actual edit points.

On week two, all seven matching inputs from the first edit onward gave identical choices. Their totals were 3.70 seconds live and 5.74 rebuilt. The week-two rebuild disabled prompt caching to force a fresh read even for consecutive prefixes. The pilot rebuild used ordinary GEN with zero reuse verified on every request. Only the matching inputs isolate a cut. The remaining requests in the rebuild runs used fresh retrieval.

Two preliminary GPU protocols failed on all 11 eligible decisions. The first exhausted a 16-token budget and the second gave invalid one-token choices after a plain prefix. Both were discarded before the paired test. An early CPU run with the integer protocol stayed silent throughout. The final protocol prefills `{"choice":"` and accepts exactly one option letter. This deliberately tests selection, without paying for free-form explanations. Durations do not predict the cost of writing prose.

GPU trial wall times totaled 625 seconds including loads, teardown and both discarded formats. The small CPU model used 516 CPU seconds for 22 selections. It chose a nonexistent option once in each sequence. Both choices were blocked. Model changes, quantization and backend are confounded in the CPU comparison. These measurements apply only to the configurations tested.

These short trials never approached the physical 262,144-token context. An edit leaves recurrent state behind. Equal visible tokens can lead to different answers. No result here demonstrates beyond-window recall or durable KV recovery. On restart rebuild from notes and authorized evidence and charge the full cold start.

## Reproduce

From the Zap root, `python -B cairn/test_review.py` runs the model-free tests. `python -B cairn/review_probe.py` is an optional read-only check on the local Zap project. It needs Harlan. Its output is aggregate counts and timing only.

For the small model, set `$model` to the local path of [Qwen3 1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf). Its SHA-256 was `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`. The temporary llama.cpp server (build 13075) used four CPU threads, 2,048 context, one slot, authentication and loopback only.

On the staged Windows host use a fresh external output directory for each arm. The [benchmark](review_bench.py) uses psutil. The [GPU runner](review_gpu.py) uses the [existing worker](worker.py) and may unload an idle managed model during handoff. Run GPU arms only in a free window.

```powershell
$py = 'C:/opt/local-llm/bench/qwen4-basalt-v0.7.1/serve-venv/Scripts/python.exe'
$out = 'C:/opt/local-llm/bench/review-' + (Get-Date -Format yyyyMMdd-HHmmss)
& $py -B cairn/review_bench.py rules pilot "$out/rules"
& $py -B cairn/review_bench.py lexical pilot "$out/words"
& $py -B cairn/review_bench.py cpu pilot "$out/cpu" --model $model
& $py -B cairn/review_bench.py fresh pilot "$out/fresh"
& $py -B cairn/review_bench.py cairn pilot "$out/live"
& $py -B cairn/review_bench.py recent pilot "$out/recent"
& $py -B cairn/review_bench.py cairn pilot "$out/cut" --target 1536
& $py -B cairn/review_bench.py rebuild pilot "$out/rebuilt" --target 1536 --source "$out/cut"
python -B cairn/review_grade.py --compare-cuts "$out/cut/report.json" "$out/rebuilt/report.json"
```

Repeat with `confirmation` and fresh directories, reversing the primary GPU order. The current snapshot writer also saves subsequent checkpoints after the first cut. Each report records per-decision references and timings. Keep the synthetic databases, model files, logs and survivor IDs outside Git.
