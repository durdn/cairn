# Cairn interim results · 14 December 2026

[Resume and reproduce](RESUME.md) · [Prior synthetic results](RESULTS.md) · [Experiment plan](RERAMP.md)

**Keep the integration opt-in.** Cairn reduced live memory and extended one continuous session through 660 jobs. It lost 65 correct jobs against full history. In the first 11 repository pairs the two arms passed exactly the same patches. There is no demonstrated agentic gain over the control or the earlier Pi and hosted runs.

## What to try next

The [repetition investigation](STALLS.md) traces the stale receipts through
the saved cuts and measures repeated shell results in the 11 sealed pairs.
The operator prioritized low-thinking Zebench ahead of another long desk run.

The [revised re-ramp plan](RERAMP.md) supersedes the earlier recommendation to finish the thinking-off pairs first. Preserve the 11-pair baseline. Compare low thinking with the existing Pi and hosted grades. Isolate the stale answers on the desk by comparing actual cache eviction with and without a release prompt. Test selective retention and retrieval against automatic eviction before deciding what to train. Keep the existing 660 seed for diagnosis and reserve new seeds for evaluation.

## Git and SQLite endurance

Each trial used one continuous Qwen4 session per arm, with no reset between jobs or audits. A kept full history. B could release completed groups. Both had a 262,144-token ceiling. The 12-, 120- and 660-job trials each started fresh. The workload used scale 2, at most eight steps per job or audit, 512 output tokens per step and a shared budget of 60 seconds per scheduled job. The [desk verifier](desk_verify.py) regenerated the fixture and replayed actions against Git and SQLite.

**What a receipt means.** The model reads a signed code, looks up the routing lane and submits both. A valid submission creates a database row. The desk returns a receipt code, or simulates a timeout so the agent must look up the job's status. Success requires exactly one row for that job and the matching final code. A final message alone earns nothing. A receipt code is only meaningful with its job number.

| Recipe 1 | Correct jobs A / B | One-time questions A / B | Archive questions A / B | Final live tokens A / B |
|---|---|---|---|---|
| 12 · seed 710413 | 12 / 12 | 2 / 2 of 2 | 1 / 1 of 1 | 5,407 / 5,431 |
| 120 · seed 197421 | 120 / 120 | 23 / 23 of 23 | 12 / 10 of 12 | 58,800 / 22,384 |
| First 547 of the long run | 547 / 482 | 109 / 97 of 109 | 52 / 18 of 54 | — |
| All 660 · seed 6280197 | 547 / 482 | 109 / 97 of 131 | 52 / 20 of 66 | 261,072 / 26,701 |

The first exploratory 12-job prompt confused region and lane and scored 0/12 in both arms. Before the scored trials we explained the guide's `REGION = LANE` syntax equally to both arms. The revised 12-job check passed. At 120 B made two fallback cuts covering 39,272 tokens. Its archive score had already slipped by two.

### Where the long session broke down

| 660-job run | A · full history | B · Zap |
|---|---:|---:|
| Last primary answered | 547 | 660 |
| Correct of 660 scheduled | 547 (82.9%) | 482 (73.0%) |
| Fresh input tokens | 235,760 | 237,583 |
| Peak live tokens | 261,072 | 41,658 |
| Model / host cuts | 0 / 0 | 0 / 12 |
| Tokens released | 0 | 235,112 |
| Total edit time | 0 ms | 75.87 ms |
| Uncertain submissions | 78 | 69 |
| Rejected stale routes | 2 | 0 |
| Duplicates / attempted audit writes | 0 / 0 | 0 / 0 |
| Scheduled audits skipped | 34 | 0 |
| Elapsed | 957.25 s | 969.51 s |

A ran out of room for step 2 of job 548. B missed jobs 363, 399 and 440, then returned **the same old receipt `R77357` for every job from 486 through 660**. It belonged to job 476. For all 175 new jobs B answered immediately on step one. There were no reads, submissions or status checks for those primary requests. The last posted row was for job 485. An edit at job 454 preceded the loop and another at 571 occurred during it. The trace cannot establish the cause. The reduced tool traffic during the loop also affects memory and speed comparisons.

B got 97/97 one-time questions right when it had opened the source. It never opened the other 34, including 12 in the shared prefix. Archive retrieval was weaker even on the first 547. Full-schedule scores include skipped and unopened probes. These dependent jobs represent a single run per arm. The engine sustained a smaller cache, while the agent's work became unreliable.

For context, the [original Inkling trial](../docs/history/distance.scores.json) recorded 660/660 correct jobs, 121/131 closed-source answers, 65/66 archive answers and zero duplicates with trained weights, pins, a locator and 21 restores. Its model, prompts, memory target and recovery procedure differ. The [earlier Cairn ticket test](RESULTS.md#32k-target-inside-a-256k-window) reached 252/252 across 309,819 fresh tokens with host-pinned dependencies. Neither result predicts repository patch success.

### Check the offer timing

In the 660-job Zap trace, 654 turns offered a release and the model accepted none. There were 12 transitions from no offer to an offer. The last four coincided with premature answers at jobs 363, 399, 440 and 486. No edit executed on any of those turns. These observations motivate the [controlled comparisons](RERAMP.md). They do not identify a cause.

After setting `$py` and `$out` in [the CPU preflight](RESUME.md#first-check-cpu-only), run this read-only check on the verified fixture. Each printed row gives the job, step, post-reply live length, action and whether an edit ran immediately before the turn.

```powershell
@'
import hashlib, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
raw = (p / "trace.jsonl").read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((p / "end.json").read_bytes())["trace.jsonl"]
t = [json.loads(line) for line in raw.splitlines()]
starts = [e for i, e in enumerate(t) if e["offer"] and (not i or not t[i-1]["offer"])]
print("Offers, accepted, starts", sum(bool(e["offer"]) for e in t),
      sum(bool(e["action"].get("zap")) for e in t if e["offer"]), len(starts))
for e in starts:
    a = e["action"]
    print(e["job"], e["step"], e["turn"]["live"], a.get("tool", a.get("answer")), bool(e["edit"]))
late = [e for e in t if e["phase"] == "primary" and e["job"] >= 486]
assert [e["job"] for e in late] == list(range(486, 661))
assert all(e["step"] == 1 and e["action"].get("answer") == "R77357" for e in late)
print("Distinct late requests", len({e["prompt"] for e in late}))
'@ | & $py -B - "$out\desk2-660-confirm\desk"
```

Expect `654 0 12`, then eight tool actions followed by `R71422`, `R71422`, `R19464` and `R77357`. Expect 175 distinct late requests. The [full verifier](DESK.md#cpu-checks) independently checks the recorded actions and SQLite rows.

## Zebench Track B · 11 completed repository pairs

Each attempt used a fresh Pi session through aw, isolated settings, an independent engine and a 600-second cap including cold startup. Both arms used Qwen4-35B-A3B-NVFP4, INT8 KV, greedy seed 42, 16,384 maximum answer tokens, thinking and DFlash off, Pi compaction and automatic retries disabled. The physical limit was **262,144 tokens**. A retained history. B offered private cuts above **32,768**, aiming for **21,845**, with host fallback above **40,960**. Only eligible completed observations can expire. Protected work can grow well beyond 32K.

All 54 parent and reference controls passed. Grades use the saved patch on disk and independent regrading. A timely pass requires finishing before the timeout. The long and extreme groups use earlier Pi peak input above 65,536 and 131,072 respectively. Extreme is a subset of long.

| Cohort | n | Both | A only | B only | Neither | Net | Two-sided sign p |
|---|---:|---:|---:|---:|---:|---:|---:|
| all patches | 11 | 2 | 0 | 0 | 9 | +0.0% | 1 |
| all timely | 11 | 1 | 0 | 0 | 10 | +0.0% | 1 |
| long patches | 6 | 0 | 0 | 0 | 6 | +0.0% | 1 |
| long timely | 6 | 0 | 0 | 0 | 6 | +0.0% | 1 |
| short patches | 5 | 2 | 0 | 0 | 3 | +0.0% | 1 |
| short timely | 5 | 1 | 0 | 0 | 4 | +0.0% | 1 |
| extreme patches | 2 | 0 | 0 | 0 | 2 | +0.0% | 1 |
| extreme timely | 2 | 0 | 0 | 0 | 2 | +0.0% | 1 |

No task flipped. The sign test has zero discordant pairs and cannot distinguish the policies. `zb-qual-41f4822` passed on time and `zb-mm-595d57f` passed on disk at timeout in both arms. Both arms timed out on 9/11. Neither passed any of the first three medium tasks.

### Speeds and live memory

| Metric | A · full history | B · Zap |
|---|---:|---:|
| Public turns recorded | 1,756 | 2,437 |
| Public output tokens | 282,758 | 247,084 |
| Decode tokens/s | 96.54 | 97.72 |
| Fresh input tokens/s during prefill | 825.53 | 703.07 |
| Output tokens/s over entire attempt | 48.62 | 43.01 |
| Median peak / median final live | 62,332 / 62,332 | 54,558 / 54,558 |
| Largest verified peak | 206,419 | 130,479 |
| Median first successful Pi patch in 3 matched tasks | 75.27 s | 66.62 s |
| Model / fallback cuts | 0 / 0 | 9 / 4 |
| Tokens released | 0 | 119,288 |
| Total edit time | 0 ms | 902.43 ms |

Speeds pool complete public turns in the 11 sealed pairs. Divide token totals by the corresponding summed milliseconds converted to seconds. For wall throughput divide by total agent seconds, including startup, tools and private decisions. B's 144 private turns are excluded from public token totals. A killed turn can leave no receipt. First patch measures Pi edit or write success and may miss shell edits.

B changed live KV on 7/11 pairs. The median of paired peak changes was −4,824 tokens. Peaks varied considerably by task. In `character-creation-e8ab850a` peak live length went from 206,419 to 47,801. In `harlan-bf877430` it rose from 93,211 to 130,479. Both tasks timed out in both arms. The target offers no guarantee of a stable working set.

Tool repetition is a plausible contributor to timeouts. For example, on `zb-imagestream-ea0b9b8` B made 434 calls with only nine distinct tool and argument combinations. On `eris-6306b30b` the counts were 290 calls with 31 distinct in A and 323 with 25 distinct in B. The median recorded repeat-read count was zero. That narrow measure misses shell command repetition.

### Historical comparison on the same IDs

| Profile | Pass | Timely | Pass at timeout | Timeouts | Median s | Long pass |
|---|---:|---:|---:|---:|---:|---:|
| A | 2/11 | 1 | 1 | 9 | 600.143 | 0/6 |
| B | 2/11 | 1 | 1 | 9 | 600.145 | 0/6 |
| Pi Qwen4 256K low | 3/11 | 3 | 0 | 4 | 363.836 | 0/6 |
| Codex Sol 6.2 medium | 4/11 | 4 | 0 | 1 | 274.615 | 0/6 |
| codex gpt-6.2-astra medium | 4/11 | 4 | 0 | 0 | 182.836 | 0/6 |
| agy gemini-4-hydrogen low | 4/11 | 4 | 0 | 2 | 126.094 | 0/6 |
| codex gpt-6-luna low | 2/11 | 2 | 0 | 0 | 142.144 | 0/6 |
| agy gemini-4-neon medium | 3/11 | 3 | 0 | 2 | 339.273 | 0/6 |
| codex gpt-6.2-sol low | 4/11 | 4 | 0 | 1 | 179.522 | 0/6 |

The historical Pi run used low thinking and speculative decoding. The hosted rows come from saved grades. No new hosted inference ran. Differences in harness, decoding, time and model make these descriptive comparisons. Across the prior full 18 and 27 tasks, Pi scored 6/18 and 10/27 and Sol medium 9/18 and 12/27. The current 11 pairs are an interim subset.

### Attempt ledger

| Task | Order | A | B | B retired |
|---|---|---|---|---:|
| eris-6306b30b | AB | fail / timeout | fail / timeout | 11656 |
| harlan-2784d77d | BA | fail / timeout | fail / timeout | 19728 |
| ood-s-go-ndjson | AB | fail / timeout | fail / timeout | 0 |
| ood-s-ts-cron | BA | fail / timeout | fail / completed | 0 |
| zb-accounting-9df58f8 | AB | fail / completed | fail / timeout | 10288 |
| zb-imagestream-ea0b9b8 | BA | fail / timeout | fail / timeout | 0 |
| zb-mm-595d57f | AB | pass / timeout | pass / timeout | 6256 |
| zb-qual-41f4822 | BA | pass / completed | pass / completed | 0 |
| character-creation-e8ab850a | AB | fail / timeout | fail / timeout | 53120 |
| fxtty-abc231c6 (extreme) | BA | fail / timeout | fail / timeout | 1180 |
| harlan-bf877430 (extreme) | AB | fail / timeout | fail / timeout | 17060 |

**One grading exception.** On `ood-s-go-ndjson` A, the agent timed out and both graders hit their 60-second limit. A separate minimal reader test using the saved patch on a clean parent reproduced the hang in `Reader.fill()` with a three-second Go timeout and no hidden tests. The candidate reads into a nil buffer. The original grades and patch stay intact. The verifier requires the reproduced hang, matching patch and probe hashes and both failed timeout grades. A counts as a failure. The [checkpoint](RESUME.md) records the review and the excluded partial next pair.

## Integration and controls

- The [Pi adapter](PI.md) and Imagestream text CLI can select Cairn explicitly. The synthetic Imagestream two-turn check reused 1,270 tokens, then handed off the GPU and started fresh. No live project media or hosted vision calls were involved.
- After two unsuccessful attempts to elicit parallel opening calls, the synthetic gate supplied the two opening reads. Results arrived in reverse order. Both one-time facts survived. B cut 52,236 live tokens to 596 in 10.848 ms with model confirmation. The next append reused exactly 596. Both writes happened once despite retry. A made zero cuts. The scored repository attempts received no prefilled calls.
- A separate aw and Pi read/write smoke exercised three real turns. The 600.17-second timeout test confirmed worker and engine exit and free lease 8791 after the Windows pipe cancellation fix. CPU checks passed for 43 Python tests, 13 Pi checks and 67 Imagestream CLI checks.
- Track A has 20/20 valid controls and no new Cairn scores. Historical HTTP Basalt 64K results were 3/8 with thinking off and 3–4/8 with low thinking. A future bounded run tests independent responses. It provides no evidence about live cache cuts.
