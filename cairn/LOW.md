# Low-thinking Zebench on RTX11

14 December 2026 · [Deployment decision](RESULTS.md) · [Resume](RESUME.md) · [Paired protocol](PAIRS.md) · [Repetition](STALLS.md)

**Stopped at 13/18 repository pairs.** Both arms passed the same three
tasks (23.1%). All 26 attempts have independent regrades. The direct-edit
pass below is separate. The nine-pair results are a historical checkpoint.

## What changed in the second GPU window

The four new pairs all failed both grades. Three timed out in both arms.
The Go task completed in both arms. None of the eight sessions entered a
tool cycle. Time is in seconds. Peak is the live cache at a completed turn.
Cuts show model approvals plus host interventions.

| Medium task | Order | A result | B result | A peak | B peak | B cuts | B tokens retired |
|---|---|---|---|---:|---:|---:|---:|
| fxtty-abc231c6 | BA | Timeout 600.2 | Timeout 600.6 | 50,017 | 55,482 | 1 + 0 | 4,680 |
| harlan-bf877430 | AB | Timeout 600.1 | Timeout 600.2 | 111,072 | 81,233 | 3 + 15 | 172,544 |
| imagestream-dafd6acd | BA | Timeout 600.2 | Timeout 600.2 | 114,952 | 88,449 | 0 + 15 | 56,468 |
| ood-m-go-gitignore | AB | Fail 388.7 | Fail 361.5 | 38,363 | 33,218 | 2 + 0 | 4,080 |

Across 13 pairs A returned 12 nonempty patches and B returned nine.
A had six timeouts and B had five plus one agent error. Neither exhausted
its context. All three passes finished on time. The sign test has zero
discordant pairs (p = 1). That gives no estimate of an advantage on
tasks that one policy alone can solve. The historical Pi groups above
65,536 and above 131,072 tokens scored 0/7 and 0/3 under both policies.
All saved hosted profiles also missed the seven historically long tasks.
These groups include difficult tasks that could fail for other reasons.

Zap exceeded its 32,768 target in 10/13 sessions and lowered the peak on
7/13 tasks. Median within-task change was −320 live tokens and +0.038 s.
Of 45 cuts (14 approved, 31 fallback) retiring 297,688 tokens, 44 had
exact reuse on the next recorded append. The fxtty timeout followed the
edit without another completed turn. Reuse there remains unobserved.

### Was the physical window a constraint?

The [capacity calculation](capacity.py) adds back earlier retired tokens
at each recorded append. It includes the actual prompt and the reservation
of 16,384 tokens for a public answer or one for a private decision. This
holds the observed trajectory fixed. A model that retained everything
could naturally take a different path, as the paired control did.

Only the edited Harlan trajectory would have exceeded 262,144 slots with
all deleted rows restored. It needed up to 267,212 including the answer
reservation. It ended with an empty patch. The paired control peaked at
111,072 and produced a failing 1,964-byte patch. The edited Imagestream
run likewise returned an empty patch. At one edit, protected
history alone reached 73,634 tokens, more than twice the soft target.

The [deployment assessment](RESULTS.md) separates capacity from utility.
Digest `9130a630d9e5`. The external `ca14-low/paused-13` directory holds
the verified comparison, capacity report and cycle counts.

## Direct edits

**3/8** on one cold pass through the four small and four medium Zebench tasks.
All three passes were small. The 0/4 medium result closed the hard gate.
Six replies reached 4,096 private tokens. All eight finished within 16,384
total tokens. There were no tools or previous exchanges to retire.

| Task | Tier | Checks passed | Reasoning | Total completion | Inference s |
|---|---|---:|---:|---:|---:|
| im-join-name | S | 5/5 | 4,096 | 4,281 | 51.78 |
| im-router-image | M | 5/6 | 4,096 | 4,973 | 59.73 |
| im-progress-compat | M | 6/8 | 4,096 | 4,507 | 52.45 |
| zb-bnd-mm-kraken-end | S | 5/5 | 469 | 1,092 | 14.89 |
| zb-bnd-accounting-bitvavo | S | 6/6 | 485 | 3,174 | 39.39 |
| zb-bnd-fxtty-sprites | M | 2/6 | 4,096 | 10,548 | 120.54 |
| ood-b-py-interval | S | Syntax error | 4,096 | 5,666 | 64.55 |
| ood-b-ts-lru-ttl | M | 5/8 | 4,096 | 6,175 | 75.06 |

The eight turns used 10,800 prompt tokens, 25,530 reasoning tokens within
40,416 completion tokens, and 478.40 seconds of inference excluding startup
and grading. Completion counts include the reasoning close and final delimiter.
The [wire receipts](PI.md#low-thinking) show a forced close for each 4,096
row. For example, on `im-join-name` the second APPEND reused 4,503 tokens,
read the pending pick and the close, and generated 184 more picks.

**Grading correction.** The server Python lacked Polars and initially
recorded 2/8. Kraken failed at checker import before testing any assertions.
The grading Python passed all 20 controls. Its Kraken parent failed at 3/5
and the reference passed 5/5. Two independent grades of the unchanged
candidate both passed 5/5. The [verifier](bounded_verify.py) requires the
same prompt and answer hashes, the specific import failure, both controls
and matching regrades. It preserves the original and corrected scores.
The Python interval candidate misplaced a future import. That syntax error
reproduced in both environments and counts as a failure.

On the same eight prompt hashes the earlier no-tools 64K HTTP Basalt runs
scored 3, 4 and 4 with low thinking and 3, 3 and 3 with thinking off. Saved
hosted results with tools ranged from 4/8 to 8/8. Sol 6.2 medium passed 8/8.
No new API requests ran. Different runtimes, budgets, tools and the single
new pass preclude a claim of improvement.

## Repository comparison

The independent 54-control report covers all 27 tasks. The low-thinking
study starts with the same eight small and ten medium tasks and keeps the
three-medium-passes-per-arm gate. The [original 11 pairs](INTERIM.md)
stay separate. The first launch of `eris-6306b30b` refused to load because
available Windows commit fell below 44 GiB. There were zero model turns
and zero patch bytes. The entire attempt was parked outside the scored
directory. Both arms then started fresh under the original frozen plan.

### All eight small tasks

Both arms passed the **same three of eight** before timeout. On these IDs
the earlier thinking-off runs passed the same two tasks in each arm, one at
timeout. Both low runs added `ood-s-ts-cron`. Neither edited its cache on
that task. Both low arms returned seven nonempty patches and neither entered
a [repeated tool cycle](STALLS.md) on the small tasks.

Each task ran once per arm with an independent regrade. A retains full
history and B uses private confirmation with a host fallback. Both used low
thinking with 4,096 private tokens inside 16,384 total per public response.
Each had 600 seconds including engine load. Order alternated. The grading
comparison includes patches recovered at timeout. Times below are seconds.
The peak columns count live tokens. B cuts show model approvals plus host
interventions.

| Small task | Order | A result | B result | A peak | B peak | B cuts | B tokens retired |
|---|---|---|---|---:|---:|---:|---:|
| eris-6306b30b | AB | Fail 333.0 | Fail 424.0 | 44,547 | 54,663 | 0 | 0 |
| harlan-2784d77d | BA | Timeout 600.2 | Timeout 600.2 | 51,594 | 55,828 | 2 + 1 | 8,384 |
| ood-s-go-ndjson | AB | Fail 410.9 | Fail 470.9 | 41,084 | 37,832 | 3 + 0 | 13,244 |
| ood-s-ts-cron | BA | **Pass 226.3** | **Pass 237.5** | 24,358 | 24,038 | 0 | 0 |
| zb-accounting-9df58f8 | AB | Fail 137.1 | Fail 248.8 | 15,472 | 30,853 | 0 | 0 |
| zb-imagestream-ea0b9b8 | BA | Timeout 600.2 | No answer 553.5 | 73,852 | 73,989 | 0 | 0 |
| zb-mm-595d57f | AB | **Pass 253.4** | **Pass 227.3** | 18,202 | 26,018 | 0 | 0 |
| zb-qual-41f4822 | BA | **Pass 303.1** | **Pass 406.0** | 37,933 | 33,970 | 3 + 0 | 38,288 |

**Where editing worked.** On `zb-qual-41f4822` B made three approved cuts
and still passed. The first cut took the live cache from 33,970 to 18,546
tokens. The next append reused exactly 18,546. A also passed and finished
about 103 seconds sooner. On `harlan-2784d77d` the host cut 46,646 to 42,026
after a decline. Both attempts timed out. Cuts can shrink the current cache
while later turns still drive the peak above target.

**Where the agent failed.** On `zb-imagestream-ea0b9b8` the B worker closed
normally. The aw wrapper reported no final answer and exited with code 1.
The patch was empty. Count this as an agent error. Neither a timeout nor a
tool cycle was recorded for B. It crossed the soft target nine times but
never reached a private decision. On the final turn the engine recorded
4,096 private tokens, the forced reasoning close and an immediate stop,
4,098 tokens in all. Pi recorded a normal stop with no content blocks.
There was no final answer for the wrapper to deliver.

### First medium task

On `character-creation-e8ab850a` A ran first. It timed out after 600.168 s
with a 7,479-byte patch that failed both grades. It peaked at 86,003 live
tokens. B timed out after 600.146 s with an empty patch. Its last
recorded turn ended at 67,424 tokens. No KV edit took place.
The [cycle diagnosis](STALLS.md#low-thinking-on-the-first-medium-task)
explains why this task matters for rollout. Historical Pi and all six
saved hosted profiles also failed this task.

### Nine matched pairs

Each of the 18 original grades matched its independent regrade, including
the empty patches. The primary endpoint counts passing patches even at timeout.
Three tasks passed in both arms and six failed in both. With no
disagreements, the paired two-sided sign test gives p = 1.00.

| Same nine tasks | Patches passed | Before timeout | Timeouts | Nonempty patches | Sessions with cycles | Repeated / completed shell results |
|---|---:|---:|---:|---:|---:|---:|
| Off, full | 2 | 1 | 7 | 4 | 4 | 1,095 / 1,537 |
| Off, Zap | 2 | 1 | 7 | 4 | 5 | 2,008 / 2,201 |
| Low, full | 3 | 3 | 3 | 8 | 0 | 5 / 164 |
| Low, Zap | 3 | 3 | 2 | 7 | 1 | 226 / 398 |

Repeated results count equal command arguments, output and error flag
within a session. A cycle needs three consecutive copies of a pattern of
one to eight calls. Off and low are different runs. Effort was not
randomized. The frozen off study still contains 11 pairs. Only its first
nine task IDs enter this table.

Zap had a lower peak live token count on four of nine tasks. The median
within-task time difference was +11.2 s (B minus A). Qwen approved eight
edits and the host made one. Median edit latency
was 15.699 ms. Edit latency excludes generation and tool time. Measured
peaks use recorded turns. A timeout can cut short the last turn.

Both arms scored 0/4 on tasks where historical Pi exceeded 65,536 tokens
and 3/5 on the other tasks.
No historical session in this subset exceeded 131,072 tokens.

**Evidence.** Cohort digest `7961f1e88ba2`. In the external `ca14-low`
directory, `paused-9/comparison.json` and `paused-9/comparison.md` record
the matched analysis and saved historical profiles. `paused-9/stalls.json`
records the cycle counts. Follow the [CPU checks](RESUME.md#low-thinking-zebench)
to reverify. Raw tool calls, patches and grader logs remain outside Git.

### First sealed pair · eris-6306b30b

Both low runs finished and produced patches. Both patches failed on the
original grade and independent regrade. The historical Pi 256K low profile
and all six saved hosted profiles also failed this task.

| Effort and policy | Seconds | Patch bytes | First successful Pi edit s | Peak live | KV edits | Repeated / completed shell results |
|---|---:|---:|---:|---:|---:|---:|
| Off, full | 600.141 | 0 | — | 87,200 | 0 | 259 / 289 |
| Off, Zap | 600.156 | 0 | — | 89,240 | 1 | 296 / 320 |
| Low, full | 333.033 | 8,972 | 185.823 | 44,547 | 0 | 0 / 34 |
| Low, Zap | 424.010 | 8,072 | 176.686 | 54,663 | 0 | 0 / 37 |

Both earlier runs timed out in [cycles](STALLS.md) of alternating calls.
Neither low run repeated a shell call with identical returned content.
The low Zap run crossed the soft target on public turn 9 but never had an
eligible observation group. Its only recognized read shared a group with
other calls that the policy could not classify as disposable. That prevented
both private offers and fallback cuts, even beyond 40,960. Keep the pair
in the study. It shows a behavioral difference across runs and supplies no
evidence that eviction improved coding. One task cannot establish an effort
effect. The next pair reversed order.

## Reproduce the direct-edit result

The runner at `47c02f5` used `--effort low --repeats 1` with Qwen4 35B A3B
NVFP4, INT8 KV, greedy seed 42, DFlash off and one new 262,144-token engine
per task. For another pass, use the same Python with Polars for controls,
generation and grading. The [README](README.md#agent-sessions) has the commands.
To regrade the saved low pass without inference on RTX11, run from Zap
in the benchmark environment. Grading executes the saved candidate code.

```powershell
$checks = 'C:\opt\local-llm\bench\ca14-low-check'
$controls = 'C:\opt\local-llm\bench\cairn-agentic-20261214-0109\bounded-controls.json'
python -B cairn/bounded_verify.py "$checks/bounded" --controls $controls
```
