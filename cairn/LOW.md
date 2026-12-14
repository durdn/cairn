# Low-thinking Zebench on RTX11

14 December 2026 · [Resume](RESUME.md) · [Paired protocol](PAIRS.md) · [Repetition](STALLS.md)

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
effect. The next pair reverses order.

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
