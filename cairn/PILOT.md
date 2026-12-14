# Repetition and silent eviction on RTX11

These are focused diagnostics on tasks selected from the [first nine pairs](LOW.md).
Keep these attempts out of the frozen grades. All three use fresh, isolated
Pi sessions with low effort, seed 42, INT8 KV, 4,096 private tokens within
16,384 total per public response, a 262,144-token context and 600 seconds
including startup. Each patch receives a second grade. Leave clients and
the default provider unchanged.

## What happened before scoring

The [historical cycle](STALLS.md#low-thinking-on-the-first-medium-task)
began at turn 5. Turn 6 requested the same search twice. That completed
three matching observations in two turns, so the first warning would be
before turn 7. Across the original nine low pairs this was the only
trigger. Replay also flagged both passing `zb-mm-595d57f` runs in the
thinking-off study. Repetition can occur during useful work.

The first live replay regenerated the original calls for two turns. It
diverged at turn 3 and stopped. A subsequent launch passed the wrong
argument to the probe and stopped early. Both attempts remain unscored.
At `57641d2` the [cold probe](loop_probe.py) used the same 10,880-token
public history in both conditions. Without a warning Qwen chose a different
shell command. Adding the 44-token warning changed the next action to two
reads. Neither reproduced the old search. This shows a response to the
warning but cannot establish recovery from the original loop.

The synthetic dependency check completed exactly one write per engine.
The host rejected a repeated request for that write. Each editing mode
retired 51,640 tokens and the next append reused every surviving token.

| Policy | Before cut | After cut | Next reuse | Private decisions |
|---|---:|---:|---:|---:|
| Confirm | 52,268 | 628 | 628 | 1 |
| Silent | 52,142 | 502 | 502 | 0 |

Confirm sees the latest tool result and the release instruction before it
edits. Silent cuts before consuming the new suffix. The two before counts
refer to different points within a turn.

## Deferred comparisons

The operator stopped the broad benchmark after 13 pairs. **No scored pilot
attempts ran.** The following design and commands are retained for
reproducibility. There is no active queue. See the [decision](RESULTS.md).

| Task | First | Second | Reason for inclusion |
|---|---|---|---|
| character-creation-e8ab850a | Guard | Confirm | Zap repeated one successful search 227 times |
| zb-qual-41f4822 | Confirm | Silent | Three accepted cuts and a passing patch |
| ood-s-go-ndjson | Silent | Confirm | Three accepted cuts and a failing patch |

**Confirm** uses the existing private release question and host fallback.
**Guard** adds one system message when the same pattern of one to eight
tool calls and results occurs three times consecutively. It compares tool
names, parsed arguments, text blocks and the error bit in call order. IDs
join calls to results. A different observation ends a run, and a new user
request resets detection. The bridge never invokes a tool. An unchanged
cycle receives one warning, including when a batch completes the pattern.

**Silent** uses the same oldest eligible groups and trigger as Confirm.
Above a projected 32,768 prompt tokens, the host cuts toward 21,845
before appending the incoming suffix. The current call and its results
remain intact. There is no release question, one-token decision or resume
instruction. Protected history can exceed the target. An independent check
reconstructs the ranges using the projected size, verifies the incoming
length and checks the surviving prefix on the next append.

## What to measure

For each trial report both grades, elapsed time, peak live tokens, released
tokens, intervention counts and repeated tools. A departure is the first
subsequent call outside the repeated set of names and arguments. Time it
from completion of the triggering batch to Pi recording the next different
call. Record first successful edit or write since session start. Count
duplicates of successful write, edit and apply_patch calls by identical
arguments. This misses shell writes and semantically equivalent edits.
Replaying the rule on saved sessions measures when a warning would fire.
Only a live treatment can measure the subsequent behavior.

## Reproduce

Follow [the paired setup](PAIRS.md) for the benchmark Python, controls,
worktrees, GPU handoff and lease. Use a fresh external directory. Set
`$low` to the verified original low study. Run from the pilot revision.

```powershell
& $py -B cairn/pilot.py replay $low
& $py -B -m unittest discover -s cairn
node cairn/test-pi.mjs
```

In an available GPU window, first run the synthetic dependencies and
single-write retry in all three memory modes, cancellation and Pi smoke.
Run the probe separately. It supplies recorded tool results only after
matching the corresponding calls on the first six turns. It checks lengths
against the original receipts and compares input and output token hashes
between the two new runs. No proposed call is executed. Omit
`--gpu-released` from the probe command to verify the saved actions on CPU.
If the generated history diverges, preserve the partial directory. For a
separate cold test add `--prefill` and choose a new directory. This variant
encodes the six public exchanges with empty reasoning blocks, checks both
input hashes against the reconstructed prompts and scores only the next
action. The original recurrent state and private reasoning are unavailable.

```powershell
& $py -B cairn/gate.py "$checks/gate" --effort low --silent
& $py -B cairn/qualify.py "$checks/guard" --effort low --pilot guard cancel smoke
& $py -B cairn/qualify.py "$checks/silent" --effort low --pilot silent smoke
& $py -B cairn/loop_probe.py $low "$checks/probe" --gpu-released
```

Use the 54-control report at `$checks/controls.json`. Inspect any error
before proceeding. Freeze once, then run one or more fresh attempts.
The runner stops before the next attempt if `pause-after-attempt` exists
in the pilot directory. It verifies all saved attempts before continuing.

```powershell
& $py -B cairn/pilot.py freeze $pilot --checks $checks
& $py -B cairn/pilot.py run $pilot --gpu-released --attempts 6
& $py -B cairn/pilot.py report $pilot
```
