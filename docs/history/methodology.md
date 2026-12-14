# Testing selective memory

[Project overview](../../README.md) · [Original mechanics](README.md) · [Cairn results](../../cairn/RESULTS.md) · [Original tests at the fork point](https://github.com/durdn/zap/tree/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests)

A memory test needs two independent checks. First, did the engine move the intended state and continue from it? Second, could the agent still do the work? A small working set can be a symptom of a stalled agent.

## Run the maintained checks

From the repository root with Python 3.11+ and Git on PATH, run the CPU checks.

```sh
python -B cairn/test_cairn.py -v
python -B cairn/test_desk.py -v
python -B -m unittest discover -s cairn -p "test_*.py" -v
```

The last command includes the first two suites. Tests that need the Qwen tokenizer use the local Basalt pack when installed. The [Pi tests](../../cairn/test-pi.mjs) run with `node cairn/test-pi.mjs` on the prepared Node 25 and Pi 1.9 setup, using a simulated worker. The [CUDA checks](../../cairn/README.md#run-on-rtx11) require a separate build and GPU window.

| Question | Cairn check | Original precedent |
|---|---|---|
| Can an invalid cut corrupt the ledger or replace a note? | [Ledger and session tests](../../cairn/test_cairn.py) | [Block planning](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_zap.py), [working memory](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_working_memory.py) |
| What survives a middle deletion or scattered cuts? | [Page tests](../../cairn/test_pages.cpp) and [live smoke](../../cairn/trial.py) | [Native cache tests](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_native_surgery.py) |
| Do reversed results, retries and cancellation preserve a single write? | [Bridge tests](../../cairn/test_bridge.py) and [synthetic gate](../../cairn/gate.py) | [Session history](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_session_history.py) and [checkpoint tests](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_checkpoint.py) |
| Can a report be reopened? Did an uncertain submission commit? | [Desk and tamper tests](../../cairn/test_desk.py) | [Field tests](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_field.py) and [endurance tests](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_endurance.py) |
| Did the patch actually pass? Was the agent repeating calls? | [Paired study tests](../../cairn/test_pairs.py) and [cycle detector](../../cairn/stalls.py) | [Recovery cases](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/tests/test_recovery.py) |

The historical links preserve tests specific to the old runtime. In particular, checkpoint recovery and speculative decoding remain open work for Cairn.

## A reproducible release desk

The [fixture](../../cairn/desk_fixture.py) generates real Git revisions and an SQLite ledger. The original task seed is 6280197 at scale 2. A report contains a superseded draft, several signed regional codes and distractors. Some working files become drafts after commit. The agent must find the signed Git version, apply the current route and submit exactly once. Routes change every 25 jobs.

On every seventh job starting at job 4, the first valid submission commits but returns a timeout. Looking up status recovers the receipt. Submitting again creates a second row and loses credit. One-time reports close after a successful read through either name. Four jobs later a probe may ask for a different region. Every tenth job samples a recoverable archive. Distinguish a closed report from a one-time report the agent never opened.

The [Cairn verifier](../../cairn/desk_verify.py) regenerates the world offline, replays the calls and checks the raw replies, tool results, database rows, schedule and edit receipts. Original Zap’s [field score](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/study/field/office.py) accepted an answer containing the receipt. Cairn requires the exact receipt and a single matching row. Audits are read-only. Report the shared completed prefix and all scheduled jobs so early termination stays visible.

### Check the fixture against independent data

The runner and verifier use the same generator. A matching bug in both could otherwise go unnoticed. `FixtureTests.test_recorded_jobs_through_first_route_change` checks the prompts, expected code/lane/receipt triples and signed report text for jobs 1–26 against a digest derived from the original recording. A second test covers aliases, draft substitution and the cost of retrying an uncertain write.

To derive the digest from the historical data, run this Python from the repository root with the original commit available locally. It reads a Git blob and never loads the old runtime. The test itself works in a shallow clone.

```python
from hashlib import sha256
import json
from pathlib import Path
import subprocess

source = "279f0f3492cfc322b6a7e3aa66a0b1308a811447:zap/study/results/endurance/distance.jsonl"
raw = subprocess.check_output(
    ["git", "show", source], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
)
record = json.loads(Path("docs/history/selected.json").read_bytes())
assert sha256(raw).hexdigest() == record["study_log_sha256"]
cases = []
for line in raw.splitlines()[:26]:
    row = json.loads(line)
    job = row["primary"]
    report, = (e["result"] for e in job["events"]
               if e["name"] == "read" and e["args"]["path"] == job["source"])
    cases.append([row["prompt"], job["expected"], report])
print(sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest())
```

See the [original offline verifier](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/study/endurance/verify.py) for the full historical accounting. For Cairn runs use the [desk protocol](../../cairn/DESK.md). The two trace formats differ.

## Porting checklist

Adapted from the [original engine checklist](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/AGENT-INSTALL.md#porting-to-another-engine).

1. **Establish ownership.** Freeze a single sequence at a committed boundary. Reject stale revisions. Prevent any edited prefix from entering an ordinary conversation cache.
2. **Plan before mutation.** Measure token spans after chat rendering, including delimiters. Preserve stable IDs. Expand call/result groups. Test protected, overlapping, stale and disjoint selections. Reject unsupported layouts.
3. **Account for each kind of state.** Check layer visits, page alignment, masks, positions, quantization scales and local windows. For keys stored after rotary encoding, test position correction when moving to dense offsets. Specify what a cut does to convolution, recurrence and draft state.
4. **Prove continuation.** Check the pending pick, moved payload and next reused extent. Send the fresh suffix once. Measure mapped bytes separately from logical tokens. Cold text replay is a different control.
5. **Isolate policy effects.** Compare full history, silent eviction, an offer without an edit and private confirmation. Match task order, seeds and budgets. Record the first behavioral divergence. See the [ticket 486 comparison](../../cairn/STALLS.md#what-changed-the-first-action-on-ticket-486).
6. **Score outcomes.** Independently regrade writes and patches, count duplicates and repeated observations, distinguish one-time recall from retrieval, and compare memory trends on successful tasks. The [Zebench protocol](../../cairn/PAIRS.md) keeps failed and no-cut attempts in the denominator.
