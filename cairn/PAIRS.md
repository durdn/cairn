# Cairn paired repository study

For the existing 14 December run, use [the checkpoint instructions](RESUME.md).
The freeze procedure below is only for a new study.

The original study uses sibling zebench at `8f429ff`, the [isolated Pi provider](PI.md)
and one worker at a time. The commands below run from the Zap root on Windows.
The low-thinking comparison has a separate freeze. The original off study
remains readable from this checkout. Only its pinned revision can resume it.

## CPU checks

```powershell
python -B -m unittest discover -s cairn -p "test_pairs*.py" -v
```

These use fabricated traces and artifacts. No model or benchmark runs during the tests.

## Freeze and run

Use the leader's 54-control report and the output directory from a successful `gate.py`
run with this build. Verify cancellation and lease recovery separately before scoring.
The synthetic gate prefills two parallel read calls so both runs receive their results
in reverse order. Qwen must read the archive and status, write the two original codes
once and finish the conversation. The fixture refuses a repeated write response.
No opening calls are supplied to scored tasks or the independent Pi smoke check.
Keep controls, gate outputs and the new study outside the source checkouts and all
candidate directories. Use a short path to leave room for Pi session filenames.

```powershell
# From Zap, set $py to the Basalt Python executable and $out to a fresh external directory.
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
Push-Location ../zebench
try {
    & $py -B -m zebench validate --track agentic --tier S --tier M --tier H --control both --report "$out/controls.json"
    if ($LASTEXITCODE) { throw 'Inspect controls' }
} finally { Pop-Location }
# The following two commands use the GPU.
& $py -B cairn/gate.py "$out/gate" --effort low
if ($LASTEXITCODE) { throw 'Inspect synthetic gate' }
& $py -B cairn/qualify.py --effort low "$out/live" cancel smoke
if ($LASTEXITCODE) { throw 'Inspect cancellation and Pi checks' }
$study = Join-Path $out 'pairs'
& $py -B cairn/pairs.py freeze $study --effort low --controls "$out/controls.json" --gate "$out/gate"
```

Freeze requires a new directory. It checks both task digests, controls, engine and gate
receipts. It saves the schedule, settings, revisions, source hashes and historical outcomes
in `plan.json`. Use `--reverse` on a separate freeze for a replication with reversed order.
The runner records the Imagestream checkout at freeze and pins the last revision and
content hashes of both GPU handoff scripts and the historical grade file, so unrelated
Studio work can continue. Zap and Zebench revisions stay pinned. Omitting `--effort`
selects the original off budget for a new study.

**Only after the operator releases the GPU for the window**, run one pair at a time or
set the maximum number of additional pairs. At 600 seconds per arm, allow up to 20
minutes per pair plus setup and grading. The worker owns lease 8791.

```powershell
python -B cairn/pairs.py run $study --gpu-released --pairs 1
# Repeat during the window. The runner stops at the applicable gate.
python -B cairn/pairs.py run $study --gpu-released --pairs 26
```

Each arm gets an empty worker directory, separate Pi settings and extension, and a
private aw configuration. Both required aw routes select that arm at the frozen effort.
Zebench copies the configuration to its own temporary home. The scheduler calls
`zebench run` with aw, Pi, one agentic task, one job and timeout 600, then
`zebench grade` on the saved patch from a fresh parent. It records process exit and
whether lease 8791 could be bound after the run. A missing close after an agent timeout
or aw output limit requires independent cleanup evidence.

An empty file named `pause-after-pair` at the study root prevents the scheduler
from starting another pair. A pair in progress finishes both arms and grading.
Inspect the reports and lease before resuming with that file removed.

Resume rechecks both arms of every completed pair. A partial task, altered evidence,
unverified cleanup, missing receipt or grading discrepancy blocks progression. Preserve
the entire directory for investigation. The runner never overwrites a failed attempt.
One exception allows the second arm after a confirmed first-arm candidate hang.
Both grades must time out with code 124 on a failing patch, and an independent
reproduction must bind the task, patch and probe log in `candidate-hang.json`.
The original arm remains scored as a failure. Both arms must pass at least three medium tasks
to extend from 18 to 27 pairs. Frontier tasks are excluded.

## In-flight status

From the current Zap checkout, `python -B cairn/progress.py $study`
rechecks the sealed prefix against the patches, regrades, cleanup receipts
and traces. It shows unfinished arms separately, with the time and size of
the last completed public turn, write proposals, cuts, retired tokens and
repeated tool results. The snapshot ignores an unterminated final JSONL
record. It cannot confirm process liveness or authorize a resume. A missing
or half-written seal during the handoff can require a second snapshot.
Use the full report at a completed boundary.

## Offline reports

```powershell
python -B cairn/pairs.py report $study > "$out/comparison.json"
python -B cairn/pairs.py report $study --markdown > "$out/comparison.md"
python -B cairn/pairs.py report $study --check-runtime --markdown
python -B cairn/stalls.py pairs $study
```

The `--check-runtime` command checks the current checkout and all recorded runtime hashes
without launching an arm. The JSON report preserves the original `revisions`
and lists the exact `expected_runtime` for continuation. A local `verification.json`
may pin a reviewed Zap commit and hashes for `pairs.py` and `pairs_verify.py`
with the plan SHA-256 and a reason. Keep the original plan, evidence and
previous reviews. Every other source hash and all settings must still match.

JSON includes per-attempt diagnostics and matched medians by historical Pi pressure.
The Markdown summary lists flips and each task's termination. Timely passes exclude agent
timeouts. First patch time uses the first successful Pi edit, write or apply_patch result
since the session header. Shell-only edits can be missed. First write proposal time is
relative to worker startup. Fresh tokens count new input. Generated tokens are separate.
A hard kill can leave only completed turns in the trace.

For low runs, `reasoning` counts private model picks. `answer_tokens` includes the
public turn delimiter and excludes the reasoning close. The turn trace records
the [physical budget split](PI.md#low-thinking). Each edit records ordered block
lengths, eligibility, the pending tail, removed spans and mapped bytes. The
verifier reconstructs the cut from the snapshot and checks the next prefix.
It trusts the worker's classification of eligible observations. The separate
[repetition diagnostic](STALLS.md) also reads the original sealed off sessions.

Historical Pi and Sol scores come from Imagestream's pinned `qwen4-agentic.json`.
Complete `core-*/run.json` hosted profiles contribute only their matching S/M/H agentic rows.
Partial runs and HTTP bounded profiles are excluded. Historical comparisons are descriptive
and use saved scores. Only the new A/B pairs enter the exact two-sided sign test.
Keep raw patches, Pi sessions, worker traces and grader output outside Git.
