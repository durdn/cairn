# Continuous Cairn release desk

The [fixture](desk_fixture.py) generates the reports, Git revisions and
SQLite effects from the original Zap desk. The [Cairn protocol](desk_protocol.py)
defines prompts and action parsing. The [test guide](../docs/history/methodology.md)
shows how we check compatibility with the first 26 recorded jobs and which
scoring rules differ.

The caller supplies a fresh, started 262,144-token engine and its codec to
`desk.run(engine, codec, out, mode, jobs, seed)`. It owns the lease, startup,
shutdown and engine provenance. Give each trial an empty Path outside Git.
The worker puts this directory under its output as `desk`. A process restart
requires a new directory and a fresh trial. Verify both shorter traces before
starting the endurance pair.

The initial study uses recipe 1. In a separate follow-up, `version=2` repeats
a short instruction at the start of each job and audit in both arms. It puts
the release decision before the current task in the confirmation arm and
asks for an explicit true or false. The host still cannot supply missing facts,
choose calls, reject a guessed answer or retry a failed write on the model's
behalf. Compare only trials with matching recipes. The verifier checks the
prompts against the recorded version and rejects mixed pairs.

| Jobs per arm | Seed | Arm seconds | One-time probes | Archive probes |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 710413 (worker smoke) | 720 | 2 | 1 |
| 120 | 197421 | 7200 | 23 | 12 |
| 660 | 6280197 | 39600 | 131 | 66 |

Both arms use scale 2, up to 8 steps per primary or audit and 512 generated
tokens per step. The shared wall budget is 60 seconds times scheduled jobs,
starting after fixture and session initialization. Check it before and after
each append. A late reply cannot trigger a tool or score. A blocking engine
can overrun the deadline. The caller owns process cancellation.

## CPU checks

From the checkout root, with Python and Git on PATH, use the test script
or pass one or two trial directories to the verifier. These commands load
no weights. Verification writes only to a temporary fixture.

```powershell
python -B cairn/test_desk.py -v
python -B cairn/desk_verify.py "$off/desk"
python -B cairn/desk_verify.py "$off/desk" "$confirm/desk"
```

Each arm writes its instructions and budgets to `config.json` before the
first job. `trace.jsonl` contains raw replies, actions, results and receipts.
`rows.json` captures the final SQLite tables. `end.json` records digests,
termination, pending work and token totals. Retain all artifacts externally,
including partial logs and `failed.json` on exceptions. A failed trial cannot
enter a pair. The verifier regenerates the Git history and database and
checks the raw actions, prompts, schedule, exact tool results, rows, release
ranges and continuation receipts. It trusts recorded tokenizer lengths and
engine measurements. Digests detect accidental changes. They provide no
independent proof of inference or hardware identity.

## Policy and scores

- A single JSON object requests one tool or returns an answer. Truncation
  and malformed replies consume a step without executing anything. A final
  step's tool result carries into the next request. A primary without a
  final answer skips its audit. Count all scheduled probes in the denominator.
- A completed request and its tool exchanges form one release unit.
  Protect unfinished work, any task carrying a pending call, the latest
  signed read marked one-time and the last standing guide until visibly
  revised or replaced. Apply these rules in both arms. Only `confirm`
  offers cuts above 32,768 and permits fallback above 40,960 toward 21,845.
  Execute a staged release only on the next reserved append.
- Success requires exactly one row and the exact receipt after trimming
  outer whitespace. An audit needs the exact code and zero attempted writes.
  The desk rejects audit submissions before dispatch. Classify one-time
  reports by availability when the question arrives. A stale route means
  a rejected submission using the immediately preceding guide's lane.
  Repeated reads count repeat paths within each primary or audit.
- Scores use [correct, total]. The common prefix covers days settled by
  both arms, including step-limit failures. The full schedule credits a
  completed primary if its audit was interrupted and gives no credit for
  missing work. `days` counts settled days. `last_completed_job` identifies
  the most recent primary with a final answer. Read `reason` and `pending`
  for a time or context stop. These dependent jobs belong to one session.
