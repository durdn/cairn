# Repeated work in Cairn

14 December 2026 · [Zebench protocol](PAIRS.md) · [Desk checkpoint](INTERIM.md) · [Next experiments](RERAMP.md)

## Pi repeated successful shell operations before memory pressure

The original 11 sealed Zebench pairs contained long runs of identical tool calls
and identical returned content. This occurred with both memory policies.
Four sessions in each arm began such a cycle before reaching 32,768 tokens
or never reached that threshold. A KV cut or a release prompt cannot explain
those onsets. Thinking was off throughout this comparison.

| Across 11 sessions | Full history | Confirmation and fallback |
|---|---:|---:|
| Sessions with a cycle | 6 | 7 |
| First cycle before pressure or without pressure | 4 | 4 |
| First cycle before a cut or without any cut | 6 | 4 |
| Completed shell results | 2,078 | 2,966 |
| Same command arguments, content and error flag seen earlier in that session | 1,582 | 2,706 |

On `zb-imagestream-ea0b9b8`, B started cycling on assistant turn 7, reached pressure
on turn 187 and never edited KV. The same successful grep and four-character
result occurred 426 times in succession. The first 180 occurred before pressure.
A alternated two calls for 371 calls.
On `character-creation-e8ab850a`, B's first edit preceded the first cycle
(turns 7 and 18). The longest run repeated one grep and its 11-character
result 607 times. Both tasks timed out in both arms.

The [detector](stalls.py) aligns each call with its result by ID. It compares
tool name, parsed arguments with sorted keys, exact returned content and error
flag. It ignores call IDs when comparing observations and breaks a cycle at a
missing result. The first cycle starts at the first of three consecutive
copies of a pattern spanning one to eight calls. The longest span may occur
later. Call order can include parallel calls within one turn. Repeated shell
results also count nonconsecutive repeats. An identical result can be useful,
for example when checking work again. These diagnostics neither change the
prompt nor retry a tool. No inference is needed to compute them.

**Test next.** Compare first-cycle position, longest span, time to first patch
and passes under matched low thinking. If either arm still loops, test a
separate assisted condition that tells the agent when the same calls return
the same observations. Never replay a command or a write. Keep that
intervention outside the unassisted comparison.

## A routing guide and a stale receipt shared the same ticket

The [original desk replay](INTERIM.md#check-the-offer-timing) verified Git
results and SQLite receipts. Following each committed answer's position
through the saved ZAP ranges adds a clue about *which* answers were copied.
All three stale codes came from jobs that refreshed the guide after a visible
route change. Each original answer still occupied live KV on the failed turn.

| Offer onset | Step | Copied from | Guide still current at the onset | Earlier incorrect copy also live |
|---:|---:|---:|---|---|
| 363 | 2 | 351 | Yes | No |
| 399 | 2 | 351 | No, revised at 376 | Yes, from 363 |
| 440 | 2 | 426 | Yes | No |
| 486 | 1 | 476 | Yes | No |

The [desk ledger](desk.py) pins the whole job containing the standing guide.
That protects the completed submission and final receipt along with the guide.
A revision makes the old group eligible. It can still survive the next cut.
At 399 the superseded source and the stale answer at 363 both survived.
The first three early replies were followed by successful new work. At 486
the agent skipped even the initial read. By the cut before job 571 there
were 85 previous unsupported primary answers with the same code. **All 85
survived that cut**, as did the original answer at 476. Another 90 primary
requests got the same code after the offers ceased.

The timing is consistent with an inline instruction disrupting tool selection
and repeated examples sustaining the wrong response. The trace alone cannot
identify the trigger. Active routing information, previous receipt examples
and recurrent state can all coexist. One test of retention would preserve a
complete guide read and its result separately from the closed submission
exchange. Protect all pending work, including a timed-out submission awaiting
status. Check both retention of the correct route and rejection of stale
answers. A new hint or a status reminder belongs in a separate treatment.

## Reproduce on the benchmark machine

Run the sealed-pair and Git/SQLite checks in [RESUME.md](RESUME.md) first.
Use only the isolated benchmark directories. These commands produce counts
and hashes without printing the commands, tool contents or messages.

```powershell
& $py -B cairn/stalls.py pairs $study
$desk = "$out/desk2-660-confirm/desk"
& $py -B cairn/stalls.py desk $desk
& $py -B cairn/boundary.py $desk 486
```

[Boundary reconstruction](boundary.py) re-encodes each visible exchange and
applies saved cuts to token IDs on CPU. It verifies every input length, answer
length, delimiter, pending length and post-cut extent up to the requested turn.
At 73, 326, 363, 399, 440 and 486 the original offer added 30 tokens. At 486
the prompt had 32,817 tokens, or 32,787 without the offer. A neutral suffix
brings the latter back to 32,817.

For a separate GPU diagnostic, add `--out <fresh-directory> --gpu-released`.
It makes one next-action prediction per variant in a fresh engine and executes
no tool calls. The original variant must first reproduce the observed action
to support a comparison. The retained text cannot reconstruct the original
recurrent state or key requantization, and equal lengths cannot prove the
historical token IDs were identical. Treat these as cold probes, never as
live edits, recovered jobs or endurance scores.
