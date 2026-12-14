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

## Low thinking on the first medium task

The first eight low-thinking pairs had no repeated shell results. That
changed on pair 9, `character-creation-e8ab850a`. Full history had five
repeated results but no cycle and produced a failing patch. Zap began a
cycle on public turn 5, roughly 57 seconds after worker startup. That turn
ended with 10,582 live tokens. The first pressure event preceded public
turn 93. By then 90 identical search results had already arrived.

The same search pipeline returned an identical 312-character successful
result 227 times in a row. The [bridge classifier](bridge.py) excludes compound
shell commands containing a pipe from automatic disposal. The only recognized
read shared a group with unclassified calls. No group became eligible
for release. Across 138 pressure events the worker issued no private
offer and made no edit.
It reached the 600-second limit without a write or a patch.
Protection explains why this trace could grow. The cycle began long before
pressure, so neither a private offer nor a KV edit started it.

This differs from the [ticket 486 experiment](#what-changed-the-first-action-on-ticket-486).
There the model produced a stale final answer instead of calling a tool.
Here it kept using a tool without advancing the task. Fixing release prompt
placement alone would miss this failure.

**Test next.** Leave the frozen comparison unassisted. In a separate
treatment detect three copies of the same call pattern and result. Tell
the agent that the observation is unchanged and ask for a different action.
Measure time to the next distinct call, first successful edit, patch grade
and duplicate writes. Never replay a command or write automatically. Keep
the stall detector separate from the decision to discard observations.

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

## What changed the first action on ticket 486

**Only the original release request after replaying the 11 earlier cuts
produced the old receipt.** Replacing just that request with an equal-length
neutral suffix restored the read. The shorter prompt also restored it.
Feeding the surviving tokens to a cold engine failed to reproduce the bug.

| How the engine reached ticket 486 | Original offer · 32,817 | Offer omitted · 32,787 | Neutral suffix · 32,817 |
|---|---|---|---|
| Surviving tokens in one append | Read job-486.log | Read job-486.log | Read job-486.log |
| Saved exchanges with 11 actual KV edits | Answer R77357 from job 476 | Read job-486.log | Read job-486.log |

Each cell is one next action in a fresh engine. All six used identical
engine binaries and arguments, greedy seed 42, recipe 1, thinking off and
a 512-token cap. The three prompt hashes matched across rows. The edited
runs each read 237,454 IDs through the last cut, retired 215,768 and reused
21,686. The final append read another 11,131 IDs or 11,101 without the offer.
Every edit matched its planned ranges and before/after counts. No edit ran
on the measured turn. No proposed action was dispatched.

Changing the final offer was sufficient to change this prediction at the
same length and with the same earlier edits. The result supports keeping
release decisions separate from the task. The rows also differ in exposure
to discarded text, recurrent state, prefill boundaries and KV relocation.
They cannot distinguish those effects or establish a defect in the KV
implementation. This tests the **start** of the loop. It does not show
whether removing the offer would recover an already stuck agent, prevent
other failures or change the final score. The earlier Pi shell loops used
a different protocol.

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

For a separate GPU diagnostic in an available window, add
`--out <fresh-directory> --gpu-released`. The default supplies only the
surviving prefix. Add `--prior-edits` to feed saved exchanges in chunks
through each original cut. Each chunk produces one unused, uncommitted pick.
The next append supplies only the fresh suffix after relocation. This mode
stops if the original variant fails to reproduce. Both modes re-encode
historical text. Matching lengths cannot prove identical historical IDs,
and prefilling the saved answers differs from decoding them one by one.
Keep probes out of the endurance results.

The two external directories under `ca14-low-check` are `boundary486`
and `edited486`. Each holds a plan, engine metadata and the action per
variant. The edited runs also retain `prefill.json` with all 11 receipts.
Rebuild both plans and check the recorded actions, engine hash, positions
and edit receipts offline on RTX11 with the following commands. These
checks rely on the saved action records. They perform no new decoding.

```powershell
$checks = 'C:\opt\local-llm\bench\ca14-low-check'
& $py -B cairn/boundary.py $desk 486 --check "$checks\boundary486"
& $py -B cairn/boundary.py $desk 486 --prior-edits --check "$checks\edited486"
```
