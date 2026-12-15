# Cairn worklog and handoff

## 15 December 2026 · Ideas across tasks

The [pilot results](REVIEWER.md) cover selection of existing notes. The [next re-ramp](RERAMP.md) records the real replay observations and proposes discovery of new ideas across tasks. The GPU is reserved for the operator. No background service was started.

## 14 December 2026 · Refocus on session review

The [reviewer plan](REVIEWER-PLAN.md) uses Harlan's project-scoped evidence to
test whether a reviewer can catch forgotten constraints across sessions.
Begin with synthetic replay and a rules baseline. The [earlier plan](ZEBENCH-PLAN.md)
remains available for interpreting the coding and endurance results.
This is a proposal. No reviewer or capture hook was installed.

## 14 December 2026 · Second GPU window, 17:54–19:16 CET

- Restored all runtime pins in isolated checkouts. Pair 10 passed the
  evidence and cleanup checks before scheduling further work. The
  operator redirected evaluation toward useful long-context behavior
  and model capability. Stopped at the next complete pair, 13, with
  [all 26 grades verified](LOW.md). No further work is queued.
- Added benchmark-only repetition warnings and silent oldest-eligible
  eviction. The [live synthetic checks and loop probe](PILOT.md) tested
  the mechanism. Neither cold prediction reproduced the old search.
  No pilot repository grades, new marathon, training or rollout.
- [Capacity and deployment](RESULTS.md) distinguish physical window
  exhaustion, memory savings and correct work. Keep the installed
  Pi profile. The GPU lease was free after shutdown.

## 14 December 2026 · Repository layout

Cairn is the active implementation. The [historical notes](../docs/history/README.md)
preserve the original Zap design and point to the exact source, tests and
training recipe at the fork point. The [desk fixture](desk_fixture.py)
now runs directly in Cairn. Regression tests cover the original prompts,
signed reports and expected outcomes through the first route change.
The saved 12-job pair replayed on CPU at 12/12 for each arm.
At this point the nine-pair benchmark was paused in its original checkout.

## 14 December 2026 · Low-thinking Zebench

[Results and deployment decision](RESULTS.md) · [Task scores](LOW.md) · [Repetition investigation](STALLS.md) · [Handoff](RESUME.md)

- Restored low thinking in the isolated Qwen4 provider. The 4,096-token
  private budget fits inside the 16,384-token response allowance. Added
  accounting for forced closes, host cuts and the next append after each
  edit. The live synthetic check retained both dependencies, cut 52,240
  tokens to 596 and reused 596. Cancellation and single-write retry passed.
- Validated 20 direct-edit controls and 54 repository controls. Graded the
  eight cold edits. A missing Polars import in the server Python caused a
  false failure. Both independent regrades of the unchanged Kraken answer
  passed under the grading Python. Preserved the original 2/8 and the
  verified 3/8 result.
- Froze the separate `ca14-low` study at `47c02f5`. The first launch was
  refused before inference because available Windows commit was below
  44 GiB. Kept its empty attempt outside scoring. Started both sides fresh
  at 11:35 CET. The first pair verified at 11:49.
- Used six isolated next-action predictions on the saved ticket 486 history.
  Only the original inline offer following the 11 prior edits reproduced
  job 476's stale receipt. Both prompt controls restored the read. The
  probes dispatched no tools. The long desk stayed parked.
- Started the remaining small and medium schedule at 11:56. Added a
  read-only [progress check](progress.py) and an offline
  [receipt check](boundary.py) without changing the running checkout.
  All 53 Python and 14 Pi tests passed. Strict TypeScript checking passed.
  The original 11 thinking-off pairs verified at digest `32dfcb210f78`.
- At 13:29 both arms had passed the same three of eight small tasks. At
  13:41 the operator requested the GPU. Set `pause-after-pair` while the
  second arm of pair 9 was active so its patch and independent regrade
  could be preserved.
- At 13:49 the scheduler stopped after pair 9. Both medium attempts timed
  out. Zap repeated the same successful search 227 times, starting on turn 5
  before any pressure. Across the nine pairs, full history and Zap passed
  the same 3/9. Eight model approvals and one host edit retired 59,916
  tokens. All nine next appends reused the expected prefix. Keep the
  installed Pi default. Leave the 660-job rerun and training deferred.
- Verified that the scheduler, workers and engine had exited. An exclusive
  bind and release of loopback port 8791 succeeded at 13:49:41 CET. The
  device then reported 2,043 MiB in use and 8% utilization. The marker
  remains in place. Pair 10 never started. The CPU report checked the
  pinned runtime, all 18 grade and regrade pairs, and each cleanup receipt.
  The nine-pair digest is `7961f1e88ba2`. Saved the comparison and cycle
  counts in `C:\opt\local-llm\bench\ca14-low\paused-9`. Resume with
  `fxtty-abc231c6` only in a new GPU window.

## 14 December 2026 · Selective memory editing

The [revised plan](ZEBENCH-PLAN.md) prioritized selective retention and retrieval.
The [offline trace check](INTERIM.md#check-the-offer-timing) found zero acceptances
in 654 desk offers. All 12 cuts came from the host. The last four offer periods
began with stale receipts. Separate the prompt from the edit, test low thinking
and compare against automatic eviction before training. The original 11 pairs
remain frozen. No further inference ran during this review.

## 14 December 2026 · Paused at pair 12

[Resume here](RESUME.md) · [Results and recommendations](INTERIM.md) · [Pi and Imagestream](PI.md)

The private Pi provider and Imagestream CLI handoff work on synthetic text.
Both arms passed the same 2 of 11 repository tasks. Zap reached job 660
with 482 correct receipts. Full history reached 547 with all 547 correct.
The operator stopped the next pair and the GPU lease was released at 07:26 CET.
The earlier build notes below describe the state before these integrations.

## 13 December 2026 · First working build

13 December 2026 · [First working build](https://github.com/durdn/zap/commit/9ac83afa192e0f1e1d5b26ff2e6df816184edb43) · [Results and graph](RESULTS.md) · [Build guide](README.md)

**Ready today** — an isolated Qwen4 text benchmark on RTX11. The cache editor and Python session interface work. Pi and Imagestream still use their existing providers. No Qwen LoRA was trained, loaded or needed for these trials.

## Run the 256K experiment

Paste this into PowerShell 7.4 or newer on RTX11 from any directory. The previous run took about four minutes. It takes the shared GPU lease and can unload idle managed models. It runs 252 synthetic tickets, closes the engine and checks the recorded results. It does not start an interactive chat or change the default provider.

```powershell
$cairn = "$HOME\dev\zap\cairn"
$out = "C:\opt\local-llm\bench\cairn-$(Get-Date -Format yyyyMMdd-HHmmss-fff)"
& "$cairn\run.ps1" -Runtime "$HOME\dev\basalt-cairn" -OutDir $out `
    -Mode confirm -Memory med -Context 262144 -PinOpen -Backstop `
    -Tickets 252 -Lines 58 -Delay 35 | Out-Null
python -B "$cairn\report.py" $out
```

The report includes the run directory name. `commits` counts all cache edits and `assists` counts the subset made by the host. Check `reason` and `turns` before interpreting `correct`. A run can answer every attempted question correctly and still stop early. Inspect `$out\trial.err` and `$out\engine.log` if startup fails.

For a quick GPU test, run the following block separately. It checks the CUDA moves, a middle cut, two scattered cuts and reuse of the remaining prefix. Look for both `retained_exact` and `protected_exact` to be true.

```powershell
$cairn = "$HOME\dev\zap\cairn"
$out = "C:\opt\local-llm\bench\cairn-smoke-$(Get-Date -Format yyyyMMdd-HHmmss-fff)"
& "$cairn\run.ps1" -Runtime "$HOME\dev\basalt-cairn" -OutDir $out -Smoke | Out-Null
python -B "$cairn\report.py" $out
```

To audit the original 256K trial without using the GPU, run this while its local trace is available.

```powershell
python -B "$HOME\dev\zap\cairn\report.py" "C:\opt\local-llm\bench\cairn-20261213-1921-med"
```

## Worklog

1. **Reviewed the baseline.** Plain Pi used Basalt Preview at 256K with low thinking, INT8 KV and DFlash2 depth eight. The earlier repository study passed 10/27. Of 1,141 assistant turns, 846 exceeded 32K input. The six tasks over 128K failed on both Qwen and Sol. Five of those Qwen sessions timed out.
2. **Ported [Zap](https://timkellogg.me/blog/2026/12/10/zap).** Kept the custom engine source, policy and harness in this fork. [prepare.py](prepare.py) exports pinned Basalt `ac31618ac8fc` and applies [the engine changes](engine). The built executable is at `$HOME\dev\basalt-cairn\bin\basalt.exe`. Rebuilding requires a fresh output directory.
3. **Verified the edits.** The CUDA tests passed 16 combinations. A live edit reduced 11,095 tokens to 75 and mapped KV from 132 to 52 MiB. The following turn reused all 75 tokens and read 27 new ones. Qwen's recurrent state still carries past influence. Releasing a span cannot guarantee forgetting.
4. **Tuned the policy.** Tested model-selected cuts, explicit suggestions, confirmation, FIFO and no edits. Longer delays exposed stale notes, truncated responses and missed releases. Added host protection for open items and an optional fallback for completed work.
5. **Ran the comparison.** The pinned 32K trial read 309,819 fresh tokens in a 256K window. It finished 252/252, including seven recalls 35 turns later. Qwen accepted 13 proposed cuts and the host made six. The separate eight-task coding test passed the same three tasks with FIFO and with editing off. [All 16 run summaries](results.json) include the failed pilots.

## Learnings

- **Separate the ceiling from the target.** `-Context 262144` is the hard limit. `-Memory med` requests 32,768 live tokens. Use `-Target N` to override the preset. The harness proposes a cut toward 21,845 when the projected input exceeds the medium target. With `-Backstop`, a turn that ends above 40,960 without a model cut can trigger a host release. Protected evidence can keep the live count above target.
- **The host knew what to retain.** Without pinned evidence, the confirmation policy missed all three delayed probes whose original sources were gone. With pins alone it scored 62/62 and then filled the window before completing 72 turns. Pins plus the fallback completed 72/72. Real tool dependencies are harder to identify.
- **Keep training separate from the cache mechanism.** The current pack uses its original weights. CUDA performs the edit. The model sees a prompt and can accept a proposed cut. The existing Inkling adapters target a different model and action interface. A future Qwen LoRA could teach better choices if matched agent runs show recurring policy mistakes. It would need Qwen-specific training examples and a held-out evaluation.

## Integration status on 13 December

| Consumer | Current interface | Missing work |
|---|---|---|
| Cairn harness | [engine.py](engine.py) owns one text process over stdin/stdout with `CAIRN`, `APPEND` and `ZAP`. | The benchmark supplies the task boundaries. There is no interactive provider or persistent session recovery. |
| Pi | [pi-qwen.ts](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/ops/local/pi-qwen.ts#L205-L325) registers the existing streaming OpenAI-compatible providers and manages the GPU lease. | Add a separate provider with session identity, incremental history, streamed responses, tool call/result pairing, cancellation and reset. |
| Imagestream | [Chat](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/app/server/chat.ts#L502) and [Director](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/app/server/director.ts#L375) use local HTTP chat completions. Cairn reuses the GPU handoff only. | Text Chat could use the future bridge. Director also needs vision support and separate validation. |

Simply replacing the Basalt executable or changing the URL will not activate Cairn. Ordinary requests never enter its private session. Replaying a full transcript after a cut would bring retired material back. Cairn currently runs with thinking and speculative decoding off.

## Original next steps on 13 December

1. **Build an opt-in Pi text provider first.** Keep the engine and session bridge in Zap. Start with one disposable benchmark session per task. Assign GPU lease ownership to one component. Keep the existing Pi provider and defaults intact. Handle shutdown, cancellation and diverging history by explicitly discarding stale state.
2. **Test tool boundaries before real repository runs.** Use synthetic tool fixtures with two overlapping dependencies, out-of-order results, retries and a cancelled call. Preserve user instructions, unresolved calls and paired results. Verify that only completed eligible work can expire, that an append sends only fresh IDs and that private memory actions never appear as user-visible tools.
3. **Measure agent quality.** Run the same 27 repository tasks with editing off and on, using the same build, tools, thinking mode, 256K limit and 600-second task budget in both arms. Start at a 32K target. Grade patches on disk and track regressions, timeouts, repeat reads, time to first patch, peak live tokens and host interventions. The old 10/27 is historical context because it used different decoding settings.
4. **Decide on training and wider rollout from those results.** Compare prompt-only decisions to the fallback and review failed choices before spending GPU time on an adapter. Test Imagestream text Chat separately. Leave vision and DFlash2 disabled on this path until their state handling has dedicated tests.
