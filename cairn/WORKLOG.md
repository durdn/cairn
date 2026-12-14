# Cairn worklog and handoff

## 14 December 2026 · Selective memory editing

The [revised plan](RERAMP.md) prioritizes selective retention and retrieval.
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

## Integration status

| Consumer | Current interface | Missing work |
|---|---|---|
| Cairn harness | [engine.py](engine.py) owns one text process over stdin/stdout with `CAIRN`, `APPEND` and `ZAP`. | The benchmark supplies the task boundaries. There is no interactive provider or persistent session recovery. |
| Pi | [pi-qwen.ts](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/ops/local/pi-qwen.ts#L205-L325) registers the existing streaming OpenAI-compatible providers and manages the GPU lease. | Add a separate provider with session identity, incremental history, streamed responses, tool call/result pairing, cancellation and reset. |
| Imagestream | [Chat](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/app/server/chat.ts#L502) and [Director](https://github.com/durdn/imagestream/blob/1142a7b73d80fee4e583431b00164674224d6356/app/server/director.ts#L375) use local HTTP chat completions. Cairn reuses the GPU handoff only. | Text Chat could use the future bridge. Director also needs vision support and separate validation. |

Simply replacing the Basalt executable or changing the URL will not activate Cairn. Ordinary requests never enter its private session. Replaying a full transcript after a cut would bring retired material back. Cairn currently runs with thinking and speculative decoding off.

## Next steps

1. **Build an opt-in Pi text provider first.** Keep the engine and session bridge in Zap. Start with one disposable benchmark session per task. Assign GPU lease ownership to one component. Keep the existing Pi provider and defaults intact. Handle shutdown, cancellation and diverging history by explicitly discarding stale state.
2. **Test tool boundaries before real repository runs.** Use synthetic tool fixtures with two overlapping dependencies, out-of-order results, retries and a cancelled call. Preserve user instructions, unresolved calls and paired results. Verify that only completed eligible work can expire, that an append sends only fresh IDs and that private memory actions never appear as user-visible tools.
3. **Measure agent quality.** Run the same 27 repository tasks with editing off and on, using the same build, tools, thinking mode, 256K limit and 600-second task budget in both arms. Start at a 32K target. Grade patches on disk and track regressions, timeouts, repeat reads, time to first patch, peak live tokens and host interventions. The old 10/27 is historical context because it used different decoding settings.
4. **Decide on training and wider rollout from those results.** Compare prompt-only decisions to the fallback and review failed choices before spending GPU time on an adapter. Test Imagestream text Chat separately. Leave vision and DFlash2 disabled on this path until their state handling has dedicated tests.
