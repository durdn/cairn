# Resume Cairn · Selective memory editing

**Start with the [Harlan reviewer re-ramp](RERAMP.md).** The next proposed
step is an offline CPU replay of four synthetic cases. The benchmark
instructions below preserve earlier evidence. No GPU work is scheduled.

**RTX11, 14 December 2026 · stopped at 19:16 CET.** The GPU was released.
There are 13 verified low-thinking pairs, no incomplete arm and a
`pause-after-pair` marker. Keep it in place. The operator redirected
the study to long-context usefulness and model capability. There is no
active queue. The [deployment decision](RESULTS.md) keeps the installed
Pi provider. Leave the remaining five medium tasks, the pilot grades,
training and the 660-job rerun parked.

[Low-thinking results](LOW.md) · [Repetition investigation](STALLS.md) · [Earlier results](INTERIM.md) · [Paired runner](PAIRS.md) · [Clients](PI.md)

## Low-thinking Zebench

Both arms passed the same 3/13 tasks, 0/5 medium and 0/7 historically
long. Digest `9130a630d9e5`. The current checkpoint is
`ca14-low/resume-9/medium8.json`. The filename reflects the scheduler's
maximum budget. It ran three pairs after the separately verified pair 10.
`sm.json` and `paused-9` describe the earlier stop. All new reports
are under `paused-13`. Keep raw logs, receipts, patches and controls
outside Git. Preserve the 11-pair thinking-off study unchanged.

From the current checkout, recheck all grades, receipts, the capacity
calculation and the cold next-action probe on CPU.

```powershell
Set-Location "$HOME\dev\zap"
$bench = 'C:\opt\local-llm\bench'
$low = "$bench\ca14-low"
$checks = "$bench\ca14-low-check"
$env:PYTHONUTF8 = '1'
$env:PATH = "C:\opt\local-llm\runtime\llama.cpp\current;$env:PATH"
$py = "$bench\qwen4-basalt-v0.7.1\serve-venv\Scripts\python.exe"
Get-Content "$low\resume-9\medium8.json"
Get-Item "$low\pause-after-pair"
& $py -B cairn/progress.py $low
& $py -B cairn/pairs.py report $low --markdown
& $py -B cairn/capacity.py $low
& $py -B cairn/stalls.py pairs $low
& $py -B cairn/loop_probe.py $low "$bench\ca14-tune\checks\prefill2" --prefill
```

The [separate pilot](PILOT.md) qualified the dependency gate at
`9dbf5e1` and the cold probe at `57641d2`. Two earlier diagnostics under
`ca14-tune/checks/probe` and `prefill` stopped early. Neither is scored.
The proposed six repository attempts did not run. No study was frozen
for those treatments.

### Runtime provenance

The immutable plan SHA-256 is
`9d044b064c3a558a3e34d1a1b704c643b929028608d1744ea16d34133c9c1431`.
The original low study validated 54 controls and passed the `gate2`
dependency check, retry, cancellation and synthetic Pi read/write.
Both arms use low thinking with 4,096 private tokens within 16,384 total.
A keeps full history. B uses confirmation and host fallback. Compaction,
retry and speculative decoding stay disabled.

The first stop was after pair 9. Imagestream later changed its two GPU
handoff scripts. For this continuation we used temporary sibling
checkouts of Zap `47c02f5c3bc24aa8423fe5577aceb252cc719229` and
Imagestream `071979f14e10a6befdfb78eda0127f0d6f15423c`. The handoff
input revision is `6bca6dbbf086b8b007f2d45f0828e4f73c6e7ec8`. The
historical `research/qwen4-agentic.json` requires the original CRLF bytes.
The new checkout initially produced LF. Restoring the matching file from
the working checkout satisfied its exact SHA-256. Pi, Zebench and
basalt-cairn resolved through local directory junctions. The pinned
`pairs.py report --check-runtime` verified all inputs before pair 10,
after pair 10 and at 13. The temporary checkouts were then removed.

Only if the operator chooses to continue this specific comparison, recreate
the sibling layout, verify the entire pinned report, check the GPU lease
and remove only the empty marker. The next task is `ood-m-py-dag` in BA
order. Keep the original cap and independent regrades. Never refreeze or
overwrite any attempt. The original 18-pair digest is `f65a601b0877`.
The hard tier requires three medium passes per arm. See [PAIRS.md](PAIRS.md).

The first low cold-edits pass uses `$checks\bounded` and the saved controls at `C:\opt\local-llm\bench\cairn-agentic-20261214-0109\bounded-controls.json`. Use the normal Python with Polars for [regrading](bounded_verify.py). The original Kraken checker could not import Polars in the Basalt environment. Preserve its error and the separately verified correction. The live GPU qualification logs, new control reports and all raw data stay outside Git.

## Original thinking-off checkpoint at 07:26 CET

- **Zebench Track B** has 11 sealed pairs out of the first 18, digest `32dfcb210f78`. Both arms passed the same 2/11 patches, one before timeout. Both are 0/3 on medium. Seven medium pairs remain. The hard tier is conditional.
- **Continuous desk** completed the planned comparison. Zap kept the cache small and answered through job 660. It returned 482 correct receipts. Full history returned 547 correct receipts before filling the context. Keep Cairn opt-in. The earlier synthetic 252/252 result did not predict agent reliability.
- **Track A** has 20/20 valid controls. No new bounded model attempts ran. Saved historical comparisons used no new API calls.
- **Shutdown** stopped the scheduler and its private Basalt engine. The worker and benchmark subprocesses exited. An exclusive bind and release of loopback port 8791 succeeded. GPU usage was 1,023 MiB and 4% immediately afterwards. This describes the checkpoint only.
- **Pair 12** was interrupted by request about 294.56 seconds into B. It left an empty patch. A never started. The unscored directory is `$study\interrupted-20261214-0726-imagestream-dafd6acd`, with `INTERRUPTION.txt`. Preserve it outside `pairs`. If the old study resumes, run both arms fresh. Never count the interruption as a failure or reuse that session.

## First check, CPU only

Use PowerShell 7 from RTX11. Read current working agreements in Zap, Imagestream and zebench. Work from the Zap checkout and inspect its sibling revisions. Preserve unrelated edits. The untracked Imagestream file `ciao-encounter.txt` was already there.

```powershell
Set-Location "$HOME\dev\zap"
$study = 'C:\opt\local-llm\bench\ca14'
$out = 'C:\opt\local-llm\bench\cairn-agentic-20261214-0109'
$py = 'C:\opt\local-llm\bench\qwen4-basalt-v0.7.1\serve-venv\Scripts\python.exe'
$env:PATH = "C:\opt\local-llm\runtime\llama.cpp\current;$env:PATH"
$env:PYTHONUTF8 = '1'
git status -sb
git -C ..\imagestream status -sb
git -C ..\zebench status -sb
Get-Content "$study\verification.json"
& $py -B cairn/pairs.py report $study --markdown
if ($LASTEXITCODE) { throw 'Investigate the saved evidence before proceeding' }
```

This rechecks every sealed pair against receipts and the saved grade and regrade. Expect **paused · 11 · next imagestream-dafd6acd** unless newer work has advanced the study. The evidence check works from the documentation revision. The additional `--check-runtime` check below requires the exact pinned checkout. Never freeze over this directory, bypass a mismatch or edit a seal.

| Provenance | Checkpoint |
|---|---|
| Zap | Plan `5bf47dc`, adapter and studies `685c024`, frozen generation `dca0a30727e54908feec3329532cf178c2bdea9c`. Read `resume_zap` from the external `verification.json` for the exact continuation commit. |
| Plan SHA-256 | `7af34f9941c65bbc7a40120291e797d91c89f384128d4a094e5834f69bc7e46d` |
| Engine | Zap engine changes `9ac83af`. `$HOME\dev\basalt-cairn\bin\basalt.exe` SHA-256 `b10f380a36196803006595f02f86b1e30c94194176ad92b048b2ea36de0510bd` |
| Zebench | `8f429ff3b3b94f5768218671e48ade5983b59ede` |
| Imagestream | CLI opt-in `c533583`, frozen checkout `99f11f93bdd5af12b95cc2acee8edcacc5f6cac9` |
| Pi | `e022af5bdcbe7606afad8d89440d155b92964f2d`. The built Pi utilities, aw executable and launch script are hashed in `plan.json`. |

The plan and its hash stay immutable. `verification-at-pause.json` records the grading amendment for the reproduced Go hang. `verification.json` pins the committed verifier and resume check. Only `pairs.py`, `pairs_verify.py` and the Zap commit differ from the original runtime pins. The generation sources, settings, schedule and completed attempts stay fixed.

## Original GPU handoff

Check the active Rex tabs, `nvidia-smi`, lease 8791 and operator availability again. The earlier SeedVR2 session finished before this study. Do not displace other workloads. Run a single managed engine with hidden Windows children. If parallel help is needed, use `aw-agents`. Check the five-hour Claude allowance with `harlan` before delegating to Claude. The original helper tabs used Codex and have stopped.

Use benchmark-only agent directories and synthetic or isolated source fixtures. The [archived study](ZEBENCH-PLAN.md) requires its own settings, controls and verifier. Leave the original hashes and results untouched.

## Optional continuation of the old thinking-off baseline

Use this only to finish `ca14` in a future GPU window. The runner compares the exact Zap commit as well as file hashes. The documentation revision is newer than the approved runtime. From the Zap root, use a separate sibling worktree so Pi, Imagestream, zebench and the engine resolve in their original locations. Reuse an existing checkout only after verifying it. The following setup and preflight are CPU-only.

```powershell
$pin = (Get-Content "$study\verification.json" -Raw | ConvertFrom-Json).resume_zap
$base = "$HOME\dev\zap-ca14"
if (-not (Test-Path -LiteralPath $base)) {
    git worktree add --detach $base $pin
    if ($LASTEXITCODE) { throw 'Could not prepare the frozen checkout' }
}
if ((git -C $base rev-parse HEAD) -ne $pin -or (git -C $base status --porcelain)) {
    throw 'Inspect the existing checkout before proceeding'
}
& $py -B "$base\cairn\pairs.py" report $study --check-runtime --markdown
if ($LASTEXITCODE) { throw 'Investigate the frozen runtime or evidence mismatch' }
```

Run one old pair only after a successful check and GPU handoff.

```powershell
& $py -B -u "$base\cairn\pairs.py" run $study --gpu-released --pairs 1
if ($LASTEXITCODE) { throw 'Inspect the partial attempt, worker exit and lease' }
& $py -B "$base\cairn\pairs.py" report $study --check-runtime --markdown
```

Allow about 20 minutes plus grading per pair. After pair 12, use the same command with `--pairs 6` if time permits, or progress one pair at a time. Stop at a completed boundary. At 18 pairs expect digest `f65a601b0877`. Proceed to the nine hard pairs **only if both arms score at least 3/10 medium**. Otherwise publish 18. The 27-task digest is `decd6470abb0`. Keep frontier parked. Check for worker and engine exit and a free lease at handoff.

## Evidence and follow-ups

- `$study\plan.json`, `plan.sha256`, reviews and `pairs\<id>\verified.json` are the resumption state. Each arm has isolated Pi, worker, grading and cleanup evidence. Keep raw logs, transcripts, patches and hidden checks outside Git. `$out\interim.json` and `interim.md` preserve the 11-pair snapshot.
- `$out` contains `controls.json`, `bounded-controls.json`, `gate3`, `live2`, `aw-check2`, `aw-timeout2` and `studio`. The earlier retries and initial ambiguous desk smoke remain for diagnosis.
- The accepted desk recipe is **version 1**. The directory prefix `desk2` means the second prompt attempt. For each of 12, 120 and 660, use `$out\desk2-N-verified.json` and the two `desk2-N-{off,confirm}\desk` folders. To recheck the longest pair on CPU run `& $py -B cairn/desk_verify.py "$out\desk2-660-off\desk" "$out\desk2-660-confirm\desk"`. This regenerates a temporary Git and SQLite fixture.
- Recipe 2 is separate and has CPU tests only. `desk.run(..., version=2)` exists. The pinned worker still selects recipe 1. It combines two changes in the same prompt. Test those separately in the new study and preserve the v1 traces.
- Optional bounded baseline in a later GPU window uses `& $py -B cairn/bounded.py "$out\bounded" --controls "$out\bounded-controls.json"` with a fresh output directory. Three independent runs, 8,192 output cap, 2/4 medium gate per run. It measures cold generation without cache retirement.

## Client status

[Pi](PI.md) can opt into `pi --offline --no-session -e "$HOME\dev\zap\cairn\pi-cairn.ts" --model cairn/qwen4-zap --thinking off`. Select `cairn/qwen4-off` for full history. In Imagestream, `.\bin\is-pi.ps1 --llm cairn` enables text chat and lookup. It closes the session before a Studio or separate planning handoff. The next chat starts fresh. These commands can use the GPU. Keep them out of the offline preflight.

The [Pi provider](PI.md) also supports `--thinking low`. The configured vision Director and client defaults are unchanged. Only synthetic text was used for the integration check. Do not inspect live project inputs, LoRAs or generated media. No model training or production rollout is pending automatically.
