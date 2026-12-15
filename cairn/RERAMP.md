# Cairn re-ramp · Ideas across tasks

15 December 2026 · [Reviewer results](REVIEWER.md) · [Original experiment](REVIEWER-PLAN.md) · [Paused benchmarks](RESUME.md)

**Can Cairn notice that the work one agent is doing gives another agent a useful shortcut, experiment or new direction?** The operator wants the other half of the background reviewer idea. A warning asks someone to revisit a decision. An idea offers a possibility even when everything is going well. Give ideas a quiet private inbox of their own.

**Ramp-down state.** The operator is using the GPU. Leave it alone until explicitly released again. No Cairn worker or lease was active at handoff. The idea experiment was interrupted before inference started. No listener, notification service or agent integration was installed. Start on CPU. Keep the 13-pair Zebench pause intact.

## What we learned

Commit `5845a4e` contains the [synthetic replay](review.py), [fixtures](review_fixture.py), [grader](review_grade.py), [measurements](review_results.json) and [bounded Harlan probe](review_probe.py). The four original controls and the 79-test suite passed. There is no need to redo the benchmark to begin.

- Across two simulated weeks, exact rules caught 6/12, word matching 10/12, CPU Qwen3 1.7B 8/12, fresh Qwen4 11/12 and continuing 8K Qwen4 11/12. The exploratory 1,536-token target caught 12/12 without false alarms. The 8K runs never edited. The smaller target needs independent confirmation.
- The model chose one existing note by letter. The host supplied the check and citations. This leaves discovery, writing useful notes and judging novelty untested. The one-token budget in [review_bench.py](review_bench.py) cannot measure idea generation.
- The CPU process peaked below 29 MiB. Qwen4 took about 44 seconds to load and occupied roughly 14.3 GiB of whole-card VRAM when ready. Keep notes and evidence references on CPU. Batch inference only in an authorized window. Any future worker must use the existing exclusive lease, close on exit and verify release of port 8791.

### Real history after the commit

A one-off local replay in the Zap checkout used 68 filtered Harlan events, five briefs and three native sessions. Two Qwen4 passes saw nine historical checkpoints with anonymized identities and bounded topic labels. These were exploratory judgments on the same history. They used no cache cuts. The ad hoc driver was not saved. The checked-in probe counts coverage only. No raw session data belongs in Git.

1. Joining by session would have credited five briefs with success. Explicit links supported three. Two briefs even shared a completion timestamp. The first model pass spotted an unconfirmed acceptance and also invented a worker/session mismatch. Resolve identities in code.
2. Passing synthetic checks preceded an actual routing preflight failure. The first pass missed the connection. A second pass with clearer identity semantics and hand-written topic labels noticed it, repeated it and missed the earlier acceptance issue. Attribute the extra clues to the host. An unrecorded verdict proves neither failure nor closure.
3. A GPU qualification question was worth checking against later records. The [integration evidence](INTERIM.md#integration-and-controls) documents a real smoke test and teardown. A missing keyword alone cannot show that work was skipped. Later evidence belongs in a separate retrospective check.

## What a good idea might look like

These are **author-written examples** inspired by the work streams. No model generated or validated them. Check for existing implementations before surfacing them. Keep these out of the blind evaluation prompts.

- **Pi cancellation × paired benchmark isolation.** Could the next worker start double as a cleanup test for the last one? In a disposable CPU fixture cancel a fake worker during a reply, then try acquiring its test lease from the other arm. Check that the successor gets a clean transcript. Compare with existing [bridge](test_bridge.py) and [pair](test_pairs.py) tests first.
- **Desk replay × reviewer evaluation.** The desk verifier already deals with stale evidence arriving amid unrelated work. Could it supply harder reviewer cases? Convert one synthetic desk dependency into an event sequence with a late correction. Score whether the reviewer retires its suggestion before the handoff.
- **Routing preflight × synthetic fixtures.** Could the synthetic harness consume the same generated routing settings as the benchmark launcher? First inspect the existing route tests. If both already check the same failure, suppress the suggestion or identify a genuinely missing boundary.

## First CPU cycle

1. Run `python -B cairn/test_review.py` from the checkout root. Inspect `review_probe.py` and the [event contract and privacy rules](REVIEWER-PLAN.md#use-the-existing-collector). Build a small reproducible, offline idea replay under `cairn/`. Keep its scoring separate from warning accuracy.
2. Start with fabricated project-scoped pages. Include independent tasks sharing a failure mode, a reusable artifact, a surprising connection across different terminology, similar words with unrelated causes, a suggestion already implemented, a dismissed idea and a second project with colliding names. Reserve another unseen sequence. Do not feed expected links or later evidence to any reviewer.
3. At a handoff or a natural pause, retrieve candidate pairs across distinct tasks within one project. Compare simple content-word overlap and shared artifact references against fresh model review later. Save at most one idea per checkpoint or stay quiet. A proposal needs **two attributable earlier facts from different tasks, the inferred connection, a cheap next experiment and what result would make it worth pursuing**. Distinguish evidence from speculation. Reject invalid citations before display.
4. Coalesce repeats by task pair and proposed action. Retire ideas when later evidence makes them redundant. Respect dismissals until material new evidence arrives. Test replay, restart, source erasure and changed attribution. Do not count a rejected delivery as useful.
5. Present a short digest with the strongest examples and one rejected near miss. Ask the operator which were new and worth trying, already known, wrong or distracting. Report these judgments separately from citation validity, duplicates, latency, memory and inference cost. Do not claim usefulness from topic overlap alone. If the cheap baseline is enough, stop there.

For a bounded real replay, stay in the same project and use the read-only Harlan events cursor with a frozen filter. Process arrival order and validate project and kind before projection. Link by instance, child lifetime, issuance event and request. Keep the native session separate. Restrict model input to local, sanitized facts. Treat observed text as untrusted. Exclude capture chunks, secrets, raw transcripts, reasoning, unrestricted paths, the reviewer's own activity and live Imagestream content or media. Keep private state outside Git. No hosted inference, continuous observation, external communication or automatic action.

Once GPU time is explicitly available, try a short local generation budget on the same evidence. Compare fresh retrieval with continuing memory only if useful ideas survive human review. Keep prompts, retrieval and output allowance matched. Count cold starts. Verify actual edits before attributing a benefit to Cairn.

## Paste after reset

> Read `cairn/RERAMP.md` and `cairn/REVIEWER.md` in the Cairn checkout. Start the CPU-only idea discovery cycle. Build and test a bounded replay that connects work across tasks, cites both sources, proposes a small experiment and stays quiet on redundant or unsupported suggestions. Show the strongest examples and one rejected near miss. Keep ideas separate from warnings. No GPU until I explicitly release it, no deployment, live subscription, session export, settings changes, training or Zebench runs. Preserve unrelated work, commit and push completed changes.
