# From Zap to Cairn

[Cairn today](../../README.md) · [Test methodology](methodology.md) · [Original source tree](https://github.com/durdn/zap/tree/279f0f3492cfc322b6a7e3aa66a0b1308a811447) · [Tim Kellogg’s article](https://timkellogg.me/blog/2026/12/10/zap)

Tim Kellogg’s [Zap](https://github.com/tkellogg/zap) asked a practical question. If an agent reads a large build log, finds the failing check and runs a focused test, why keep the whole log in attention? A useful agent should be able to discard the log, retain the test and leave itself a note about what to do next.

Cairn takes that idea to Qwen4 and Basalt. This page records how the original Inkling 2 Mini experiment worked. Its scores, model hooks and checkpoint behavior belong to the historical implementation at [`279f0f3`](https://github.com/durdn/zap/commit/279f0f3492cfc322b6a7e3aa66a0b1308a811447).

![Original Zap example showing instructions, a test and a progress note surviving removal of the build log](zap.svg)

## Why edit live memory?

Attention uses cached keys to find relevant positions and values to retrieve information from them. When a later token is computed, it can incorporate information from earlier tokens. If an engine removes the earlier rows and retains the later rows, it preserves some of that computation. Re-encoding the shorter transcript gives the surviving tokens a different history.

The effect is unreliable. In Zap’s [retrieval experiment](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/README.md#why-can-anything-survive-deletion), full context recovered 29 of 30 random codes. With a 2,048-token source removed, a neutral 200-token passage recovered 0 of 30. Replaying without the source also recovered 0 of 30. Keep irreplaceable evidence, store a useful fact explicitly or keep a way to reopen it. Live cache removal cannot guarantee erasure.

## The original private tool

Inkling could issue this kind of request between ordinary model steps.

```json
{
  "name": "zap",
  "args": {
    "through": "b0018",
    "keep": ["b0012"],
    "note": "The focused retry test in b0012 reproduces the timeout. Check the backoff calculation next."
  }
}
```

- `through` selected eligible work up to a stable handle. `keep` retained the named block and its tool partner. `block_ids` could identify scattered ranges.
- A note could replace the previous note without dropping any blocks. The note budget was 1,200 characters.
- The runner protected instructions, ordinary user turns, human answers and unfinished calls. Only the independent-ticket protocol let the agent retire older user requests. The web route had no automatic eviction threshold.
- The model saw live handles, pressure, recent growth, repeated work and its latest note. The runner validated the chosen blocks and kept each tool call together with its results.

The [original ledger](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/ledger.py) expanded groups, merged adjacent spans and rejected invalid overlap before changing state. Surviving handles kept their identity as offsets shifted.

## How the implementations differ

| Decision | Original Zap on Inkling and oMLX | Cairn on Qwen4 and Basalt |
|---|---|---|
| Session owner | A private Python runner loaded oMLX. A DSH bridge exposed ordinary tools. | One private text process accepts `CAIRN`, `APPEND` and `ZAP`. Pi keeps the public transcript. |
| Release policy | Inkling chose ranges and could update a note. The desk also supported a source pin. | The Pi bridge proposes eligible completed groups. The model confirms privately and the host can intervene above a second threshold. The synthetic harness also tests other policies. |
| Attention | Across 48 visits the engine gathered retained rows from eight global caches. It preserved available sliding-window rows and counted missing rows. | Ten attention layers move aligned four-token ranges. The CUDA pass corrects the rotary part of moved keys, then requantizes it. Values and unaffected key data retain their payloads. |
| Other state | The runner reset affected convolution tails and aligned or discarded draft history. | Thirty recurrent layers keep their state. The planner protects both ends of the cache and rejects tail rewinds. Speculative decoding stays off. |
| Recovery | A checkpoint grouped the live cache, ledger, note and last response. Clients resumed with a response ID. A stale cursor or incompatible state failed explicitly. | A revision and committed length guard every continuation. A lost session ends that run. Cairn does not restore live KV from disk. |

Inspect the original [cache operations](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/surgery.py), [session lifecycle](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/session.py), [tensor serialization](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/native_checkpoint.py) and [checkpoint commit](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/checkpoint.py). The corresponding Cairn starting points are [memory.py](../../cairn/memory.py), [bridge.py](../../cairn/bridge.py) and [the engine guide](../../cairn/README.md#what-survives-a-release).

## What the adapters learned

Inkling reused a core three times, so the numbers below index **visits**. Its frozen weights supported two different interventions.

- The small [chat head](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/memory_head.py) read visits 29 and 41 and adjusted the score for starting a private Zap call. The model still supplied the arguments.
- The [endurance adapter](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/study/endurance/network.py) used visits 5, 17, 29, 41, 47 and final mixture 48. It also read up to 80 current-request tokens and pressure relative to the target. Its 5,216,688 trainable parameters modified the final representation before normalization.

The [training recipe](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/study/endurance/README.md#refit-the-adapter) collected frozen activations from scripted trajectories through the real parser and deletion path. It held out shard zero of each family. A rank-192 fit learned actions with current-request attention. A rank-24 update added pressure sensitivity. A rank-48 mixed fit practiced source references, archive reads and other actions.

The [selection record](selected.json) gives the checkpoint fingerprint, training stages and trace hash. Its paths refer to the original tree. Cairn uses the unmodified Qwen4 pack. A Qwen controller would need its own representation, action boundaries and evaluation.

## Reading the 660-job result

Inkling’s selected run used an 8,192-token target, explicit permission to retire old jobs, a pin for the most recent one-time report and a filename reminder. It restored state 21 times, including process restarts after jobs 90 and 600. Those conditions matter when interpreting the result.

![Original Inkling desk run. Mean live tokens were 5,021 in the first hundred jobs and 5,019 in the last hundred.](endurance.svg)

| Original Zap measure | Recorded outcome |
|---|---:|
| Jobs with correct receipts | 660/660 |
| One-time sources already closed | 121/131 |
| Recoverable archive sources | 65/66 |
| Duplicate submissions / audit writes | 0 / 0 |
| Tokens retired / final live | 919,094 / 5,606 |

On day 32 the agent had pinned the correct report from day 28 and still answered `UNKNOWN`. That miss motivates scoring **retention**, **retrieval** and **use of evidence** separately. See the [run configuration](distance.json), [score summary](distance.scores.json), [original recording](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/zap/study/results/endurance/distance.jsonl) and [Cairn’s separate desk results](../../cairn/INTERIM.md#git-and-sqlite-endurance).

## Provenance

The two diagrams and three JSON records here come from the original Apache-2.0 release. The [fixture](../../cairn/desk_fixture.py) and [fixture tests](../../cairn/test_desk.py) adapt that work. The original implementation, adapters and test sources remain accessible in Git history. With full history available, `git show 279f0f3:zap/surgery.py` reads a file without switching branches. See the [original README](https://github.com/durdn/zap/blob/279f0f3492cfc322b6a7e3aa66a0b1308a811447/README.md) and [license](../../LICENSE).
