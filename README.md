# Cairn

**Can a coding agent discard a large tool result and keep working from the cache it already built?** Cairn experiments with that question on Qwen4 35B A3B, using a private Basalt process, CUDA and an INT8 attention cache on Windows.

[Harlan reviewer trial](cairn/REVIEWER.md) · [Build and run](cairn/README.md) · [Results](cairn/RESULTS.md) · [Pi integration](cairn/PI.md) · [Repetition investigation](cairn/STALLS.md) · [How Zap inspired Cairn](docs/history/README.md)

## One edit, end to end

On a passing Zebench task, the agent reached **33,970 live tokens**. It approved releasing 15,424 tokens of completed work. Basalt moved the surviving rows and the next request reused **18,546 tokens**. The agent made two more cuts and submitted a passing patch. Full history passed the same task 103 seconds sooner.

That example captures the two questions we measure separately. Did the engine preserve the intended state? Did the agent produce better work with less memory?

1. The [Pi bridge](cairn/bridge.py) groups each call with its results. The [ledger](cairn/memory.py) protects instructions, pending work, pinned evidence and the newest exchange.
2. Under pressure the host can propose a release in a private turn. The model accepts or declines. A configured fallback can release older eligible groups. The 32,768-token target is soft.
3. The [engine](cairn/engine/) checks the session revision and ranges, moves retained rows in order and corrects rotary key positions. The [next append](cairn/engine.py) sends fresh IDs and checks the length reused.

Qwen’s recurrent layers retain their state. A cut can leave earlier influences behind. It cannot guarantee forgetting, secure erasure or accurate recall.

## What we measured

**Keep the installed Pi provider.** At the [13-pair checkpoint](cairn/LOW.md), full history and Cairn Zap passed the same three tasks. Neither passed any of the seven historically long tasks. No full-history run exhausted its 256K window. The [capacity check](cairn/capacity.py) shows where deletion saved room and whether the agent produced a correct patch.

| Experiment | Observation | What it tests |
|---|---|---|
| [Zebench repository patches](cairn/RESULTS.md) | 3/13 in each arm. Paused at 13 of 18 pairs | Independent patch grades, timeouts and live cache use with low thinking |
| [Continuous release desk](cairn/INTERIM.md) | 482/660 correct with Zap, 547/660 with full history before it filled | Tool use, one-time evidence, stale answers and duplicate writes |
| [Synthetic tickets](cairn/RESULTS.md#32k-target-inside-a-256k-window) | 252/252 with host-pinned dependencies | Continuation across 309,819 fresh tokens in a 262,144-token window |

The [failure analysis](cairn/STALLS.md) separates a stale receipt triggered in a reconstructed session from a repeated search that began before any cache edit.

## Next experiment

The [Harlan reviewer plan](cairn/RERAMP.md) asks whether a background agent can spot a missed constraint when work moves between sessions. Start with a CPU replay and measure how often a warning would change a decision. Compare live memory with simple rules and retrieval only if the evidence supports useful warnings.

## Start with the CPU tests

From the checkout root with Python 3.11+ and Git on PATH, run the ledger tests and a scripted desk with real temporary Git and SQLite state. Neither command starts an inference engine.

```sh
python -B cairn/test_cairn.py -v
python -B cairn/test_desk.py -v
```

For the full Python suite, run `python -B -m unittest discover -s cairn -p "test_*.py" -v`. Some tests use the local Qwen tokenizer when its pack is installed. See the [test guide](docs/history/methodology.md) for what each suite checks.

## Run on a GPU

The [Windows build guide](cairn/README.md#build-on-windows) covers the pinned Basalt source, Blackwell CUDA build, local model pack and smoke checks. The measured setup used an RTX 5060 Ti with 16 GB of VRAM. Weights and external runtimes are separate. The managed launcher uses a sibling Imagestream checkout for GPU handoff. Pi and Zebench have their own integration requirements.

- [Pi text sessions](cairn/PI.md) · [Paired repository protocol](cairn/PAIRS.md) · [Continuous desk](cairn/DESK.md)
- [Worklog](cairn/WORKLOG.md) · [Resume the paused benchmark on RTX11](cairn/RESUME.md)

## Origins and license

Cairn grew out of [Tim Kellogg’s Zap](https://github.com/tkellogg/zap). We adapted the release-desk fixture and built a Qwen-specific cache editor and evaluation harness. The [historical notes](docs/history/README.md) explain the original Inkling design, implementation, adapters and test results, with links to the exact source revision.

[Apache 2.0](LICENSE). External engines, models and tools retain their own licenses.
