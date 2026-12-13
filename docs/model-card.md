---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
tags:
- mlx
- adapters
- tool-use
- memory
language:
- en
---

# Inkling 2 Mini · Zap

**Zap lets Inkling release selected parts of its working memory during a task.** The model can keep a progress note, hold on to a tool result and let go of thousands of other tokens in a single call. A local oMLX runner validates each call and changes the live attention cache.

[Get the runner and installation guide](https://github.com/tkellogg/zap) · [Agent instructions](https://github.com/tkellogg/zap/blob/main/AGENT-INSTALL.md) · [Training recipe](https://github.com/tkellogg/zap/tree/main/zap/study/endurance)

## Which file do I need?

**For a chat in DSH, choose `autonomy/memory-head.npz`.** It reads the second and third passes through Inkling's shared layers and adjusts the score for starting a Zap call. Inkling chooses the arguments. The two files in `focused-desk/` support a separate, optional advice tool for dispatch tasks. The included web launcher loads all three.

**For the endurance experiment, choose `endurance/mixed.e10.npz`.** This 5,216,688-parameter residual adapter reads six internal states, the last 80 tokens of the current request and a measure of memory use. It was trained on generated examples of tool use, selective retention, changing memory pressure and source references. It needs the research runner with `--pin --locator`. The two adapters use different hooks. Load one at a time.

## Try it

The GitHub checkout includes these same files and checks their hashes. To fetch them separately, use `hf download kelloggt/Inkling-2-Mini-Zap --local-dir zap/study/results --include "*.npz"` from the repository root.

```sh
git clone https://github.com/tkellogg/zap.git
cd zap
bash scripts/install.sh
mkdir -p work
bash zap/study/performance.sh -m zap.study.endurance.trial \
  --weights zap/study/results/endurance/mixed.e10.npz --out work/demo \
  --days 12 --seed 6280197 --restore 6 --pin --locator --delayed --probe-all
python3 -m zap.study.endurance.verify work/demo
```

These are custom MLX arrays. They require the matching Zap code and [publisher checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337). The base weights are distributed separately. The current runner targets Apple Silicon, macOS 15 or later and oMLX 0.8.6rc1. Generic PEFT loaders and hosted inference APIs lack the cache operations needed here.

## How far did it get?

**One simulated release desk completed 660 of 660 jobs and 186 of 197 follow-up questions.** The study used greedy decoding, two process restarts and a soft target of 8,192 live tokens. A total of 919,094 tokens were released. The model could retire old tickets and keep one original file by reference. Ordinary chat protects user turns, so its memory can grow. The 660-job result applies to this experiment alone.

The study missed 10 of 131 questions about one-time files and one of 66 archive questions. Check critical details against sources. Deleting active tokens does not securely erase prior information. Surviving states, checkpoints, transcripts and tool logs can retain it.

Zap adapters and code are released under Apache 2.0. The base model and dependencies retain their own terms.
