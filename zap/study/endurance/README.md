# Reproduce the endurance experiment

**Use `mixed.e10.npz` with the ticket runner, `--pin` and `--locator`.** The web chat adapter has a different interface. Start in the repository root. [Install the engine](../../../AGENT-INSTALL.md) for live work. Stop any competing Zap worker before loading the model. The study uses synthetic files, a local Git repository and SQLite. A model can only use the supplied task tools.

## Inspect the recorded trial

**No inference is needed to check the scores.** Run Python 3.12 with assertions enabled and Git installed. The verifier creates a fresh release desk and checks the model's recorded calls, receipts, surprise questions, write counts and token arithmetic against it. This does not regenerate model output.

```sh
python3 -m zap.study.endurance.verify distance
open zap/study/results/endurance/report.html
```

[The selected checkpoint](../results/endurance/selected.json) records hashes of the weights and the [660-job log](../results/endurance/distance.jsonl). The [offline report](../results/endurance/report.html) includes earlier comparisons and interactive examples. The repository ships the final trial, the trained release weights and the code to collect new training features. Earlier candidate checkpoints, historical ablation inputs, intermediate activation caches and private sessions are excluded. The original `report.py` and `bundle.py` document the historical analysis and require that full working directory.

## Run a new trial

**Start with 12 jobs.** Use a new path for each trial. This runs greedy decoding with 512 tokens per step and a checkpoint restore after job 6.

```sh
mkdir -p work
weights=zap/study/results/endurance/mixed.e10.npz
bash zap/study/performance.sh -m zap.study.endurance.trial \
  --weights "$weights" --out work/demo --days 12 --seed 6280197 \
  --restore 6 --pin --locator --delayed --probe-all
python3 -m zap.study.endurance.verify work/demo
```

The verification command takes a path without an extension. For the smaller chat head under the same ticket rules, omit `--weights "$weights"` and change `--out`. For a fresh comparison, use 37 days, restore every 12, and set `--seed 197421 --stop-limits 3`. Choose `--target med` or `--target high` to explore other targets. The selected experiment trained and ran at `low`.

The prompt explicitly tells the model to pin a one-time source. Its `zap({"note":"@pin latest"})` call holds the original tool pair in live memory until the reference is replaced. The filename reminder comes from the read arguments. At the next independent ticket, `through: "previous"` becomes available for older work. The model still generates all calls, arguments and answers. These permissions and instructions are part of the experiment. The result measures the complete setup.

```mermaid
flowchart LR
    A["Open a one-time file"] --> B["Model pins the original read"]
    B --> C["New independent ticket"]
    C --> D["Model releases earlier work"]
    D --> E["Pinned result remains in live KV"]
    E --> F["Answer a question four jobs later"]
```

## Refit the adapter

**Start with the one-epoch check to make sure feature collection works.** The complete recipe uses separate output paths. Reserve several GB for features and intermediate fits. No separate dataset download is required.

```sh
bash zap/study/endurance/refit.sh work/check smoke
bash zap/study/endurance/train_release.sh work/new-fit
shasum -a 256 work/new-fit/mixed.e10.npz
```

1. [recipe.py](recipe.py) checks the model, tokenizer, draft loader, Python and NumPy against the recorded environment and fingerprints local inputs.
2. [collect.py](collect.py) captures activations from scripted successful trajectories through the real parser and deletion code. Each shard pairs frozen features and labels with up to 80 tokens of the current request. Shard zero in each family is held out. Remaining shards train the model. The smoke variant uses two shards per family and omits the pin stage.
3. [train.py](train.py) fits a rank-192 update plus current-request attention. The loss uses the frozen final normalization and language head. The 18-epoch stage produces `retain.e18.npz`.
4. [tune.py](tune.py) learns a rank-24 interaction with memory pressure on paired choices and produces `tuned.e10.npz`. [pin.sh](pin.sh) collects examples of source references and trains a reference-only comparison. The final fit adds a rank-48 update with mixed practice for archive reads, source references and other actions. It produces `mixed.e10.npz`.
5. Test those weights with the same trial command and a fresh output path. Report primary jobs, follow-ups by source type, duplicate writes, output limits, repeated tool calls, and live memory over time. Small numerical differences can change later choices. Compare behavior as well as digests.

## Repeat all 660 jobs

**Allow several hours for a full run.** The long test uses a 32,768-token allowance per step. It checkpoints every 30 simulated jobs and starts new processes after jobs 90 and 600. The runner stops early after six consecutive failed jobs or two output-limit hits. The shell script checks the expected row counts.

```sh
weights=zap/study/results/endurance/mixed.e10.npz
bash zap/study/endurance/long.sh work/full repeat "$weights" 6280197 locator
python3 -m zap.study.endurance.verify work/full/repeat
```

To compare a continuous 32-job segment, newspaper questions and configuration edits, run `bash zap/study/endurance/transfer.sh work/control "$weights"`. The tasks have different prompts and step budgets. Compare candidates on identical settings. Keep the fixture output, configuration and weights together when resuming. Logs and retired handle metadata can grow even while the live token count stays bounded.
