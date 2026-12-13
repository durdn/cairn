# Recovery fixtures

**For the selected adapter, follow the [endurance guide](../endurance/README.md).** This directory contains the earlier recovery experiment. It supplies synthetic cases, demonstrations, retry tests, the native loader and reference fingerprints used during endurance training.

The repository contains the original engine and run identifiers. Historical frozen features and recovery checkpoints are excluded. To run this earlier experiment, install the [native environment](../../../AGENT-INSTALL.md), stop competing workers and generate a fresh dataset first.

```sh
bash zap/study/performance.sh -m zap.study.recovery run --out work/recovery
bash zap/study/performance.sh -m zap.study.recovery check --from-run work/recovery
bash zap/study/performance.sh -m zap.study.recovery refit --from-run work/recovery --out work/refit
```

Use separate, fresh output folders. For a short fixture check, run `bash zap/study/performance.sh -m unittest zap.tests.test_recovery`. The recovery readout uses the smaller memory-head interface.
