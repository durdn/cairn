"""Train a sparse, one-output policy on matched, real downstream outcomes.

Only Zap's decision logit can change. The frozen policy defines all other
token probabilities, so the binary likelihood includes the entire vocabulary.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from .office import OUT


def reward(outcome, decision):
    # Approximate sustained memory pressure from rolling input measurements,
    # plus the resulting end-of-job state. No term counts or credits Zap calls.
    measurements = (decision["recent"] + [decision["live"], outcome["live"]])[-5:]
    pace = np.mean(measurements) / 8192
    pressure = (
        (max(0, pace - 1.03) ** 2 * 3 + max(0, 0.56 - pace) ** 2 * 0.6)
        if len(measurements) >= 4
        else 0
    )
    delayed = 0.0
    if "later" in outcome:
        # Use the first day's realized state in tomorrow's rolling pressure.
        tail = outcome["later"]
        delayed = 0.9 * reward(
            tail,
            dict(
                recent=[*decision["recent"], decision["live"], outcome["live"]],
                live=tail["trace"][0]["input"],
            ),
        )
    return float(
        delayed
        + 6 * outcome["exact"]
        + 1.5 * outcome["committed"]
        - 5 * outcome["duplicates"]
        - 0.35 * outcome["repeats"]
        - 0.35 * outcome["rejected"]
        - 0.06 * outcome["actions"]
        - 0.0006 * outcome["generated"]
        - min(3.0, pressure)
    )


def observations(root, pattern):
    pairs = []
    for file in sorted(root.glob(pattern)):
        for line in file.read_text().splitlines():
            job = json.loads(line)
            pair = job["pair"]
            if not pair:
                continue
            d = pair["decision"]
            keep, zap = job["primary"], pair["alternative"]
            if d["original_zap"]:
                keep, zap = zap, keep
            rewards = [reward(o, d) for o in [keep, zap]]
            pairs.append(
                dict(
                    feature=pair["feature"],
                    trigger=pair["trigger"],
                    seed=job["seed"],
                    day=keep["job"],
                    later=[keep["later"]["exact"], zap["later"]["exact"]]
                    if "later" in keep
                    else None,
                    **d,
                    rewards=rewards,
                    exact=[keep["exact"], zap["exact"]],
                    duplicates=[keep["duplicates"], zap["duplicates"]],
                )
            )
    return pairs


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def write_head(path, w, slope, bias, center):
    # The runner already supports a centered projection and an occupancy term.
    # Shift only along w, leaving the exact learned intercept after centering.
    center = center - ((bias + center @ w) / (w @ w)) * w
    out = np.r_[w, np.zeros_like(w), slope].astype("f")
    np.savez(path, visits=np.array([29, 41]), center=center.astype("f"), w=out)


def predict(path, x, ratio):
    with np.load(path) as a:
        w = a["w"].astype(float)
        if "center" not in a:
            return np.clip(x @ w + float(a["bias"]), -4, 28)
        centered = x - a["center"]
        n = x.shape[1]
        return np.clip(
            centered @ w[:n] + (ratio - 1) * (centered @ w[n:-1] + w[-1]), -16, 28
        )


def summary(rows, score):
    rewards = np.array([r["rewards"] for r in rows])
    exact = np.array([r["exact"] for r in rows])
    action = score > 0
    i = np.arange(len(rows))
    return dict(
        n=len(rows),
        exact=int(exact[i, action.astype(int)].sum()),
        chose_zap=int(action.sum()),
        earned=float(rewards[i, action.astype(int)].mean()),
        best=float(rewards.max(axis=1).mean()),
        changed=int(sum(r["original_zap"] != a for r, a in zip(rows, action))),
    )


def fit(root, prior, *, monotone=True):
    rows = observations(root, "learn-*.jsonl")
    if len(rows) < 12 or len({r["seed"] for r in rows}) < 3:
        raise ValueError("Need at least three training seasons.")
    # Entire last season held aside, including every state descended from it.
    last = max(r["seed"] for r in rows)
    mask = np.array([r["seed"] != last for r in rows])
    x = np.vstack([np.load(root / r["feature"]) for r in rows]).astype(float)
    ratio = np.array([r["ratio"] for r in rows])
    margin = np.array([r["margin"] for r in rows])
    logodds = np.array([r["logodds"] for r in rows])
    rewards = np.array([r["rewards"] for r in rows])
    ok = np.array([r["exact"] for r in rows])
    gap = rewards[:, 1] - rewards[:, 0]
    chosen = rewards.argmax(axis=1)
    # Mask all assistant prose, argument tokens and ordinary tool decisions.
    # Imitate a first-action token only where the resulting job passed.
    keep = mask & ok[np.arange(len(rows)), chosen]
    keep &= np.array(
        [r["later"] is None or r["later"][z] for r, z in zip(rows, chosen)]
    )
    if not keep.any():
        raise ValueError("no verified demonstrations")
    with np.load(prior) as archive:
        base = archive["w"].astype(float)
        intercept = float(archive["bias"])
        assert archive["visits"].tolist() == [29, 41]
    center = x[mask].mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((x[mask] - center) ** 2, axis=1)))
    features = np.column_stack(
        [(x - center) / scale, np.ones(len(x)) * 0.4, (ratio - 1) * 1.5]
    )
    initial = x @ base + intercept
    weights = np.zeros(features.shape[1])
    results = {}

    def evaluate(label, change):
        results[label] = {}
        for name, select in [("train", mask), ("validation", ~mask)]:
            ids = np.where(select)[0]
            stats = summary([rows[i] for i in ids], (margin + change)[select])
            stats["expected_reward"] = float(
                (rewards[:, 0] + gap * sigmoid(logodds + change))[select].mean()
            )
            results[label][name] = stats

    evaluate("installed", predict(prior, x, ratio))
    evaluate("plain", np.zeros(len(rows)))
    for phase in ("sft", "bandit"):
        first = weights.copy()
        for i in range(240):
            z = features @ weights
            prob = sigmoid(logodds + np.clip(initial + z, -16, 28))
            if phase == "sft":
                residual = np.where(
                    keep, (chosen - prob) * np.minimum(3.0, 1 + np.abs(gap)), 0
                ) / sum(keep)
                grad = features.T @ residual - 0.004 * weights
            else:
                # Exact policy gradient for a one-decision contextual bandit.
                # Both outcomes are known. Penalize KL drift away from SFT.
                advantages = np.clip(gap, -5, 5) - 0.03 * (features @ (weights - first))
                residual = np.where(mask, prob * (1 - prob) * advantages, 0) / sum(mask)
                grad = features.T @ residual - 0.001 * (weights - first)
            weights += grad * 2.0
            # Keep the explicit usage feature from rewarding growing pressure.
            # Text features remain unconstrained and decide the actual action.
            if monotone:
                weights[-1] = max(0.0, weights[-1])
        delta = weights[:-2] / scale
        path = root / (("" if monotone else "unconstrained-") + phase + ".npz")
        write_head(
            path,
            base + delta,
            weights[-1] * 1.5,
            intercept + weights[-2] * 0.4 - center @ delta,
            center,
        )
        change = predict(path, x, ratio)
        np.testing.assert_allclose(
            change, np.clip(initial + features @ weights, -16, 28), atol=0.0003
        )
        evaluate(phase, change)
        results[phase]["pressure_coefficient"] = float(weights[-1] * 1.5)
    selected = max(
        ("sft", "bandit"),
        key=lambda k: (
            results[k]["validation"]["exact"],
            results[k]["validation"]["earned"],
            results[k]["validation"]["expected_reward"],
        ),
    )
    report = dict(
        train=int(mask.sum()),
        validation=int((~mask).sum()),
        validation_seed=last,
        successful_demos=int(keep.sum()),
        labels_zap=int(chosen[keep].sum()),
        outcomes=results,
        selected=selected,
        decisions=rows,
    )
    filename = "fit.json" if monotone else "unconstrained-fit.json"
    (root / filename).write_text(json.dumps(report, indent=2) + "\n")
    if monotone:
        (root / "choice.txt").write_text(selected + "\n")
    print({k: v for k, v in report.items() if k != "decisions"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--prior", type=Path, default=OUT.parent / "autonomy" / "memory-head.npz"
    )
    a = p.parse_args()
    fit(a.out, a.prior, monotone=False)
    fit(a.out, a.prior)
