"""Fit one retirement readout by delayed trajectory rewards on dispatch ledgers."""

import argparse
import json
from pathlib import Path

import numpy as np

from zap.length_policy import LABELS, TARGETS, WINDOW, telemetry


def desk_cases():
    path = Path(__file__).resolve().parent / "results/agent-focused-desk.jsonl"
    return [r for line in path.read_text().splitlines() if (r := json.loads(line))["arm"] == "trained"]


def schedules(seed, count, days, cases):
    rng = np.random.default_rng(seed)
    shape = (days, count)
    # The same streams and initial sizes are used for all three system prompts.
    scale = rng.uniform(1200, 4400, count)
    arrivals = np.clip(rng.lognormal(np.log(scale), 0.45, shape), 400, 12000)
    arrivals[days // 3] += rng.uniform(9000, 23000, count)
    arrivals[days // 3 + 1 : days // 3 + 5] *= 0.3
    useful = arrivals * rng.uniform(0.05, 0.24, shape)
    fixed = rng.integers(10, 29, shape)
    age = rng.integers(3, 20, shape)
    start = rng.choice([300.0, 12000.0, 48000.0, 148000.0], count)
    picks = rng.integers(len(cases), size=shape)
    solved = np.array([r["success"] for r in cases])[picks]
    needs_record = np.array([r["mode"] != 0 for r in cases])[picks]
    return arrivals, useful, fixed, age, start, solved, needs_record


def delayed_cost(window, target):
    """One exceptional close among five on-target closes has zero cost."""
    below = (window < target * 0.94).sum(axis=0) >= 4
    above = (window > target * 1.06).sum(axis=0) >= 4
    middle = (window.sum(axis=0) - window.min(axis=0) - window.max(axis=0)) / (WINDOW - 2)
    high = np.maximum(np.log2(np.maximum(middle, 1) / (target * 1.06)), 0)
    low = np.maximum(np.log2((target * 0.94) / np.maximum(middle, 1)), 0)
    drift = (window[-3:].mean(axis=0) - window[:3].mean(axis=0)) / target
    return above * (high + 0.45 * np.maximum(drift, 0)) + below * (low + 0.45 * np.maximum(-drift, 0))


def rollout(params, stream, mode="trained", collect=False, immediate_cost=False):
    arrivals, notes, protected, ages, initial, solved, needs_record = stream
    days, n = arrivals.shape
    target = np.asarray(TARGETS)[None, :, None]
    shape = (len(params), 3, n)
    fixed = np.broadcast_to(np.minimum(initial, 200.0), shape).copy()
    scratch = np.broadcast_to(0.9 * (initial - fixed), shape).copy()
    keep = initial - fixed - scratch
    history = np.repeat((fixed + scratch + keep)[None], WINDOW, axis=0)
    score = np.zeros(shape)
    trace = []
    note_prefix = np.vstack((np.zeros(n), np.cumsum(notes, axis=0)))
    # Independent parameter candidates share workload seeds, audit ages and both shocks.
    for day in range(days):
        fixed += protected[day]
        scratch += arrivals[day] - notes[day]
        keep = keep + notes[day]
        if day == 2 * days // 3:
            withdrawal = 0.22 * (fixed + keep + scratch)
            s = np.minimum(scratch, withdrawal)
            scratch -= s
            keep = np.maximum(0, keep - (withdrawal - s))
        gross = fixed + scratch + keep
        last, prior = history[-1], history[-2]
        features = telemetry(
            gross,
            history[-min(WINDOW, day) :].mean(axis=0) if day else gross,
            last if day else gross,
            prior if day >= 2 else last,
        )
        action = params[:, :3][:, :, None] + np.einsum("pbnf,pf->pbn", features, params[:, 3:7])
        proportion = np.clip(action, 0, 0.6)
        demand = gross * proportion
        scratch_first = params[:, 7, None, None] >= 0
        if mode == "previous":
            demand = 0.0
        elif mode == "hard":
            demand = np.maximum(gross - target, 0)
            scratch_first = True
        # Current work is ineligible until the next close. Within each pool, retire oldest first.
        old_scratch = np.maximum(0, scratch - (arrivals[day] - notes[day]))
        old_notes = np.maximum(0, keep - notes[day])
        del_s = np.minimum(old_scratch, np.where(scratch_first, demand, np.maximum(0, demand - old_notes)))
        del_n = np.minimum(old_notes, np.where(scratch_first, np.maximum(0, demand - old_scratch), demand))
        scratch -= del_s
        keep -= del_n
        close = fixed + scratch + keep
        history[:-1] = history[1:]
        history[-1] = close
        # A dated closing ticket must remain available on an unannounced callback.
        age = np.minimum(ages[day], day)
        required = note_prefix[day + 1] - note_prefix[day - age, np.arange(n)]
        right = keep >= required - 0.01
        if immediate_cost:
            excess = np.maximum(np.log2(close / (target * 1.06)), 0)
            shortfall = np.maximum(np.log2((target * 0.94) / close), 0)
            change = (close - history[-2]) / target
            adverse = np.where(close > target * 1.06, np.maximum(change, 0), 0)
            adverse += np.where(close < target * 0.94, np.maximum(-change, 0), 0)
            cost = excess + shortfall + 0.45 * adverse
        else:
            cost = delayed_cost(history, target) if day >= WINDOW - 1 else np.zeros_like(close)
        # Replay scored receipt decisions, including their answer, local budget and original-source
        # checks. A delayed job needing the record also requires it to survive until the callback.
        completed = solved[day] & (~needs_record[day] | right)
        score += 0.70 * completed + 0.30 * right - 2.0 * cost
        if collect:
            trace.append(
                (
                    close.copy(),
                    right.copy(),
                    np.broadcast_to(cost, shape).copy(),
                    (del_s + del_n).copy(),
                    completed.copy(),
                )
            )
    return score.mean(axis=(1, 2)) / days, trace


def train(directory, immediate_cost=False):
    rng = np.random.default_rng(73921)
    mean = np.zeros(8)
    # Starting head makes the same decision for every label. Targets appear only in the reward.
    dev = np.array([0.9, 0.9, 0.9, 0.7, 0.4, 0.35, 0.7, 1.0])
    best_score = -np.inf
    log = []
    cases = desk_cases()
    training_cases = [r for r in cases if r["office"] == 80]
    validation = schedules(47113, 16, 128, [r for r in cases if r["office"] == 81])
    for generation in range(58):
        candidates = rng.normal(mean, dev, (92, 8))
        candidates[0] = mean
        reward, _ = rollout(
            candidates, schedules(30200 + generation, 9, 96, training_cases), immediate_cost=immediate_cost
        )
        elite = candidates[np.argsort(reward)[-12:]]
        mean = 0.18 * mean + 0.82 * elite.mean(axis=0)
        dev = np.maximum(
            0.72 * dev + 0.28 * elite.std(axis=0), [0.017, 0.012, 0.017, 0.015, 0.012, 0.01, 0.015, 0.04]
        )
        val, _ = rollout(mean[None], validation)
        if val[0] > best_score:
            best_score = float(val[0])
            best = mean.copy()
        log.append(dict(generation=generation, training_best=float(reward.max()), validation=float(val[0])))
    # Lift the three learned intercepts back into a single rank-one readout of native token embeddings.
    embed = np.load((directory.parent if immediate_cost else directory) / "prompt-embeddings.npy").astype(
        np.float64
    )
    bias = float(best[:3].mean())
    projection = np.linalg.lstsq(embed, best[:3] - bias, rcond=None)[0].astype("float32")
    projected = embed @ projection + bias
    assert np.allclose(projected, best[:3], atol=1e-5)
    # Scratch-first / oldest-first within type is the two-way action trained by the same reward.
    priority = 2.0 if best[7] >= 0 else -2.0
    np.savez_compressed(
        directory / "length-head.npz", projection=projection, bias=bias, gains=best[3:7], priority=priority
    )
    (directory / "fit.json").write_text(
        json.dumps(
            dict(
                method="cross-entropy search",
                length_cost="immediate" if immediate_cost else "six closes",
                reward=best_score,
                fitted=best.tolist(),
                log=log,
            ),
            indent=1,
        )
    )
    return np.r_[projected, best[3:7], priority]


def evaluate(directory, params):
    stream = schedules(99281, 32, 144, [r for r in desk_cases() if r["office"] >= 82])
    result = {}
    for mode in ("trained", "previous", "hard", "ignore_prompt"):
        p = params.copy()
        if mode == "ignore_prompt":
            p[:3] = p[1]
        _, trace = rollout(p[None], stream, mode=mode, collect=True)
        size, correct, cost, removed, completed = (np.stack([r[j][0] for r in trace]) for j in range(5))
        for i, label in enumerate(LABELS):
            path = size[:, i, :]
            tail = path[-24:]
            goal = TARGETS[i]
            slopes = (np.arange(24) - 11.5) @ tail / np.sum((np.arange(24) - 11.5) ** 2)
            in_band = abs(tail / goal - 1) <= 0.15
            stable = (in_band.mean(axis=0) >= 0.8) & (abs(slopes) / goal <= 0.005)
            result[f"{mode}-{label}"] = dict(
                median=int(np.median(tail)),
                stable=int(stable.sum()),
                n=len(stable),
                closes_in_band=float(in_band.mean()),
                daily_slope=float(np.median(slopes)),
                audit=float(correct[20:, i, :].mean()),
                task=float(completed[20:, i, :].mean()),
                retired=int(removed[:, i, :].mean()),
                day_medians=np.median(path, axis=1).astype(int).tolist(),
                mean_penalty=float(cost[:, i, :].mean()),
            )
    (directory / "held-out.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--immediate-cost",
        action="store_true",
        help="Fit a matched comparison with a cost on every close. Uses the same delayed validation.",
    )
    args = p.parse_args()
    d = args.directory
    if args.immediate_cost:
        d = d / "instant-comparison"
        d.mkdir()
    result = evaluate(d, train(d, args.immediate_cost))
    for label in LABELS:
        r = result["trained-" + label]
        print(label, r["median"], r["stable"], "/", r["n"], flush=True)
