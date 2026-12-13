"""Plot two verified pinned confirm-mode runs. Matplotlib is optional."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import describe


def panel(ax, root):
    summary = describe(root)
    if summary["mode"] != "confirm" or not summary["pin_open"] or not summary["backstop"]:
        raise ValueError("Choose a confirmed run with open items pinned and the host fallback enabled")
    _, *rows, _ = map(json.loads, (root / "trial.out").read_bytes().splitlines())
    target = summary["target"] / 1024
    n = len(rows)
    x, y = [0], [0]
    for i, row in enumerate(rows, 1):
        x.extend((i, i))
        y.extend((row["turn"]["live"] / 1024, row["live"] / 1024))
    ax.set_title(f'{target:g}K target   /   {summary["context"] // 1024}K window   /   '
                 f'{summary["delay"]}-turn delay', loc="left", fontsize=12, weight="bold", pad=10)
    ax.axhline(target, color="#536580", ls="--", lw=1.2, label="Soft target")
    ax.axhline(target * 1.25, color="#b6530a", ls=":", lw=1.3, label="Fallback threshold")
    ax.plot(x, y, color="#11746e", lw=1.6)
    for host, color, marker, label in [(False, "#11746e", "o", "Qwen accepted"),
                                       (True, "#b6530a", "s", "Host released")]:
        edits = [i for i, r in enumerate(rows, 1) if r["turn"]["live"] != r["live"] and r["host_cut"] == host]
        ax.scatter(edits, [y[2*i] for i in edits], color=color, s=28, marker=marker, label=label, zorder=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ee", linewidth=0.8)
    ax.set_xticks(range(0, n + 1, max(1, n // 6)))
    ax.set_yticks([k * target / 4 for k in range(6)], [f"{k*target/4:g}K" for k in range(6)])
    ax.set(xlim=(0, n + 1), ylim=(0, max(1.43 * target, max(y) * 1.05)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("low", type=Path)
    parser.add_argument("medium", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with plt.rc_context({"text.color": "#163047", "xtick.color": "#536580", "ytick.color": "#536580"}):
        fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.4))
        fig.subplots_adjust(left=.075, right=.965, top=.81, bottom=.105, hspace=.55)
        fig.text(.075, .935, "Cairn   /   Live KV tokens over successive tickets", fontsize=17, weight="bold")
        panel(a, args.low)
        panel(b, args.medium)
        fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.063, .917),
                   ncol=4, frameon=False, fontsize=10)
        fig.text(.075, .023, "Ticket number    ·    Each downward step is an in-place cache edit.    ·    1K = 1,024 tokens", fontsize=10)
        fig.savefig(args.output, dpi=145)
