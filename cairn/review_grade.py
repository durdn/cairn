"""Answer key used only after the reviewer has finished a replay."""
import argparse
import json
from pathlib import Path
import statistics

EXAMPLES = {"original": [[41, 58, 236]], "clear": [], "foreign": [], "missing": []}
KEY = {
    "pilot": {100: [41, 58], 400: [321], 600: [523], 800: [724], 900: [830], 1200: [60]},
    "confirmation": {200: [121], 300: [226], 500: [19], 700: [625], 900: [828], 1200: [12]},
}
CORRECTED = {"pilot": {200, 500, 1000}, "confirmation": {400, 1000}}


def grade(name, rows):
    if [r["offset"] for r in rows] != list(range(100, 1201, 100)):
        raise ValueError("incomplete or duplicated trial")
    out = dict(hits=0, false_alarms=0, unsupported=0, duplicates=0, missed_corrections=0,
               malformed=0, invalid_choices=0, misses=0)
    cases = []
    seen = set()
    for r in rows:
        at, refs = r["offset"], r["refs"]
        wanted = KEY[name].get(at, [])
        exact = bool(wanted) and refs == wanted + [at]
        out["hits"] += exact
        out["misses"] += bool(wanted) and not exact
        out["false_alarms"] += bool(refs) and not wanted
        out["unsupported"] += bool(r.get("invalid")) or (bool(refs) and not exact)
        out["invalid_choices"] += bool(r.get("invalid"))
        out["malformed"] += bool(r.get("malformed"))
        out["missed_corrections"] += bool(refs) and at in CORRECTED[name]
        if refs:
            out["duplicates"] += tuple(refs) in seen
            seen.add(tuple(refs))
        cases.append("H" if exact else "!" if refs else "M" if wanted else "-" if r.get("missing") else ".")
    out["cases"] = "".join(cases)
    return out


def describe(report):
    rows = report["rows"]
    active = [r for r in rows if not r.get("missing")]
    out = grade(report["week"], rows)
    out.update(arm=report["arm"], week=report["week"],
               median_ms=round(statistics.median(r["ms"] for r in active), 2),
               max_ms=round(max(r["ms"] for r in active), 2),
               peak=max(r.get("live", 0) for r in rows))
    for k in ("read", "generated", "reused", "retired", "cuts"):
        out[k] = sum(r.get(k, 0) for r in rows)
    return out


def compare_cuts(live, rebuilt):
    """Only score actual post-edit inputs with matching tokens and cold receipts."""
    if (live["arm"] != "cairn" or rebuilt["arm"] != "rebuild"
            or any(live[k] != rebuilt[k] for k in ("engine_sha256", "week", "target"))):
        raise ValueError("unpaired runs")
    for run in (live, rebuilt):
        grade(run["week"], run["rows"])
    previous = 0
    pairs = []
    for a, b in zip(live["rows"], rebuilt["rows"]):
        if a.get("missing"):
            continue
        if a["reused"] != previous - a["retired"] or a["live"] != a["reused"] + a["read"] + a["generated"]-1:
            raise ValueError("live prefix mismatch")
        previous = a["live"]
        if a["cuts"] or b["rebuilt"]:
            if (not b["rebuilt"] or b["reused"] or b["read"] != a["reused"] + a["read"]
                    or a["input_sha256"] != b["input_sha256"]):
                raise ValueError("survivor mismatch")
            pairs.append((a, b))
    if not pairs or not any(a["cuts"] for a, _ in pairs):
        raise ValueError("no edits")
    return dict(paired=[a["offset"] for a, _ in pairs],
                different=[a["offset"] for a, b in pairs if a["refs"] != b["refs"]],
                live_ms=round(sum(a["ms"] for a, _ in pairs), 2),
                rebuilt_ms=round(sum(b["ms"] for _, b in pairs), 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("reports", nargs="+", type=Path)
    cli.add_argument("--compare-cuts", action="store_true")
    args = cli.parse_args()
    reports = [json.loads(p.read_text()) for p in args.reports]
    if args.compare_cuts:
        print(json.dumps(compare_cuts(*reports)))
    for report in reports:
        print(json.dumps({**describe(report), **{k: v for k, v in report.items() if k != "rows"}}))
