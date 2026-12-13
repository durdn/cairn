"""Verify isolated Cairn receipts and produce metrics without prompts or answers."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def describe(root):
    raw = (root / "trial.out").read_bytes()
    meta, *rows, final = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require((root / "parity.out").read_text().strip().endswith("GPU parity passed"), "GPU check missing")
    edits = final["edits"]
    test = final["test"]
    turns = final["turns"] if test == "smoke" else [r["turn"] for r in rows]
    history, live, index, retired = [], 0, 0, 0

    def apply():
        nonlocal index, live, retired
        e = edits[index]
        require(live == e["before"] > e["after"] > 0, "edit extent")
        require((live - e["after"]) % 4 == 0, "unaligned retirement")
        require(e["mapped_before"] >= e["mapped_after"] > 0, "unexpected allocation")
        retired += live - e["after"]
        index += 1
        live = e["after"]

    for i, t in enumerate(turns):
        if meta["mode"] == "fifo" and t["reused"] != live:
            apply()
        require(live == t["reused"], f"prefix mismatch at {i}")
        require(t["read"] > 0 and t["generated"] > 0, "empty generation")
        live += t["read"] + t["generated"] - 1
        require(live == t["live"], f"pending token at {i}")
        if test == "smoke":
            if index < len(edits) and edits[index]["before"] == live:
                apply()
        else:
            if meta["mode"] in ("model", "guided", "confirm") and rows[i]["retired"] != retired:
                apply()
                if rows[i].get("host_cut"):
                    require(meta["mode"] == "confirm" and final["backstop"]
                            and t["live"] > meta["target"] * 5 // 4, "unauthorized host release")
                elif meta["mode"] == "confirm":
                    if "offer" in rows[i]:
                        require(rows[i]["offer"], "no offer")
                    reply = json.loads(rows[i]["reply"])
                    require(reply.keys() == {"answer", "zap"} and reply["zap"] is True, "missing confirmation")
            require(rows[i]["retired"] == retired, "retired tokens")
            if test == "tickets":
                require(rows[i]["live"] == live and rows[i]["commits"] == index, "ticket ledger")
        history.append(live)
    require(index == len(edits) and retired == final["retired"], "incomplete receipts")
    result = dict(run=root.name, test=test, mode=meta["mode"], target=meta["target"],
                  context=int(meta["args"][meta["args"].index("--max-context")+1]),
                  engine=meta["engine_sha256"], trace_sha256=hashlib.sha256(raw).hexdigest(),
                  turns=len(turns), read=sum(t["read"] for t in turns),
                  generated=sum(t["generated"] for t in turns), peak=max(t["live"] for t in turns),
                  retired=retired, commits=index, final=live,
                  median_edit_ms=median(e["ms"] for e in edits) if edits else None)
    if edits:
        returned = [(e["mapped_before"] - e["mapped_after"]) / (1024 ** 2) for e in edits]
        result.update(min_returned_mib=min(returned), max_returned_mib=max(returned))
    if test == "smoke":
        result.update(edits=edits, retained_exact=final["retained_exact"], protected_exact=final["protected_exact"])
    elif test == "tickets":
        require(final["done"] == len(rows) and final["correct"] == sum(r["exact"] for r in rows), "ticket total")
        require(final["resume_correct"] == sum(r["exact"] for r in rows if r["kind"] == "RESUME"), "recall")
        require(final["resumes"] == sum(r["kind"] == "RESUME" for r in rows), "recall count")
        require(final["done"] <= final["requested"] and
                (final["reason"] == "finished") == (final["done"] == final["requested"]), "completion")
        require(all(r["ticket"] == i for i, r in enumerate(rows)), "ticket order")
        if all("reply" in r for r in rows):
            invalid = 0
            for record in rows:
                try:
                    obj = json.loads(record["reply"])
                except ValueError:
                    obj = None
                valid = isinstance(obj, dict) and isinstance(obj.get("answer"), str)
                invalid += not valid
                require(record["exact"] == (valid and obj["answer"] == record["expected"]), "wrong answer score")
            require(invalid == final["invalid"], "invalid JSON count")
        width = final["mean_width"]
        if width:
            require(sum(history[:width]) / width == final["mean_first"] and
                    sum(history[-width:]) / width == final["mean_last"], "memory trend")
        for key in ("correct", "requested", "resumes", "resume_correct", "invalid", "rejected",
                    "mean_width", "mean_first", "mean_last", "reason"):
            result[key] = final[key]
        result["after_edit_peak"] = max(history)
        if "backstop" in final:
            require(sum(r["host_cut"] for r in rows) == final["assists"], "host count")
            result.update(backstop=final["backstop"], assists=final["assists"])
        if "sources_at_resume" in final:
            require(sum(r["source_available"] for r in rows if r["kind"] == "RESUME")
                    == final["sources_at_resume"], "source count")
            require(not final["pin_open"] or final["sources_at_resume"] == final["resumes"], "lost pinned source")
            for key in ("delay", "pin_open", "sources_at_resume", "lines"):
                result[key] = final[key]
    elif test == "coding":
        graded = json.loads((root / "grades.json").read_text(encoding="utf-8-sig"))
        require(len(graded["rows"]) == len(rows) == 8, "eight offline checks required")
        for grade, row in zip(graded["rows"], rows):
            require(all(grade[k] == v for k, v in row.items()), "grade identity")
            answer = json.loads((root / (row["task"] + ".json")).read_text(encoding="utf-8"))["answer"]
            require(hashlib.sha256(answer.encode()).hexdigest() == grade["answer_hash"], "graded answer")
        require(graded["passed"] == sum(r["passed"] for r in graded["rows"]), "grade total")
        result["passed"] = [r["task"] for r in graded["rows"] if r["passed"]]
        result["truncated"] = [r["task"] for r in rows if r["turn"]["finish"] == "length"]
    else:
        raise ValueError("Unexpected test")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([describe(root) for root in args.runs], indent=2))
