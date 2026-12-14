"""Regrade isolated, completed low-effort Zebench direct edits without an engine."""
import argparse
import json
from pathlib import Path

from bounded import compare, grade_bounded, load_bounded_tasks
from pairs import ZB, ZB_REV, output
from pairs_verify import check_low, read, require, sha


def verify(root, controls):
    plan = read(root / "plan.json")
    tasks = load_bounded_tasks()
    require(plan["revisions"]["zebench"] == ZB_REV == output(ZB, ["git", "rev-parse", "HEAD"])
            and not output(ZB, ["git", "status", "--porcelain", "--", "zebench", "suites"])
            and plan["tasks"] == [t.id for t in tasks] and plan["controls"] == sha(controls.read_bytes())
            and plan["effort"] == "low" and plan["cap"] == 16384 and plan["reasoning_budget"] == 4096
            and plan["seed"] == 42 and plan["repeats"] in (1, 2, 3), "unexpected cold plan")
    checks = read(controls)
    require(checks["all_valid"] and checks["valid_count"] == len(checks["rows"]) == 20
            and {(r["task_id"], r["control"], r["passed"]) for r in checks["rows"]} ==
            {(t.id, kind, kind == "reference") for t in tasks for kind in ("parent", "reference")},
            "wrong bounded controls")
    reports = []
    for i in range(1, plan["repeats"] + 1):
        trial = root / str(i)
        summary = read(trial / "summary.json")
        rows, repairs = [], []
        for tier in ("SM", "H"):
            if tier == "H" and sum(r["passed"] for r in rows if r["tier"] == "M") < 2:
                break
            for task in tasks:
                if task.tier not in tier:
                    continue
                folder = trial / task.id
                answer = read(folder / "answer.json")
                turn = read(folder / "turn.json")
                start = read(folder / "start.json")
                check_low(turn)
                require(start["engine_sha256"] == plan["revisions"]["engine"] and start["mode"] == "off"
                        and start["effort"] == answer["effort"] == "low" and start["reasoning_budget"] == 4096
                        and start["seed"] == 42 and start["context"] == 262144
                        and answer["task_id"] == task.id and answer["finish_reason"] == turn["finish"]
                        and turn["reused"] == 0 and answer["usage"] == dict(prompt_tokens=turn["read"],
                            completion_tokens=turn["generated"], reasoning_tokens=turn["reasoning"]),
                        "cold turn or effort mismatch")
                old = read(folder / "grade.json")
                fresh = grade_bounded(task, answer_record=answer)
                saved = summary["tasks"][len(rows)]
                keys = ("task_id", "tier", "passed", "checks_passed", "checks_total", "truncated",
                        "prompt_sha256", "answer_sha256", "usage", "error", "timed_out")
                require(all(old.get(k) == v for k, v in saved.items()) and saved["task_id"] == task.id
                        and saved["passed"] is old["passed"], "original summary differs from saved grade")
                if (task.id == "zb-bnd-mm-kraken-end" and old["passed"] is False
                        and old["checks_total"] == 0 and not old.get("timed_out")
                        and old.get("error", "").strip().endswith("ModuleNotFoundError: No module named 'polars'")):
                    # Preserve the failed environment's receipt. A replacement needs
                    # both controls here and two independent grades of identical bytes.
                    for kind in ("parent", "reference"):
                        result = grade_bounded(task, control=kind)
                        require(result["passed"] is (kind == "reference") and result["checks_total"] == 5
                                and not result.get("error") and not result.get("timed_out"), "invalid Kraken control")
                    require(all(old[k] == fresh[k] for k in ("prompt_sha256", "answer_sha256", "usage"))
                            and fresh["checks_total"] == 5 and not fresh.get("error"), "invalid Kraken regrade")
                    repairs.append(dict(task_id=task.id, cause="missing polars", original=old["passed"],
                                        regraded=fresh["passed"], answer_sha256=fresh["answer_sha256"]))
                    old = grade_bounded(task, answer_record=answer)
                require(not fresh.get("timed_out") and not fresh.get("grader_error")
                        and all(old.get(k) == fresh.get(k) for k in keys),
                        f"independent regrade differs for {task.id}")
                rows.append(dict(task_id=task.id, tier=task.tier, passed=fresh["passed"],
                                 forced_close=turn["forced_close"], truncated=fresh["truncated"],
                                 elapsed_s=answer["elapsed_s"], prompt_sha256=fresh["prompt_sha256"],
                                 **answer["usage"]))
        require({p.name for p in trial.iterdir()} == {"summary.json", *(r["task_id"] for r in rows)}
                and len(summary["tasks"]) == len(rows)
                and summary["passed"] == sum(r["passed"] for r in summary["tasks"]),
                "unexpected cohort or score")
        reports.append(dict(passed=sum(r["passed"] for r in rows), original=summary["passed"],
                            repairs=repairs, tasks=rows, previous=compare(rows),
                            small_medium=compare([r for r in rows if r["tier"] != "H"])))
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--controls", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(verify(args.out, args.controls), indent=2))
