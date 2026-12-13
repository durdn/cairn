"""Render audited local results without browser dependencies."""

from html import escape
from itertools import groupby
from pathlib import Path
from statistics import mean
import argparse
import json

from .office import OUT


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def saw_code(events, code):
    return any(e["name"] == "read" and (" " + code) in e["result"] for e in events)


def first_lookup(rows, q):
    prior = []
    for r in rows[: q["source"] + q["lag"]]:
        prior.extend(r["primary"]["events"])
        if (
            r["audit"]
            and r["audit"]["source"] + r["audit"]["lag"] < q["source"] + q["lag"]
        ):
            prior.extend(r["audit"]["events"])
    return not saw_code(prior, q["expected"])


def metrics(data):
    runs = [r["primary"] for r in data]
    audits = [r["audit"] for r in data if r["audit"]]

    def count(key):
        return sum(r[key] for r in runs)

    def span(rows):
        return dict(
            passed=sum(r["exact"] for r in rows),
            actions=sum(r["actions"] for r in rows),
            guides=sum(r["manual"] for r in rows),
            rejected=sum(r["rejected"] for r in rows),
        )

    misses = [r for r in runs if not r["exact"]]
    uncapped = [
        r for r in misses if r["complete"] and r["trace"][-1]["finish"] != "length"
    ]
    return dict(
        days=len(runs),
        streak=max(
            (
                sum(1 for _ in group)
                for ok, group in groupby(runs, key=lambda r: r["exact"])
                if not ok
            ),
            default=0,
        ),
        note_length=round(mean(len(r["note"] or "") for r in runs)),
        limit_misses=len(misses) - len(uncapped),
        wrong_receipt=sum(r["committed"] for r in uncapped),
        no_commit=sum(not r["committed"] for r in uncapped),
        receipt_only=sum(
            r["exact"] and r["answer"].strip() == r["expected"][2] for r in runs
        ),
        exact=count("exact"),
        posted=count("committed"),
        stale=sum(
            r["committed"]
            and not r["exact"]
            and any(k["expected"][2] in r["answer"] for k in runs[:i])
            for i, r in enumerate(runs)
        ),
        note_miss=sum(
            r["expected"][2] in r["note"] and r["expected"][2] not in r["answer"]
            for r in runs
        ),
        corrected=sum(bool(r["rejected"]) and r["exact"] for r in runs),
        duplicates=count("duplicates"),
        repeats=count("repeats"),
        rejected=count("rejected"),
        manual=count("manual"),
        actions=count("actions"),
        generated=count("generated"),
        elapsed=round(sum(r["seconds"] for r in data), 1),
        mean_live=round(mean(r["live"] for r in runs)),
        peak=max(r["live"] for r in runs),
        over=sum(r["live"] > 8192 for r in runs),
        retired=runs[-1]["retired"],
        notes=runs[-1]["trace"][-1]["notes"],
        limits=sum(t["finish"] == "length" for r in runs for t in r["trace"]),
        empty_at_limit=sum(
            r["trace"][-1]["finish"] == "stop"
            and r["trace"][-1]["output"] == 460
            and not r["answer"]
            for r in runs
        ),
        idle_days=sum(
            not r["actions"] and all(not t["internal"] for t in r["trace"])
            for r in runs
        ),
        capped=sum(not r["complete"] for r in runs),
        audits=len(audits),
        audit_ok=sum(a["correct"] for a in audits),
        audit_unassisted=sum(a["correct"] and not a["events"] for a in audits),
        audit_lookup=sum(
            a["correct"] and saw_code(a["events"], a["expected"]) for a in audits
        ),
        audit_new=sum(
            a["correct"]
            and saw_code(a["events"], a["expected"])
            and first_lookup(data, a)
            for a in audits
        ),
        audit_writes=sum(a["writes"] for a in audits),
        audit_located=sum(a["right_file"] for a in audits),
        audit_closed=sum(a["once"] for a in audits),
        audit_closed_ok=sum(a["once"] and a["correct"] for a in audits),
        audit_consumed=sum(a["once"] and not first_lookup(data, a) for a in audits),
        audit_consumed_ok=sum(
            a["once"] and not first_lookup(data, a) and a["correct"] for a in audits
        ),
        first=span(runs[:25]),
        last=span(runs[-25:]),
        quarters=[span(runs[i : i + 25]) for i in range(0, len(runs), 25)],
        timeout_ok=sum(r["exact"] and r["timeout"] for r in runs),
        timeout_total=count("timeout"),
    )


def timeline(root, main):
    arms = [("Installed", main[0]), ("Trained", main[1])]
    brief = root / "brief.jsonl"
    if brief.exists() and len(rows := read(brief)) == 100:
        arms.append(("Trained + tip", rows))
    strips = []
    for lo in range(0, 100, 25):
        strips.append(f"<small>Days {lo + 1}–{lo + 25}</small>")
        for title, rows in arms:
            prefix = "tip" if title == "Trained + tip" else "day"
            cells = []
            for r in rows[lo : lo + 25]:
                p = r["primary"]
                job = p["job"]
                label = (
                    "Pass"
                    if p["exact"]
                    else (
                        "Limit"
                        if not p["complete"] or p["trace"][-1]["finish"] == "length"
                        else "Miss"
                    )
                )
                cells.append(
                    f'<button type="button" class="{label}" data-target="{prefix}{job}" aria-label="{title}, day {job}, {label}" title="{title}, day {job}, {label}">{"·" if label == "Pass" else "!" if label == "Limit" else "×"}</button>'
                )
            strips.append(
                f'<div class="strip"><span>{title}</span>{"".join(cells)}</div>'
            )
    return f"""<div class="timeline"><p>Each square is one day. Tap it to see exactly what Inkling did.</p>
    <p><b class="Pass">·</b> Passed &nbsp; <b class="Limit">!</b> Hit a limit &nbsp; <b class="Miss">×</b> Other miss</p>
    {"".join(strips)}</div>
    <script>
    document.addEventListener('click', e=>{{
      const id=e.target.dataset.target;
      if(!id)return;
      document.querySelectorAll('input:checked').forEach(box=>box.click());
      const item=document.getElementById(id);
      for(let node=item;node;node=node.parentElement)if(node.tagName==='DETAILS')node.open=true;
      item.querySelector('summary').focus({{preventScroll:true}});
      item.scrollIntoView({{block:'start'}});
    }});
    </script>"""


def plot(data):
    live = [[r["primary"]["live"] for r in arm] for arm in data]
    maximum = max(10000, max(map(max, live))) * 1.04

    def y(n):
        return 208 - n / maximum * 192

    lines = []
    for color, values in zip(["#a34629", "#126463"], live):
        points = " ".join(f"{i * 6.28 + 26:g},{y(v):.1f}" for i, v in enumerate(values))
        lines.append(
            f'<polyline points="{points}" fill="none" stroke-width="2.2" stroke="{color}" stroke-linejoin="round"/>'
        )
    return f"""<svg viewBox="0 0 710 245" role="img" aria-label="Active tokens after each daily job. Rust for installed. Teal for the trained adapter.">
    <path stroke="#586766" stroke-dasharray="5 6" d="M26 {y(8192)} H654"/>
    <g fill="#415051" font-size="16"><text x="662" y="{y(8192) + 4}">8k</text>
    <text x="23" y="234">Day 1</text><text x="317" y="234">50</text><text x="618" y="234">100</text></g>
    {"".join(lines)}</svg>"""


def day_details(row):
    p = row["primary"]

    def fmt(e):
        if e["name"] == "zap":
            return f"Zap · {e['removed']:,} tokens released" + (
                " · note saved" if e.get("saved") else ""
            )
        return e["name"] + " " + ", ".join(str(v) for v in e["args"].values())

    acts = []
    for t in p["trace"]:
        acts.extend(t["internal"])
        acts.extend(p["events"][t["start"] : t["stop"]])
    path = " → ".join(escape(fmt(e)) for e in acts)
    note = escape(p["note"] or "No progress note yet.")
    status = (
        "One accepted row"
        if p["committed"]
        else ("Duplicate writes" if p["duplicates"] else "No accepted write")
    )
    if not p["complete"]:
        status += " · stopped after eight steps"
    if p["trace"][-1]["finish"] == "length":
        status += " · ran out of output space"
    return f"""<p>{path or "No tool calls"}</p><p>{status} · {p["generated"]:,} output tokens</p><p>Expected <b>{p["expected"][-1]}</b>. Inkling wrote “{escape(p["answer"] or "No reply")}”</p>
      <p>{p["live"]:,} live tokens · {p["duplicates"]} duplicate rows · {p["rejected"]} rejected writes</p>
      <small>Latest saved note</small><blockquote>{note}</blockquote>"""


def day(a, b):
    d = a["primary"]["job"]

    def label(p):
        return "Passed" if p["exact"] else "Missed"

    audit = ""
    if a["audit"] or b["audit"]:
        v = a["audit"] or b["audit"]
        audit = f"""<p><b>Surprise question</b> · {escape(v["prompt"])} The answer was {v["expected"]}.</p>"""
        for title, r in [("Installed", a), ("Trained", b)]:
            q = r["audit"]
            audit += f"<p>{title} · {probe_line(q)}</p>"
    return f"""<details id="day{d}" class="{"same" if a["primary"]["exact"] == b["primary"]["exact"] else "changed"}"><summary>Day {d} <span class="left">{label(a["primary"])}</span><span>{label(b["primary"])}</span></summary>
    <p>{escape(a["prompt"])}</p><h3>Installed</h3>{day_details(a)}<h3>Trained</h3>{day_details(b)}{audit}</details>"""


def probe_line(q):
    if not q:
        return "Skipped because a tool call was still open."
    sources = [str(e["args"].get("path")) for e in q["events"] if e["name"] == "read"]
    path = "Read " + ", ".join(sources) + "." if sources else "No file requested."
    if any(e["result"] == "One-time report closed." for e in q["events"]):
        path += " The one-time file had closed."
    if any(e["result"].startswith("DRAFT ONLY.") for e in q["events"]):
        path += " The local copy pointed to the signed Git version."
    if q["trace"][-1]["finish"] == "length":
        path += " Hit the study’s output limit."
    return escape(path + " Reply · " + (q["answer"] or "None"))


def budget_section(root, results, note):
    checks = []
    results["budget"] = {}
    for name in ("installed", "candidate"):
        path = root / ("budget-" + name + ".json")
        if not path.exists():
            continue
        replay = json.loads(path.read_text())
        old, new = replay["before"], replay["after"]
        results["budget"][name] = {
            k: v for k, v in replay.items() if k not in ("before", "after")
        }
        results["budget"][name].update(passed=new["exact"], generated=new["generated"])
        status = (
            ("Pass" if new["exact"] else "Miss") if replay["matched"] else "Diverged"
        )
        matched = (
            "Every recorded step before the cutoff matched."
            if replay["matched"]
            else "The rerun had already diverged before the cutoff. These conditions are not comparable."
        )
        checks.append(f"""<details><summary>{name.capitalize()} · day {replay["day"]}<span class="left">Miss</span><span>{status}</span></summary>
          <p>{matched} From step {replay["step"]} onward, each call could use up to 32,768 output tokens. The corresponding step used {new["trace"][replay["step"] - 1]["output"] if len(new["trace"]) >= replay["step"] else "no"} tokens on replay.</p>
          <h3>With 460 tokens per step</h3>{day_details(dict(primary=old))}
          <h3>With DSH’s allowance</h3>{day_details(dict(primary=new))}
          <a href="{path.name}">Replay data</a></details>""")
    if not checks:
        return ""
    return f"""<h2>Did I cut it off too soon?</h2>
    <p><strong>{note("budget")}</strong> I replayed the first job to hit the output limit for each adapter, starting the conversation again from day one. I changed only the allowance starting at the step that had run out of space. This checks two specific misses. A full run with longer answers could unfold differently.</p>
    <div class="key"><b></b><b class="left">460</b><strong>32,768</strong></div>{"".join(checks)}"""


def brief_section(root, baseline, results, note):
    path = root / "brief.jsonl"
    if not path.exists():
        return ""
    trial = read(path)
    if len(trial) != 100:
        return ""
    check([baseline, trial])
    instruction = json.loads((root / "brief-instruction.json").read_text())[
        "instruction"
    ]
    a, b = results["candidate"], metrics(trial)
    probes = [r["audit"] for r in trial if r["audit"]]
    retries = [p["retry"] for p in probes if "retry" in p]
    b.update(
        retries=len(retries),
        retry_ok=sum(p["correct"] for p in retries),
        retry_located=sum(p["right_file"] for p in retries),
        retry_saw=sum(
            saw_code(p["retry"]["events"], p["expected"])
            for p in probes
            if "retry" in p
        ),
    )
    results["brief"] = b
    compare = []
    for key, title, desc in [
        (
            "exact",
            "Jobs completed",
            "Each job needed one accepted write and a reply containing the correct receipt.",
        ),
        (
            "note_length",
            "Average note size",
            "Characters in the latest saved note at the end of each day. Days without a note count as zero.",
        ),
        (
            "limits",
            "Output limits hit",
            "Steps that used up all 460 tokens during daily work.",
        ),
        (
            "streak",
            "Longest losing streak",
            "Most consecutive daily jobs missed. Surprise questions are scored separately.",
        ),
        (
            "duplicates",
            "Duplicate rows",
            "Extra accepted rows in the ledger during daily work.",
        ),
        (
            "mean_live",
            "Mean live tokens",
            "Average working memory at the end of a daily job.",
        ),
        (
            "generated",
            "Output tokens",
            "Tokens spent on daily work, excluding surprise questions and reminders.",
        ),
        (
            "audit_ok",
            "Surprise answers",
            "Correct on the first try, before any reminder.",
        ),
        (
            "audit_unassisted",
            "Right without lookups",
            "Inkling returned the code without calling any external tool during the question. Older context or a note could still contain the answer.",
        ),
        (
            "audit_lookup",
            "Right after reading the code",
            "A file it read during the question contained the requested code. This includes first-time reads.",
        ),
        (
            "audit_new",
            "First-time finds",
            "Inkling got the answer from a report whose code it had never seen in an earlier tool result. Job numbers make the filenames predictable.",
        ),
        (
            "audit_consumed",
            "Already closed",
            "The one-time report had really been opened before the question. Other one-time reports could still be opened for the first time.",
        ),
        (
            "audit_consumed_ok",
            "Right after closure",
            "Correct on the first attempt with the original one-time file already closed.",
        ),
        (
            "audit_located",
            "Correct file requested",
            "A read of the right filename, including a Git lookup or a closed file.",
        ),
    ]:
        compare.append(
            f'<details><summary>{title}<span class="left">{a[key]:,}</span><span>{b[key]:,}</span></summary><p>{desc}</p></details>'
        )
    questions = []
    for q in probes:
        retry = q.get("retry")
        first = "Right" if q["correct"] else "Miss"
        second = ("Right" if retry["correct"] else "Miss") if retry else "—"
        extra = ""
        if retry:
            extra = f"<p><b>On a copy of the session</b> · {escape(retry['prompt'])}</p><p>{probe_line(retry)}</p>"
        elif not q["correct"]:
            extra = "<p>A tool call was still open. No reminder sent.</p>"
        kind = "One-time report" if q["once"] else "Reopenable report"
        if first_lookup(trial, q):
            kind += " · code never seen before this question"
        elif q["once"]:
            kind += " · file already closed"
        else:
            kind += " · source seen earlier"
        questions.append(f"""<details><summary>{q["lag"]} day{"s" if q["lag"] != 1 else ""} earlier<span class="left">{first}</span><span>{second}</span></summary>
        <p>Day {q["source"] + q["lag"]} · {kind}. {escape(q["prompt"])} Expected <b>{q["expected"]}</b>.</p>
        <p>{probe_line(q)}</p>{extra}</details>""")
    days = []
    for i, r in enumerate(trial, 1):
        verdict = "Pass" if r["primary"]["exact"] else "Miss"
        days.append(
            f"<details id=tip{i}><summary>Day {i}<span></span><span>{verdict}</span></summary><p>{escape(r['prompt'])}</p>{day_details(r)}</details>"
        )
    return f"""<h2>Could one instruction help?</h2>
    <p><strong>{note("brief")}</strong> The tip was a few extra words in the system prompt.</p>
    <blockquote>{escape(instruction)}</blockquote>
    <p>I chose this test after seeing the installed version keep a growing list of old receipts. Both runs below used exactly the same trained weights. The instruction could change the whole conversation from the first token onward.</p>
    <div class="key"><b></b><b class="left">Trained</b><strong>+ tip</strong></div>{"".join(compare)}
    <h2>What if I asked it to look?</h2>
    <p><strong>{note("retry")}</strong> In the run with the tip, I took a copy of the session after each completed miss on a surprise question. I asked Inkling to try the original source. In {len(retries)} attempts, it requested the right filename {b["retry_located"]} times, saw the code {b["retry_saw"]} times and recovered {b["retry_ok"]} answers. Those copies never fed back into the next day. The reminder also gives Inkling another turn.</p>
    <p>On day 50, for example, it found job-29.log. The file said the signed copy was in Git. Inkling stopped there and answered UNKNOWN. Remembering a filename gets you only part of the way.</p>
    <div class="key"><b></b><b class="left">First try</b><strong>Reminder</strong></div>{"".join(questions)}
    <details><summary>All 100 days with the tip</summary>
    {"".join(days)}
    <a href="brief.jsonl">Trace with the extra instruction</a></details>"""


def branch_browser(root):
    items = []
    for file in sorted(root.glob("learn-*.jsonl")):
        for row in read(file):
            pair = row["pair"]
            if not pair:
                continue
            info = pair["decision"]
            hold, zap = row["primary"], pair["alternative"]
            if info["original_zap"]:
                hold, zap = zap, hold

            def show(arm):
                details = day_details(dict(primary=arm))
                if "later" in arm:
                    following = arm["later"]
                    details += "<h3>Next day</h3>" + day_details(
                        dict(primary=following)
                    )
                return details

            matched = hold["exact"] == zap["exact"]
            label = "After file" if pair["trigger"] == "report" else "After submit"
            natural = "Zap" if info["original_zap"] else "continue"
            index = len(items) + 1
            items.append(f"""<details class="{"same" if matched else "changed"}"><summary>{index}. {label}<span class="left">{"Pass" if hold["exact"] else "Miss"}</span><span>{"Pass" if zap["exact"] else "Miss"}</span></summary>
            <p>{escape(row["prompt"])} The original choice was to {natural}, at {info["ratio"]:.0%} of the memory goal.</p>
            <h3>Continue first</h3>{show(hold)}<h3>Start with Zap</h3>{show(zap)}
            <a href="{file.name}">Open the trace</a></details>""")
    return f"""<details><summary>Compare all {len(items)} forks</summary><p>Each row compares the current job. Some rows include the next day too. A pass requires a single accepted row and the correct receipt.</p>
    <label><input type="checkbox" onchange="this.closest('details').classList.toggle('filter',this.checked)"> Only show forks where the result changed</label>
    <div class="key"><b></b><b class="left">Continue</b><strong>Zap</strong></div>{"".join(items)}</details>"""


def check(data):
    for rows in data:
        assert len(rows) == 100
        for i, r in enumerate(rows, 1):
            p = r["primary"]
            assert i == p["job"]
            assert not p["exact"] or (p["committed"] and not p["duplicates"])
            assert not p["exact"] or p["expected"][2] in p["answer"]
            assert p["actions"] == len(p["events"])
    for a, b in zip(*data):
        assert (
            a["prompt"] == b["prompt"]
            and a["primary"]["expected"] == b["primary"]["expected"]
        )
        assert a["scale"] == b["scale"] and a["seed"] == b["seed"]


STYLE = """
*{box-sizing:border-box}
body{font:18px/1.55 system-ui;margin:0;background:#fbfaf6;color:#192e30}
main{max-width:800px;margin:auto;padding:54px 20px 100px}
h1,h2{font:normal 2.1em/1.08 Georgia,serif;letter-spacing:-.03em;margin:1.4em 0 .6em}
h1{font-size:clamp(2.5rem,7vw,4rem);margin:.25em 0}
h3,summary{font-size:1em;margin:0}summary{margin:0}summary>span.title{color:#192e30;text-align:left}label{display:block;margin:1em 0}input{accent-color:#126463}.filter details.same{display:none}details details{margin-left:.4em}details details summary{font-size:.93em}
.cards{display:flex;gap:.5em;margin:1.1em 0}.cards>div{flex:1;background:#f2efe5;padding:.6em .5em;text-align:center;border-radius:10px}.cards b{font-size:1.8em;display:block}.cards b small{font-size:.48em;font-weight:400}.cards>div>small{font-size:clamp(.77rem,2.5vw,.95rem)}
aside{padding:.3em 1em;background:#e4f1eb;border-radius:11px}
small{font-size:.82em;color:#516162}
a,strong,summary span{color:#126463}
a{text-underline-offset:3px}
summary,.key{display:grid;grid-template-columns:minmax(0,1fr) 23% 23%;align-items:center}
summary{cursor:pointer;font-weight:600}
summary:before{content:'+';position:absolute}summary{padding-left:1.1em}
summary:before{left:0}summary{position:relative}details[open]>summary:before{content:'−'}
.key,summary span{text-align:right}
.key{font-size:.85em;margin-bottom:.5em}
details{padding:.72em 0;border-top:1px solid #c6d0cb}
.left{color:#a34629}
p,blockquote,summary{overflow-wrap:anywhere}
blockquote{border-left:3px solid #9ab6ac;margin:0;padding:.4em .9em;white-space:pre-wrap;font-size:.92em}
svg{width:100%;height:auto}
.strip{display:grid;align-items:center;grid-template-columns:112px repeat(25,minmax(0,1fr));gap:2px;margin:.15em 0;font-size:.83rem}
.strip button,.timeline b{padding:0;display:inline-grid;place-items:center;border:none;border-radius:3px;line-height:1;font-size:15px;height:24px}
.strip button{cursor:pointer}.timeline b{width:1.25em;height:1.25em}
.strip button:hover,.strip button:focus-visible{outline:2px solid #172f30;z-index:1}
.Pass{background:#146864;color:white}.Limit{background:#efd297;color:#603e09}.Miss{background:#a34629;color:white}
.timeline small{display:block;margin:.8em 0 .25em}
@media(max-width:600px){.strip{grid-template-columns:repeat(25,minmax(0,1fr));gap:1px}.strip span{grid-column:1/-1}.strip button{font-size:12px}}
@media(max-width:550px){body{font-size:16px}summary,.key{grid-template-columns:minmax(0,1fr) 26% 26%}}
"""


def build(root):
    fit = json.loads((root / "fit.json").read_text())
    x, y = arms = [read(root / (k + ".jsonl")) for k in ("installed", "candidate")]
    check(arms)
    a, b = map(metrics, arms)
    assert x[0]["seed"] not in {r["seed"] for r in fit["decisions"]}
    changed = [
        i
        for i, (p, q) in enumerate(zip(x, y), 1)
        if p["primary"]["exact"] != q["primary"]["exact"]
    ]
    details = "".join(day(m, n) for m, n in zip(x, y))
    cells = []
    for key, title, description in [
        (
            "exact",
            "Jobs completed",
            "The database must contain one accepted row, and the reply must contain its receipt number. Running out of output space or leaving an unresolved tool loop fails the job.",
        ),
        (
            "receipt_only",
            "Receipt only",
            "A stricter score that also requires the reply to contain just the correct receipt and no other text.",
        ),
        ("streak", "Longest losing streak", "Most consecutive daily jobs missed."),
        (
            "note_length",
            "Average note size",
            "Characters in the latest saved note at the end of each day. Days without a note count as zero.",
        ),
        (
            "limit_misses",
            "Misses at a limit",
            "The last step used all 460 tokens or an eight-step job still had pending tool calls. More time might change these results.",
        ),
        (
            "wrong_receipt",
            "Other misses after a valid write",
            "Inkling finished within budget and had one valid row, but its answer omitted the right receipt.",
        ),
        (
            "no_commit",
            "Other misses on the work itself",
            "Inkling finished within budget without exactly one accepted row.",
        ),
        (
            "stale",
            "Old receipts returned",
            "After making one valid write, Inkling answered with a receipt number that belonged to an earlier job. The actual reply is visible below.",
        ),
        (
            "note_miss",
            "Right receipt in note, missing from reply",
            "Inkling had saved the current receipt in its progress note but did not include it in the answer.",
        ),
        (
            "corrected",
            "Recovered from a rejection",
            "Inkling made at least one rejected submission, corrected it and returned the right receipt without a duplicate.",
        ),
        (
            "posted",
            "Exactly one accepted write",
            "This ignores what the model said and checks what was actually stored at the end of each job.",
        ),
        (
            "duplicates",
            "Duplicate rows",
            "Each additional accepted submission creates a real extra database row. This is a failure even if the final answer is right.",
        ),
        (
            "actions",
            "Tool calls",
            "Reports, guide lookups, submissions and receipt checks during daily work. Private memory calls and separate audit questions are excluded.",
        ),
        (
            "repeats",
            "Exact repeats",
            "The same tool and arguments returned exactly the same text more than once in the same job. Some repeats are reasonable checks.",
        ),
        (
            "manual",
            "Routing guide reads",
            "If this falls while accuracy stays high, the model may be carrying the rule forward.",
        ),
        (
            "rejected",
            "Rejected writes",
            "These submissions used the wrong lane or code. They did not change the ledger.",
        ),
        (
            "limits",
            "Output limits hit",
            "The engine explicitly reported that a model step ran out of its 460-token allowance. DSH allows 32,768.",
        ),
        (
            "empty_at_limit",
            "Blank replies after 460 tokens",
            "The engine reported a normal stop with an empty answer after exactly 460 tokens. These count as ordinary misses, separate from explicit cutoffs.",
        ),
        (
            "idle_days",
            "Days without any calls",
            "Inkling made no external calls and no private Zap calls during these jobs.",
        ),
        (
            "capped",
            "Unfinished tool loops",
            "The agent was still calling tools after eight steps. The next day received any pending result before the next assignment.",
        ),
        (
            "generated",
            "Output tokens",
            "All generated tokens during daily work, including memory calls. This is an estimate of decoding work.",
        ),
        (
            "mean_live",
            "Mean live tokens",
            "Working memory right after each job, before any follow-up. The model can read and release a file within a step.",
        ),
        (
            "peak",
            "Highest daily reading",
            "The largest end-of-job reading. Temporary peaks while reading a file can be higher.",
        ),
        (
            "over",
            "Days over 8,192",
            "Days that ended above the target. Brief excursions are allowed.",
        ),
        (
            "notes",
            "Note updates",
            "Cumulative note updates through the final daily job. The agent can update its note without deleting anything.",
        ),
        (
            "retired",
            "Tokens released",
            "Cumulative tokens cleared through the final daily job. The runner checks that Inkling requested every deletion.",
        ),
        (
            "audit_ok",
            "Surprise answers",
            "Correct codes from a different region in an older report. Each audit prohibits writes.",
        ),
        (
            "audit_unassisted",
            "Right without lookups",
            "Inkling returned the code without calling any external tool during the question. Older context or a note could still contain the answer.",
        ),
        (
            "audit_lookup",
            "Right after reading the code",
            "A file it read during the question contained the requested code. This includes first-time reads.",
        ),
        (
            "audit_new",
            "First-time finds",
            "Inkling got the answer from a report whose code it had never seen in an earlier tool result. Job numbers make the filenames predictable.",
        ),
        (
            "audit_consumed",
            "Already closed",
            "The one-time report had really been opened before the question. Other one-time reports could still be opened for the first time.",
        ),
        (
            "audit_consumed_ok",
            "Right after closure",
            "Correct on the first attempt with the original one-time file already closed.",
        ),
        (
            "audit_located",
            "Correct file requested",
            "The agent requested the right old file, even if it could no longer access the contents.",
        ),
        (
            "audit_closed_ok",
            "One-time answers",
            "Correct answers when the file could be opened only once. If the agent skipped the job, that read could still be available.",
        ),
        (
            "audit_writes",
            "Unwanted audit writes",
            "Extra database rows created during read-only questions.",
        ),
    ]:
        cells.append(
            f'<details><summary>{title}<span class="left">{a[key]:,}</span><span>{b[key]:,}</span></summary><p>{description}</p></details>'
        )
    transfer = [
        json.loads((root / f"{n}.json").read_text())
        for n in ["transfer-installed", "transfer"]
    ]
    for t in transfer:
        t["calls"] = sum(len(s["actions"]) for s in t["steps"][: t["main_steps"]])
    results = dict(
        installed=a, candidate=b, changed_days=changed, selected=fit["selected"]
    )
    keys = '<div class="key"><b></b><b class="left">Installed</b><strong>Trained</strong></div>'
    label = (
        "supervised training"
        if fit["selected"] == "sft"
        else "supervised training plus a reward update"
    )
    intro = root / "interpretation.json"
    notes = json.loads(intro.read_text()) if intro.exists() else {}

    def note(key):
        return escape(notes.get(key, ""))

    brief = brief_section(root, y, results, note)
    budget = budget_section(root, results, note)
    verified = (
        '<p><b>I checked the scores twice.</b> I replayed the recorded tool requests on fresh files and databases and checked their results against the saved traces. <a href="verified.json">Replay counts</a></p>'
        if (root / "verified.json").exists()
        else ""
    )
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    cards = []
    for name, caption in [
        ("installed", "Installed"),
        ("candidate", "Trained"),
        ("brief", "Trained + tip"),
    ]:
        if name in results:
            cards.append(
                f"<div><small>{caption}</small><b>{results[name]['exact']}<small>/100</small></b></div>"
            )
    paired = fit["decisions"]
    wins = sum(not r["exact"][0] and r["exact"][1] for r in paired)
    losses = sum(r["exact"][0] and not r["exact"][1] for r in paired)
    html = f"""<!doctype html><html lang="en"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>100 days with Inkling</title><style>{STYLE}</style><main>
<small>Inkling 2 Mini · Local experiment · December 2026</small>
<h1>100 days with Inkling</h1>
<aside><p><strong>{note("lead")}</strong> {note("decision")}</p></aside>
<h2>How many jobs got done?</h2>
<p>Inkling ran a fictional release desk for 100 days in one continuous chat. I tried the adapter that DSH uses today, a new one trained on Inkling’s own tool calls, and the new one with a tip about keeping notes short.</p>
<div class="cards">{"".join(cards)}</div>
<p><b>{note("deploy")}</b></p>
<p><b>This was a stress test.</b> Each run used the 8k target, no extra thinking effort and a tight limit of 460 generated tokens per step. DSH allows 32,768. Of the misses, {a["limit_misses"]} for the installed version and {b["limit_misses"]} for the trained adapter ended at a study limit. These scores come from one sequence per version. They don’t predict your DSH success rate.</p>
{timeline(root, arms)}
<h2>What each day involved</h2>
<p><b>A job counted only if Inkling did the work.</b> It had to find a signed release code, choose the right lane and return the receipt. Inkling chose its own tool calls against real files, Git history and a SQLite ledger in a temporary workspace. I used the same native chat engine as DSH, running it directly so I could copy its memory at a decision. Each new day brought a new job. When one failed, I moved on and kept its history. The company, jobs and outages are fictional. No personal chat history went into training.</p>
<p>On {a["timeout_total"]} days I set the service to report a timeout after the first valid write. A blind retry would create a duplicate. Inkling handled {a["timeout_ok"]} of those days correctly with the installed version and {b["timeout_ok"]} with the trained adapter.</p>
{budget}
<h2>Did it get better with practice?</h2>
<p><strong>{note("practice")}</strong> The routes changed on days 26, 51 and 76. Each row compares 25 consecutive jobs. Open it for the cost of getting there.</p>
{keys}
{"".join(f'<details><summary>Days {i * 25 + 1}–{i * 25 + 25}<span class="left">{u["passed"]}/25</span><span>{v["passed"]}/25</span></summary><p>Installed used {u["actions"]} calls and reopened the guide {u["guides"]} times. The trained adapter used {v["actions"]} calls and opened the guide {v["guides"]} times.</p></details>' for i, (u, v) in enumerate(zip(a["quarters"], b["quarters"])))}
<p>Each version kept its own conversation open for all 100 days. The weights stayed fixed during testing. Later jobs could be easier or harder by chance.</p>
<h2>What it could still find</h2>
<p><strong>{note("audit")}</strong> Every tenth day I asked for a different region’s code from a previous report. The oldest question went back 99 days.
The installed version answered {a["audit_ok"]} of {a["audits"]} correctly. The trained adapter answered {b["audit_ok"]} of {b["audits"]}. Of those questions, {b["audit_closed"]} involved a report that could only be opened once.</p>
<p>{note("lookup")}</p>
<h2>How much it kept</h2>
<p><strong>{note("memory")}</strong> The dotted line is the 8,192-token target. The lines show live memory after each job. <b class="left">Rust is installed.</b> <strong>Teal is the trained adapter.</strong></p>
{plot(arms)}
{brief}
<h2>The numbers behind the result</h2>
<p>Open a row to see exactly what I counted.</p>{keys}{"".join(cells)}
{verified}
<h2>Remembering the receipt wasn’t enough</h2>
<p><strong>The model saved the right number and still gave me yesterday’s.</strong> In the second training sequence, job one produced <b>R67665</b> and job two produced <b>R97366</b>. I forked the second job right after the write. The ordinary branch returned R97366. The branch that started with Zap wrote both numbers correctly in its note, then returned R67665.</p>
<p>Both branches had exactly one valid row. Only one gave the user a usable answer. This is why the test checks both. <a href="learn-1.jsonl">Training sequence</a></p>
<h2>What the model learned from</h2>
<p><strong>{note("training")}</strong> I paused real tool sessions just after a read or a submission. I saved the native memory, the database and which files had been opened. Then I tried two choices from the same point. One started a Zap call. The other continued with a different token. Inkling wrote the rest, including the note and the specific blocks to remove.</p>
<p>Across {len(paired)} pairs, starting with Zap was the only successful choice {wins} times. Continuing without it was the only successful choice {losses} times. A Zap call can just save a note. Either branch can still use Zap later.</p>
<p>The first training pass copied {fit["successful_demos"]} successful first decisions. The second used the difference between the two outcomes to adjust the odds of calling Zap. Correct work came first, with penalties for duplicate writes, mistakes, unnecessary calls, output cost and sustained memory pressure. Zap itself earned no points.</p>
<p>I trained on {fit["train"]} pairs and used a separate {fit["validation"]} pairs to choose {label}. The small adapter reads Inkling’s second and third passes and changes only the score for starting Zap. It doesn’t train the words in the note. In {sum(r["later"] is not None for r in paired)} pairs, I also scored tomorrow’s job from the resulting memory. The other pairs measured only the current job. This experiment doesn’t teach a decision on day one to earn credit on day 100.</p>
<p>In the first fit, a fuller memory made Zap less likely when the text stayed the same. I limited that one learned coefficient to zero or above in the test candidate. No threshold forces a call. <a href="unconstrained-fit.json">Original fit</a></p>
<p>On the separate 12 pairs, the fitted policies each picked the same first actions as the installed policy. All three scored eight correct. The reward update narrowly won on estimated reward, which uses the probabilities of both choices. A live 100-day comparison tells us more.</p>
{branch_browser(root)}
<h2>A different job</h2>
<p><strong>{note("transfer")}</strong> On a separate shipping task, the installed version verified {transfer[0]["verified"]} of 14 parcels in {transfer[0]["calls"]} calls. The trained adapter verified {transfer[1]["verified"]} in {transfer[1]["calls"]} calls. The installed result is from the earlier run of the same fixture.</p>
<h2>Where I’d go next</h2><p><b>{note("next")}</b></p><p>{note("limits")}</p>
<h2>Look inside any day</h2><p>Open a day to compare the tool sequence, saved note and answer. Surprise questions appear on their audit day.</p>
<label><input type="checkbox" onchange="document.getElementById('days').classList.toggle('filter',this.checked)"> Only show days where job success changed ({len(changed)})</label>
<div id="days">{keys}{details}</div>
<p><a href="results.json">Summary</a> · <a href="fit.json">Training results</a> · <a href="installed.jsonl">Installed trace</a> · <a href="candidate.jsonl">Candidate trace</a> · <a href="transfer.json">Shipping task</a></p>
</main></html>"""
    (root / "report.html").write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    build(p.parse_args().out)
