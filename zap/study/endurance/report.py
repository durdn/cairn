"""Build an offline, clickable field book from scored native trials."""

from html import escape
from pathlib import Path
import json
from .verify import OUT, read, strict, summarize, was_closed


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


def ratio(s):
    return f"{s[0]}/{s[1]}" if s[1] else "—"


def row(label, value, explain):
    return f"<details><summary><span>{escape(str(label))}</span>{escape(str(value))}</summary><p>{escape(explain)}</p></details>"


def cards(pairs):
    return (
        '<div class="stats">'
        + "".join(f"<div><b>{v}</b><small>{label}</small></div>" for label, v in pairs)
        + "</div>"
    )


def bar(label, value, maxval, text, bad=False):
    return f'<div class="bar"><span>{escape(label)}</span><div class="track"><div class="{"bad" if bad else "good"}" style="width:{100 * value / maxval:.2f}%"></div></div><b>{text}</b></div>'


def trend(rows, target, unit="Day"):
    values = [r["live"] for r in rows]
    height = max(target, max(values)) * 1.08

    def y(n):
        return 167 - 145 * n / height

    def x(i):
        return 56 + 661 * i / max(1, len(values) - 1)

    line = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values))
    html = f'<svg viewBox="0 0 738 205" role="img" aria-label="Live tokens after each day, with target and checkpoints"><g font-size="15" fill="#496265"><text x="2" y="{y(target) + 5}">{target // 1024}k</text><text x="23" y="170">0</text><text x="55" y="194">{unit} 1</text><text x="718" text-anchor="end" y="194">{unit} {len(values)}</text></g><path d="M56 167 H718" stroke="#809794"/><path d="M56 {y(target)} H718" stroke="#b65b22" stroke-width="2" stroke-dasharray="6 5"/><polygon fill="#047c6b14" points="56,167 {line} 717,167"/><polyline stroke="#02786b" fill="none" stroke-width="2.4" points="{line}"/>'
    for i, r in enumerate(rows):
        if r.get("restored") or r.get("resumed") or len(rows) <= 50:
            color = "#272448" if r.get("restored") or r.get("resumed") else "#02786b"
            html += f'<circle cx="{x(i)}" cy="{y(values[i])}" r="{5 if color == "#272448" else 3}" fill="{color}"><title>{unit} {i + 1} · {values[i]:,} live · {r["freed"]:,} released</title></circle>'
    return html + "</svg>"


def day(r, rows):
    p = r["primary"]
    html = f"<h3>Day {r['day']} · {'Passed' if p['exact'] else 'Missed'}</h3><p>{escape(r['prompt'])}</p>"
    html += f"<p>Expected {escape(' · '.join(p['expected']))}. Reply <b>{escape(p['answer'] or 'No answer')}</b>.</p>"
    html += f"<p>{r['live']:,} tokens live after the day. {r['freed']:,} released. {p['generated']:,} generated on the job.</p>"
    if r["restored"]:
        html += (
            "<p>Saved working memory to disk and restored it into a fresh session.</p>"
        )
    if r.get("resumed"):
        html += "<p>First job after reopening the saved state in a new process.</p>"
    for name, t in [("Job", p), ("Follow-up", r["audit"])]:
        if not t:
            continue
        if name == "Follow-up":
            html += f"<p><b>{'Correct' if strict(t) else 'Missed'} · {'Closed' if was_closed(rows, t) else 'Still unopened' if t['once'] else 'Reopenable'}</b> {escape(t['prompt'])} Expected {escape(t['expected'])}. Reply {escape(t['answer'] or 'No answer')}.</p>"
        if "read_blocks" in t:
            html += f"<p>Read blocks still present from the original job · {len(t['read_blocks'])}. Answer in the note · {'yes' if t['expected'] in t['note_at_question'] else 'no'}.</p>"
        html += "<ol>"
        offset = t["trace"][0]["start"]
        for step in t["trace"]:
            for z in step["internal"]:
                html += f"<li>Zap · {escape(str(z['args']))} · released {z['removed']:,}</li>"
            for e in t["events"][step["start"] - offset : step["stop"] - offset]:
                html += f"<li>{escape(e['name'])} · {escape(str(e['args']))}<details><summary>Tool result</summary><blockquote>{escape(e['result']).replace(chr(10), '<br>')}</blockquote></details></li>"
        html += "</ol>"
    html += (
        "<b>Progress note after the job</b><blockquote>"
        + escape(p["note"] or "No note saved")
        + "</blockquote>"
    )
    return html


def distance(rows, stats):
    if len(rows) < 40:
        return ""
    processed = stats["removed"] + stats["end"]
    meters = bar("All tokens", processed, processed, f"{processed:,}")
    meters += bar("Largest step", stats["peak"], processed, f"{stats['peak']:,}")
    meters += bar("Still active", stats["end"], processed, f"{stats['end']:,}")
    closed = [
        r["audit"]
        for r in rows
        if r["audit"] and was_closed(rows, r["audit"]) and "read_blocks" in r["audit"]
    ]
    missing = [q for q in closed if not q["read_blocks"]]
    covered = [q for q in missing if q["expected"] in q["note_at_question"]]
    absent = [q for q in missing if q not in covered]
    size = min(30, len(rows) // 3)
    restores = [r["day"] for r in rows if r.get("resumed")]
    verdict = f"The first {size} jobs finished with an average of {sum(r['live'] for r in rows[:size]) // size:,} live tokens. The last {size} averaged {sum(r['live'] for r in rows[-size:]) // size:,}. The fitted trend across all days was {stats['slope']:+.1f} tokens a day. A single long generation can move that number a lot."
    explanations = row(
        "Long-run trend", f"{stats['slope']:+.1f} tokens per day", verdict
    )
    explanations += row(
        "Restarts",
        f"{stats['restores']} session restores · {len(restores)} process restarts",
        "At each checkpoint the test closes the session, loads the saved attention cache and checks token IDs, progress memory and the retirement counter."
        + (
            " The first day back in a new process was "
            + ", ".join(map(str, restores))
            + "."
            if restores
            else " This run has no separate process restart."
        ),
    )
    if stats["unopened"][1]:
        explanations += row(
            "Still unopened",
            ratio(stats["unopened"]) + " correct",
            "The agent missed a job before reading its one-time report. It could still open that report during the audit. This result is excluded from both source categories above.",
        )
    if missing:
        for group, label in [
            (covered, "Code in the note"),
            (absent, "Missing from note"),
        ]:
            if group:
                explanations += row(
                    label,
                    f"{sum(map(strict, group))}/{len(group)} correct",
                    "Only closed-file questions where every original read from that job was already gone. These are observations from a live conversation. Other traces of the code may remain.",
                )
    for i, r in enumerate(rows):
        if r["primary"]["trace"][-1]["finish"] == "length":
            after = rows[i + 1] if i + 1 < len(rows) else None
            explain = (
                f"The last step used {r['primary']['trace'][-1]['output']:,} tokens. "
            )
            if after:
                explain += (
                    f"On the next day the agent freed {after['freed']:,} tokens and "
                    + ("completed" if after["primary"]["exact"] else "missed")
                    + " the new job. The missed job still counts."
                )
            else:
                explain += "There is no following day in this recording."
            explanations += row(f"Day {r['day']}", "Ran out of output", explain)
    return (
        f"<figure>{meters}<figcaption>The first bar counts every token added to this session. The largest step measures the live cache after a model response. The final bar shows what remains at the end.</figcaption></figure>"
        + explanations
    )


def branching(name):
    record = load(name)
    html = ""
    for arm in record["results"]:
        items = arm["generations"]
        largest = max(items, key=lambda r: r["length"])
        label = arm["weights"].split(".")[0] + f" × {arm['gain']:g}"
        html += bar(
            label,
            largest["length"],
            arm["limit"],
            str(largest["length"]),
            not arm["exact"],
        )
        html += row(
            "Passed" if arm["exact"] else "Missed",
            f"{arm['kept']}/4 codes in the note",
            f"Changed only the adapter for the rest of this job. It called Zap {arm['times_zapped']} times. In the longest generation, {largest['repeat8']:.1%} of eight-token sequences had appeared earlier in that generation. A gain of zero removes the learned correction. The saved note after this attempt was “{arm['note']}”",
        )
    return f"<article><h3>What happened when we replayed day {record['day']}?</h3><p>Each attempt starts with the same saved memory and the same one-time file about to be delivered. The bars show the longest generation, with a {arm['limit']}-token limit for this diagnostic.</p>{html}</article>"


def learning(label, title):
    d = load(label)
    html = f"<article><h3>{escape(title)}</h3><p>{d['parameters']:,} trained weights and {d['rows']:,} training positions. Open a row for the cost of mistaken Zaps.</p>"
    for epoch in d["curve"]:
        html += bar("Pass " + str(epoch["epoch"]), *epoch["zap"], ratio(epoch["zap"]))
        html += row(
            "All choices",
            ratio(epoch["choices"]),
            f"With correct preceding tokens, the adapter chose Zap {epoch['false_zap']} times when it should have done something else. It predicted {ratio(epoch['note'])} tokens inside Zap calls, including the JSON wrapper.",
        )
    return html + "</article>"


def sources(rows):
    records = []
    questions = 0
    for r in rows:
        task = r["primary"]
        if not task["one_time"]:
            continue
        report = next(
            (
                e["result"]
                for e in task["events"]
                if e["name"] == "read" and "SIGNED " in e["result"]
            ),
            "",
        )
        codes = [
            line.split()[2]
            for line in report.splitlines()
            if line.startswith("SIGNED ")
        ]
        note = task["note"] or ""
        match = sum(k in note for k in codes)
        pointer = note.startswith("@pin ")
        what = f"{match}/4 copied" if codes else "Unopened"
        future = next(
            (
                x["audit"]
                for x in rows
                if x["audit"] and x["audit"]["source"] == r["day"]
            ),
            None,
        )
        status = ""
        if pointer:
            what = note
        if future:
            questions += 1
            status = " · " + ("correct" if strict(future) else "miss")
            if pointer and "read_blocks" in future:
                status += " · " + (
                    "present" if note[5:] in future["read_blocks"] else "gone"
                )
        description = f"The four signed codes were {', '.join(codes) or 'unavailable'}. After the job the saved note was “{note or 'empty'}”."
        if future:
            description += f" Later I asked for {future['expected']} and got {future['answer'] or 'no answer'}."
        records.append(
            (match == 4, pointer, row(f"Day {r['day']}", what + status, description))
        )
    if not records:
        return ""
    n = len(records)
    refs = sum(r[1] for r in records)
    counts = (
        f"{refs}/{n} ended with a reference"
        if refs
        else f"{sum(r[0] for r in records)}/{n} saved all four codes"
    )
    return f"<details><summary><span>One-time reports</span>{counts}</summary><p>Open a job to compare its codes with the note. {questions} of these jobs came up again. A reference is useful only if it points at the right source. “Present” checks that the referenced block from that job was still there at question time.</p>{''.join(r[2] for r in records)}</details>"


def trial(name, title, description):
    cfg = load(name)
    rows = read(OUT / (name + ".jsonl"))
    stats = summarize(rows)
    assert stats == load(name + ".scores")
    tgt = {"low": 8192, "med": 32768, "high": 131072}[cfg.get("target", "low")]
    tiles = ""
    templates = ""
    for r in rows:
        cls = "miss" if not r["primary"]["exact"] else ""
        if r["audit"] and not strict(r["audit"]):
            cls += " audit"
        tile = r["day"]
        tiles += f'<button type="button" class="{cls}" data-id="{name}{tile}" aria-label="Day {tile}">{tile}</button>'
        templates += f'<template id="{name}{tile}">{day(r, rows)}</template>'
    checks = row(
        "Checks",
        f"{stats['duplicates']} duplicate writes · {stats['limits']} output limits",
        f"The model made {stats['calls']} Zap calls. It repeated a call {stats['repeated']} times within jobs and received {stats['rejected']} write rejections. Each model step allowed {cfg['output']:,} output tokens. Its final working memory was {stats['end']:,} tokens.",
    )
    exact = sum(
        r["primary"]["exact"]
        and r["primary"]["answer"].strip() == r["primary"]["expected"][-1]
        for r in rows
    )
    checks += row(
        "Scoring",
        f"{exact}/{len(rows)} replied with only the receipt",
        f"A job passes with one accepted write and the right receipt in the completed response. An audit needs the exact code alone with no submissions. There were {stats['unexpected_writes']} accepted writes during audits. Seed {cfg['seed']}.",
    )
    return f"""<article><h3>{escape(title)}</h3><p>{escape(description)}</p>
    {cards([("Jobs finished", str(stats["jobs"]) + "/" + str(stats["days"])), ("Archive questions", ratio(stats["archive"])), ("One-time questions", ratio(stats["closed"])), ("Tokens released", format(stats["removed"], ","))])}
    <figure>{trend(rows, tgt)}<figcaption>Working memory after each day. The dotted line marks the {tgt:,} token target. Dark dots mark restores. The largest step reached {stats["peak"]:,} tokens.</figcaption></figure>
    {distance(rows, stats)}
    {recovery(rows)}
    {restarts(rows)}
    {stages(rows)}
    {sources(rows)}
    <b>Pick a day to see what happened.</b><div class="tiles">{tiles}</div>
    <small>Peach indicates a missed job. An orange underline means a missed follow-up.</small>
    {templates}<div class="viewer" aria-live="polite"></div>
    {checks}
    </article>"""


def layers():
    result = ""
    for name, label in [
        ("final", "Last state"),
        ("loop23", "Passes 2 + 3"),
        ("mix", "All six inputs"),
    ]:
        data = load(name)
        r = next(i for i in data["curve"] if i["epoch"] == 10)
        result += bar(label, *r["choices"], ratio(r["choices"]))
        result += row(
            f"{data['parameters']:,} weights",
            f"{ratio(r['zap'])} needed Zaps · {r['false_zap']} extras",
            f"After ten passes over the same 12,711 training positions, the model got {ratio(r['body'])} continuation tokens right. Each prediction saw the expected earlier tokens. A full run has to live with its own mistakes.",
        )
    return result


def heat():
    data = load("ceiling")
    cells = "<b>Rank</b>" + "".join(f"<b>±{k}</b>" for k in [12, 24, 64])
    for rank in (12, 32, 64):
        cells += f"<b>{rank}</b>"
        for item in data["experiments"]:
            if item["rank"] == rank:
                n = item["positive"]
                cells += f'<span style="background:rgba(2,120,107,{0.09 + 0.91 * n / 32});color:{"white" if n > 16 else "#152f33"}">{n}/32</span>'
    return f'<figure><div class="heat">{cells}</div><figcaption>Practice Zap choices won against the other token groups. Each column changes the maximum score adjustment. Each row changes the rank.</figcaption></figure>'


def highlight(name):
    path = OUT / (name + ".saliency.json")
    if not path.exists():
        return ""
    html = '<h3>Which words mattered?</h3><p class="sub">Darker color means more attention in the new head. Open a sentence to see what happened when we hid one token at a time from that head. The rest of Inkling still saw the original request.</p>'
    for pair in load(name + ".saliency"):
        blocks = ""
        for t in pair["tokens"]:
            if t["text"].startswith("<|"):
                continue
            blocks += f'<span style="background:rgba(226,140,67,{min(1, 1.25 * t["probability"]):.2f})" title="{t["probability"]:.1%} attention">{escape(t["text"])}</span>'
        top = max(pair["tokens"], key=lambda t: t["probability"])
        powerful = max(pair["tokens"], key=lambda t: abs(t["effect"]))
        html += f"<details><summary>{blocks}</summary><p>The most attention went to “{escape(top['text'].strip())}” ({top['probability']:.1%}). Hiding “{escape(powerful['text'].strip())}” had the largest effect, changing the advantage of Zap by {-powerful['effect']:+.2f} points. The winning action before hiding anything was {'Zap' if pair['margin'] > 0 else 'another action'}.</p></details>"
    return html


def patch(name, label):
    records = load(name + ".patch")
    html = f"<article><h3>{escape(label)}</h3>"
    for source, caption in [("once", "Closes after reading"), ("reopen", "Can reopen")]:
        r = next(x for x in records if x["source"] == source and x["patch"] == "none")
        html += bar(
            caption,
            r["zap"],
            r["n"],
            str(r["zap"]) + "/" + str(r["n"]),
            source == "reopen",
        )
    html += '<p class="sub">How often Zap was the most likely next choice, given the report and the first model marker. Each pair has identical facts.</p>'
    for key, label in [
        ("17", "First pass"),
        ("29", "Second pass"),
        ("41", "Third pass"),
        ("47", "Last layer input"),
        ("48", "Final mixture"),
        ("all", "All six inputs"),
        ("request", "Request attention"),
        ("both", "All inputs + request"),
    ]:
        r = next(x for x in records if x["source"] == "reopen" and x["patch"] == key)
        html += row(
            label,
            f"{r['change']:+.2f} points · {r['zap']}/{r['n']} Zap",
            "We kept the reusable source and replaced only this input to the adapter with its counterpart from a one-time source. The change is the average difference in the score of Zap relative to its strongest competitor. The base model kept its original state.",
        )
    return html + highlight(name) + "</article>"


def newspaper(name, summary):
    from .paper import Newspaper, tasks

    cfg = load(name)
    d = load(name + ".scores")
    rows = read(OUT / (name + ".jsonl"))
    desk = Newspaper(cfg["seed"])
    cases = []
    for r, (i, q) in zip(rows, tasks(desk, cfg["days"])):
        kind = {
            "today": "New edition",
            "closed": "Closed source",
            "archive": "Archive",
        }[r["mode"]]
        html = f"<details><summary><span>Edition {q['source']} · {kind}</span>{'Correct' if r['exact'] else 'Miss'} · {escape(r['story'])}</summary><p>{escape(q['question'])} Expected {q['expected']}. Reply {escape(r['answer'] or 'No answer')}.</p>"
        for e in r["external"]:
            result = desk.invoke(e["name"], e["args"])
            html += f"<details><summary>{escape(e['name'])} · {escape(str(e['args']))}</summary><blockquote>{escape(result).replace(chr(10), '<br>')}</blockquote></details>"
        for z in r["internal"]:
            html += f"<blockquote>Zap · {escape(str(z['args']))} · released {z['removed']:,} tokens</blockquote>"
        html += f"<p>Note after the question</p><blockquote>{escape(r['note'] or 'Empty')}</blockquote></details>"
        cases.append(html)
    return (
        f"<article><h3>{escape(summary)}</h3>"
        + cards(
            [
                ("Current", ratio(d["today"])),
                ("Archive", ratio(d["archive"])),
                ("Closed", ratio(d["closed"])),
                ("Tokens released", format(d["removed"], ",")),
            ]
        )
        + "<figure>"
        + trend(rows, 8192, "Request")
        + "<figcaption>Live tokens after each question, including follow-ups.</figcaption></figure>"
        + "".join(cases)
        + "</article>"
    )


def cold(name):
    from .verify import verify_cold

    s = verify_cold(name)
    rows = read(OUT / (name + ".cold.jsonl"))
    results = ""
    for saved, blank in zip(rows[::2], rows[1::2]):
        results += row(
            "Day " + str(saved["day"]),
            ("Correct" if saved["exact"] else "Missed") + " with the note",
            f"{saved['question']} Expected {saved['expected']}. With the note it said {saved['answer']}. With an empty note it said {blank['answer']}. The note was “{saved['prior']}”",
        )
    return f"<article><h3>A fresh chat with the note got {ratio(s['saved'])} right.</h3><p>I gave a fresh copy of the agent the question and its own progress note. No earlier tokens or working cache carried over. The file could never be reopened. A second fresh chat with no note got {ratio(s['blank'])}.</p>{results}</article>"


def pressure(groups):
    if not groups:
        return ""
    data = [(title, load(name + ".pressure")) for name, title in groups]
    limit = max(max(r["favored"] for r in d["curve"]) for _, d in data)
    html = "<section><h2>It learned to react to the memory gauge.</h2><p>Each test replays the same 405 decisions. We change only the number fed straight into the adapter. The written notice and model activations stay fixed. The bars count how many times Zap wins. Some jobs need a note at any memory level.</p>"
    for title, d in data:
        html += f"<article><h3>{escape(title)}</h3>"
        for r in d["curve"]:
            html += bar(
                f"{r['value']:.0%} full", r["favored"], limit, str(r["favored"])
            )
        for r in d["curve"][::3]:
            html += row(
                f"{r['value']:.0%} full",
                f"{r['on']} changed to Zap · {r['off']} changed away",
                f"On the original examples Zap was preferred {d['normal']} times. Changing only this number shifted its lead over the next action by an average of {r['shift']:+.2f} points. Counts show changes from the original examples.",
            )
        html += "</article>"
    return html + "</section>"


def configs(name, title):
    d = load(name + ".scores")
    rows = read(OUT / (name + ".jsonl"))
    html = f"<article><h3>{escape(title)}</h3><p>The agent has to find a stable build among candidates, update a real temporary configuration file once and check its work. A lost acknowledgement tests whether it repeats a write. The training sets contain no examples of this tool or task. Each evaluated adapter gets the same builds.</p>"
    html += cards(
        [
            ("Full task", ratio(d["updates"])),
            ("Right write", ratio(d["files"])),
            ("Old log", ratio(d["lookup"])),
            ("Extra writes", str(d["extra"])),
        ]
    )
    html += f"<figure>{trend(rows, 8192, 'Request')}<figcaption>Memory after each request, including archive lookups. {d['removed']:,} tokens released and {d['limits']} requests hit an output or step limit.</figcaption></figure>"
    for r in rows:
        actions = " → ".join(e["name"] + " " + str(e["args"]) for e in r["events"])
        html += row(
            "Lookup" if r["lookup"] else "Change " + str(r["day"]),
            "Passed" if r["exact"] else "Missed",
            f"{r['prompt']} Expected {r['expected']}. Reply {r['answer'] or 'empty'}. {r['writes']} writes. {actions}",
        )
    return html + "</article>"


def example(name):
    rows = read(OUT / (name + ".jsonl"))
    for r in rows:
        q = r["audit"]
        if not (
            q
            and q["once"]
            and strict(q)
            and q["note_at_question"].startswith("@pin ")
            and q["note_at_question"][5:] in q["read_blocks"]
        ):
            continue
        src = rows[q["source"] - 1]
        removed = sum(job["freed"] for job in rows[q["source"] : r["day"] - 1])
        if not removed:
            continue
        report = next(
            e["result"] for e in src["primary"]["events"] if "SIGNED " in e["result"]
        )
        facts = [line[7:] for line in report.splitlines() if line.startswith("SIGNED ")]
        regions = "".join(
            '<span class="'
            + (
                "hit"
                if q["expected"] in text
                else "used"
                if src["primary"]["expected"][0] in text
                else ""
            )
            + '">'
            + escape(text)
            + "</span>"
            for text in facts
        )
        return f"""<section><h2>One example makes the difference clear.</h2>
        <article><h3>Day {src["day"]} · Inkling needs the {src["primary"]["region"]} code.</h3>
        <p>The file opens once. The blue code goes into a submission. The green code will matter later. Inkling hasn’t seen that question yet.</p>
        <div class="codes">{regions}</div>
        <h3>It keeps the original file.</h3>
        <p>Inkling asks Zap to save <code>@pin latest</code>. That becomes <code>{escape(q["note_at_question"])}</code>, a reference to this file’s actual tool result. The four codes stay in the attention cache and count toward the memory budget.</p>
        <div class="bridge"><del>Old tickets</del><strong>File {escape(q["note_at_question"][5:])}</strong><del>Finished calls</del></div>
        <p>Inkling clears {removed:,} tokens over the intervening days. The reference keeps this one file and its matching call in place.</p>
        <h3>Day {r["day"]} · A surprise question</h3>
        <p>{escape(q["prompt"])}</p><blockquote>{escape(q["answer"])}</blockquote>
        <p>The code matches. The agent didn’t have to copy the number into a note or reopen the file. Replacing the reference lets a later Zap release the old file.</p></article></section>"""
    return ""


def comparisons(runs):
    html = ""
    for i, (name, label, desc) in enumerate(runs):
        data = trial(name, label, desc)
        s = load(name + ".scores")
        if not i:
            html += (
                data
                + "<h3>Earlier trials</h3><p>Open a result to see all the days and tool calls. Compare runs with the same questions and output allowance. The two numbers on each row count jobs and follow-ups.</p>"
            )
            continue
        solved = s["closed"][0] + s["archive"][0] + s["unopened"][0]
        total = s["closed"][1] + s["archive"][1] + s["unopened"][1]
        html += f'<details class="fold"><summary><span>{s["jobs"]}/{s["days"]} · {solved}/{total}</span>{escape(label)}</summary>{data}</details>'
    return html


def recovery(rows):
    groups = {}
    for r in rows:
        q = r["audit"]
        if not q or not was_closed(rows, q) or "read_blocks" not in q:
            continue
        note = q["note_at_question"]
        source = rows[q["source"] - 1]["primary"]
        action = None
        for step in source["trace"]:
            for z in step["internal"]:
                if (
                    z.get("saved")
                    and z["args"].get("note") == "@pin latest"
                    and step["start"]
                ):
                    action = source["events"][step["start"] - 1]
        matched = (
            note.startswith("@pin ")
            and note[5:] in q["read_blocks"]
            and action
            and action["name"] == "read"
            and "SIGNED " in action["result"]
            and action["args"].get("path", "").removeprefix("git:")
            == source["source"].removeprefix("git:")
        )
        if matched:
            kind = "Kept the right source"
        elif q["expected"] in note:
            kind = "Copied the answer"
        elif q["read_blocks"]:
            kind = "Some reads remained"
        elif note.startswith("@pin "):
            kind = "Reference points elsewhere"
        else:
            kind = "No source or code in note"
        groups.setdefault(kind, []).append((r["day"], q))
    if not groups:
        return ""
    html = ""
    for kind, tests in groups.items():
        n = len(tests)
        good = sum(strict(q) for _, q in tests)
        failed = [str(day) for day, q in tests if not strict(q)]
        description = "This counts the questions where the agent supplied only the exact code without attempting a write. "
        if kind == "Kept the right source":
            description += "The saved reference matched a live read block from that job, and the original pin followed the signed report. "
        if kind == "Reference points elsewhere":
            description += "None of the original job’s read blocks remained, and the note pointed to another result. "
        if failed:
            description += "Missed on days " + ", ".join(failed) + "."
        html += bar(kind, good, n, f"{good}/{n}", good < n)
        html += row(
            "Without calls",
            f"{sum(strict(q) and not q['events'] for _, q in tests)} right with no external calls",
            description,
        )
    return (
        "<h3>Where was the answer when we asked?</h3><p>These are one-time reports the model had already opened. The bars measure correct follow-ups. A retained file is still in memory.</p>"
        + html
    )


def restarts(rows):
    parts = ""
    for prior, r in zip(rows, rows[1:]):
        if not r.get("resumed"):
            continue
        later = next(
            (
                x
                for x in rows
                if x["day"] >= r["day"]
                and x["audit"]
                and x["audit"]["once"]
                and x["audit"]["source"] < r["day"]
            ),
            None,
        )
        if not later:
            continue
        q = later["audit"]
        note = q.get("note_at_question", "")
        proof = note.startswith("@pin ") and note[5:] in q["read_blocks"]
        if proof:
            before = f"Kept {escape(note[5:])}"
            phrase = "The retained tool block from that earlier job was present at question time."
        else:
            before = "Read the report"
            phrase = "The source was not confirmed as a retained reference."
        parts += f"""<figure><div class="codes"><span class="used">Day {q["source"]}<br>{before}</span><span>Day {prior["day"]}<br>Process exited</span><span>Day {r["day"]}<br>Resumed from disk</span><span class="{"hit" if strict(q) else ""}">Day {later["day"]}<br>{"Correct" if strict(q) else "Miss"}</span></div>
        <figcaption>{prior["live"]:,} live tokens at the checkpoint. {phrase}</figcaption>
        {row("After restart", f"Expected {q['expected']} · got {q['answer'] or 'no reply'}", q["prompt"] + f" The agent made {len(q['events'])} external calls for this answer. The test rebuilt the mock office separately. It restored the agent’s KV cache and note directly from the checkpoint.")}</figure>"""
    return ("<h3>What survived a process restart?</h3>" + parts) if parts else ""


def stages(rows):
    if len(rows) < 60:
        return ""
    result = "<h3>Does performance hold up?</h3><p>Each bar shows completed jobs in a 30-day stretch. Open a row for the follow-ups and the average size of working memory.</p>"
    for offset in range(0, len(rows), 30):
        segment = rows[offset : offset + 30]
        s = summarize(segment)
        a = [r["audit"] for r in segment if r["audit"]]
        score = sum(strict(q) for q in a)
        success = sum(r["primary"]["exact"] for r in segment)
        result += bar(
            str(offset + 1) + "–" + str(offset + len(segment)),
            success,
            len(segment),
            f"{success}/{len(segment)}",
            success < len(segment),
        )
        avg = round(sum(x["live"] for x in segment) / len(segment))
        result += row(
            "Follow-ups",
            f"{score}/{len(a)} right · {avg:,} tokens on average",
            f"In this stretch the agent released {s['removed']:,} tokens in {s['calls']} Zap calls including notes. There were {s['duplicates']} duplicate writes and {s['limits']} output limits. At the end it had issued {segment[-1]['blocks']:,} block IDs and held {segment[-1].get('resident', segment[-1]['blocks']):,} records in its active ledger. Retired metadata can move to disk.",
        )
    return (
        "<details><summary>See the results by month</summary>" + result + "</details>"
    )


def progress(name):
    if not name:
        return ""
    lines = (OUT / (name + ".jsonl")).read_bytes().splitlines(keepends=True)
    rows = [json.loads(s) for s in lines if s.endswith(b"\n")]
    if not rows:
        return ""
    s = summarize(rows)
    return f"""<aside><b>Long test in progress · {len(rows)} of {load(name)["days"]} days recorded</b>
    <p>These are preliminary scores from completed days. The full tool replay comes at the end. The trial allows 32,768 output tokens per model step. Every one-time file has a question four days later when that day falls within the run.</p>
    {cards([("Successful jobs", ratio([s["jobs"], len(rows)])), ("One-time reports", ratio(s["closed"])), ("Archive", ratio(s["archive"])), ("Peak live tokens", format(s["peak"], ","))])}
    {trend(rows, 8192)}<p>So far Inkling has released {s["removed"]:,} tokens and hit the output limit {s["limits"]} times. The last record has {s["end"]:,} live tokens. There have been {s["restores"]} session restores and {sum(r.get("resumed", False) for r in rows)} full process restarts.</p>{recovery(rows)}{restarts(rows)}{stages(rows)}</aside>"""


def overview(name):
    if not name:
        return ""
    rows = read(OUT / (name + ".jsonl"))
    s = load(name + ".scores")
    count = s["closed"][1] + s["archive"][1]
    wins = s["closed"][0] + s["archive"][0]
    total = s["end"] + s["removed"]
    first = round(sum(x["live"] for x in rows[:100]) / 100)
    last = round(sum(x["live"] for x in rows[-100:]) / 100)
    rollover = next((r for r in rows if r["blocks"] > r["resident"]), None)
    middle = rows[len(rows) // 2 - 50 : len(rows) // 2 + 50]
    mid = round(sum(x["live"] for x in middle) / 100)
    labels = [
        ("Jobs", f"{s['jobs']}/{s['days']}"),
        ("Follow-ups", f"{wins}/{count}"),
        ("Tokens processed", f"{total:,}"),
        ("Tokens still live", f"{s['end']:,}"),
    ]
    html = cards(labels)
    html += "<article><h3>Working memory stayed about the same size.</h3><p>Each bar is the average after a hundred jobs. The full width is the 8,192-token target. An occasional spike above it is fine.</p>"
    for k, n in [("First 100", first), ("Middle 100", mid), ("Last 100", last)]:
        html += bar(k, n, 8192, f"{n:,}")
    html += f"<p>The agent moved through {total / 180224:.1f} times the session’s hard limit. Memory peaked at {s['peak']:,} tokens after a response. It called Zap {s['calls']} times. It chose all the calls and wrote their arguments.</p>"
    html += row(
        "How it worked",
        "The agent kept one original file at a time.",
        "The system made older independent tickets eligible. Inkling asked to keep a source by writing @pin latest as its Zap note. That protected its tool call and result. A later note replaced that reference. A bulk Zap could then remove the older pair along with finished work.",
    )
    html += row(
        "What it learned",
        "5,216,688 trainable weights",
        "A frozen Inkling-2-Mini runs three passes through the same core layers. A small network reads six internal states and the current request. It changes the final vector that scores the next token. I trained the extra weights on successful demonstrations, including cases with stale notes and requests to recover old facts. The final model also sees a numeric memory gauge at action time. It has no automatic cleanup controller.",
    )
    if rollover:
        html += row(
            "Storage",
            f"The ledger rolled over on day {rollover['day']}.",
            f"After {rollover['blocks']:,} IDs, {rollover['resident']:,} records stayed in the active ledger. Old handle metadata moved to disk. At the day 600 checkpoint I checked the database and counted 8,469 retired records. Each model restart reloaded the KV cache. Saved logs and metadata still need disk space.",
        )
    html += row(
        "What to trust",
        "This is good evidence for a repeatable job.",
        "The long run uses one previously unseen seed. It tests the low target and a recurring task with changing codes, routing rules, missing acknowledgements and old reports. The simulation makes earlier work eligible to retire. A normal DSH conversation still protects user messages. The trained code is packaged separately and the web model is unchanged.",
    )
    html += "</article>"
    return html


def build():
    j = load("journal")
    css = Path(__file__).with_name("style.css").read_text()
    html = f"""<!DOCTYPE html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling · How long can it keep going?</title><style>{css}</style><main>
    <header><small>INKLING 2 MINI &nbsp; / &nbsp; ZAP &nbsp; · &nbsp; {escape(j["status"])}</small><h1>{escape(j["headline"])}</h1><p>{escape(j["lead"])}</p></header>
    <nav><a href="#live">Live trials</a><a href="#transfer">Newspaper</a><a href="#layer">Layers</a><a href="#swaps">Inside the decision</a><a href="#log">Lab notes</a></nav>
    {overview(j.get("feature"))}
    {progress(j.get("progress"))}
    {example(j["example"]) if "example" in j else ""}
    <section id="live"><h2>Filing the jobs was easier than remembering every detail.</h2>
    <p>Inkling reads signed reports, checks a routing guide and writes to a database. It needs exactly one accepted row and the matching receipt. I periodically ask for a different region in an old report, unless the agent is still waiting on a tool. The follow-up requires the exact code and no submission.</p>
    {comparisons(j["runs"])}</section>
    {"".join(cold(k) for k in j.get("cold", []))}
    {"".join(branching(k) for k in j.get("forks", []))}
    <section id="transfer"><h2>New work exposed different mistakes.</h2><p>Each issue has 20 fictional local stories. Six editions later, a question asks about a different story in an issue that can no longer be opened. Another question tests a different edition that can still be read. An exact number is required. The first newsroom test was a new task. Later versions practised on other editions with the same story templates. Those tests use fresh numbers and shuffled pages.</p>{"".join(newspaper(*r) for r in j.get("news", []))}</section>
    {"".join(configs(*r) for r in j.get("configs", []))}
    {pressure(j.get("pressure", []))}
    <section id="layer"><h2>More room to change the answer helped.</h2><p>The old score limit put most of the desired decisions out of reach. Even the smallest rank learned the practice examples once we raised that limit. In live tests the wider output adapter still missed both one-time reports.</p>{heat()}
    <h2>The later loops already carry a useful signal.</h2><p>These are separate fits of the internal adapter. Each bar counts correct next actions on the same 127 validation decisions, after ten training passes.</p><article>{layers()}</article></section>
    <section><h2>Practice scores improved quickly.</h2><p>Each bar shows how often Inkling chose Zap when a demonstration called for it. The practice sets differ between recipes. The real test comes when the agent has to finish a job on its own.</p>{"".join(learning(*k) for k in j.get("fits", []))}</section>
    <section id="swaps"><h2>The wording about access changed the decision.</h2><p>Change one sentence about the file and see if Inkling chooses differently. Open a row to see what happens when we swap a single internal signal between the two versions.</p>{"".join(patch(*r) for r in j["patches"])}</section>
    <section id="log"><h2>Lab notes</h2><p>Open any row for the setup and what we learned.</p><article>{"".join(row(*r) for r in j["experiments"])}</article></section>
    <aside><b>How far this evidence goes</b><p>These are local simulations running the actual Inkling model. Files, Git repositories and databases are temporary. The agent decides what to remove. Older work tickets are eligible by explicit agreement in the lab. Restores load the saved attention cache from disk. No automatic cleanup or transcript summarizer ran. A finite run cannot guarantee indefinite performance.</p></aside>
    <footer>Inkling · Apple Silicon · Offline report</footer></main>"""
    html += """<script>document.querySelectorAll(".tiles").forEach(list=>{const view=list.parentNode.querySelector(".viewer");list.addEventListener("click",e=>{let b=e.target.closest("button");if(!b)return;list.querySelectorAll("button").forEach(other=>other.setAttribute("aria-pressed",String(b===other)));view.replaceChildren(document.getElementById(b.dataset.id).content.cloneNode(true))}); (list.querySelector(".audit")||list.firstElementChild).click()})</script></html>"""
    tmp = OUT / "report.partial.html"
    tmp.write_text(html)
    tmp.replace(OUT / "report.html")


if __name__ == "__main__":
    build()
