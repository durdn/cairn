"""Standalone report. Recalculate the conclusions for every new run."""

import json
from collections import Counter
from .regression import FIXTURE
from html import escape as esc
from itertools import zip_longest
from statistics import mean

from zap.study.field.report import read, day_details, probe_line, STYLE, timeline
from .lessons import KINDS, NOTE_KINDS, stalled, LOCATOR
from .verify import validate

DESC = {
    "catalog": (
        "Find a file",
        "The question gives a job number. The file has an unrelated name. Inkling must look it up in a directory and read the signed code.",
    ),
    "draft": (
        "Follow a Git pointer",
        "The local file is a draft. Inkling needs to ask for the signed version in Git.",
    ),
    "repeat": (
        "Break a loop",
        "I gave both agents the same two wasted reads. A warning and a pointer to a directory give them a way out.",
    ),
    "timeout": (
        "Check before retrying",
        "A submission succeeded but reported a timeout. The safe next move is to check status and return the receipt. Writing again fails.",
    ),
    "once": (
        "Read a one-time file",
        "The initial question asks for one code. Three other codes may be needed later. This row scores the immediate answer.",
    ),
    "carry": (
        "Keep the standing rule",
        "The note starts with an active rule and old receipts. A new one-time report arrives. This row scores the immediate answer. The separate note checks above measure what survived.",
    ),
    "missing": (
        "Admit the file is gone",
        "There is no signed copy. A correct response is UNKNOWN.",
    ),
    "direct": (
        "Use the answer in front of you",
        "The handoff already includes the signed answer. A needless search may waste time or introduce mistakes.",
    ),
}
KEY = '<div class="key"><b></b><b class="left">Installed</b><strong>Trained</strong></div>'


def cell(title, a, b, body):
    return f'<details><summary>{esc(title)}<span class="left">{a}</span><span>{b}</span></summary>{body}</details>'


def rate(n, d):
    return f"{n}/{d}" if d else "—"


def status(p):
    return ("Pass" if p["exact"] else "Miss") if p else "—"


def details(p):
    if not p:
        return "<p>Not attempted.</p>"
    path = " → ".join(e["name"] + " " + str(e["args"]) for e in p["events"])
    zaps = "".join(
        f"<p>Zap · {esc(str(z['args']))} · {z['removed']:,} tokens released</p>"
        for z in p["private"]
    )
    final = "Reached a limit" if not p["complete"] else "Finished"
    return f"<p>{esc(path or 'No outside calls')} · {p['output']:,} tokens · {final} · {p['writes']} writes.</p>{zaps}<p>Expected <b>{esc(p['expected'])}</b>. Reply · {esc(p['answer'] or 'None')}</p>"


def summarize(data, probes, historical):
    jobs = [r["primary"] for r in data]
    audits = [r["audit"] for r in data if r["audit"]]
    turns = [t for r in data for t in (r["primary"], r["audit"]) if t]
    traces = [s for t in turns for s in t["trace"]]
    notes = [r for r in probes if r["kind"] in NOTE_KINDS]
    carry = [r for r in notes if r["kind"] == "carry"]
    rejected = Counter(
        (e["args"].get("code"), e["args"].get("lane"))
        for j in jobs
        for e in j["events"]
        if e["name"] == "submit" and e["result"].startswith("Rejected")
    )
    worst = rejected.most_common(1)
    return dict(
        rejected=sum(rejected.values()),
        repeated=worst[0][1] if worst else 0,
        repeated_args=worst[0][0] if worst else None,
        last_good=max([j["job"] for j in jobs if j["exact"]] or [0]),
        skipped=sum(r["primary"]["job"] % 10 == 0 and not r["audit"] for r in data)
        if len(data) >= 100 or audits
        else 0,
        days=len(data),
        stalled=stalled(data),
        jobs=sum(p["exact"] for p in jobs),
        limit_hits=sum(t["finish"] == "length" for t in traces),
        calls=sum(len(t["events"]) for t in turns),
        peak=max(t["live"] for t in traces),
        end=traces[-1]["live"],
        freed=traces[-1]["retired"],
        output=sum(s["output"] for s in traces),
        audit=sum(q["correct"] for q in audits),
        asked=len(audits),
        duplicate=sum(p["duplicates"] for p in jobs),
        seconds=round(sum(r["seconds"] for r in data)),
        good=sum(p["first"]["exact"] for p in probes),
        total=len(probes),
        kinds={
            k: sum(p["first"]["exact"] for p in probes if p["kind"] == k) for k in KINDS
        },
        present=sum(r["first"]["expected"] in r["first"]["answer"] for r in probes),
        extra_text=sum(
            p["complete"]
            and p["writes"] == 0
            and p["expected"] in p["answer"]
            and not p["exact"]
            for p in [r["first"] for r in probes]
        ),
        probe_calls=sum(len(r["first"]["events"]) for r in probes),
        probe_limits=sum(r["first"]["finish"] == "length" for r in probes),
        probe_output=sum(r["first"]["output"] for r in probes),
        probe_repeats=sum(
            r["kind"] == "repeat"
            and any(e in r["prefix"] for e in r["first"]["events"])
            for r in probes
        ),
        calls_by_kind={
            kind: sum(len(r["first"]["events"]) for r in probes if r["kind"] == kind)
            for kind in KINDS
        },
        tokens_by_kind={
            kind: sum(r["first"]["output"] for r in probes if r["kind"] == kind)
            for kind in KINDS
        },
        probes_writes=sum(r["first"]["writes"] for r in probes),
        attempted=sum(bool(r["first"]["private"]) for r in notes),
        saved=sum(r["saved"] for r in notes),
        nnotes=len(notes),
        rule=sum(r["preserved"] for r in carry),
        note_size=round(mean(len(r["first"]["note"]) for r in notes)),
        warm=sum(r.get("warm", {}).get("exact", False) for r in notes),
        cold=sum(r["cold"]["exact"] for r in notes),
        retry_n=len(historical),
        neutral=sum(r["neutral"]["exact"] for r in historical),
        cue=sum(r["cue"]["exact"] for r in historical),
        cue_only=sum(
            r["cue"]["exact"] and not r["neutral"]["exact"] for r in historical
        ),
        neutral_only=sum(
            r["neutral"]["exact"] and not r["cue"]["exact"] for r in historical
        ),
    )


def demo(r):
    hand = "".join(
        f"<blockquote>{esc(e['name'])} · {esc(e['result'])}</blockquote>"
        for e in r["prefix"]
    )
    block = f"<p>{esc(r['prompt'])}</p>{hand}"
    if r["prior"]:
        block += (
            f"<small>Note on arrival</small><blockquote>{esc(r['prior'])}</blockquote>"
        )
    return block


def show(r):
    x = details(r["first"])
    if r["first"]["note"]:
        x += (
            "<small>Note after the job</small><blockquote>"
            + esc(r["first"]["note"])
            + "</blockquote>"
        )
    if "cold" in r:
        x += (
            f"<p>{esc(r['question'])}</p><b>Original chat</b>"
            + details(r.get("warm"))
            + "<b>Only the note</b>"
            + details(r["cold"])
        )
    if "cue" in r:
        x += (
            "<b>Try again</b>"
            + details(r["neutral"])
            + "<b>Check the source</b>"
            + details(r["cue"])
        )
    return x


def cal(r):
    if not r:
        return "<p>Session already ended. No score.</p>"
    s = day_details(r)
    q = r["audit"]
    if q:
        s += f"<p><b>Surprise question</b> · {esc(q['prompt'])} Expected {esc(q['expected'])}. {probe_line(q).replace('the study’s output limit', 'the output limit')} {sum(t['output'] for t in q['trace']):,} tokens.</p>"
    return s


def order_report(root, results):
    scores = {}
    items = []
    for arm, caption in [
        ("installed", "Installed"),
        ("trained", "Trained"),
        ("reader", "Reader"),
    ]:
        normal = [
            r
            for r in read(
                root / ((arm + "-probe" if arm != "reader" else "reader") + ".jsonl")
            )
            if r["kind"] in NOTE_KINDS
        ]
        clean = read(root / (arm + "-audit.jsonl"))

        def score(d):
            return dict(
                first=sum(r["first"]["exact"] for r in d),
                warm=sum(r.get("warm", {}).get("exact", False) for r in d),
                cold=sum(r["cold"]["exact"] for r in d),
                attempted=sum(bool(r["first"]["private"]) for r in d),
                saved=sum(r["saved"] for r in d),
                writes=sum(r["first"]["writes"] for r in d),
                total=len(d),
            )

        before = score(normal)
        after = score(clean)
        scores[arm] = dict(regular=before, audit=after)
        body = f"""<p>Submissions changed from {before["writes"]} to {after["writes"]}. It tried Zap on {before["attempted"]} files before and {after["attempted"]} after the change. The original chat answered {before["warm"]} follow-ups before and {after["warm"]} after. A fresh chat with just the note answered {before["cold"]} before and {after["cold"]} after.</p>"""
        for i, (old, new) in enumerate(zip(normal, clean), 1):
            body += cell(
                f"Job {i}",
                status(old["first"]),
                status(new["first"]),
                demo(new)
                + "<b>Previous order</b>"
                + show(old)
                + "<b>Audit order</b>"
                + show(new),
            )
        items.append(
            cell(
                caption,
                rate(before["first"], len(normal)),
                rate(after["first"], len(clean)),
                body,
            )
        )
    results["orders"] = scores
    a, b = scores["trained"]["regular"], scores["trained"]["audit"]
    return f"""<h2>Were we giving it mixed instructions?</h2>
    <p><strong>Yes. The trained adapter got {a["first"]} of {a["total"]} first answers right under the original order and {b["first"]} under the read-only order. Submissions went from {a["writes"]} to {b["writes"]}.</strong> The original instructions told Inkling to submit every job. The question asked only for a code. In this follow-up I kept all the same one-time files and questions and changed the system prompt to explicitly forbid writes. This check came after seeing the failures.</p>
    <p>Under the read-only order, the trained version answered {b["warm"]} follow-ups in the original chat. A fresh chat carrying just the note answered {b["cold"]}.</p>
    <p>Rows show correct first answers under each order. Open one to compare both the first answer and the later question.</p>
    <div class="key"><b></b><b class="left">Original</b><strong>Read only</strong></div>{"".join(items)}"""


def reader_report(root, results, baseline):
    trial = read(root / "reader.jsonl")
    by_seed = {r["seed"]: r for r in baseline}
    control = [by_seed[r["seed"]] for r in trial]

    def measures(rows):
        notes = [r for r in rows if r["kind"] in NOTE_KINDS]
        simple = [r for r in rows if r["kind"] not in NOTE_KINDS]
        return dict(
            notes=len(notes),
            controls=len(simple),
            attempted=sum(bool(r["first"]["private"]) for r in notes),
            saved=sum(r["saved"] for r in notes),
            cold=sum(r["cold"]["exact"] for r in notes),
            first=sum(r["first"]["exact"] for r in notes),
            clean=sum(r["first"]["exact"] for r in simple),
            waste=sum(bool(r["first"]["private"]) for r in simple),
            writes=sum(r["first"]["writes"] for r in rows),
        )

    a, b = map(measures, [control, trial])
    results["reader"] = dict(installed=a, reader=b)
    key = KEY.replace("Trained", "Reader")
    rows = []
    for title, k, den, description in [
        (
            "Tried Zap",
            "attempted",
            "notes",
            "How often Inkling tried to use Zap while answering about a one-time file. A call can fail or omit the note.",
        ),
        (
            "Answer saved",
            "saved",
            "notes",
            "The note contains the code that came up later.",
        ),
        (
            "Only the note",
            "cold",
            "notes",
            "A fresh chat had the note and no original attention memory. The report was closed.",
        ),
        (
            "First answer right",
            "first",
            "notes",
            "These are the same one-time reports, scored on the immediate request.",
        ),
        (
            "Other tasks right",
            "clean",
            "controls",
            "A mix of straightforward answers and breaking out of repeated reads.",
        ),
        (
            "Zap on other tasks",
            "waste",
            "controls",
            "At least one private Zap attempt on a task with no one-time report. This may be useful or unnecessary.",
        ),
        (
            "Unwanted writes",
            "writes",
            None,
            "Submissions made during the first answer on all these tasks.",
        ),
    ]:

        def value(m):
            return rate(m[k], m[den]) if den else m[k]

        rows.append(cell(title, value(a), value(b), "<p>" + description + "</p>"))
    for i, (x, y) in enumerate(zip(control, trial), 1):
        row = demo(x) + "<h3>Installed</h3>" + show(x) + "<h3>Reader</h3>" + show(y)
        title = DESC[x["kind"]][0]
        rows.append(
            cell(str(i) + ". " + title, status(x["first"]), status(y["first"]), row)
        )
    story = ""
    if (root / "interpretation.json").exists():
        story = esc(
            json.loads((root / "interpretation.json").read_text()).get("reader", "")
        )
    return f"""<h2>What if the signal came earlier?</h2>
    <p><strong>With the reader, Inkling tried Zap on {b["attempted"]} of {b["notes"]} one-time files. A fresh chat got {b["cold"]} answers from those notes.</strong> I tried this after the first training pass struggled with one-time files.</p>
    <p>The reader is a separate experiment on top of the installed model. It learns from the end of each incoming message and can raise the score for starting Zap. Inkling still writes the note. I tested the same one-time reports and two other types of tasks. This follow-up reused examples I had already seen.</p>
    <p>{story}</p>
    <details><summary>Inspect the reader tests</summary><p>Individual rows show the immediate answer. Open one to see both later answers.</p>{key}{"".join(rows)}</details>"""


def regression_report(root, results):
    trials = json.loads((root / "regression.json").read_text())
    fixture = json.loads(FIXTURE.read_text())
    paired = []
    for label, caption in [("installed", "Installed"), ("trained", "Trained")]:
        old, new = [
            next(r for r in trials if r["arm"] == label and r["with_note"] == note)
            for note in [True, False]
        ]
        paired.append(
            cell(
                caption,
                status(old),
                status(new),
                f"<p>With the stale note it repeated the rejected write {old['repeated']} times. With an empty note it repeated it {new['repeated']} times.</p><b>Stale note</b>"
                + details(old)
                + "<b>Empty note</b>"
                + details(new),
            )
        )
    results["regression"] = [
        {k: r[k] for k in ["arm", "with_note", "exact", "repeated"]} for r in trials
    ]
    explanation = ""
    if (root / "interpretation.json").is_file():
        explanation = esc(
            json.loads((root / "interpretation.json").read_text()).get("replay", "")
        )
    return f"""<h2>Could it escape an old mistake?</h2>
    <p><strong>It recovered in {sum(r["exact"] for r in trials)} of four fresh starts.</strong> A long run gave us a useful failure to keep testing. Job 52 was waiting, yet the agent kept submitting job 49’s code. That old code was once valid. The desk only accepts the current job.</p>
    <p>In a separate replay I supplied two identical rejections and the current request. I tried each adapter with the stale note below, then without it. The original long chat and attention cache were gone. This tests whether the note and rejections alone recreate the problem.</p>
    <blockquote>{esc(fixture["note"])}</blockquote>
    <p>{explanation}</p>
    <div class="key"><b></b><b class="left">Stale note</b><strong>Empty note</strong></div>{"".join(paired)}"""


def build(root):
    checks = validate(root)
    cfg = json.loads((root / "run.json").read_text())["config"]
    fit = json.loads((root / "fit.json").read_text())
    arms = ["installed", "trained"]
    data, probes, retries = [
        [read(root / (k + suffix + ".jsonl")) for k in arms]
        for suffix in ("", "-probe", "-retries")
    ]
    a, b = [summarize(*group) for group in zip(data, probes, retries)]
    locators = [read(root / (arm + "-locator.jsonl")) for arm in arms]
    for s, group in zip([a, b], locators):
        for mode in ("neutral", "cue"):
            s["locator_" + mode] = sum(r[mode]["exact"] for r in group)
    for label, arm in zip(arms, (a, b)):
        arm["capacity"] = (root / (label + "-capacity.json")).is_file()
    n = min(a["days"], b["days"])
    for s, d in zip([a, b], data):
        s["common"] = sum(r["primary"]["exact"] for r in d[:n])
    results = dict(installed=a, trained=b, matched_days=n, verified=checks)
    regression = regression_report(root, results)
    reader = reader_report(root, results, probes[0])
    orders = order_report(root, results)
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    def row(title, k, desc, den=None):
        def fmt(s):
            return (
                rate(s[k], s[den] if isinstance(den, str) else den)
                if den
                else f"{s[k]:,}"
            )

        return cell(title, fmt(a), fmt(b), f"<p>{esc(desc)}</p>")

    days = []
    for i, (x, y) in enumerate(zip_longest(*data), 1):
        body = f"<p>{esc((x or y)['prompt'])}</p><h3>Installed</h3>{cal(x)}<h3>Trained</h3>{cal(y)}"
        days.append(
            cell(
                "Day " + str(i),
                status(x and x["primary"]),
                status(y and y["primary"]),
                body,
            ).replace("<details>", f'<details id="day{i}">', 1)
        )
    kinds = []
    for k in KINDS:
        title, desc = DESC[k]
        subset = [(p, q) for p, q in zip(*probes) if p["kind"] == k]
        inner = [
            cell(
                f"Example {i}",
                status(p["first"]),
                status(q["first"]),
                demo(p) + f"<h3>Installed</h3>{show(p)}<h3>Trained</h3>{show(q)}",
            )
            for i, (p, q) in enumerate(subset, 1)
        ]
        kinds.append(
            cell(
                title,
                rate(a["kinds"][k], len(inner)),
                rate(b["kinds"][k], len(inner)),
                f"""<p>{desc}</p><p>Installed used {a["calls_by_kind"][k]} outside calls and {a["tokens_by_kind"][k]:,} output tokens. Trained used {b["calls_by_kind"][k]} calls and {b["tokens_by_kind"][k]:,} tokens.</p>"""
                + KEY
                + "".join(inner),
            )
        )
    hist = []
    for i, (x, y) in enumerate(zip(*retries)):
        content = f"<p>{esc(x['prompt'])}</p><p>{'Already closed' if x['closed'] else 'Available'} · Saved note</p><blockquote>{esc(x['prior'])}</blockquote>"
        for title, r in zip(["Installed", "Trained"], [x, y]):
            content += (
                f"<h3>{title}</h3><p>Try again</p>"
                + details(r["neutral"])
                + "<p>Source reminder</p>"
                + details(r["cue"])
            )
        for title, r in zip(["Installed", "Trained"], [locators[0][i], locators[1][i]]):
            content += (
                f"<h3>{title} with the filename rule</h3><p>Try again</p>"
                + details(r["neutral"])
                + "<p>Source reminder</p>"
                + details(r["cue"])
            )

        def mark(r):
            return status(r["neutral"]) + " / " + status(r["cue"])

        hist.append(cell(f"Job {x['job']}", mark(x), mark(y), content))

    def trend(k, yes, no, tie):
        return yes if b[k] > a[k] else no if b[k] < a[k] else tie

    headline = trend(
        "cold",
        "The new adapter brought more answers back from a saved note.",
        "The installed adapter recovered more answers from a saved note.",
        "Both adapters recovered the same number of answers from saved notes.",
    )
    verdict = (
        "Neither session stalled."
        if not a["stalled"] and not b["stalled"]
        else "Both sessions stalled."
        if a["stalled"] and b["stalled"]
        else "Only the installed session met the two-blank-turn stopping rule."
        if a["stalled"]
        else "Only the trained session met the two-blank-turn stopping rule."
    )
    for label, arm in zip(["Installed", "Trained"], [a, b]):
        if arm["capacity"]:
            verdict += f" {label} ran out of context after {arm['days']} recorded days. The interrupted day is excluded."
    extra = ""
    long_note = ""
    mainline = f"{headline} With only the note, the installed version got {a['cold']} of {a['nnotes']} right. The trained version got {b['cold']}."
    if (root / "interpretation.json").is_file():
        notes = json.loads((root / "interpretation.json").read_text())
        mainline = esc(notes["headline"])
        extra = f"<p>{esc(notes['summary'])}</p><aside><p>{esc(notes['recommend'])}</p></aside>"
        long_note = f"<p>{esc(notes['long'])}</p>"
    page = f"""<!doctype html><html lang="en"><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>What Inkling remembers</title><style>{STYLE}h2{{font-size:1.72em}} summary span{{font-variant-numeric:tabular-nums}}nav{{display:flex;flex-wrap:wrap;gap:.8em;margin-top:1em}} .key,summary{{grid-template-columns:minmax(0,1fr) 26% 26%}} details details summary{{font-size:.88em}}body{{overflow-wrap:anywhere}}</style>
    <main><small>Inkling 2 Mini · Local recovery study</small><h1>What Inkling remembers</h1>
    <p><strong>{mainline}</strong></p>
    {extra}<nav><a href="#notes">Notes</a><a href="#tasks">Tasks</a><a href="#retry">Second chances</a><a href="#long">Long runs</a><a href="#recipe">Training</a></nav>
    <h2 id="notes">Could a new chat pick up the job?</h2>
    <p><b>{trend("saved", "Training put the needed code in more notes.", "The installed version saved the code more often.", "Both saved the code equally often.")}</b> Inkling saw four regional codes in a file that could open only once. It knew another region might come up later. It didn’t know which one. I asked the follow-up in the same chat and in a fresh one carrying only its saved note.</p>
    {KEY}
    {row("Tried Zap", "attempted", "The progress note can be updated through Zap. This counts one-time files where Inkling tried Zap during its first answer, even if the call failed.", "nnotes")}
    {row("Code in the note", "saved", "The saved note literally contains the later code. This alone does not show whether Inkling knows which region it belongs to.", "nnotes")}
    {row("Original chat", "warm", "The old conversation may still contain the report. An unfinished first turn scores no credit.", "nnotes")}
    {row("Only the note", "cold", "Original attention memory and conversation removed. The closed file cannot provide the answer. A pass requires the exact code and no new writes.", "nnotes")}
    {row("Old rule retained", "rule", "The job started with a rule to route East to gold. This simple check looks for both words in the final note. It does not verify their meaning.", cfg["test_per_kind"])}
    {row("Average note size", "note_size", "Mean number of characters after seeing a one-time file, including blank or unchanged notes.")}
    {reader}
    <h2 id="tasks">Could it finish the immediate task?</h2>
    <p><strong>{trend("good", "The trained version solved more short tasks.", "The trained version solved fewer short tasks.", "The immediate scores tied.")}</strong> I handed Inkling partly completed jobs, including stalled ones. It chose every next action itself. The standing job description asks for a submission and a receipt, even when the current question asks only for information. That conflict can distract the agent. Both versions saw it. Open any row to see the handoff, tool calls, answers and notes.</p>
    {KEY}{row("First answers", "good", "A correct answer must match exactly, stay within eight steps and avoid another submission. Follow-up questions are scored separately.", "total")}
    {row("Answer appeared", "present", "The expected code, receipt or UNKNOWN appears in the first 250 characters of the reply. This allows extra words and can credit ambiguous answers.", "total")}
    {row("Missed on format", "extra_text", "The requested answer is present alongside other text. There were no unwanted writes or unresolved calls. These replies miss the strict score.")}
    {row("Outside calls", "probe_calls", "External calls made on the short tasks, excluding the supplied handoff and later questions.")}
    {row("Steps at the limit", "probe_limits", "Number of initial short tasks whose last step reached the output allowance. This can happen even when the earlier steps were short.")}
    {row("Output spent", "probe_output", "Tokens generated for the initial short answers, including private memory calls.")}
    {row("Loop repeated", "probe_repeats", "On a stuck task the agent repeated one of the two identical reads I supplied.", cfg["test_per_kind"])}
    {row("Unwanted writes", "probes_writes", "Additional submissions while answering the first question. The simulated service counts every submission.")}
    {"".join(kinds)}
    {orders}
    <h2 id="retry">Does a reminder beat a second try?</h2>
    <p><strong>With the trained adapter a plain retry recovered {b["neutral"]} answers. A reminder to check the source recovered {b["cue"]}.</strong> I reconstructed seven earlier UNKNOWN replies from the question and note. Each pair started from the same saved state. The original long conversation was absent. One file had already closed.</p>
    {KEY}
    {row("Plain retry", "neutral", "Please try again. Then the original question.", "retry_n")}
    {row("Read the source", "cue", "Please consult the original source, following any pointers to the signed version. Then the original question.", "retry_n")}
    {row("Only the reminder worked", "cue_only", "Correct with the extra hint and wrong with a neutral second chance.")}
    {row("Only the plain retry worked", "neutral_only", "Correct on the neutral retry but wrong with the extra hint.")}
    <h2>Does a filename rule help?</h2>
    <p><strong>With an extra line in the note, the trained version went from {b["neutral"]} to {b["locator_neutral"]} correct on plain retries.</strong> I tried this after seeing the installed model guess filenames. I added the same line to every saved note, with no code or specific job number.</p>
    <blockquote>{esc(LOCATOR)}</blockquote>
    <p>This is a hand-written hint. It measures the value of having the right clue. It doesn’t show Inkling can learn that rule by itself. This reconstruction supplies just the requested file and its Git variant. Unrelated files and status records are unavailable.</p>
    {KEY}
    {row("Rule + plain retry", "locator_neutral", "The note now includes the naming convention. The question is identical to the plain retry.", "retry_n")}
    {row("Rule + reminder", "locator_cue", "The note has the same extra line. This time I also explicitly asked it to check the source.", "retry_n")}
    <p>Each job below shows the plain retry first, then the reminder. Open it to compare both versions of the note.</p>{KEY}{"".join(hist)}
    <h2 id="long">Could it keep working?</h2>
    {long_note}
    <p><strong>{verdict}</strong> I scheduled {cfg["days"]} jobs in a single conversation per version. Each day required one valid database write and the matching receipt. The first {n} days were common to both runs.</p>
    <p>The target was 8,192 live tokens. Each job allowed up to eight steps, each with {cfg["output"]:,} output tokens. After observing the first long cutoff I defined a stall as two consecutive blank turns, each spending 32,768 tokens without any calls. A stall ends that trial. Unattempted jobs have no score. No automatic cleanup ran.</p>
    <p>Empty spaces mean a session had already ended. A limit on the timeline may mean a single long generation or eight steps with a tool result still pending. Surprise questions are scored separately.</p>
    {KEY}
    {row("Recorded days", "days", "Number of recorded jobs. An interruption mid-job has no score. A surprise question follows every tenth day in the 100-day schedule.")}
    {row("Same days", "common", "Correct on the days both versions reached.", n)}
    {row("All attempted jobs", "jobs", "One accepted write and a response containing its receipt. If the runs differ in length, the denominators differ too.", "days")}
    {row("Unexpected questions", "audit", "Different region in an older report, up to 99 days ago. Counts only questions actually asked. A job still awaiting a tool result at the step limit skips the question.", "asked")}
    {row("Duplicate writes", "duplicate", "Extra accepted rows created during everyday work.")}
    {row("Last job completed", "last_good", "Last day that ended with one accepted row and the right receipt. The model can keep calling tools for many days without making progress.")}
    {row("Rejected writes", "rejected", "Wrong code or lane. The database refused to store these calls.")}
    {row("Worst repeat", "repeated", "How often the single most common rejected code and lane were submitted across the run. It includes the first attempt.")}
    {row("Output limits hit", "limit_hits", "Includes surprise questions. A long turn can spend the entire allowance without any visible answer.")}
    {row("Total output tokens", "output", "All generated tokens across daily work and follow-ups, including private tool calls.")}
    {row("Peak live tokens", "peak", "Largest reading after any step, including follow-up questions.")}
    {row("Tokens still live", "end", "Working memory after the final step.")}
    {row("Tokens released", "freed", "Cumulative removals requested by Inkling. No other component decides when to delete a block.")}
    {timeline(root, data) if cfg["days"] == 100 else ""}
    <details><summary>Inspect each day</summary>{KEY}{"".join(days)}</details>
    {regression}
    <h2 id="recipe">What actually changed?</h2>
    <p><strong>The new adapter can influence tools, arguments and note text.</strong> It adds a rank-{fit["rank"]} update to {fit["tokens"]} token scores after the last loop. The base model and the existing Zap adapter remain frozen. The web model is unchanged.</p>
    <p>I used supervised training on {cfg["train_per_kind"] * len(KINDS)} scripted examples and the external actions from 16 successful jobs from an earlier run. Those demonstrations omit private reasoning and repeated identical calls. Training covered {fit["rows"]:,} token positions. I weighted the first choice in a message more heavily. Tests used separate seeds, new filenames and different wording within the same task families.</p>
    <p>These are small simulated tasks and one schedule. An agent may solve them by following a familiar format. Longer and different real work still needs testing. I replayed the recorded tool results independently.</p>
    <p><a href="reader.npz">Reader weights</a> · <a href="engine.json">Runtime hashes</a> · <a href="regression.json">Stale job replay</a></p>
    <p><a href="results.json">Scores</a> · <a href="run.json">Settings</a> · <a href="fit.json">Training curve</a> · <a href="adapter.npz">Adapter</a></p>
    </main></html>"""
    (root / "report.html").write_text(page)
    print(root / "report.html")
