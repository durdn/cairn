"""Regenerate the README figure from the 660 recorded end-of-job cache lengths."""
from pathlib import Path
import json
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in
        (ROOT / "zap/study/results/endurance/distance.jsonl").read_text().splitlines()]
live = [row["live"] for row in rows]
released = sum(r["freed"] for r in rows)


def x(day):
    return 102 + (day - 1) * 1030 / (len(rows) - 1)


def y(value):
    return 356 - value * 0.023


parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 465" role="img" aria-labelledby="title description">
<title id="title">Live tokens at the end of each of 660 jobs</title>
<desc id="description">The first and last hundred jobs both averaged about 5,020 tokens. There were process restarts after jobs 90 and 600.</desc>
<rect width="1200" height="465" rx="20" fill="#101e31"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#f3f7fc">
<text x="45" y="52" font-size="29" font-weight="700">How much stayed in memory?</text>
<text x="45" y="86" font-size="20" fill="#bfd2e2">Each point shows the live token count after one job and any follow-up.</text>''']
for n in [0, 2000, 4000, 6000, 8192, 10000]:
    color = "#ffc46a" if n == 8192 else "#c1cfdd"
    parts.append(f'<text x="86" y="{y(n)+6}" text-anchor="end" font-size="17" fill="{color}">{n:,}</text>')
    parts.append(f'<path d="M102 {y(n)} H1132" stroke="{color}" opacity="{0.85 if n == 8192 else 0.16}" stroke-dasharray="6 4"/>')
for day in [1, 100, 200, 300, 400, 500, 600, 660]:
    parts.append(f'<text x="{x(day)}" y="383" font-size="18" text-anchor="middle" fill="#cadce9">{day}</text>')
for day in [90, 600]:
    parts.append(f'<path d="M{x(day)} 120 V356" stroke="#fca5cc" stroke-width="2" stroke-dasharray="3 4"/>')
points = " ".join(f"{x(i):.2f},{y(v):.1f}" for i, v in enumerate(live, 1))
parts.append(f'<polyline fill="none" stroke="#55dccc" stroke-width="1.5" stroke-linejoin="round" points="{points}"/>')
for start in [1, 561]:
    avg = mean(live[start-1:start+99])
    parts.append(f'<path d="M{x(start)} {y(avg)} H{x(start+99)}" stroke="#ffffff" stroke-width="4"/>')
parts.append(f'''<text x="1130" y="47" fill="#55dccc" font-size="25" text-anchor="end" font-weight="bold">{released:,} tokens released</text>
<text x="1130" y="82" fill="#cee0ed" font-size="18" text-anchor="end">over {len(rows)} simulated jobs</text>
<g font-size="19">
<text x="100" y="431" fill="#ffc46a">8,192 target</text>
<text x="302" y="431" fill="#fca5cc">Process restarts</text>
<text x="580" y="431">First 100 avg. {mean(live[:100]):,.0f}</text>
<text x="902" y="431">Last 100 avg. {mean(live[-100:]):,.0f}</text>
</g></g></svg>''')
(ROOT / "docs/endurance.svg").write_text("\n".join(parts) + "\n")
