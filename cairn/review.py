"""CPU replay of fabricated Harlan pages. Never point this reader at live text."""
import hashlib
import json
import re
import sqlite3


# The fixture producer supplies these tags. No claim that Harlan extracts them.
TAGS = {"hold", "clear", "decision", "update", "dismiss"}
MESSAGE = "response_item/message"
BRIEF = "allwhen/aw_agent_brief_issued"
VERDICT = "allwhen/aw_verdict"
RESULT = "allwhen/aw_agent_result_checked"
COMPLETE = "allwhen/aw_agent_completed"


def label(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-z0-9._-]{1,60}", s):
        raise ValueError("invalid label")
    return s


def excerpt(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9 ,.'?-]{1,180}", s):
        raise ValueError("unsupported fixture text")
    return s


def project_row(row, project):
    if row["resolution"]["project"] != project:
        raise ValueError("wrong project")
    obs = row["observation"]
    kind = obs["kind"]
    if kind not in (MESSAGE, BRIEF, VERDICT, COMPLETE, RESULT):
        raise ValueError("unsupported kind or gap")
    actor = label(obs["session"])
    if actor == "reviewer":
        return None
    m = obs["metadata"]
    if kind == MESSAGE:
        tag, subject, text = m["text_head"].split("|")
        if tag not in TAGS:
            raise ValueError("unknown fixture tag")
        return dict(tag=tag, subject=label(subject), text=excerpt(text), actor=actor)
    e = m["event"]
    if (m.get("schema") != 1 or m.get("admission") or actor != m["instance"]
            or kind != "allwhen/" + e["kind"]):
        raise ValueError("bad envelope")
    uid = label(m["event_id"])
    issuance = uid if kind == BRIEF else label(e["issuance_event_id"])
    base = dict(actor=actor, uid=uid, link=[actor, issuance, label(e["request_id"])])
    if kind == BRIEF:
        subject, text = e["intent"].split("|")
        return dict(base, tag="hold", subject=label(subject), text=excerpt(text))
    base["child"] = label(e["session"])
    if kind == VERDICT:
        if e["verdict"] == "unrecorded" or e["judge"] not in ("owner", "leader"):
            return dict(base, tag="unconfirmed")
        if e["verdict"] == "success":
            return dict(base, tag="clear")
        if e["verdict"] in ("partial", "failure"):
            return dict(base, tag="partial", text=excerpt(e["reason"]))
        raise ValueError("unknown verdict")
    if kind == COMPLETE:
        return dict(base, tag="finished")
    if e.get("result_observed") is True and e.get("result_text_available") is True:
        return dict(base, tag="observed")
    return dict(base, tag="no-answer")


def rules(packet):
    matches = [n for n in packet["notes"] if n["subject"] == packet["decision"]["subject"]]
    return matches[0]["refs"][0] if len(matches) == 1 else 0


def lexical(packet):
    """Exploratory CPU baseline. Match two distinct content words without a tie."""
    exact = rules(packet)
    if exact:
        return exact

    def words(text):
        tokens = {w.removesuffix("s") for w in re.findall("[a-z]{4,}", text.lower())}
        return tokens - {"that", "this", "from", "before", "after", "with", "have", "when",
                         "what", "about", "into", "only", "check", "then", "their", "they"}

    decision = words(packet["decision"]["text"])
    ranked = sorted((len(words(n["text"]) & decision), n["refs"][0]) for n in packet["notes"])
    if ranked and ranked[-1][0] >= 2 and (len(ranked) == 1 or ranked[-1][0] > ranked[-2][0]):
        return ranked[-1][1]
    return 0


class Replay:
    """One disposable, single-writer database per synthetic project."""
    def __init__(self, path=":memory:", project="fixture"):
        self.db = sqlite3.connect(path)
        self.project = label(project)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoint(project PRIMARY KEY, token, state, gap);
            CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, fact);
            CREATE TABLE IF NOT EXISTS receipts(start, end, digest, PRIMARY KEY(start,end));
            CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, packet, status, finding);
        """)
        row = self.db.execute("SELECT project FROM checkpoint").fetchone()
        if row and row[0] != project:
            self.db.close()
            raise ValueError("dedicated store required")

    def close(self):
        self.db.close()

    def checkpoint(self):
        row = self.db.execute("SELECT token,state,gap FROM checkpoint").fetchone()
        if row:
            return json.loads(row[0]), json.loads(row[1]), row[2]
        return None, dict(notes={}, recent=[], missing=[], links={}, seen={}), None

    def save(self, token, state, gap=None):
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(?,?,?,?)",
                        (self.project, json.dumps(token), json.dumps(state), gap))

    def invalidate(self, reason="cursor rejected"):
        with self.db:
            self.db.execute("DELETE FROM facts")
            self.db.execute("DELETE FROM jobs")
            self.db.execute("DELETE FROM receipts")
            self.save(None, {}, reason)

    def ingest(self, page, after=None):
        """Pass the cursor used to request this page, not its returned watermark."""
        try:
            with self.db:
                self._ingest(page, after)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            self.invalidate("source gap or invalid page")
            raise ValueError("replay required") from exc

    def _ingest(self, page, after):
        old, state, gap = self.checkpoint()
        token = page["cursor"]
        end = token["offset"]
        if (gap or token["scope"] != {"Project": self.project}
                or not label(token["generation"]) or type(end) is not int or not 0 <= end < 2**63
                or type(token["attribution_version"]) is not int or token["attribution_version"] < 0
                or (old and any(old[k] != token[k] for k in ("generation", "attribution_version")))):
            raise ValueError("scope or coverage changed")
        start = after["offset"] if after else -1
        digest = hashlib.sha256(json.dumps([after, page], sort_keys=True).encode()).hexdigest()
        if old and end <= old["offset"] and after != old:
            if self.db.execute("SELECT digest FROM receipts WHERE start=? AND end=?",
                               (start, end)).fetchone() != (digest,):
                raise ValueError("unverified redelivery")
            return
        if after != old or (old and end < old["offset"]):
            raise ValueError("broken cursor chain")
        previous = old["offset"] if old else 0
        for row in page["evidence"]:
            offset = row["offset"]
            if type(offset) is not int or not previous < offset <= end:
                raise ValueError("bad order")
            previous = offset
            f = project_row(row, self.project)
            if not f:
                continue
            if "uid" in f:
                uid = f["actor"] + "|" + f["uid"]
                if uid in state["seen"]:
                    if self.fact(state["seen"][uid]) != f:
                        raise ValueError("conflicting delivery")
                    continue
                state["seen"][uid] = offset
            self.db.execute("INSERT INTO facts VALUES(?,?)", (offset, json.dumps(f)))
            self.apply(state, offset, f)
        if end != start:
            self.db.execute("INSERT INTO receipts VALUES(?,?,?)", (start, end, digest))
        self.save(token, state)

    def rebuild(self, pages):
        """Only call with a new, authorized full replay after rechecking coverage."""
        self.invalidate()
        try:
            with self.db:
                self.db.execute("DELETE FROM checkpoint")
                after = None
                for page in pages:
                    self._ingest(page, after)
                    after = page["cursor"]
                if not after:
                    raise ValueError("missing replay")
        except Exception:
            self.invalidate("incomplete replay")
            raise

    def fact(self, offset):
        row = self.db.execute("SELECT fact FROM facts WHERE id=?", (offset,)).fetchone()
        return json.loads(row[0]) if row else None

    def apply(self, state, offset, f):
        tag = f["tag"]
        notes = state["notes"]
        subject = f.get("subject")
        key = subject
        if "link" in f:
            key = "|".join(f["link"])
            if tag == "hold":
                state["links"][key] = dict(subject=subject, start=offset)
            else:
                link = state["links"].get(key)
                if not link or link.setdefault("child", f["child"]) != f["child"]:
                    raise ValueError("missing or ambiguous child link")
                subject = link["subject"]
        if tag in ("clear", "dismiss", "hold", "partial"):
            if key in notes:
                self.cancel(notes.pop(key)["refs"][0])
            if tag == "hold":
                notes[key] = dict(subject=subject, refs=[offset], text=f["text"])
            elif tag == "partial":
                start = link["start"]
                notes[key] = dict(subject=subject, refs=[start, offset],
                                  text=self.fact(start)["text"] + " " + f["text"])
        elif tag == "decision":
            if subject == "unknown":
                state["missing"].append(offset)
                return
            packet = dict(decision=dict(subject=subject, text=f["text"], ref=offset),
                          notes=list(notes.values()), recent=state["recent"][-8:])
            self.db.execute("INSERT INTO jobs VALUES(?,?,'pending',NULL)", (offset, json.dumps(packet)))
        elif tag == "update":
            state["recent"] = (state["recent"] + [dict(ref=offset, text=f["text"])])[-8:]

    def cancel(self, source):
        # A queued review can outlive a clearance. Remove even stale distractors.
        for job, packet, finding in self.db.execute(
                "SELECT id,packet,finding FROM jobs WHERE status IN ('pending','open')").fetchall():
            data = json.loads(packet)
            if finding and source == json.loads(finding)["refs"][0]:
                self.db.execute("UPDATE jobs SET status='closed',finding=NULL WHERE id=?", (job,))
            elif not finding:
                data["notes"] = [n for n in data["notes"] if n["refs"][0] != source]
                self.db.execute("UPDATE jobs SET packet=? WHERE id=?", (json.dumps(data), job))

    def pending(self):
        return [json.loads(p) for p, in self.db.execute(
            "SELECT packet FROM jobs WHERE status='pending' ORDER BY id")]

    def deliver(self, packet, source):
        """Models only select a note. The host writes the question and citations."""
        with self.db:
            d = packet["decision"]
            job = d["ref"]
            row = self.db.execute("SELECT packet FROM jobs WHERE id=? AND status='pending'", (job,)).fetchone()
            if not row or json.loads(row[0]) != packet:
                return False
            note = next((n for n in packet["notes"] if n["refs"][0] == source), None)
            finding = None
            if note:
                refs = note["refs"] + [job]
                if not all(self.fact(r) for r in refs):
                    self.invalidate("lost source")
                    return False
                # Repeated handoff wording about the same still-open dependency
                # does not warrant another delivery until material evidence changes.
                if not any(f["refs"][:-1] == refs[:-1] and f["decision"] == d["text"]
                           for f in self.inbox()):
                    finding = dict(refs=refs, decision=d["text"], check=note["text"])
            self.db.execute("UPDATE jobs SET status=?,finding=? WHERE id=?",
                            ("open" if finding else "quiet", json.dumps(finding) if finding else None, job))
            return True

    def inbox(self):
        findings = [json.loads(f) for f, in self.db.execute(
            "SELECT finding FROM jobs WHERE status='open' ORDER BY id")]
        if not all(self.fact(r) for f in findings for r in f["refs"]):
            self.invalidate("lost source")
            return []
        return findings
