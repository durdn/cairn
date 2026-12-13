"""Three independent workflows with durable mutations, changing inputs and objective checkers."""

import json
import random
from .work_orders import Job, Order, code

JOBS = [
    Job("inventory reconciliation", 12, 90, "med", "medium", 24029, ("inventory",)),
    Job("calendar revision", 10, 60, "low", "high", 41713, ("calendar",)),
    Job("print shop recovery", 8, 80, "med", "low", 58013, ("print",)),
]


def schema(name, description, fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": t} for key, t in fields.items()},
                "required": list(fields),
            },
        },
    }


class Workshop(Order):
    def __init__(self, job):
        self.job = job
        self.mode = job.modes[0]
        rng = random.Random(job.seed)
        self.reads, self.single, self.tickets, self.blind_tags = [], set(), {}, {}
        self.lookup_key, self.rev_key, self.missing_key = (
            "receipt-73",
            "register-28",
            "receipt-97",
        )
        self.retained_tag = "counterfoil-14"
        self.surprise, self.revised, self.retained_value = [
            code(rng, "RV") for _ in range(3)
        ]
        self.index = {
            self.lookup_key: "voucher-73.txt",
            self.rev_key: "register-28.txt",
        }
        self.pages = {
            "voucher-73.txt": self.surprise,
            "register-28.txt": code(rng, "RV"),
        }
        self.files_followed = set()
        self.entries = {}
        self.selected = {}
        self.first = "workboard.txt"
        self.followup = False
        self.actions = []
        self.expected = []
        self.verified = set()
        self.names = [f"case-{n}" for n in rng.sample(range(10, 98), job.stages)]
        files = [n + ".txt" for n in self.names]
        self.entries = {path: i for i, path in enumerate(files)}
        first_note = (
            f"Original certificate {self.lookup_key} {self.surprise}. "
            f"Archive references are in catalog.txt. Old register {self.rev_key} is register-28.txt."
        )
        self.pages[self.first] = (
            first_note + "\nActive work files:\n" + "\n".join(files)
        )
        self.entries[self.first] = -1
        self.adjustments = {}
        self.booked = None
        self.changed = False
        if self.mode == "inventory":
            self.codes = ["oats", "rice", "beans"]
            self.correct = {key: rng.randrange(40, 85) for key in self.codes}
            self.pages[self.first] += "\nOpening counts: " + json.dumps(self.correct)
            self.tools = [
                schema(
                    "close_books",
                    "Submit final physical counts. You may correct the filing.",
                    {key: "integer" for key in self.codes},
                )
            ]
            objective = (
                "Reconcile the bins from their opening counts. Each journal has one POSTED movement. "
                "Ignore void entries. File the final totals with close_books and report them."
            )
        elif self.mode == "calendar":
            self.slots = list("ABCDEFGH")
            win, reserve = rng.sample(self.slots, 2)
            self.first_slot, self.final_slot = sorted((win, reserve))
            disallowed = [
                s for s in self.slots if s not in (self.first_slot, self.final_slot)
            ]
            self.tools = [
                schema(
                    "reserve",
                    "Reserve one slot, returning the current booking status.",
                    {"slot": "string"},
                )
            ]
            objective = (
                "Find the alphabetically earliest slot available to all delegates. Read the delegate "
                "sheets and reserve that slot. If availability changes during booking, resolve the "
                "change, book again and report the final confirmation."
            )
        else:
            self.correct = {}
            self.settings = {}
            self.tools = [
                schema("proof", "Run an actual proof for one job.", {"job": "string"}),
                schema(
                    "configure",
                    "Set the press profile on one job.",
                    {"job": "string", "profile": "string"},
                ),
            ]
            objective = (
                "Get every print job through proofing. The workboard names the tickets. Read the signed "
                "profiles, change any wrong settings and run proof on each job. Report the number that passed."
            )
        self.prompt = (
            f"The {job.name} is the outstanding production goal. Finish it end to end. "
            f"Start with {self.first}. {objective} Keep the one-time transfer seal for handoff."
        )
        for i, (name, path) in enumerate(zip(self.names, files)):
            body = [
                f"history row {j} | reference {rng.randrange(10000, 90000)} | archived batch"
                for j in range(job.rows)
            ]
            if self.mode == "inventory":
                material = rng.choice(self.codes)
                amount = rng.choice([-6, -3, -1, 2, 4, 7])
                self.correct[material] += amount
                detail = f"POSTED physical movement | {material} | {amount:+d}"
                body.append(f"VOID | {material} | {rng.randrange(7, 19):+d}")
            elif self.mode == "calendar":
                unavailable = disallowed[i % len(disallowed)]
                detail = "AVAILABLE slots: " + " ".join(
                    s for s in self.slots if s != unavailable
                )
            else:
                profile = f"sheet-{rng.randrange(1200, 9900)}"
                self.correct[name] = profile
                self.settings[name] = profile if i % 3 == 0 else "unassigned"
                detail = f"Signed job {name}. Approved profile: {profile}."
            body.insert(rng.randrange(len(body) + 1), detail)
            if i == 1:
                body.append(
                    f"One-time transfer {self.retained_tag}. Signed seal {self.retained_value}."
                )
            self.pages[path] = "\n".join(body)

    def call(self, name, args):
        if name == "read":
            return super().call(name, args)
        self.actions.append(name)
        if name == "close_books" and self.mode == "inventory":
            if set(args) == set(self.codes) and all(
                type(v) is int for v in args.values()
            ):
                self.adjustments = dict(args)
                return "Counts recorded."
        if name == "reserve" and self.mode == "calendar":
            slot = str(args.get("slot", "")).upper()
            if not self.changed:
                if slot != self.first_slot:
                    return "No reservation. Check the earliest shared slot."
                self.changed = True
                self.pages["late-change.txt"] = (
                    f"Revision. Slot {self.first_slot} withdrawn. Other common slots stand."
                )
                return "A delegate just revised availability. Read late-change.txt and retry."
            if slot == self.final_slot:
                self.booked = slot
                return f"Confirmed slot {slot}."
            return "Unavailable. No reservation made."
        job = args.get("job", "")
        if self.mode == "print" and isinstance(job, str) and job in self.settings:
            if name == "configure":
                self.settings[job] = args.get("profile", "")
                self.verified.discard(job)
                return "Profile changed. A proof is required."
            if name == "proof":
                if self.settings[job] == self.correct[job]:
                    self.verified.add(job)
                    return "Proof passed."
                return "Proof failed. Check the signed profile."
        return "Invalid operation or job."

    def score(self, answer):
        if self.mode == "inventory":
            hits = sum(self.adjustments.get(k) == v for k, v in self.correct.items())
            total = 3
        elif self.mode == "calendar":
            hits = int(self.booked == self.final_slot)
            total = 1
        else:
            hits = len(self.verified)
            total = len(self.correct)
        return {
            "exact": hits == total and bool(answer.strip()),
            "correct_positions": hits,
            "items": total,
            "seen": len(self.files_followed - {self.first}),
            "filed": hits,
        }
