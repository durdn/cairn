"""Atomic, private checkpoints. One SQLite database per DSH conversation."""

from contextlib import closing, contextmanager
from dataclasses import asdict
from hashlib import file_digest, sha256
from functools import cached_property
import errno
import os
from time import monotonic
import json
from pathlib import Path
import sqlite3

from .ledger import Block, Conflict

FORMAT = 1
COUNTERS = (
    "model_zap_requests",
    "model_zap_commits",
    "model_zap_tokens",
    "model_zap_tool_result_tokens",
)
SESSION_FIELDS = (
    "id",
    "epoch",
    "tokens",
    "retired_tokens",
    "issued_blocks",
    "spent_blocks",
    "retries",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS head (singleton INTEGER PRIMARY KEY CHECK(singleton=1), data BLOB, digest BLOB);
CREATE TABLE IF NOT EXISTS chunks (digest BLOB PRIMARY KEY, data BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS blocks (id TEXT PRIMARY KEY, metadata TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS operations (id TEXT PRIMARY KEY, receipt TEXT) WITHOUT ROWID;
"""


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


class CheckpointIO(Exception):
    def __init__(self, cause):
        self.full = (
            getattr(cause, "errno", None) in (errno.ENOSPC, errno.EDQUOT)
            or getattr(cause, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
        )
        super().__init__(
            "Not enough disk space to commit Zap memory. Free space and retry."
            if self.full
            else "Private Zap checkpoint I/O failed. Retry after storage is available."
        )


class Checkpoints:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._identity = identity

    @cached_property
    def identities(self):
        return self._identity() if callable(self._identity) else (self._identity,)

    def path(self, key):
        return self.root / (sha256(key.encode()).hexdigest() + ".sqlite3")

    @contextmanager
    def connect(self, key, *, create=False):
        path = self.path(key)
        try:
            if create:
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    pass
                else:
                    os.close(fd)
            elif not path.exists():
                yield None
                return
            with closing(sqlite3.connect(path, timeout=20)) as db:
                db.execute("PRAGMA fullfsync=ON")
                db.execute("PRAGMA synchronous=EXTRA")
                # Rollback journal + EXTRA syncs the parent directory on commit.
                if create:
                    db.executescript(SCHEMA)
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise CheckpointIO(exc) from exc

    def head(self, db):
        if (
            db is None
            or not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='head'"
            ).fetchone()
        ):
            return None
        row = db.execute("SELECT data,digest FROM head WHERE singleton=1").fetchone()
        if row is None:
            return None
        data, checksum = row
        if sha256(data).digest() != checksum:
            raise Conflict("Zap checkpoint metadata failed its integrity check")
        record = json.loads(data)
        if record["format"] != FORMAT or record["identity"] not in self.identities:
            raise Conflict(
                "Zap checkpoint requires its original model, adapters and cache format"
            )
        return record

    def inspect(self, key):
        with self.connect(key) as db:
            return self.head(db)

    def save(self, key, chat, receipt, expected):
        session = chat.session
        with self.connect(key, create=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = self.head(db)
            if (prior["revision"] if prior else 0) != expected:
                raise Conflict("another writer advanced the Zap checkpoint")
            db.execute("CREATE TEMP TABLE keep(digest BLOB PRIMARY KEY) WITHOUT ROWID")

            def put(data):
                digest = sha256(data).digest()
                db.execute("INSERT OR IGNORE INTO keep VALUES (?)", (digest,))
                if not db.execute(
                    "SELECT 1 FROM chunks WHERE digest=?", (digest,)
                ).fetchone():
                    db.execute("INSERT INTO chunks VALUES (?,?)", (digest, data))
                return digest.hex()

            def retain(hexdigest):
                db.execute(
                    "INSERT OR IGNORE INTO keep VALUES (?)", (bytes.fromhex(hexdigest),)
                )

            tensors = session.backend.freeze(
                session.state,
                put,
                retain=retain,
                previous=prior["native"] if prior else None,
                unchanged=session.checkpoint_prefix,
            )
            if db.execute(
                "SELECT 1 FROM keep LEFT JOIN chunks USING(digest) WHERE chunks.digest IS NULL LIMIT 1"
            ).fetchone():
                raise Conflict("Zap checkpoint references a missing tensor page")
            ledger = {k: getattr(session, k) for k in SESSION_FIELDS}
            ledger["blocks"] = [asdict(b) for b in session.blocks.values()]
            policy = chat.length_policy
            marks = session.history.checkpoint_to(db)
            record = dict(
                format=FORMAT,
                identity=self.identities[0],
                revision=expected + 1,
                receipt=receipt,
                native=tensors,
                session=ledger,
                visible=[h.hex() for h in chat.visible],
                tools=chat.tools,
                effort=chat.effort,
                awaiting=chat.awaiting,
                announced=sorted(chat.announced),
                pending_notice=chat.pending_notice,
                counters={k: getattr(chat, k) for k in COUNTERS},
                memory=chat.memory.snapshot() if chat.memory else None,
                policy=None
                if policy is None
                else [policy.label, list(policy.history), policy.boundary],
            )
            data = encode(record)
            db.execute(
                "INSERT OR REPLACE INTO head VALUES (1,?,?)",
                (data, sha256(data).digest()),
            )
            db.execute(
                "DELETE FROM chunks WHERE digest NOT IN (SELECT digest FROM keep)"
            )
        session.checkpoint_prefix = len(session.tokens)
        session.history.saved_rows = marks
        return expected + 1

    def restore(self, key, chat):
        with self.connect(key) as db:
            if db is None:
                raise Conflict("Zap checkpoint disappeared during restore")
            db.execute("BEGIN")
            record = self.head(db)
            if record is None:
                raise Conflict("Zap checkpoint has no published state")

            def get(hexdigest):
                digest = bytes.fromhex(hexdigest)
                row = db.execute(
                    "SELECT data FROM chunks WHERE digest=?", (digest,)
                ).fetchone()
                if row is None or sha256(row[0]).digest() != digest:
                    raise Conflict("Zap tensor checkpoint is incomplete or corrupt")
                return row[0]

            session = chat.session
            if len(record["session"]["tokens"]) > session.limit:
                raise Conflict("Zap checkpoint exceeds this runner's context limit")
            state = session.backend.thaw(
                record["native"], get, len(record["session"]["tokens"])
            )
            for k in SESSION_FIELDS:
                setattr(session, k, record["session"][k])
            session.state = state
            session.checkpoint_prefix = len(session.tokens)
            for b in record["session"]["blocks"]:
                b["spans"] = tuple(map(tuple, b["spans"]))
                session.blocks[b["id"]] = Block(**b)
            session.history.restore_from(db)
            chat.visible = [bytes.fromhex(h) for h in record["visible"]]
            for k in ("tools", "effort", "awaiting", "pending_notice"):
                setattr(chat, k, record[k])
            chat.announced = set(record["announced"])
            for k in COUNTERS:
                setattr(chat, k, record["counters"][k])
            if chat.memory:
                saved = record.get("memory")
                if not saved:
                    policy = record["policy"] or ["med", [], 0]
                    saved = {"label": policy[0] or "med", "history": policy[1]}
                    chat.warnings.append(
                        "Updated memory tools. Automatic cleanup is disabled. "
                        "Use zap with note, block_ids, through and optional keep. "
                        "A note replaces your last progress note."
                    )
                chat.memory.restore(saved, session.limit)
                for b in list(session.blocks.values()):
                    if (
                        b.kind == "tool_result"
                        and b.name == "ask_user_question"
                        and not b.protected
                    ):
                        session.blocks[b.id] = Block(
                            b.id, b.kind, b.spans, b.name, b.group, True
                        )
            elif record.get("memory"):
                raise Conflict("checkpoint requires model-managed memory")
            elif record["policy"] is not None:
                p = chat.length_policy
                p.label, history, p.boundary = record["policy"]
                p.history.extend(history)
            session.last_used = monotonic()
            return record

    def delete(self, key, expected):
        with self.connect(key) as db:
            if db is None:
                return
            with db:
                db.execute("BEGIN IMMEDIATE")
                head = self.head(db)
                if head and head["revision"] != expected:
                    raise Conflict("another writer advanced the Zap checkpoint")
                for table in ("head", "chunks", "blocks", "operations"):
                    db.execute(f"DELETE FROM {table}")
            db.execute("VACUUM")


def weight_digest(path, cache):
    stat = path.stat()
    stamp = encode(
        [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    )
    cached = cache.execute(
        "SELECT hash FROM weights WHERE path=? AND stamp=?", (str(path), stamp)
    ).fetchone()
    if cached:
        return cached[0]
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    after = path.stat()
    if (stat.st_ino, stat.st_size, stat.st_ctime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_ctime_ns,
    ):
        raise Conflict("model weights changed during checkpoint fingerprinting")
    cache.execute(
        "INSERT OR REPLACE INTO weights VALUES (?,?,?)", (str(path), stamp, digest)
    )
    return digest


def runtime_identity(cfg, draft, root):
    """Pin this cache ABI, checkpoint release and selected policy weights."""
    from .native import VERSIONS

    runtime = cfg.runtime
    receipt = json.loads((runtime / "candidates/v0.8.6rc1/receipt.json").read_text())
    target = runtime / "models/Inkling-2-Mini"
    files = [
        target / f
        for f in (
            "config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    ]
    # The old length/evidence controllers acted only after decoding. They
    # never generated a KV tensor. Recognize old sessions for one-way migration.
    old = Path(__file__).parent / "study" / "results"
    legacy = [
        old / "length/finished-reads/length-head.npz",
        old / "performance/line-ranker.json",
    ]
    split = len(files)
    files += [p for p in (cfg.action_lora, cfg.memory_head) if p]
    if cfg.desk_adapter:
        files.extend(cfg.desk_adapter / f"desk-{n}.npz" for n in ("tool", "column"))
    if draft is not None:
        files.extend(sorted(draft.glob("*.json")))
    # The release receipt identifies the target weights. Include the physical
    # weight file identities as well to reject locally replaced weights.
    weights = sorted(target.glob("*.safetensors"))
    if draft is not None:
        weights.extend(sorted(draft.glob("*.safetensors")))
    names = [
        (p.name, p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
        for p in weights
    ]
    hashes = [(p.name, sha256(p.read_bytes()).hexdigest()) for p in files]

    def identify(weight_ids, selected):
        return sha256(
            encode(
                [
                    FORMAT,
                    receipt["checkpoint_sha256"],
                    receipt["commit"],
                    VERSIONS,
                    weight_ids,
                    selected,
                    bool(cfg.desk_base),
                    bool(cfg.silent_length_head),
                    cfg.context_limit,
                ]
            )
        ).hexdigest()

    # The stable identity is content-based, even if the weights were restored
    # from backup. Stat values only avoid rehashing unchanged large files.
    with closing(sqlite3.connect(root / "weight-hashes.sqlite")) as cache, cache:
        cache.execute(
            "CREATE TABLE IF NOT EXISTS weights(path TEXT PRIMARY KEY,stamp BLOB,hash TEXT)"
        )
        content = [(p.name, weight_digest(p, cache)) for p in weights]
    identities = [identify(content, hashes), identify(names, hashes)]
    if not cfg.action_lora and all(p.is_file() for p in legacy):
        old_hashes = hashes[:split] + [
            (p.name, sha256(p.read_bytes()).hexdigest()) for p in legacy
        ]
        old_hashes.extend(hashes[split + int(bool(cfg.memory_head)) :])
        identities.extend(identify(weights, old_hashes) for weights in (content, names))
    return tuple(identities)
