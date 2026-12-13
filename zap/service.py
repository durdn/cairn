import argparse
import asyncio
import json
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext, suppress
from hashlib import sha256
from itertools import takewhile
from pathlib import Path
from threading import Event
from time import monotonic, time
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .checkpoint import CheckpointIO
from .chat import Chat
from .ledger import Conflict
from .session import Lost, Session

MODEL = "inkling-2-mini:zap"


def create_app(
    loader,
    trace,
    capability,
    context_limit=65536,
    ttl=300,
    coach_factory=None,
    length_factory=None,
    transcript_path=None,
    *,
    web_sessions=False,
    checkpoints=None,
    autonomous=False,
):
    worker = ThreadPoolExecutor(1, thread_name_prefix="inkling-zap")
    busy = asyncio.Lock()
    backend = None
    chats = {}
    published_window = context_limit

    # Only committed generations enter these maps. A failed mutation evicts its
    # RAM copy, so the next request reopens the last atomic disk transaction.
    frontiers = {}

    def discard(key):
        chat = chats.pop(key, None)
        frontiers.pop(key, None)
        if chat:
            chat.session.close()

    def open_chat(key, durable):
        nonlocal backend
        chat = chats.get(key)
        if (
            chat is not None
            and durable
            and (
                chat.session.state is None
                or monotonic() - chat.session.last_used >= ttl
            )
        ):
            discard(key)
            chat = None
        if chat is not None:
            chat.session.check(chat.session.epoch)
            return chat
        if backend is None:
            backend = loader()
        policy = length_factory(backend) if length_factory and not web_sessions else None
        coach = coach_factory(backend) if coach_factory else None
        chat = Chat(
            Session(backend, trace, limit=context_limit, ttl=ttl),
            backend.tokenizer,
            coach,
            policy,
            autonomous=(web_sessions and key is not None) or autonomous,
        )
        if durable and checkpoints.inspect(key) is not None:
            record = checkpoints.restore(key, chat)
            frontiers[key] = (record["revision"], record["receipt"])
        return chat

    def existing(key):
        if (
            checkpoints
            and key is not None
            and (key in chats or checkpoints.inspect(key) is not None)
        ):
            chats[key] = open_chat(key, True)
        return chats.get(key)

    def chat_key(request):
        if not web_sessions:
            return None
        key = request.headers.get("x-inkling-chat", "")
        if not key or len(key) > 256:
            raise HTTPException(400, "DSH session identity is required")
        return key

    def publish_window(chat):
        nonlocal published_window
        if transcript_path is None or not (chat.memory or (chat.length_policy and chat.length_policy.label)):
            return
        window = chat.session.limit + chat.session.retired_tokens
        if window != published_window:
            tmp = transcript_path.with_suffix(".tmp")
            try:
                tmp.write_text(f"{window}\n")
                tmp.replace(transcript_path)
            except OSError as exc:
                logging.getLogger(__name__).warning("Could not publish DSH transcript window: %s", exc)
                return
            published_window = window

    async def run(request, operation):
        async with busy:
            stopping = Event()

            async def watch():
                while not stopping.is_set():
                    if await request.is_disconnected():
                        stopping.set()
                        return
                    await asyncio.sleep(0.1)

            watcher = asyncio.create_task(watch())
            future = asyncio.get_running_loop().run_in_executor(worker, operation, stopping.is_set)
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                stopping.set()
                with suppress(Exception):
                    await asyncio.shield(future)
                raise
            finally:
                stopping.set()
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher

    @asynccontextmanager
    async def lifespan(app):
        def release_idle():
            nonlocal backend
            for key, chat in list(chats.items()):
                if monotonic() - chat.session.last_used >= ttl or chat.session.state is None:
                    chat.session.close()
                    if web_sessions:
                        del chats[key]
                        frontiers.pop(key,None)
            if web_sessions and not chats and backend is not None:
                backend = None
                import gc
                import mlx.core as mx
                gc.collect()
                mx.clear_cache()

        async def expire():
            while True:
                await asyncio.sleep(min(30, ttl))
                parent = os.environ.get("INKLING_ZAP_PARENT_PID")
                if web_sessions and parent and str(os.getppid()) != parent:
                    import signal
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                async with busy:
                    await asyncio.get_running_loop().run_in_executor(worker, release_idle)

        idle = asyncio.create_task(expire())
        try:
            yield
        finally:
            idle.cancel()
            with suppress(asyncio.CancelledError):
                await idle
            worker.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def auth(request):
        supplied = request.headers.get("Authorization", "").encode()
        if not secrets.compare_digest(supplied, f"Bearer {capability}".encode()):
            raise HTTPException(401, "private Zap capability required")

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        status = 410 if isinstance(exc, Lost) else 409
        return JSONResponse({"error": {"message": str(exc), "type": "zap_session"}}, status)

    @app.exception_handler(CheckpointIO)
    async def checkpoint_error(request, exc):
        return JSONResponse(
            {"error": {"message": str(exc), "type": "zap_checkpoint"}},
            status_code=507 if exc.full else 503,
        )

    @app.get("/health")
    async def health():
        return {"status": "ready", "model": MODEL}

    @app.get("/v1/models")
    async def models(request: Request):
        auth(request)
        return {"object": "list", "data": [{"id": MODEL, "object": "model",
                                           "owned_by": "local"}]}

    @app.post("/v1/responses")
    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        auth(request)
        responses = request.url.path == "/v1/responses"
        previous = None
        try:
            body = await request.json()
            if responses:
                from .response_api import decode_request
                if checkpoints is None or not isinstance(body,dict):
                    raise Conflict("Responses continuation requires durable sessions")
                body, previous = decode_request(body)
            if not isinstance(body, dict) or body.get("model") != MODEL:
                raise Conflict("select the private Inkling Zap model")
            if (body.get("n") not in (None, 1) or body.get("logprobs")
                    or body.get("logit_bias") or body.get("stop")
                    or body.get("response_format") not in (None, {"type": "text"})
                    or body.get("tool_choice") not in (None, "auto")):
                raise Conflict("unsupported decoding constraint on the private Zap route")
            messages, tools = body["messages"], body.get("tools") or []
            max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 32768))
            effort = body.get("reasoning_effort") or "high"
            effort = "none" if effort == "off" else effort
            temp, top_p = body.get("temperature"), body.get("top_p")
            temp = 1.0 if temp is None else temp
            top_p = 1.0 if top_p is None else top_p
            if (not isinstance(messages, list) or not messages or not isinstance(tools, list)
                    or type(max_tokens) is not int or max_tokens < 1
                    or effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max")
                    or not 0 <= temp <= 2 or not 0 < top_p <= 1):
                raise Conflict("invalid chat completion options")
        except (TypeError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "invalid chat completion request") from exc

        auxiliary = web_sessions and request.headers.get("x-inkling-auxiliary") == "1"
        key = None if auxiliary else chat_key(request)

        durable = checkpoints is not None and not auxiliary
        if responses and not durable:
            raise Conflict("Responses requires a private conversation identity")
        request_key = request.headers.get("Idempotency-Key")
        signature = (
            sha256(
                json.dumps(
                    [responses, previous, body], sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
            if durable
            else None
        )

        def turn(cancelled):
            saved = frontiers.get(key)
            if durable and saved is None:
                record = checkpoints.inspect(key)
                if record:
                    saved = (record["revision"], record["receipt"])
            revision, prior = saved or (0, None)
            if (
                prior
                and prior["signature"] == signature
                and prior.get("key") == request_key
            ):
                return prior
            if prior and request_key and prior.get("key") == request_key:
                raise Conflict(
                    "idempotency key already committed with a different request"
                )
            if responses and previous != (prior["id"] if prior else None):
                raise Conflict(
                    "previous_response_id does not match this conversation's latest response"
                )
            if (
                not prior
                and web_sessions
                and key not in chats
                and not auxiliary
                and any(m["role"] == "assistant" for m in messages)
            ):
                raise Lost(
                    "No live Zap memory for this conversation. Select Inkling Zap in a fresh chat."
                )
            wire_messages = messages
            if web_sessions and not auxiliary and not (responses and previous):
                from .chat import canon
                from .targets import prompt_label

                leading = takewhile(
                    lambda m: m["role"] in ("system", "developer"), messages
                )
                if prompt_label([canon(m) for m in leading]) is None:
                    wire_messages = [
                        {"role": "system", "content": "target length: med"},
                        *messages,
                    ]
            chat = open_chat(key, durable)
            epoch = chat.session.epoch
            try:
                if cancelled():
                    raise Lost("request cancelled before generation")
                selected_tools = (
                    chat.tools
                    if responses and previous and "tools" not in body
                    else tools
                )
                selected_effort = (
                    chat.effort
                    if responses and previous and "reasoning_effort" not in body
                    else effort
                )
                result = chat.complete(
                    wire_messages,
                    selected_tools,
                    selected_effort,
                    max_tokens,
                    temp,
                    top_p,
                    cancelled,
                    **({"suffix": True} if responses and previous else {}),
                )
                receipt = dict(
                    id="resp_" + uuid4().hex,
                    created=int(time()),
                    result=result,
                    signature=signature,
                    key=request_key,
                    parent=prior["id"] if prior else None,
                )
                if durable:
                    revision = checkpoints.save(key, chat, receipt, revision)
                    frontiers[key] = (revision, receipt)
                if not auxiliary:
                    chats[key] = chat
                publish_window(chat)
                return receipt
            except BaseException:
                if durable:
                    discard(key)
                    chat.session.close()
                elif chat.session.epoch != epoch or cancelled():
                    chat.session.close()
                if cancelled():
                    raise Lost("request cancelled during generation") from None
                raise
            finally:
                if auxiliary:
                    chat.session.close()

        try:
            receipt = await run(request, turn)
        except (AttributeError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "invalid chat message or tool") from exc
        if responses:
            from .response_api import encode_response
            return encode_response(receipt, MODEL)
        message, finish, usage = receipt["result"]
        common = {"id": "chatcmpl-" + receipt["id"][5:], "created":receipt["created"], "model": MODEL}
        if body.get("stream"):
            def events():
                delta = dict(message)
                if "tool_calls" in delta:
                    delta["tool_calls"] = [{**call, "index": i}
                                           for i, call in enumerate(delta["tool_calls"])]
                for choices, extra in (
                    ([{"index": 0, "delta": delta, "finish_reason": None}], {}),
                    ([{"index": 0, "delta": {}, "finish_reason": finish}], {}),
                    ([], {"usage": usage}),
                ):
                    chunk = {**common, "object": "chat.completion.chunk", "choices": choices, **extra}
                    yield "data: " + json.dumps(chunk) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")
        return {**common, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]}

    @app.get("/v1/zap/session")
    async def status(request: Request):
        auth(request)

        key = chat_key(request)

        def inspect(_):
            chat = existing(key)
            if chat is None:
                raise Lost("no private latent state")
            session = chat.session
            session.check(session.epoch)
            return {
                "session": session.id,
                "epoch": session.epoch,
                **(
                    {
                        "response_id": frontiers[key][1]["id"],
                        "checkpoint_revision": frontiers[key][0],
                    }
                    if key in frontiers
                    else {}
                ),
                "active_tokens": len(session.tokens),
                "retired_tokens": session.retired_tokens,
                "model_zap_requests": chat.model_zap_requests,
                "model_zap_commits": chat.model_zap_commits,
                "model_zap_tokens": chat.model_zap_tokens,
                "model_zap_tool_result_tokens": chat.model_zap_tool_result_tokens,
                "blocks": session.manifest(),
                **(
                    {
                        "note_updates": chat.memory.notes,
                        "repeat_hits": chat.memory.repeats,
                        "memory_target_tokens": chat.memory.target,
                    }
                    if chat.memory
                    else {}
                ),
                "target_length": chat.memory.label
                if chat.memory
                else chat.length_policy.label
                if chat.length_policy
                else None,
                "policy": "model"
                if chat.memory
                else type(chat.length_policy).__name__
                if chat.length_policy
                else None,
            }

        return await run(request, inspect)

    @app.post("/v1/zap/session/{session_id}/zap")
    async def zap(session_id: str, request: Request):
        auth(request)
        body = await request.json()
        if not isinstance(body, dict) or set(body) != {
            "expected_epoch",
            "operation_id",
            "block_ids",
        }:
            raise HTTPException(
                400, "expected expected_epoch, operation_id, and block_ids"
            )

        key = chat_key(request)

        def remove(_):
            chat = existing(key)
            if chat is None or session_id != chat.session.id:
                raise Lost("private latent state is unavailable")
            try:
                ident = body["operation_id"]
                known = (
                    checkpoints
                    and isinstance(ident, str)
                    and (
                        ident in chat.session.retries
                        or chat.session.history.operation(ident) is not None
                    )
                )
                result = chat.zap(body["expected_epoch"], ident, body["block_ids"])
                if checkpoints and not known:
                    revision, receipt = frontiers[key]
                    frontiers[key] = (
                        checkpoints.save(key, chat, receipt, revision),
                        receipt,
                    )
                publish_window(chat)
            except BaseException:
                if checkpoints:
                    discard(key)
                raise
            return result

        return await run(request, remove)

    @app.delete("/v1/zap/session/{session_id}")
    async def close(session_id: str, request: Request):
        auth(request)

        key = chat_key(request)

        def release(_):
            chat = existing(key)
            if chat is None or session_id != chat.session.id:
                raise Lost("private latent state is unavailable")
            if checkpoints:
                checkpoints.delete(key, frontiers[key][0])
            if web_sessions:
                discard(key)
            else:
                chat.session.close()
            return {"closed": True}

        return await run(request, release)

    return app


def release_files(runtime):
    candidate = runtime / "candidates/v0.8.6rc1"
    receipt = json.loads((candidate / "receipt.json").read_text())
    if receipt["commit"] != "9f86abb63f5c23066933cc9a96e0f35e4b3c40c7":
        raise RuntimeError("the local oMLX candidate does not match the pinned release")
    import omlx

    package = candidate / "site/omlx"
    loader = package / "speculative/dflash/__init__.py"
    if (Path(omlx.__file__).resolve().parent != package.resolve()
            or sha256(loader.read_bytes()).hexdigest() != receipt["installed_loader_sha256"]):
        raise RuntimeError("the oMLX import does not match the installed candidate receipt")
    target = runtime / "models/Inkling-2-Mini"
    fingerprint = {
        "config.json": "8216dd43157f5474cfff88f486a1e433fef703c674f694e485a86a761c412b1e",
        "model.safetensors.index.json": "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838",
    }
    for filename, expected in fingerprint.items():
        if sha256((target / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Inkling checkpoint fingerprint mismatch: {filename}")


def local_loader(runtime, external_draft, action_lora=None, memory_head=None):
    health = "http://127.0.0.1:18265/health"
    try:
        with urlopen(health, timeout=2) as response:
            if json.load(response)["engine_pool"]["loaded_count"]:
                raise Conflict("the ordinary Inkling engine is resident; wait for idle unload")
    except URLError:
        pass
    release_files(runtime)
    from .native import Native

    engine = Native(runtime / "models/Inkling-2-Mini", external_draft)
    if action_lora is not None:
        from .action_lora import install
        install(engine.model, engine.tokenizer, action_lora)
    if memory_head is not None:
        from .memory_head import install
        install(engine.model, engine.tokenizer, memory_head)
    return engine


def main():
    args = argparse.ArgumentParser(description="Run one private Inkling Zap session")
    args.add_argument("--runtime", type=Path, required=True)
    args.add_argument("--run-dir", type=Path, required=True)
    args.add_argument("--port", type=int, default=18266)
    args.add_argument("--context-limit", type=int, default=65536, metavar="1..180224")
    args.add_argument("--length-adapter", type=Path, help="Apply a fitted retirement head after completed turns with a target length in the system prompt")
    args.add_argument("--evidence-adapter", type=Path, help="Keep short excerpts from automatically retired reads using a fitted line ranker")
    args.add_argument("--silent-length-head", action="store_true", help="Omit the finished-read head's system cue about automatic cleanup")
    args.add_argument("--web-sessions", action="store_true", help="Isolate DSH chats by transport identity and omit token traces")
    args.add_argument("--checkpoint-dir", type=Path, help="Persistent private web session directory")
    args.add_argument("--ttl", type=int, default=300)
    args.add_argument("--dflash2", action="store_true")
    args.add_argument("--memory-head", type=Path, help="Inkling loop readout for choosing the zap tool")
    args.add_argument(
        "--action-lora",
        type=Path,
        help="Load the experimental Inkling tool-choice LoRA",
    )
    desk = args.add_mutually_exclusive_group()
    desk.add_argument(
        "--desk-adapter",
        type=Path,
        help="Enable the dispatch memory adviser with fitted policy files from this directory",
    )
    desk.add_argument(
        "--desk-base",
        action="store_true",
        help="Enable the same dispatch adviser with the original model",
    )
    cfg = args.parse_args()
    if cfg.memory_head and (
        not cfg.memory_head.is_file() or cfg.action_lora or cfg.length_adapter
    ):
        args.error(
            "--memory-head needs a trained file and exclusive control of the Zap logit"
        )
    if cfg.action_lora is not None and not cfg.action_lora.is_file():
        args.error("--action-lora requires a trained adapter file")
    if not 1 <= cfg.context_limit <= 180224:
        args.error("--context-limit must be in 1..180224")
    if cfg.ttl < 1:
        args.error("--ttl must be positive")
    if cfg.context_limit > 65536:
        import mlx.core as mx

        # Retain less unused allocator memory in this private long-context process.
        mx.set_cache_limit(1024**3)
    coach_factory = None
    length_factory = None
    if cfg.web_sessions and (cfg.length_adapter or cfg.evidence_adapter):
        args.error("Automatic retirement is only available in legacy headless studies")
    if cfg.evidence_adapter and (not cfg.length_adapter or not cfg.evidence_adapter.is_file()):
        args.error("--evidence-adapter requires a fitted ranker and --length-adapter")
    if cfg.length_adapter:
        from functools import partial
        from .length_policy import LengthPolicy
        if not cfg.length_adapter.is_file():
            args.error("--length-adapter requires a fitted weights file")
        length_factory = partial(LengthPolicy, filename=cfg.length_adapter, coordinate=not cfg.silent_length_head)
        if cfg.evidence_adapter:
            from .evidence_policy import EvidencePolicy
            length_factory = partial(EvidencePolicy, filename=cfg.length_adapter, evidence_file=cfg.evidence_adapter, coordinate=not cfg.silent_length_head)
    if cfg.desk_adapter or cfg.desk_base:
        from functools import partial
        from .study.daily_desk import load_adapter
        from .study.desk_coach import DeskCoach

        try:
            heads = load_adapter(cfg.desk_adapter) if cfg.desk_adapter else {}
        except (OSError, KeyError, ValueError) as exc:
            args.error(f"unable to load dispatch adapter: {exc}")
        coach_factory = partial(DeskCoach, heads=heads)
    cfg.run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    (cfg.run_dir / "context-limit").write_text(f"{cfg.context_limit}\n")
    token = secrets.token_urlsafe(32)
    (cfg.run_dir / "capability").write_text(token + "\n")
    draft = (
        cfg.runtime / "candidates/a21e83b04e60/weights/Inkling-2-Mini-DFlash2"
        if cfg.dflash2
        else None
    )

    import uvicorn

    checkpoints = None
    if cfg.checkpoint_dir or cfg.web_sessions:
        if not cfg.web_sessions:
            args.error("--checkpoint-dir requires --web-sessions")
        from .checkpoint import Checkpoints, runtime_identity

        root = cfg.checkpoint_dir or cfg.runtime / "state" / "zap-sessions"
        checkpoints = Checkpoints(root, lambda: runtime_identity(cfg, draft, root))
    trace_output = (
        nullcontext(None)
        if cfg.web_sessions
        else (cfg.run_dir / "trace.jsonl").open("x", encoding="utf-8")
    )
    with trace_output as trace:
        app = create_app(
            lambda: local_loader(cfg.runtime, draft, cfg.action_lora, cfg.memory_head),
            trace,
            token,
            cfg.context_limit,
            cfg.ttl,
            coach_factory,
            length_factory,
            None if cfg.web_sessions else cfg.run_dir / "transcript-window",
            web_sessions=cfg.web_sessions,
            checkpoints=checkpoints,
            autonomous=not cfg.web_sessions and not length_factory,
        )
        uvicorn.run(app, host="127.0.0.1", port=cfg.port, access_log=False)


if __name__ == "__main__":
    os.umask(0o077)
    main()
