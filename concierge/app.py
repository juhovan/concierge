"""OpenAI-compatible front door: model aliases plus chat priority over background.

Two lanes:
  * chat        `POST /v1/chat/completions`
  * background  `POST /bg/v1/chat/completions` or `X-Priority: background`

Per backend there is an in-flight limit and one queue per lane. Chat is admitted
before background work; on a backend that can cancel (`strata_cancel`) a running
background answer is preempted to let a chat start, then resumed after it.

`aliases` in the config maps stable client-facing model ids (`architect`) to a
`<backend>/<model>` target, so repointing an alias needs no client change. An
exact alias hit always resolves; with `aliases` configured, a bare unknown name
is a 404 instead of silently landing on the default backend.

Every upstream completion is requested with `stream: true`, even when the client
asked for a non-streaming response: that is what makes a background job
cancellable and spliceable. A background answer on a `strata_resume` backend is
parked with `POST /v1/strata/cancel` and resumed by re-sending the original
request plus the partial assistant turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time

import aiohttp
from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

from . import __version__
from .config import CANCEL_STRATA, Config
from .landing import COUNTER_KEYS, render_index
from .scheduler import BackendScheduler, Job
from .sse import ClientGone, SSEParser, Streamer, role_only

log = logging.getLogger("concierge")


# --------------------------------------------------------------------------- errors

def _error(message: str, type_: str = "invalid_request_error", code=None) -> dict:
    error = {"message": message, "type": type_}
    if code is not None:
        error["code"] = code
    return {"error": error}


def error_response(status: int, message: str, type_: str = "invalid_request_error") -> web.Response:
    return web.json_response(_error(message, type_), status=status)


async def _json_body(request: web.Request) -> dict | None:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _upstream_message(text: str, status: int) -> str:
    try:
        payload = json.loads(text)
    except ValueError:
        return text.strip()[:500] or f"upstream returned HTTP {status}"
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if isinstance(error, str):
        return error
    return text.strip()[:500] or f"upstream returned HTTP {status}"


def _error_text(error: object) -> str:
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


# --------------------------------------------------------------------------- auth

def make_auth_middleware(config: Config):
    @web.middleware
    async def auth(request: web.Request, handler):
        path = request.path
        if path == "/healthz":
            return await handler(request)
        lane = "chat"
        if path.startswith("/bg/"):
            lane = "bg"
        elif path.endswith("/completions") and request.headers.get("X-Priority", "").strip().lower() == "background":
            lane = "bg"
        expected = config.bg_api_key if lane == "bg" else config.chat_api_key
        header = request.headers.get("Authorization", "")
        token = header[7:] if header[:7].lower() == "bearer " else ""
        if not token or not hmac.compare_digest(token, expected):
            return error_response(401, "invalid api key", type_="authentication_error")
        request["lane"] = lane
        return await handler(request)

    return auth


# --------------------------------------------------------------------------- discovery

def _auth_headers(backend) -> dict:
    headers = {"Content-Type": "application/json"}
    if backend.host_header:
        # A backend behind DNS-rebinding protection (Strata with no key) only
        # answers the Host names its nginx sites use.
        headers["Host"] = backend.host_header
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    return headers


class ModelCache:
    """Merged `/v1/models` plus the configured aliases; one fetch per
    `models_cache_seconds`, stale on failure."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._at = float("-inf")
        self._data: list[dict] | None = None
        self._last: dict[str, list[dict]] = {}

    async def get(self, config: Config, session: ClientSession) -> list[dict]:
        now = asyncio.get_running_loop().time()
        if self._data is not None and now - self._at < config.models_cache_seconds:
            return self._data
        async with self._lock:
            now = asyncio.get_running_loop().time()
            if self._data is not None and now - self._at < config.models_cache_seconds:
                return self._data
            names = list(config.backends)
            fetched = await asyncio.gather(*(self._fetch(config.backends[name], session) for name in names))
            merged: list[dict] = []
            for name, models in zip(names, fetched):
                if models is None:
                    models = self._last.get(name, [])
                else:
                    self._last[name] = models
                merged.extend(models)
            for alias in sorted(config.aliases):
                merged.append({"id": alias, "object": "model", "created": 0,
                               "owned_by": "concierge"})
            self._data = merged
            self._at = asyncio.get_running_loop().time()
            return merged

    async def _fetch(self, backend, session: ClientSession) -> list[dict] | None:
        try:
            async with session.get(backend.url("/models"), headers=_auth_headers(backend),
                                   timeout=ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    log.warning("models: %s returned HTTP %s", backend.name, resp.status)
                    return None
                payload = await resp.json(content_type=None)
        except Exception as exc:  # discovery is best-effort; a stale list beats a 500
            log.warning("models: %s failed: %s", backend.name, exc)
            return None
        models = []
        for item in (payload or {}).get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                models.append({
                    "id": f"{backend.name}/{item['id']}",
                    "object": "model",
                    "created": item.get("created", 0),
                    "owned_by": backend.name,
                })
        return models


# --------------------------------------------------------------------------- upstream streaming

def _upstream_headers(job: Job) -> dict:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if job.backend.host_header:
        headers["Host"] = job.backend.host_header
    if job.backend.api_key:
        headers["Authorization"] = f"Bearer {job.backend.api_key}"
    if job.session_header:
        # abyss derives the conversation slot's session from this header; it must
        # survive a resume or the resumed prompt cannot find the slot.
        headers["X-Claude-Code-Session-Id"] = job.session_header
    return headers


def _sse_headers() -> dict:
    return {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }


async def _cancel_job(job: Job, session: ClientSession) -> None:
    """POST the abyss cancel for a strata_resume job. A no-op without a job id."""
    if not job.jid:
        return
    backend = job.backend
    try:
        async with session.post(
            backend.url("/strata/cancel"),
            json={"id": job.jid},
            # Same auth and Host header as the generation request: a backend with
            # a key would otherwise answer the cancel with 401.
            headers=_auth_headers(backend),
            timeout=ClientTimeout(total=10),
        ) as resp:
            await resp.read()
            if resp.status != 200:
                log.warning("cancel %s/%s: HTTP %s", backend.name, job.jid, resp.status)
    except Exception as exc:  # the engine stops at the next token; a failed POST is logged, not fatal
        log.warning("cancel %s/%s failed: %s", backend.name, job.jid, exc)


async def _cancel_watcher(job: Job, session: ClientSession) -> None:
    await job.preempt.wait()
    await _cancel_job(job, session)


async def _fail(job: Job, streamer: Streamer | None, status: int, message: str) -> None:
    if job.failed_sent:
        return
    job.failed_sent = True
    job.segment_finished = True
    job.error = (status, message)
    if streamer is not None and not job.abandoned:
        try:
            await streamer.chunk({"error": {"message": message, "type": "upstream_error", "code": status}})
            await streamer.done()
        except ClientGone:
            job.abandoned = True


async def _handle_event(job: Job, event: str | None, payload: bytes | None, streamer: Streamer | None) -> None:
    if payload is None:
        return
    if payload == b"[DONE]":
        job.saw_done = True
        return
    try:
        chunk = json.loads(payload)
    except ValueError:
        return
    if not isinstance(chunk, dict):
        return
    if chunk.get("id"):
        job.jid = str(chunk["id"])
        if not job.started:
            job.started = True
            if job.scheduler is not None:
                await job.scheduler.wake()
    if "error" in chunk:
        await _fail(job, streamer, 502, _error_text(chunk["error"]))
        return
    job.accum.feed(chunk)
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            job.segment_finished = True
    if streamer is None:
        return
    if job.resuming and not job.role_skipped and role_only(chunk):
        job.role_skipped = True
        return
    out = dict(chunk)
    out["id"] = job.completion_id
    if "model" in out:
        out["model"] = job.model
    await streamer.chunk(out)


async def _wait_admitted(job: Job, streamer: Streamer | None) -> None:
    while not job.admit.is_set():
        try:
            await asyncio.wait_for(job.admit.wait(), job.backend.heartbeat_seconds)
        except asyncio.TimeoutError:
            if streamer is not None and not job.abandoned:
                try:
                    await streamer.comment("keep-alive")
                except ClientGone:
                    job.abandoned = True


async def _run_segment(job: Job, session: ClientSession, streamer: Streamer | None) -> None:
    backend = job.backend
    job.started = False
    job.jid = None
    job.segment_finished = False
    job.saw_done = False
    job.role_skipped = False

    body = dict(job.body)
    body["model"] = job.upstream_model
    body["stream"] = True
    if job.lane == "bg" and backend.resume:
        body["strata_resume"] = True
    if job.resuming:
        messages = list(body.get("messages") or [])
        if not job.accum.empty():
            messages.append(job.accum.assistant_message())
        body["messages"] = messages

    timeout = ClientTimeout(total=None, sock_connect=backend.connect_timeout, sock_read=backend.read_timeout)
    watcher: asyncio.Task | None = None
    try:
        async with session.post(backend.url("/chat/completions"), json=body,
                                headers=_upstream_headers(job), timeout=timeout) as resp:
            if resp.status != 200:
                text = await resp.text()
                await _fail(job, streamer, resp.status, _upstream_message(text, resp.status))
                return
            watcher = asyncio.create_task(_cancel_watcher(job, session))
            parser = SSEParser()
            while True:
                if job.preempt.is_set() and not job.segment_finished:
                    job.preempted = True
                    break
                try:
                    data = await asyncio.wait_for(resp.content.read(65536), timeout=backend.heartbeat_seconds)
                except asyncio.TimeoutError:
                    if streamer is not None and not job.abandoned:
                        try:
                            await streamer.comment("keep-alive")
                        except ClientGone:
                            job.abandoned = True
                            break
                    continue
                if not data:
                    # The watcher may have cancelled upstream while this read was
                    # blocked: the stream then ends before the top-of-loop check.
                    if job.preempt.is_set() and not job.segment_finished:
                        job.preempted = True
                    break
                for event, payload in parser.feed(data):
                    if job.preempt.is_set() and not job.segment_finished:
                        job.preempted = True
                        break
                    try:
                        await _handle_event(job, event, payload, streamer)
                    except ClientGone:
                        job.abandoned = True
                        break
                if job.preempted or job.abandoned:
                    break
                if job.segment_finished and job.saw_done:
                    break
    except asyncio.TimeoutError:
        if not job.abandoned:
            await _fail(job, streamer, 502, f"upstream {backend.name} timed out")
    except (aiohttp.ClientError, OSError) as exc:
        if not job.abandoned:
            await _fail(job, streamer, 502, f"upstream {backend.name}: {exc}")
    finally:
        if watcher is not None:
            if job.preempted:
                with contextlib.suppress(Exception):
                    await watcher
            else:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
        if job.abandoned and job.jid:
            await _cancel_job(job, session)


async def _run_job(job: Job, scheduler: BackendScheduler, session: ClientSession,
                   streamer: Streamer | None, counters: dict[str, int]) -> None:
    resuming = False
    while True:
        job.resuming = resuming
        await scheduler.submit(job)
        await _wait_admitted(job, streamer)
        try:
            if not job.abandoned:
                await _run_segment(job, session, streamer)
        finally:
            await scheduler.release(job)
        if job.abandoned:
            return
        if job.preempted:
            job.preempted = False
            job.preempt.clear()
            resuming = True
            counters["resumptions"] += 1  # this submit re-runs the preempted segment
            continue
        return


def _final_json(job: Job) -> web.Response:
    if job.error is not None:
        status, message = job.error
        return web.json_response(_error(str(message), "upstream_error", status), status=status)
    message = {"role": "assistant", "content": job.accum.content}
    if job.accum.reasoning:
        message["reasoning_content"] = job.accum.reasoning
    payload = {
        "id": job.completion_id,
        "object": "chat.completion",
        "created": job.created,
        "model": job.model,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": job.accum.finish_reason or "stop"}],
    }
    if job.accum.usage:
        payload["usage"] = job.accum.usage
    return web.json_response(payload)


# --------------------------------------------------------------------------- handlers

async def handle_health(request: web.Request) -> web.Response:
    config: Config = request.app["config"]
    return web.json_response({"status": "ok", "backends": sorted(config.backends)})


def _uptime(app: web.Application) -> float:
    return time.monotonic() - app["started"]


def _counters(app: web.Application) -> dict[str, int]:
    """App counters plus the scheduler-summed preemptions, in display order."""
    preempt = sum(s.preemptions for s in app["schedulers"].values())
    return {key: preempt if key == "preemptions" else app["counters"][key]
            for key in COUNTER_KEYS}


def _count_finished(counters: dict[str, int], job: Job) -> None:
    # Mutually exclusive: an upstream error whose client vanished mid-error-write
    # is an abandoned client, not (also) an upstream failure.
    if job.abandoned:
        counters["abandoned_client"] += 1
    elif job.error is not None:
        counters["failed_upstream"] += 1
    else:
        counters["finished_ok"] += 1


def _request_origin(request: web.Request) -> str:
    """This request's public origin (scheme + host), for the copy-paste URLs.

    aiohttp builds the absolute URL from the Host header, so the host is the
    one the client addressed — including through the nginx site. The scheme
    needs `X-Forwarded-Proto`: TLS terminates at the proxy, so the request
    that reaches concierge is plain http. No X-Forwarded trust beyond that
    (the only listener is local / the site's proxy), and the value is only
    ever used as text on a page behind the bearer token.
    """
    origin = request.url.origin()
    proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
    if proto in ("http", "https"):
        origin = origin.with_scheme(proto)
    return str(origin)


async def handle_index(request: web.Request) -> web.Response:
    app = request.app
    page = render_index(app["config"], app["schedulers"], _counters(app), _uptime(app),
                        _request_origin(request))
    return web.Response(text=page, content_type="text/html", charset="utf-8")


def _stats_payload(app: web.Application) -> dict:
    """Machine-readable twin of the landing page."""
    config: Config = app["config"]
    schedulers: dict[str, BackendScheduler] = app["schedulers"]
    backends = []
    for name in sorted(config.backends):
        backend = config.backends[name]
        snap = schedulers[name].snapshot()
        backends.append({
            "name": name,
            "base_url": backend.base_url,
            "limit": backend.limit,
            "cancel": backend.cancel,
            "resume": backend.resume,
            "preempt": backend.preempt,
            "pause_bg_during_chat": backend.pause_bg_during_chat,
            "completions": backend.completions,
            "running": snap["running"],
            "bg_paused": snap["bg_paused"],
            "queues": snap["queues"],
        })
    return {
        "version": __version__,
        "uptime_seconds": round(_uptime(app), 3),
        "requests": _counters(app),
        "backends": backends,
        "aliases": dict(config.aliases),
    }


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response(_stats_payload(request.app))


async def handle_models(request: web.Request) -> web.Response:
    config: Config = request.app["config"]
    models = await request.app["models"].get(config, request.app["session"])
    return web.json_response({"object": "list", "data": models})


def _unknown_model_error(config: Config, model: str) -> web.Response:
    """404 for a bare model name the aliases do not define."""
    return error_response(
        404,
        f"unknown model {model!r}; available aliases: {config.alias_names()}"
        " (or address a model directly as '<backend>/<model>')",
        type_="not_found_error",
    )


async def handle_chat(request: web.Request) -> web.Response:
    config: Config = request.app["config"]
    session: ClientSession = request.app["session"]
    schedulers: dict[str, BackendScheduler] = request.app["schedulers"]
    body = await _json_body(request)
    if body is None:
        return error_response(400, "invalid JSON body")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        return error_response(400, "model is required")
    resolved = config.resolve_model(model)
    if resolved is None:
        return _unknown_model_error(config, model)
    backend, upstream_model = resolved
    client_stream = bool(body.get("stream"))
    job = Job(
        lane=request["lane"],
        backend=backend,
        body=body,
        model=model,
        upstream_model=upstream_model,
        session_header=request.headers.get("X-Claude-Code-Session-Id"),
    )
    counters: dict[str, int] = request.app["counters"]
    counters["accepted_" + job.lane] += 1  # accepted: it passed validation and routing
    scheduler = schedulers[backend.name]
    streamer: Streamer | None = None
    response: web.StreamResponse | None = None
    if client_stream:
        response = web.StreamResponse(status=200, headers=_sse_headers())
        await response.prepare(request)
        streamer = Streamer(response)
    await _run_job(job, scheduler, session, streamer, counters)
    _count_finished(counters, job)
    if response is not None:
        if not job.abandoned and not job.failed_sent:
            with contextlib.suppress(ClientGone):
                await streamer.done()
        return response
    return _final_json(job)


async def handle_completions(request: web.Request) -> web.Response:
    """Minimal passthrough for backends that serve `/v1/completions`.

    It shares the backend's admission limit but is never preempted or resumed
    (there is no delta splice for the legacy format). Aliases resolve here as
    well; the legacy body keeps its `prompt` shape.
    """
    config: Config = request.app["config"]
    session: ClientSession = request.app["session"]
    schedulers: dict[str, BackendScheduler] = request.app["schedulers"]
    body = await _json_body(request)
    if body is None:
        return error_response(400, "invalid JSON body")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        return error_response(400, "model is required")
    resolved = config.resolve_model(model)
    if resolved is None:
        return _unknown_model_error(config, model)
    backend, upstream_model = resolved
    if not backend.completions:
        return error_response(404, f"backend {backend.name} does not serve /v1/completions",
                              type_="not_found_error")
    client_stream = bool(body.get("stream"))
    job = Job(
        lane=request["lane"],
        backend=backend,
        body=body,
        model=model,
        upstream_model=upstream_model,
        session_header=request.headers.get("X-Claude-Code-Session-Id"),
    )
    counters: dict[str, int] = request.app["counters"]
    counters["accepted_" + job.lane] += 1
    scheduler = schedulers[backend.name]
    await scheduler.submit(job)
    await job.admit.wait()
    # No preempt/resume path here, so one job is at most one upstream attempt:
    # outcome defaults to upstream failure (a raised connect/read error is one),
    # flips on the upstream status, and to abandoned when a stream write proves
    # the client left.
    outcome = "failed_upstream"
    try:
        upstream_body = dict(body)
        upstream_body["model"] = upstream_model
        headers = _upstream_headers(job)
        if not client_stream:
            # The legacy endpoint forwards the client's own `stream` flag, so
            # don't ask a JSON client's upstream for SSE.
            headers["Accept"] = "application/json"
        timeout = ClientTimeout(total=None, sock_connect=backend.connect_timeout, sock_read=backend.read_timeout)
        async with session.post(backend.url("/completions"), json=upstream_body,
                                headers=headers, timeout=timeout) as resp:
            if resp.status == 200:
                outcome = "finished_ok"
            if client_stream:
                response = web.StreamResponse(status=resp.status, headers=_sse_headers())
                await response.prepare(request)
                try:
                    async for data in resp.content.iter_any():
                        await response.write(data)
                except ConnectionError:
                    outcome = "abandoned_client"
                await response.write_eof()
                return response
            data = await resp.read()
            return web.Response(status=resp.status, body=data,
                                content_type=resp.content_type or "application/json")
    finally:
        counters[outcome] += 1
        await scheduler.release(job)


# --------------------------------------------------------------------------- app

async def create_app(config: Config) -> web.Application:
    session = ClientSession(connector=TCPConnector(limit=0))
    schedulers = {name: BackendScheduler(backend) for name, backend in config.backends.items()}
    for scheduler in schedulers.values():
        await scheduler.start()

    app = web.Application(middlewares=[make_auth_middleware(config)])
    app["config"] = config
    app["session"] = session
    app["schedulers"] = schedulers
    app["models"] = ModelCache()
    app["started"] = time.monotonic()
    # Plain counters, incremented where the event happens; preemptions live on
    # the schedulers (where preempt.set() fires) and are summed for display.
    app["counters"] = {key: 0 for key in COUNTER_KEYS if key != "preemptions"}

    app.router.add_get("/", handle_index)
    app.router.add_get("/stats", handle_stats)
    app.router.add_get("/healthz", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/bg/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/bg/v1/chat/completions", handle_chat)
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_post("/bg/v1/completions", handle_completions)

    async def cleanup(_app: web.Application) -> None:
        await session.close()
        for scheduler in schedulers.values():
            await scheduler.stop()

    app.on_cleanup.append(cleanup)
    return app


__all__ = ["create_app", "CANCEL_STRATA"]
