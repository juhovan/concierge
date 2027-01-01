"""OpenAI-compatible front door: model aliases plus 5-level priority admission.

Priorities: every request resolves to a level 1..5 (1 = highest). First
match wins: a well-formed `X-Priority` header (`1`..`5`) > the `/p<N>/...`
path prefix (level N; only the exposed levels are routed, so an unknown or
unexposed prefix is a 404, never a silent fallback) > the default priority
of the API key that authenticated the request (named keys, or 1 for the shared
`chat_api_key`). A malformed non-empty `X-Priority` is a 400 — a client
that set the header but got it wrong must hear about it.

Named keys (`api_keys` in the config) attribute every request to its origin:
requests authenticated with the same shared token behind the nginx edge are
otherwise indistinguishable, because the peer address is the proxy's. Each
key's name shows up in `/stats` (`by_key`) and on the landing page; the key
VALUE never appears on either.

Per backend there is an in-flight limit shared across levels and one queue
per level; on a backend that can cancel (`strata_cancel`) a waiting job
preempts running work at a strictly lower priority, then that work is
resumed and spliced into one continuous stream. Cancel/resume registration
(`strata_resume`) keys on preemptibility — every job below the best exposed
level registers — so preempted work is spliced, not dropped, whatever path
spelling carried it.

`aliases` in the config maps stable client-facing model ids (`architect`) to a
`<backend>/<model>` target, so repointing an alias needs no client change. An
exact alias hit always resolves; with `aliases` configured, a bare unknown name
is a 404 instead of silently landing on the default backend.

Every upstream completion is requested with `stream: true`, even when the client
asked for a non-streaming response: that is what makes a preemptible job
cancellable and spliceable. Such an answer on a `strata_resume` backend is
parked with `POST /v1/strata/cancel` and resumed by re-sending the original
request plus the partial assistant turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

import aiohttp
from aiohttp import ClientSession, TCPConnector, web

from .auth import make_auth_middleware
from .config import Config
from .discovery import ModelCache
from .errors import error_response, json_body
from .landing import COUNTER_KEYS, render_index
from .metrics import Metrics
from .scheduler import BackendScheduler, Job
from .session_stats import SessionStats
from .sse import ClientGone, Streamer
from .stats import (
    count_accepted, count_finished, counter_totals, global_by_key, global_by_session,
    global_by_user_agent, record_finished, stats_payload, uptime)
from .upstream import (
    final_json, post_upstream, read_upstream_answer, run_job, sse_headers, upstream_headers,
    wait_admitted, with_heartbeats)

log = logging.getLogger("concierge")


@web.middleware
async def count_rejections(request: web.Request, handler):
    """Count requests answered with an error before they became a job. Errors
    of accepted requests are upstream failures and counted as such."""
    status = 500
    try:
        response = await handler(request)
        status = response.status
        return response
    except web.HTTPException as exc:
        status = exc.status
        raise
    except asyncio.CancelledError:
        status = 0  # the client left
        raise
    finally:
        if status >= 400 and not request.get("accepted"):
            request.app["metrics"].reject(status)


async def handle_health(request: web.Request) -> web.Response:
    config: Config = request.app["config"]
    return web.json_response({"status": "ok", "backends": sorted(config.backends)})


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
    page = render_index(app["config"], app["schedulers"], counter_totals(app), uptime(app),
                        _request_origin(request), global_by_key(app),
                        global_by_user_agent(app), global_by_session(app))
    return web.Response(text=page, content_type="text/html", charset="utf-8")


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response(stats_payload(request.app))


async def handle_metrics(request: web.Request) -> web.Response:
    metrics: Metrics = request.app["metrics"]
    return web.Response(body=metrics.render(), headers={"Content-Type": metrics.content_type})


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


def _disconnected(request: web.Request) -> Callable[[], bool]:
    def check() -> bool:
        return request.transport is None or request.transport.is_closing()
    return check


async def handle_chat(request: web.Request) -> web.Response:
    config: Config = request.app["config"]
    session: ClientSession = request.app["session"]
    schedulers: dict[str, BackendScheduler] = request.app["schedulers"]
    body = await json_body(request)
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
        backend=backend,
        body=body,
        model=model,
        upstream_model=upstream_model,
        session_header=request.headers.get("X-Claude-Code-Session-Id"),
        priority=request["priority"],
        key_name=request["key_name"],
        user_agent=request["user_agent"],
        client_id=request["client_id"],
        session_id=request["session_id"],
        flow_id=request["flow_id"],
    )
    counters: dict[str, int] = request.app["counters"]
    job.submitted_at = time.monotonic()  # the wall/run/wait clocks start here
    job.disconnected = _disconnected(request)
    job.output_limit = config.output_limit(model, backend)
    count_accepted(request.app, job, schedulers[backend.name])
    request["accepted"] = True
    scheduler = schedulers[backend.name]
    streamer: Streamer | None = None
    response: web.StreamResponse | None = None
    if client_stream:
        response = web.StreamResponse(status=200, headers=sse_headers())
        await response.prepare(request)
        streamer = Streamer(response)
    await run_job(job, scheduler, session, streamer, counters)
    count_finished(counters, job)
    record_finished(request.app, job)
    if response is not None:
        if not job.abandoned and not job.failed_sent:
            with contextlib.suppress(ClientGone):
                await streamer.done()
        return response
    return final_json(job)


# The legacy endpoint's local outcome strings -> session-stats outcomes (its
# outcome never lands on the job, so record_finished cannot derive it).
_LEGACY_OUTCOME = {"finished_ok": "ok", "failed_upstream": "failed",
                   "abandoned_client": "abandoned"}


async def handle_completions(request: web.Request) -> web.Response:
    """Minimal passthrough for backends that serve `/v1/completions`.

    It shares the backend's admission limit and priority queue but is never
    preempted or resumed (there is no delta splice for the legacy format).
    Aliases resolve here as well; the legacy body keeps its `prompt` shape.
    """
    config: Config = request.app["config"]
    session: ClientSession = request.app["session"]
    schedulers: dict[str, BackendScheduler] = request.app["schedulers"]
    body = await json_body(request)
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
        backend=backend,
        body=body,
        model=model,
        upstream_model=upstream_model,
        session_header=request.headers.get("X-Claude-Code-Session-Id"),
        priority=request["priority"],
        key_name=request["key_name"],
        user_agent=request["user_agent"],
        client_id=request["client_id"],
        session_id=request["session_id"],
        flow_id=request["flow_id"],
    )
    counters: dict[str, int] = request.app["counters"]
    job.submitted_at = time.monotonic()  # the wall/run/wait clocks start here
    job.disconnected = _disconnected(request)
    job.output_limit = config.output_limit(model, backend)
    count_accepted(request.app, job, schedulers[backend.name])
    request["accepted"] = True
    scheduler = schedulers[backend.name]
    job.queued_at = job.submitted_at
    job.record_requeue()  # every submit queues: the wait clock starts here
    await scheduler.submit(job)
    await wait_admitted(job, None)
    job.record_admit(time.monotonic())  # the wait just ended: account it
    # No preempt/resume path here, so one job is at most one upstream attempt:
    # outcome defaults to upstream failure (a raised connect/read error is one),
    # flips on the upstream status, and to abandoned when a stream write proves
    # the client left.
    outcome = "failed_upstream"
    response: web.StreamResponse | None = None

    async def forward() -> web.StreamResponse:
        nonlocal outcome, response
        upstream_body = dict(body)
        upstream_body["model"] = upstream_model
        headers = upstream_headers(job)
        if not client_stream:
            # The legacy endpoint forwards the client's own `stream` flag, so
            # don't ask a JSON client's upstream for SSE.
            headers["Accept"] = "application/json"
        # The legacy endpoint parses no deltas, so the whole upstream call is
        # this request's generation (run_s); the segment end is accounted in
        # the finally below.
        job.record_generate(time.monotonic())
        async with await post_upstream(job, session, "/completions", upstream_body, headers) as resp:
            if resp.status == 200:
                outcome = "finished_ok"
            else:
                job.error = (resp.status, "")
            if client_stream:
                response = web.StreamResponse(status=resp.status, headers=sse_headers())
                await response.prepare(request)
                async for data in resp.content.iter_any():
                    try:
                        await response.write(data)
                    except ConnectionError as exc:
                        raise ClientGone from exc
                await response.write_eof()
                return response
            data = await resp.read()
            # Best-effort token accounting: the answer is forwarded raw, so
            # only a parseable body with usage contributes.
            read_upstream_answer(job, data)
            return web.Response(status=resp.status, body=data,
                                content_type=resp.content_type or "application/json")

    try:
        if job.abandoned:
            raise ClientGone
        return await with_heartbeats(job, None, forward())
    except ClientGone:
        outcome = "abandoned_client"
        return web.Response(status=499)  # nobody is there to read it
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as exc:
        outcome = "failed_upstream"
        reason = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
        message = f"upstream {backend.name}: {reason}"
        job.error = (502, message)
        log.warning("completions: %s", message)
        if response is not None:
            raise  # mid-stream: break the connection, the answer is incomplete
        return error_response(502, message, type_="upstream_error")
    finally:
        counters[outcome] += 1
        await scheduler.release(job)
        job.record_segment_end(time.monotonic())
        # This handler's outcome is a local variable (job.abandoned is never
        # set here), so it is mapped into the session outcome.
        record_finished(request.app, job, _LEGACY_OUTCOME[outcome])


async def create_app(config: Config) -> web.Application:
    session = ClientSession(connector=TCPConnector(limit=0))
    schedulers = {name: BackendScheduler(backend, config.priorities)
                  for name, backend in config.backends.items()}
    for scheduler in schedulers.values():
        await scheduler.start()

    app = web.Application(middlewares=[count_rejections, make_auth_middleware(config)],
                          client_max_size=config.max_request_body_bytes)
    app["config"] = config
    app["session"] = session
    app["schedulers"] = schedulers
    app["models"] = ModelCache()
    app["started"] = time.monotonic()
    # Plain counters, incremented where the event happens; preemptions live on
    # the schedulers (where preempt.set() fires) and are summed for display.
    # `accepted_p<n>` exist for the exposed priority levels only, and per-key
    # accepts live beside them (names, never key values).
    app["counters"] = {key: 0 for key in COUNTER_KEYS if key != "preemptions"}
    for level in config.priorities:
        app["counters"][f"accepted_p{level}"] = 0
    app["key_counters"] = {}
    # Display-only traffic tags: last-seen origin labels per key, lifetime
    # accepts per User-Agent ("" = the client sent none).
    app["key_labels"] = {}
    app["ua_counters"] = {}
    # Bounded per-session / per-flow usage stats keyed by the sanitized
    # X-Session-Id / X-Claude-Code-Session-Id and X-Flow-Id headers.
    app["session_stats"] = SessionStats()
    app["metrics"] = Metrics(config, schedulers, app["counters"], app["session_stats"])

    app.router.add_get("/", handle_index)
    app.router.add_get("/stats", handle_stats)
    app.router.add_get("/metrics", handle_metrics)
    app.router.add_get("/healthz", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/v1/completions", handle_completions)
    # One route set per exposed level: /p<N>/... selects level N. An
    # unexposed or malformed level prefix matches no route — a plain 404,
    # never a silent fallback.
    for level in config.priorities:
        app.router.add_get(f"/p{level}/v1/models", handle_models)
        app.router.add_post(f"/p{level}/v1/chat/completions", handle_chat)
        app.router.add_post(f"/p{level}/v1/completions", handle_completions)
    # The old name of the worst level, for clients that still use it.
    app.router.add_get("/bg/v1/models", handle_models)
    app.router.add_post("/bg/v1/chat/completions", handle_chat)
    app.router.add_post("/bg/v1/completions", handle_completions)

    async def cleanup(_app: web.Application) -> None:
        await session.close()
        for scheduler in schedulers.values():
            await scheduler.stop()

    app.on_cleanup.append(cleanup)
    return app


__all__ = ["create_app"]
