"""OpenAI-compatible front door: model aliases plus 5-level priority admission.

Priorities: every request resolves to a level 1..5 (1 = highest). First
match wins: a well-formed `X-Priority` header (`1`..`5`) > the `/p<N>/...`
path prefix (level N; only the exposed levels are routed, so an unknown or
unexposed prefix is a 404, never a silent fallback) > the default priority
of the API key that authenticated the request (named keys, or the implicit
identities) > 3. A malformed non-empty `X-Priority` is a 400 — a client
that set the header but got it wrong must hear about it. The deprecated
two-lane spellings (`/bg/...` paths, the legacy `chat`/`background` header
values, `bg_api_key`) still map to levels 1 and 5 for one release.

Named keys (`api_keys` in the config) attribute every request to its origin:
requests authenticated with the same shared token behind the nginx edge are
otherwise indistinguishable, because the peer address is the proxy's. Each
key's name shows up in `/stats` (`by_key`) and on the landing page; the key
VALUE never appears on either. Without `api_keys`, auth keeps the original
rule: the chat token guards the normal paths and the (deprecated) lane
token the lane paths, and priority comes from header/path alone.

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
import hmac
import json
import logging
import re
import time
from collections.abc import Callable, Coroutine

import aiohttp
from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

from . import __version__
from .config import BG_IDENTITY_PRIORITY, CANCEL_STRATA, CHAT_IDENTITY_PRIORITY, MAX_PRIORITY, ApiKey, Config
from .landing import COUNTER_KEYS, render_index
from .metrics import Metrics
from .scheduler import BackendScheduler, Job
from .session_stats import SessionStats
from .sse import ClientGone, SSEParser, Streamer, has_output, role_only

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

def _priority_header(raw: str | None) -> int | None:
    """`X-Priority` as a level, or None when the header does not decide.

    Accepted: `1`..`MAX_PRIORITY`, plus the legacy lane names (`chat` -> 1,
    `background` -> MAX_PRIORITY). Absent or blank is "no header". Anything
    else is clearly malformed (a word that is not a lane name, a number
    outside 1..5) and raises — the request is a 400 rather than a silently
    different priority than the client asked for.
    """
    value = (raw or "").strip().lower()
    if not value:
        return None
    if value == "chat":
        return CHAT_IDENTITY_PRIORITY
    if value == "background":
        return BG_IDENTITY_PRIORITY
    try:
        level = int(value)
    except ValueError:
        raise ValueError(f"malformed X-Priority {raw!r}")
    if not 1 <= level <= MAX_PRIORITY:
        raise ValueError(f"X-Priority out of range 1..{MAX_PRIORITY}: {raw!r}")
    return level


def _same_token(presented: str, expected: str) -> bool:
    """Constant-time comparison. As bytes, because compare_digest refuses
    non-ASCII strings, and a header can hold any byte."""
    return hmac.compare_digest(presented.encode("utf-8", "surrogateescape"),
                               expected.encode("utf-8"))


def _identity(config: Config, token: str) -> ApiKey | None:
    """The configured identity a bearer token matches, or None.

    Constant-time against every candidate: named keys first, then the two
    shared lane tokens (identities `chat`/`bg`, priorities 1 and 5 — the
    two-lane model as the degenerate case). Never logs or echoes the token.
    """
    for entry in config.api_keys:
        if _same_token(token, entry.key):
            return entry
    if _same_token(token, config.chat_api_key):
        return ApiKey(name="chat", key=config.chat_api_key, priority=CHAT_IDENTITY_PRIORITY)
    if _same_token(token, config.bg_api_key):
        return ApiKey(name="bg", key=config.bg_api_key, priority=BG_IDENTITY_PRIORITY)
    return None

# Display-only origin tags. `_client_label` is the capture-time sanitizer:
# whitespace (including CR/LF, which would forge lines in logs and split the
# one-line-per-entry landing blocks) collapses to single spaces, remaining
# control characters go with it, and the result is truncated. The value is
# still attacker-controlled free text, so html.escape stays mandatory at
# render — but no consumer has to repeat this part.
_LABEL = re.compile(r"[\x00-\x20\x7f]+")


def _client_label(raw: str | None, limit: int) -> str:
    collapsed = _LABEL.sub(" ", (raw or "").strip())
    return collapsed[:limit].rstrip() if len(collapsed) > limit else collapsed


def _path_priority(path: str) -> int | None:
    """The priority level a `/p<N>/...` prefix names, or None for no prefix.

    Only the exposed levels are ever routed (see `create_app`), so a
    well-formed prefix here is always an exposed level; `/p9/...` with levels
    1..5 matches no route and 404s — an unexposed level never falls back
    silently.
    """
    if not path.startswith("/p"):
        return None
    index = 2
    while index < len(path) and path[index].isdigit():
        index += 1
    if index == 2 or index >= len(path) or path[index] != "/":
        return None
    try:
        return int(path[2:index])
    except ValueError:
        return None


def make_auth_middleware(config: Config):
    """Bearer auth + priority resolution. Header validation precedes route
    matching: a malformed X-Priority answers 400 even where the path itself
    would 404, and an unknown /p<N>/ prefix is still authenticated first
    (401 without a token, 404 with one)."""

    @web.middleware
    async def auth(request: web.Request, handler):
        path = request.path
        if path == "/healthz":
            return await handler(request)
        header = request.headers.get("Authorization", "")
        token = header[7:] if header[:7].lower() == "bearer " else ""
        identity = _identity(config, token) if token else None
        if identity is None:
            return error_response(401, "invalid api key", type_="authentication_error")
        # Deprecated two-lane spelling, kept for one release: the lane now
        # drives only the shared-token rule and the accepted_chat/accepted_bg
        # counters; priority comes from the header, the path level, the key.
        lane = "chat"
        if path.startswith("/bg/"):
            lane = "bg"
        elif path.endswith("/completions") \
                and (request.headers.get("X-Priority") or "").strip().lower() == "background":
            lane = "bg"
        if not config.api_keys:
            # Full back-compat: with no named keys the token must match the
            # lane's shared token exactly — the lane token never reaches the
            # normal paths and the chat token never reaches the lane paths.
            expected = config.bg_api_key if lane == "bg" else config.chat_api_key
            if not _same_token(token, expected):
                return error_response(401, "invalid api key", type_="authentication_error")
        try:
            # Only authenticated callers learn their header was malformed.
            header_priority = _priority_header(request.headers.get("X-Priority"))
        except ValueError as exc:
            return error_response(400, str(exc))
        # Priority: header > path level (/p<N>/, and the legacy lane path's
        # level) > the key's default. A path prefix's explicit intent beats a
        # key default (that is what addressing a level means); on the plain
        # paths the key default is the point of named keys.
        path_priority = _path_priority(path)
        if path_priority is None and lane == "bg":
            path_priority = BG_IDENTITY_PRIORITY  # the legacy lane path == /p5
        if header_priority is not None:
            priority = header_priority
        elif path_priority is not None:
            priority = path_priority
        else:
            priority = identity.priority
        request["lane"] = lane
        request["priority"] = priority
        request["key_name"] = identity.name
        # What tool is knocking: best-effort labels, consulted for nothing
        # but the status page. Keys remain the only identity.
        request["user_agent"] = _client_label(request.headers.get("User-Agent"), 200)
        request["client_id"] = _client_label(request.headers.get("X-Client-Id"), 120)
        # Display-only session/flow labels for the session stats. `X-Session-Id`
        # names the session/flow; without it, the session slot header Claude
        # Code already sends attributes the traffic with no client change.
        # Empty = the client sent neither: such requests stay in the global
        # counters only. Sanitized like every other label; never auth, never
        # priority.
        request["session_id"] = _client_label(
            request.headers.get("X-Session-Id")
            or request.headers.get("X-Claude-Code-Session-Id"), 120)
        request["flow_id"] = _client_label(request.headers.get("X-Flow-Id"), 120)
        # The key default before any header/path override: the baseline the
        # session stats compare against for est_saved_s.
        request["key_priority"] = identity.priority
        return await handler(request)

    return auth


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
            # Discovery metadata is inherited by aliases unless explicitly
            # overridden by the alias configuration below.
            backend_models: dict[str, dict] = {}
            for name, models in zip(names, fetched):
                if models is None:
                    models = self._last.get(name, [])
                else:
                    self._last[name] = models
                for model in models:
                    backend_models[model["id"]] = model
                merged.extend(models)
            for alias in sorted(config.aliases):
                target = config.aliases[alias]
                entry = dict(backend_models.get(target, {}))
                entry.update({"id": alias, "object": "model", "created": 0,
                              "owned_by": "concierge"})
                context = config.alias_context.get(alias)
                if context is not None:
                    entry["max_model_len"] = context
                caps = config.alias_reasoning.get(alias)
                if caps is not None:
                    # Explicit alias metadata takes precedence over discovery.
                    if "reasoning" in caps:
                        entry["reasoning"] = caps["reasoning"]
                        if not caps["reasoning"]:
                            entry.pop("supported_reasoning_levels", None)
                            entry.pop("default_reasoning_level", None)
                            entry.pop("reasoning_required", None)
                    if caps.get("levels"):
                        levels = list(caps["levels"])
                        if caps.get("accepts_none"):
                            levels.insert(0, "none")
                        entry["supported_reasoning_levels"] = levels
                    if caps.get("default_level"):
                        entry["default_reasoning_level"] = caps["default_level"]
                    if caps.get("reasoning_required"):
                        entry["reasoning_required"] = True
                    if caps.get("input_modalities"):
                        entry["input_modalities"] = list(caps["input_modalities"])
                    if caps.get("pricing"):
                        # OpenRouter per-token USD rates: OMP's cost reader
                        # reads the `prompt`/`completion` keys.
                        entry["pricing"] = {"prompt": caps["pricing"].get("input", 0),
                                             "completion": caps["pricing"].get("output", 0)}
                    if caps.get("max_tokens"):
                        entry["max_tokens"] = caps["max_tokens"]
                merged.append(entry)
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
                model = {
                    "id": f"{backend.name}/{item['id']}",
                    "object": "model",
                    "created": item.get("created", 0),
                    "owned_by": backend.name,
                }
                model.update(_discovery_metadata(item))
                models.append(model)
        return models


def _discovery_metadata(item: dict) -> dict:
    """Normalize public discovery fields and retain safe extension metadata.

    Engine-specific configuration is deliberately not copied wholesale. Known
    nested fields are mapped to Concierge's established public shape. Only
    top-level extension fields are retained under ``metadata``; consumed
    containers such as ``architecture``, ``reasoning`` and ``meta`` are not
    recursively exposed.
    """
    model: dict = {}
    for key in ("max_model_len", "supported_reasoning_levels",
                "default_reasoning_level", "reasoning_required",
                "input_modalities", "pricing", "max_tokens"):
        if key not in item:
            continue
        value = item[key]
        if key == "max_model_len" and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            continue
        value = _safe_metadata_value(value)
        if isinstance(value, dict) and not value:
            continue
        model[key] = value
    if isinstance(item.get("reasoning"), bool):
        model["reasoning"] = item["reasoning"]
    architecture = item.get("architecture")
    if isinstance(architecture, dict):
        modalities = architecture.get("input_modalities")
        if isinstance(modalities, list) and modalities:
            model["input_modalities"] = [
                value for value in modalities if isinstance(value, str)
            ]
    reasoning = item.get("reasoning")
    if isinstance(reasoning, dict):
        efforts = reasoning.get("supported_efforts")
        if isinstance(efforts, list) and efforts:
            efforts = [effort for effort in efforts if isinstance(effort, str)]
            model["reasoning"] = any(effort != "none" for effort in efforts)
            supported = [level for level in efforts if level != "none"]
            if "none" in efforts:
                supported.insert(0, "none")
            model["supported_reasoning_levels"] = supported
        default = reasoning.get("default_effort")
        if isinstance(default, str) and default:
            model["default_reasoning_level"] = default
    for key in ("max_model_len", "context_length"):
        context = item.get(key)
        if isinstance(context, int) and not isinstance(context, bool) and context > 0:
            model["max_model_len"] = context
            break
    meta = item.get("meta")
    if model.get("max_model_len") is None and isinstance(meta, dict):
        context = meta.get("n_ctx")
        if isinstance(context, int) and not isinstance(context, bool) and context > 0:
            model["max_model_len"] = context
    consumed = {"id", "object", "created", "owned_by", "max_model_len",
                "architecture", "reasoning", "meta", "context_length",
                "supported_reasoning_levels", "default_reasoning_level",
                "reasoning_required", "input_modalities", "pricing", "max_tokens"}
    extensions = {
        key: _safe_metadata_value(value) for key, value in item.items()
        if key not in consumed and not _is_sensitive_metadata_key(key)
    }
    extensions = {key: value for key, value in extensions.items() if value is not None}
    if extensions:
        model["metadata"] = extensions
    return model


def _is_sensitive_metadata_key(key: object) -> bool:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    normalized = re.sub(r"[^a-z0-9]+", "_", camel_split.lower()).strip("_")
    compact = normalized.replace("_", "")
    parts = {part for part in normalized.split("_") if part}
    sensitive_parts = {"token", "tokens", "key", "keys", "secret", "secrets",
                       "password", "passwd", "pwd", "credential", "credentials",
                       "authorization", "private_key", "config", "configuration"}
    sensitive_words = ("token", "secret", "password", "passwd", "pwd",
                       "credential", "authorization", "privatekey", "config")
    key_compound = re.compile(
        r"^(?:(?:auth|signing|encryption|master|session|shared)?key|keys|"
        r"apikey|accesskey|secretkey|privatekey|clientkey)(?:id|value|name)?$"
    )
    return (bool(parts & sensitive_parts) or bool(key_compound.search(compact))
            or any(word in compact for word in sensitive_words))


def _safe_metadata_value(value: object) -> object:
    """Retain JSON extension data while dropping sensitive nested fields."""
    if isinstance(value, dict):
        return {
            key: _safe_metadata_value(nested)
            for key, nested in value.items()
            if not _is_sensitive_metadata_key(key)
        }
    if isinstance(value, list):
        return [_safe_metadata_value(part) for part in value]
    return value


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


def _limit_output(body: dict, limit: int | None) -> tuple[dict, bool]:
    """`body` with its output limit lowered to `limit`, and whether the client
    had left it open. Engines read 0 and negative values as "no limit"."""
    if limit is None:
        return body, False
    limited = dict(body)
    was_open = True
    for key in ("max_tokens", "max_completion_tokens"):
        asked = body.get(key)
        if isinstance(asked, (int, float)) and asked > 0:
            was_open = False
            limited[key] = min(asked, limit)
        elif asked is not None and isinstance(asked, (int, float)):
            limited[key] = limit
    if was_open:
        limited["max_tokens"] = limit
    return limited, was_open


async def _post_upstream(job: Job, session: ClientSession, suffix: str, body: dict,
                         headers: dict) -> aiohttp.ClientResponse:
    """Send a completion request with the output limit applied.

    An engine may refuse a limit that does not fit beside a long prompt. If the
    client asked for none, the request goes out again without it: the room left
    in the context is then smaller than the limit, and ends the answer sooner.
    """
    backend = job.backend
    timeout = ClientTimeout(total=None, sock_connect=backend.connect_timeout,
                            sock_read=backend.read_timeout)
    limited, was_open = _limit_output(body, job.output_limit)
    resp = await session.post(backend.url(suffix), json=limited, headers=headers, timeout=timeout)
    if resp.status == 400 and was_open:
        resp.release()
        resp = await session.post(backend.url(suffix), json=body, headers=headers, timeout=timeout)
    return resp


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
            if job.segment_started_at is None:
                job.record_generate(time.monotonic())
            if job.scheduler is not None:
                await job.scheduler.wake()
    if "error" in chunk:
        await _fail(job, streamer, 502, _error_text(chunk["error"]))
        return
    job.accum.feed(chunk)
    if has_output(chunk):
        job.record_output(time.monotonic())
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            job.segment_finished = True
    if streamer is None:
        return
    if job.hide_usage and chunk.get("usage") and not chunk.get("choices"):
        return  # concierge asked for this chunk, the client did not
    if job.resuming and not job.role_skipped and role_only(chunk):
        job.role_skipped = True
        return
    out = dict(chunk)
    out["id"] = job.completion_id
    if "model" in out:
        out["model"] = job.model
    await streamer.chunk(out)


async def _heartbeat(job: Job, streamer: Streamer | None) -> None:
    """Runs every `heartbeat_seconds` of silence. Raises ClientGone when the
    client has left: nothing else tells for a non-streaming client, because
    aiohttp does not cancel the handler of a closed connection."""
    if job.disconnected():
        raise ClientGone
    if streamer is not None:
        await streamer.comment("keep-alive")


async def _wait_admitted(job: Job, streamer: Streamer | None) -> None:
    """Wait for a slot. A job whose client leaves is taken out of the queue
    and comes back `abandoned`."""
    while not job.admit.is_set():
        try:
            await asyncio.wait_for(job.admit.wait(), job.backend.heartbeat_seconds)
        except asyncio.TimeoutError:
            try:
                await _heartbeat(job, streamer)
            except ClientGone:
                job.abandoned = True
                if await job.scheduler.withdraw(job):
                    return


async def _with_heartbeats(job: Job, streamer: Streamer | None, work: Coroutine):
    """Await `work`; cancel it and raise ClientGone when the client leaves."""
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=job.backend.heartbeat_seconds)
            if done:
                return task.result()
            await _heartbeat(job, streamer)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})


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
    # OpenAI-style engines report a stream's usage only when asked. Always ask
    # for a non-streaming client, whose JSON answer should have it. For a
    # streaming client it is the operator's choice: Abyss and Basalt send usage
    # on the finish chunk anyway, and Basalt moves it off that chunk when asked.
    options = body.get("stream_options")
    options = options if isinstance(options, dict) else {}
    if streamer is None or (backend.request_usage and not options.get("include_usage")):
        body["stream_options"] = {**options, "include_usage": True}
        job.hide_usage = True
    # Resume registration keys on preemptibility — `priority > floor`, the
    # scheduler's own admission gate (see Job.preemptable) — not on the
    # deprecated lane: every job below the best exposed level can be
    # preempted, so it registers upstream to be resumed/spliced instead of
    # dropped when cancelled.
    if job.priority > job.priority_floor and backend.resume:
        body["strata_resume"] = True
    if job.resuming:
        messages = list(body.get("messages") or [])
        if not job.accum.empty():
            messages.append(job.accum.assistant_message())
        body["messages"] = messages

    watcher: asyncio.Task | None = None
    try:
        post = _post_upstream(job, session, "/chat/completions", body, _upstream_headers(job))
        # An engine may send its headers only after it has read the prompt.
        async with await _with_heartbeats(job, streamer, post) as resp:
            if resp.status != 200:
                text = await resp.text()
                await _fail(job, streamer, resp.status, _upstream_message(text, resp.status))
                return
            watcher = asyncio.create_task(_cancel_watcher(job, session))
            parser = SSEParser()
            while True:
                if job.preempt.is_set() and not job.segment_finished:
                    job.preempted = True
                    job.preempt_count += 1  # this request lost its slot mid-answer
                    break
                if job.disconnected():
                    raise ClientGone
                try:
                    data = await asyncio.wait_for(resp.content.read(65536), timeout=backend.heartbeat_seconds)
                except asyncio.TimeoutError:
                    await _heartbeat(job, streamer)
                    continue
                if not data:
                    # The watcher may have cancelled upstream while this read was
                    # blocked: the stream then ends before the top-of-loop check.
                    if job.preempt.is_set() and not job.segment_finished:
                        job.preempted = True
                        job.preempt_count += 1
                        break
                for event, payload in parser.feed(data or b"\n\n"):  # the end ends the last event
                    if job.preempt.is_set() and not job.segment_finished:
                        job.preempted = True
                        job.preempt_count += 1
                        break
                    await _handle_event(job, event, payload, streamer)
                if job.preempted:
                    break
                if not data or (job.segment_finished and job.saw_done):
                    break
            if not (job.preempted or job.segment_finished or job.saw_done):
                # A crashed or restarted engine can close the stream cleanly.
                # What arrived is not an answer, whatever it looks like.
                await _fail(job, streamer, 502,
                            f"upstream {backend.name} ended the answer before it was finished")
    except ClientGone:
        job.abandoned = True
    except asyncio.TimeoutError:
        if not job.abandoned:
            await _fail(job, streamer, 502, f"upstream {backend.name} timed out")
    except (aiohttp.ClientError, OSError) as exc:
        if not job.abandoned:
            await _fail(job, streamer, 502, f"upstream {backend.name}: {exc}")
    finally:
        job.record_segment_end(time.monotonic())
        if watcher is not None:
            if job.preempted:
                with contextlib.suppress(Exception):
                    await watcher
            else:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
        if job.abandoned and job.jid and backend.can_cancel:
            await _cancel_job(job, session)


async def _run_job(job: Job, scheduler: BackendScheduler, session: ClientSession,
                   streamer: Streamer | None, counters: dict[str, int]) -> None:
    resuming = False
    while True:
        job.resuming = resuming
        job.queued_at = time.monotonic()  # every submit queues: the wait clock starts here
        job.record_requeue()
        await scheduler.submit(job)
        await _wait_admitted(job, streamer)
        job.record_admit(time.monotonic())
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
            job.segment_output_at = None
            resuming = True
            job.resume_count += 1  # this re-submit continues the preempted segment
            counters["resumptions"] += 1  # this submit re-runs the preempted segment
            continue
        return


def _final_json(job: Job) -> web.Response:
    if job.error is not None:
        status, message = job.error
        return web.json_response(_error(str(message), "upstream_error", status), status=status)
    # Rebuilt from the streamed deltas, tool calls and reasoning included.
    message = job.accum.assistant_message()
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


def _count_accepted(app: web.Application, job: Job, scheduler: BackendScheduler) -> None:
    """Accepted = passed validation and routing. Per lane (unchanged keys),
    per priority level (`accepted_p<n>` for the exposed levels), per key
    name and per (truncated) User-Agent — the attribution counters. The
    priority recorded is the scheduler's level snap (the level the job
    actually runs at), matching the queue and stats. UA/client tags are
    display labels: the key that authenticated remains the only identity.
    Session/flow ids (when the client sent any) ride the bounded
    session-stats registry."""
    counters: dict[str, int] = app["counters"]
    counters["accepted_" + job.lane] += 1
    level = scheduler.level_for(job.priority)
    key = f"accepted_p{level}"
    if key in counters:
        counters[key] += 1
    key_counters: dict[str, int] = app["key_counters"]
    name = job.key_name or "?"
    key_counters[name] = key_counters.get(name, 0) + 1
    # Last request seen per key, for the status page's "who uses this key".
    app["key_labels"][name] = {"user_agent": job.user_agent, "client_id": job.client_id}
    _bump_ua(app, job.user_agent)
    app["metrics"].accept(job, level)
    if job.session_id:
        app["session_stats"].accept(job.session_id, job.flow_id, level)


def _fold_usage(job: Job, usage: dict) -> None:
    """Fold one upstream usage dict into the job's token counters
    (`job.usage_*`, what the session stats read). Best-effort: values that
    are not integers add nothing. The registry derives `total_tokens` from
    the halves when the engine reported only the halves."""
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    try:
        job.usage_prompt_tokens += int(prompt) if prompt else 0
        job.usage_completion_tokens += int(completion) if completion else 0
        job.usage_total_tokens += int(total) if total else 0
    except (TypeError, ValueError):
        return


def _record_finished(app: web.Application, job: Job, outcome: str | None = None) -> None:
    """Account one finished request in the metrics and, if it has a session
    id, in the session-stats registry. `outcome` overrides the default
    derivation from the job (the legacy endpoint's outcome is a local
    variable, not a job field); the chat path derives it here, mutually
    exclusive like the global finish counters."""
    if outcome is None:
        if job.abandoned:
            outcome = "abandoned"
        elif job.error is not None:
            outcome = "failed"
        else:
            outcome = "ok"
    app["metrics"].finish(job, outcome)
    if not job.session_id:
        return
    # Both endpoints leave the upstream's usage in `job.accum.usage` (on a
    # stream the last usage chunk wins); fold it into the counters the
    # registry reads.
    if isinstance(job.accum.usage, dict):
        _fold_usage(job, job.accum.usage)
    app["session_stats"].finish(job.session_id, job.flow_id, job, outcome)


# The UA header is attacker-controlled free text, so its bucket map is
# bounded: at most this many distinct UAs are tracked, oldest-inserted first
# out (dicts keep insertion order; updating a live bucket does not save it —
# an attacker cannot pin the map with one hot UA anyway, and losing the
# counts of stale buckets costs only display history).
MAX_UA_BUCKETS = 200


def _bump_ua(app: web.Application, ua: str) -> None:
    ua_counters: dict[str, int] = app["ua_counters"]
    ua_counters[ua] = ua_counters.get(ua, 0) + 1
    while len(ua_counters) > MAX_UA_BUCKETS:
        ua_counters.pop(next(iter(ua_counters)))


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


def _global_by_priority(app: web.Application) -> dict[str, dict[str, int]]:
    """Live in-flight/queued per priority level, summed over all backends."""
    config: Config = app["config"]
    total = {str(level): {"in_flight": 0, "queued": 0} for level in config.priorities}
    for scheduler in app["schedulers"].values():
        for level, entry in scheduler.snapshot()["by_priority"].items():
            bucket = total.setdefault(level, {"in_flight": 0, "queued": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    return total


def _global_by_key(app: web.Application) -> dict[str, dict[str, object]]:
    """Live in-flight/queued per key, lifetime accepted counts, and the
    last-seen display labels (User-Agent / X-Client-Id) for that key.

    Seeded from the configured identities, so the landing page lists the keys
    that exist before any of them has been used. The labels are capture-time
    sanitized strings; the key remains the only identity.
    """
    config: Config = app["config"]
    by_key: dict[str, dict[str, object]] = {key.name: {"in_flight": 0, "queued": 0,
                                                       "accepted": 0}
                                            for key in config.api_keys}
    for scheduler in app["schedulers"].values():
        for name, entry in scheduler.snapshot()["by_key"].items():
            bucket = by_key.setdefault(name, {"in_flight": 0, "queued": 0, "accepted": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for name, accepted in app["key_counters"].items():
        bucket = by_key.setdefault(name, {"in_flight": 0, "queued": 0, "accepted": 0})
        bucket["accepted"] += accepted
    labels: dict[str, dict[str, str]] = app["key_labels"]
    for name, row in by_key.items():
        label = labels.get(name, {"user_agent": "", "client_id": ""})
        row["user_agent"] = label["user_agent"]
        row["client_id"] = label["client_id"]
    return by_key


def _global_by_user_agent(app: web.Application) -> dict[str, dict[str, int]]:
    """Live in-flight/queued plus lifetime accepted, grouped by the truncated
    User-Agent ("" when the client sent none). Display-only observability: a
    label is free text, never an identity, and per-tool visibility works even
    while everyone shares one token."""
    by_ua: dict[str, dict[str, int]] = {}
    for scheduler in app["schedulers"].values():
        for ua, entry in scheduler.snapshot()["by_user_agent"].items():
            bucket = by_ua.setdefault(ua, {"in_flight": 0, "queued": 0, "accepted": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for ua, accepted in app["ua_counters"].items():
        bucket = by_ua.setdefault(ua, {"in_flight": 0, "queued": 0, "accepted": 0})
        bucket["accepted"] += accepted
    return by_ua


def _global_by_session(app: web.Application) -> dict[str, dict]:
    """The session-stats registry: per (session, flow) usage — requests,
    tokens, wait/run time, throughput and the est_saved_s lane estimate —
    with live in-flight/queued merged in from the scheduler snapshots.
    Sessions appear only when a client sent `X-Session-Id` or
    `X-Claude-Code-Session-Id`; requests without an id stay in the global
    counters. The ids are sanitized display labels, never identities."""
    sessions = app["session_stats"].snapshot()
    live: dict[str, dict[str, int]] = {}
    for scheduler in app["schedulers"].values():
        for session_id, entry in scheduler.snapshot()["by_session"].items():
            bucket = live.setdefault(session_id, {"in_flight": 0, "queued": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for session_id, session in sessions.items():
        row = dict(session)
        entry = live.get(session_id, {"in_flight": 0, "queued": 0})
        row["in_flight"] = entry["in_flight"]
        row["queued"] = entry["queued"]
        sessions[session_id] = row
    return sessions


async def handle_index(request: web.Request) -> web.Response:
    app = request.app
    page = render_index(app["config"], app["schedulers"], _counters(app), _uptime(app),
                        _request_origin(request), _global_by_key(app),
                        _global_by_user_agent(app), _global_by_session(app))
    return web.Response(text=page, content_type="text/html", charset="utf-8")


def _stats_payload(app: web.Application) -> dict:
    """Machine-readable twin of the landing page."""
    config: Config = app["config"]
    schedulers: dict[str, BackendScheduler] = app["schedulers"]
    requests = _counters(app)
    for level in config.priorities:
        key = f"accepted_p{level}"
        if key in app["counters"]:
            requests[key] = app["counters"][key]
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
            "by_priority": snap["by_priority"],
            # Per-backend view is LIVE counts only; `accepted` is a lifetime
            # app counter, merged per backend it would double-count a key's
            # accepts across every backend (the global `by_key` owns it).
            "by_key": snap["by_key"],
        })
    return {
        "version": __version__,
        "uptime_seconds": round(_uptime(app), 3),
        "requests": requests,
        "by_priority": _global_by_priority(app),
        "by_key": _global_by_key(app),
        "by_user_agent": _global_by_user_agent(app),
        "sessions": _global_by_session(app),
        "backends": backends,
        "aliases": dict(config.aliases),
    }


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response(_stats_payload(request.app))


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
        priority=request["priority"],
        key_name=request["key_name"],
        user_agent=request["user_agent"],
        client_id=request["client_id"],
        session_id=request["session_id"],
        flow_id=request["flow_id"],
        key_priority=request["key_priority"],
    )
    counters: dict[str, int] = request.app["counters"]
    job.submitted_at = time.monotonic()  # the wall/run/wait clocks start here
    job.disconnected = _disconnected(request)
    job.output_limit = config.output_limit(model, backend)
    _count_accepted(request.app, job, schedulers[backend.name])
    request["accepted"] = True
    scheduler = schedulers[backend.name]
    streamer: Streamer | None = None
    response: web.StreamResponse | None = None
    if client_stream:
        response = web.StreamResponse(status=200, headers=_sse_headers())
        await response.prepare(request)
        streamer = Streamer(response)
    await _run_job(job, scheduler, session, streamer, counters)
    _count_finished(counters, job)
    _record_finished(request.app, job)
    if response is not None:
        if not job.abandoned and not job.failed_sent:
            with contextlib.suppress(ClientGone):
                await streamer.done()
        return response
    return _final_json(job)


# The legacy endpoint's local outcome strings -> session-stats outcomes (its
# outcome never lands on the job, so _record_finished cannot derive it).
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
        priority=request["priority"],
        key_name=request["key_name"],
        user_agent=request["user_agent"],
        client_id=request["client_id"],
        session_id=request["session_id"],
        flow_id=request["flow_id"],
        key_priority=request["key_priority"],
    )
    counters: dict[str, int] = request.app["counters"]
    job.submitted_at = time.monotonic()  # the wall/run/wait clocks start here
    job.disconnected = _disconnected(request)
    job.output_limit = config.output_limit(model, backend)
    _count_accepted(request.app, job, schedulers[backend.name])
    request["accepted"] = True
    scheduler = schedulers[backend.name]
    job.queued_at = job.submitted_at
    job.record_requeue()  # every submit queues: the wait clock starts here
    await scheduler.submit(job)
    await _wait_admitted(job, None)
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
        headers = _upstream_headers(job)
        if not client_stream:
            # The legacy endpoint forwards the client's own `stream` flag, so
            # don't ask a JSON client's upstream for SSE.
            headers["Accept"] = "application/json"
        # The legacy endpoint parses no deltas, so the whole upstream call is
        # this request's generation (run_s); the segment end is accounted in
        # the finally below.
        job.record_generate(time.monotonic())
        async with await _post_upstream(job, session, "/completions", upstream_body, headers) as resp:
            if resp.status == 200:
                outcome = "finished_ok"
            else:
                job.error = (resp.status, "")
            if client_stream:
                response = web.StreamResponse(status=resp.status, headers=_sse_headers())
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
            _read_upstream_answer(job, data)
            return web.Response(status=resp.status, body=data,
                                content_type=resp.content_type or "application/json")

    try:
        if job.abandoned:
            raise ClientGone
        return await _with_heartbeats(job, None, forward())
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
        _record_finished(request.app, job, _LEGACY_OUTCOME[outcome])


def _read_upstream_answer(job: Job, text: bytes) -> None:
    """Keep a non-streaming upstream answer's `usage` and finish reason on the
    job. Best-effort: a body that is not JSON (or has no usage) adds nothing."""
    try:
        payload = json.loads(text)
    except ValueError:
        return
    if not isinstance(payload, dict):
        return
    if isinstance(payload.get("usage"), dict):
        job.accum.usage = payload["usage"]
    for choice in payload.get("choices") or []:
        if isinstance(choice, dict) and choice.get("finish_reason"):
            job.accum.finish_reason = choice["finish_reason"]


# --------------------------------------------------------------------------- app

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
    # Deprecated lane paths (identical to the worst level), one release.
    app.router.add_get("/bg/v1/models", handle_models)
    app.router.add_post("/bg/v1/chat/completions", handle_chat)
    app.router.add_post("/bg/v1/completions", handle_completions)

    async def cleanup(_app: web.Application) -> None:
        await session.close()
        for scheduler in schedulers.values():
            await scheduler.stop()

    app.on_cleanup.append(cleanup)
    return app


__all__ = ["create_app", "CANCEL_STRATA"]
