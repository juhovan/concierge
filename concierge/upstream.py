"""One request's way through an engine: queueing, streaming, preemption and resume.

Every chat completion is requested with `stream: true`, even for a
non-streaming client: that is what makes it cancellable and lets concierge
splice a resumed answer into one stream."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Coroutine

import aiohttp
from aiohttp import ClientSession, ClientTimeout, web

from .errors import error_body
from .scheduler import BackendScheduler, Job
from .sse import ClientGone, SSEParser, Streamer, has_output, role_only

log = logging.getLogger("concierge")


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


def auth_headers(backend) -> dict:
    headers = {"Content-Type": "application/json"}
    if backend.host_header:
        # A backend behind DNS-rebinding protection (Strata with no key) only
        # answers the Host names its nginx sites use.
        headers["Host"] = backend.host_header
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    return headers


def upstream_headers(job: Job) -> dict:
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


def sse_headers() -> dict:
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


async def post_upstream(job: Job, session: ClientSession, suffix: str, body: dict,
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
            headers=auth_headers(backend),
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


async def wait_admitted(job: Job, streamer: Streamer | None) -> None:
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


async def with_heartbeats(job: Job, streamer: Streamer | None, work: Coroutine):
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
    # path: every job below the best exposed level can be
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
        post = post_upstream(job, session, "/chat/completions", body, upstream_headers(job))
        # An engine may send its headers only after it has read the prompt.
        async with await with_heartbeats(job, streamer, post) as resp:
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


async def run_job(job: Job, scheduler: BackendScheduler, session: ClientSession,
                   streamer: Streamer | None, counters: dict[str, int]) -> None:
    resuming = False
    while True:
        job.resuming = resuming
        job.queued_at = time.monotonic()  # every submit queues: the wait clock starts here
        job.record_requeue()
        await scheduler.submit(job)
        await wait_admitted(job, streamer)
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


def final_json(job: Job) -> web.Response:
    if job.error is not None:
        status, message = job.error
        return web.json_response(error_body(str(message), "upstream_error", status), status=status)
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


def read_upstream_answer(job: Job, text: bytes) -> None:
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
