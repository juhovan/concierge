"""Shared fixtures: a fake OpenAI-style upstream and concierge wired to it."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from concierge.app import create_app
from concierge.config import Backend, Config

CHAT_KEY = "chat-key"
BG_KEY = "bg-key"


def run(coro):
    """Run one coroutine scenario in its own loop (no pytest-asyncio needed)."""
    return asyncio.run(coro)


class FakeUpstream:
    """Minimal abyss: id-bearing chunks, a cancel endpoint, a stall gate.

    `x_test_mode` in the request body selects the behaviour:
      * `"stall"` — emit one token, then block until cancelled (bg preemption)
      * anything else — emit its tokens immediately
    A request with `strata_resume: true` is the resumed segment and emits the
    continuation tokens only, like a real snapshot resume would.

    `x_test_delay` in the request body sleeps that many seconds before the
    last token (a slow engine, so the run/wait split is measurable — the
    first token still arrives promptly, so the job starts generating).

    `x_test_usage` in the request body makes the fake emit a usage chunk
    before the finish chunk (streaming usage, like an engine with
    `stream_options: {"include_usage": true}`), so token accounting is
    end-to-end testable.
    """

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.cancelled: list[str] = []
        self.jobs: dict[str, asyncio.Event] = {}
        self.produced = asyncio.Event()
        self.gate = asyncio.Event()
        self.models_hits = 0
        self.dropped = 0
        self.basalt_discovery = False
        self._next = 0

    def app(self) -> web.Application:
        # The fake stands in for a real engine: give it the same room the
        # router now allows, so a big body is not rejected one hop later.
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_post("/v1/completions", self._completions)
        app.router.add_post("/v1/strata/cancel", self._cancel)
        return app

    async def _models(self, request: web.Request) -> web.Response:
        self.models_hits += 1
        rows = [
            {"id": "fake-model", "created": 1, "object": "model",
             "max_model_len": 270336},
            # No max_model_len here: the pass-through is optional.
            {"id": "other-model", "created": 2, "object": "model"},
        ]
        if self.models_hits == 1 and self.basalt_discovery:
            rows = [{
                "id": "fake-model", "created": 1, "object": "model",
                "context_length": 1048576,
                "architecture": {"input_modalities": ["text", "image", "video"]},
                "reasoning": {"supported_efforts": ["max", "high", "low", "none"],
                              "default_effort": "high"},
                "basalt": {"gpus": 2, "gpu_ids": [0, 1], "kv": "nvfp4"},
                "future_capability": {"enabled": True, "nested_token": "must-not-leak"},
                "api_key": "must-not-leak",
                "status": {"value": "loaded"},
                "source": "preset",
            }]
        return web.json_response({"object": "list", "data": rows})

    async def _cancel(self, request: web.Request) -> web.Response:
        body = await request.json()
        jid = body.get("id")
        self.cancelled.append(jid)
        event = self.jobs.get(jid)
        if event is not None:
            event.set()
        self.gate.set()
        return web.json_response({"ok": True})

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append({"body": body, "headers": dict(request.headers)})
        if body.get("x_test_mode") == "truncate":
            # The engine dies mid-answer and the stream just ends.
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await self._send(resp, self._chunk("job-cut", body.get("model", ""), content="half an ans"))
            await resp.write_eof()
            return resp
        if body.get("x_test_mode") == "error500":
            # An engine-side failure: the answer never starts, so nothing here
            # is cancelable and no job id exists.
            return web.json_response({"error": {"message": "boom", "type": "server_error"}},
                                     status=500)
        self._next += 1
        jid = f"job-{self._next}"
        cancelled = asyncio.Event()
        self.jobs[jid] = cancelled
        delay = body.get("x_test_delay")
        if not isinstance(delay, (int, float)) or delay <= 0:
            delay = None
        usage = body.get("x_test_usage")
        if not isinstance(usage, dict):
            usage = None
        messages = body.get("messages") or []
        # A resumed segment is the original request plus the partial assistant turn;
        # the first segment of a background job also carries strata_resume (it makes
        # the job cancelable), so key on the appended assistant message, not the flag.
        resume = bool(body.get("strata_resume")) and bool(messages) and messages[-1].get("role") == "assistant"
        mode = body.get("x_test_mode")
        tokens = ["B", "C"] if resume else (["A"] if mode == "stall" else ["Q"])
        model = body.get("model", "")
        # x_test_tool_calls: a list of streamed tool-call deltas, emitted before
        # the finish chunk, so the non-streaming rebuild is testable end to end.
        tool_deltas = body.get("x_test_tool_calls")
        if not isinstance(tool_deltas, list):
            tool_deltas = None

        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        try:
            await self._send(resp, self._chunk(jid, model, role="assistant"))
            for tc in tool_deltas or []:
                await self._send(resp, {"id": jid, "object": "chat.completion.chunk",
                                        "created": 1, "model": model,
                                        "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                                      "finish_reason": None}]})
            for i, token in enumerate(tokens):
                if cancelled.is_set():
                    break
                if delay and i == len(tokens) - 1:
                    await asyncio.sleep(delay)
                await self._send(resp, self._chunk(jid, model, content=token))
                if mode == "stall" and not resume:
                    self.produced.set()
                    await self.gate.wait()
                    if cancelled.is_set():
                        break
            if not cancelled.is_set():
                if usage is not None:
                    # Usage rides its own final chunk, then the finish chunk,
                    # like an engine with stream_options.include_usage.
                    await self._send(resp, {"id": jid, "object": "chat.completion.chunk",
                                            "created": 1, "model": model,
                                            "choices": [], "usage": usage})
                finish = "tool_calls" if tool_deltas else "stop"
                await self._send(resp, self._chunk(jid, model, finish=finish))
                await resp.write(b"data: [DONE]\n\n")
        except (ConnectionError, asyncio.CancelledError):
            self.dropped += 1
        finally:
            try:
                await resp.write_eof()
            except (ConnectionError, RuntimeError):
                pass
        return resp

    async def _completions(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"body": body, "headers": dict(request.headers)})
        delay = body.get("x_test_delay")
        if isinstance(delay, (int, float)) and delay > 0:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                self.dropped += 1  # the router closed the connection
                raise
        answer = {"object": "text_completion",
                  "choices": [{"index": 0, "text": "done", "finish_reason": "stop"}]}
        usage = body.get("usage")
        if isinstance(usage, dict):
            answer["usage"] = usage
        return web.json_response(answer)

    @staticmethod
    async def _send(resp: web.StreamResponse, chunk: dict) -> None:
        await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

    @staticmethod
    def _chunk(jid: str, model: str, role: str | None = None, content: str | None = None,
               finish: str | None = None) -> dict:
        delta = {}
        if role:
            delta["role"] = role
        if content is not None:
            delta["content"] = content
        return {
            "id": jid,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }


class RouterServer(TestServer):
    """Concierge as `web.run_app` serves it. aiohttp's own test server cancels
    the handler when the client disconnects; production does not, so a test
    would pass for a reason that does not exist there."""

    __test__ = False

    async def _make_runner(self, **kwargs) -> web.AppRunner:
        kwargs["handler_cancellation"] = False
        return web.AppRunner(self.app, **kwargs)


def make_backend(base_url: str, **overrides) -> Backend:
    values = dict(
        name="abyss",
        base_url=base_url,
        api_key=None,
        host_header=None,
        limit=1,
        cancel="strata_cancel",
        resume=True,
        completions=False,
        connect_timeout=5,
        read_timeout=10,
        pause_bg_during_chat=True,
        preempt=True,
        heartbeat_seconds=0.05,
    )
    values.update(overrides)
    return Backend(**values)


def make_config(backend: Backend, **overrides) -> Config:
    values = dict(
        listen="127.0.0.1",
        port=0,
        default_backend=backend.name,
        chat_api_key=CHAT_KEY,
        bg_api_key=BG_KEY,
        models_cache_seconds=60,
        backends={backend.name: backend},
        aliases={},
    )
    values.update(overrides)
    return Config(**values)


class Rig:
    """Fake upstream + concierge app + a client, in one running loop."""

    def __init__(self) -> None:
        self.fake = FakeUpstream()
        self.upstream: TestServer | None = None
        self.router: TestServer | None = None
        self.client: TestClient | None = None
        self.config: Config | None = None

    async def start(self, config_overrides: dict | None = None, **backend_overrides) -> None:
        self.upstream = TestServer(self.fake.app())
        await self.upstream.start_server()
        base_url = f"http://127.0.0.1:{self.upstream.port}/v1"
        backend = make_backend(base_url, **backend_overrides)
        self.config = make_config(backend, **(config_overrides or {}))
        self.router = RouterServer(await create_app(self.config))
        await self.router.start_server()
        self.client = TestClient(self.router)

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
        if self.router is not None:
            await self.router.close()
        if self.upstream is not None:
            await self.upstream.close()

    def headers(self, key: str = CHAT_KEY) -> dict:
        return {"Authorization": f"Bearer {key}"}

    def sse_events(self, text: str) -> list[dict]:
        events = []
        for block in text.split("\n\n"):
            block = block.strip()
            if not block or block.startswith(":") or block == "data: [DONE]":
                continue
            if block.startswith("data: "):
                events.append(json.loads(block[6:]))
        return events


@pytest.fixture
def rig():
    yield Rig
