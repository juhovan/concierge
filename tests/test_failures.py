"""What the client and the counters see when the engine or the request is broken."""

from __future__ import annotations

import asyncio

import pytest

from concierge.sse import SSEParser
from conftest import run

CHAT = {"model": "abyss/m", "messages": [{"role": "user", "content": "x"}]}


async def outcomes(r) -> dict:
    requests = (await (await r.client.get("/stats", headers=r.headers())).json())["requests"]
    return {key: requests[key] for key in ("finished_ok", "failed_upstream")}


def test_truncated_answer_is_a_failure(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            body = {**CHAT, "x_test_mode": "truncate"}
            resp = await r.client.post("/v1/chat/completions", headers=r.headers(), json=body)
            assert resp.status == 502
            assert "before it was finished" in (await resp.json())["error"]["message"]
            resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                       json={**body, "stream": True})
            events = r.sse_events(await resp.text())
            assert events[0]["choices"][0]["delta"]["content"] == "half an ans"
            assert events[-1]["error"]["code"] == 502
            assert await outcomes(r) == {"finished_ok": 0, "failed_upstream": 2}
        finally:
            await r.close()
    run(scenario())


def test_last_event_without_a_blank_line_still_counts():
    parser = SSEParser()
    assert parser.feed(b'data: {"a": 1}\n\ndata: [DONE]') == [(None, b'{"a": 1}')]
    assert parser.feed(b"\n\n") == [(None, b"[DONE]")]


@pytest.mark.parametrize("path,body", (
    ("/v1/chat/completions", CHAT), ("/v1/completions", {"model": "abyss/m", "prompt": "x"})))
def test_engine_down_is_a_502_on_both_endpoints(rig, path, body):
    async def scenario():
        r = rig()
        await r.start(completions=True)
        try:
            await r.upstream.close()
            resp = await r.client.post(path, headers=r.headers(), json=body)
            assert resp.status == 502
            assert (await resp.json())["error"]["type"] == "upstream_error"
            assert await outcomes(r) == {"finished_ok": 0, "failed_upstream": 1}
        finally:
            await r.close()
    run(scenario())


@pytest.mark.parametrize("token", (b"caf\xc3\xa9", b"\xff\xfe"))
def test_non_ascii_token_is_a_401(rig, token):
    async def scenario():
        r = rig()
        await r.start()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", r.router.port)
            writer.write(b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + token
                         + b"\r\nConnection: close\r\n\r\n")
            await writer.drain()
            assert (await reader.read()).startswith(b"HTTP/1.1 401 ")
            writer.close()
        finally:
            await r.close()
    run(scenario())
