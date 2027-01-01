"""A client that leaves must not keep a place in the queue or an engine busy."""

from __future__ import annotations

import asyncio

import pytest

from conftest import run

QUEUE_ONLY = dict(cancel="none", resume=False, preempt=False)


async def stats(r) -> dict:
    return await (await r.client.get("/stats", headers=r.headers())).json()


async def leave(r, path: str, body: dict, stream: bool, after: float = 0.15) -> None:
    """Send a request and hang up `after` seconds later."""
    task = asyncio.create_task(r.client.post(path, headers=r.headers(), json={**body, "stream": stream}))
    await asyncio.sleep(after)
    if task.done():
        (await task).close()
    else:
        task.cancel()
    await asyncio.sleep(0.25)  # several heartbeats of the rig (0.05 s)


BODIES = {
    "/v1/chat/completions": {"model": "abyss/m", "messages": [{"role": "user", "content": "x"}]},
    "/v1/completions": {"model": "abyss/m", "prompt": "x"},
}


@pytest.mark.parametrize("path", BODIES)
@pytest.mark.parametrize("stream", (True, False))
def test_running_request_is_stopped(rig, path, stream):
    async def scenario():
        r = rig()
        await r.start(completions=True, **QUEUE_ONLY)
        try:
            await leave(r, path, {**BODIES[path], "x_test_delay": 5}, stream)
            now = await stats(r)
            assert now["backends"][0]["running"] == []
            assert now["requests"]["abandoned_client"] == 1
            assert now["requests"]["finished_ok"] == 0
            assert r.fake.dropped == 1      # the engine saw the connection close
            assert r.fake.cancelled == []   # and no cancel endpoint it does not have
        finally:
            await r.close()
    run(scenario())


@pytest.mark.parametrize("path", BODIES)
@pytest.mark.parametrize("stream", (True, False))
def test_queued_request_gives_up_its_place(rig, path, stream):
    async def scenario():
        r = rig()
        await r.start(completions=True, **QUEUE_ONLY)
        try:
            chat = "/v1/chat/completions"
            first = asyncio.create_task(r.client.post(
                chat, headers=r.headers(), json={**BODIES[chat], "x_test_delay": 1}))
            await asyncio.sleep(0.05)
            await leave(r, path, BODIES[path], stream)
            now = await stats(r)
            assert now["by_priority"]["1"] == {"in_flight": 1, "queued": 0}
            assert now["requests"]["abandoned_client"] == 1
            assert (await first).status == 200
            assert len(r.fake.requests) == 1  # it never reached the engine
            assert (await stats(r))["backends"][0]["running"] == []
        finally:
            await r.close()
    run(scenario())


def test_cancel_endpoint_is_called_where_there_is_one(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            path = "/v1/chat/completions"
            await leave(r, path, {**BODIES[path], "x_test_delay": 5}, stream=False)
            assert r.fake.cancelled == ["job-1"]
            assert (await stats(r))["requests"]["abandoned_client"] == 1
        finally:
            await r.close()
    run(scenario())


def test_slow_response_headers_still_get_heartbeats(rig):
    """An engine that answers only after the prompt read must not leave the client in silence."""
    async def scenario():
        r = rig()
        chat = r.fake._chat

        async def slow(request):
            await asyncio.sleep(0.3)
            return await chat(request)

        r.fake._chat = slow
        await r.start()
        try:
            path = "/v1/chat/completions"
            resp = await r.client.post(path, headers=r.headers(), json={**BODIES[path], "stream": True})
            text = await resp.text()
            assert text.count(": keep-alive") >= 3
            assert text.endswith("data: [DONE]\n\n")
        finally:
            await r.close()
    run(scenario())
