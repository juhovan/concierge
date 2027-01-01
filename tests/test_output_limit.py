"""`max_output_tokens` and an alias's `max_tokens` limit what a request may ask for."""

from __future__ import annotations

import pytest
from aiohttp import web

from concierge.upstream import _limit_output
from concierge.config import ConfigError, parse_config
from conftest import run

CHAT = {"messages": [{"role": "user", "content": "x"}]}


@pytest.mark.parametrize("asked,sent,was_open", (
    ({}, {"max_tokens": 100}, True),
    ({"max_tokens": None}, {"max_tokens": 100}, True),
    ({"max_tokens": 0}, {"max_tokens": 100}, True),
    ({"max_completion_tokens": -1}, {"max_completion_tokens": 100, "max_tokens": 100}, True),
    ({"max_tokens": 50}, {"max_tokens": 50}, False),
    ({"max_tokens": 5000}, {"max_tokens": 100}, False),
    ({"max_completion_tokens": 5000}, {"max_completion_tokens": 100}, False),
    ({"max_tokens": 50, "max_completion_tokens": -1},
     {"max_tokens": 50, "max_completion_tokens": 100}, False),
    ({"max_tokens": "many"}, {"max_tokens": 100}, True),
))
def test_limit_output(asked, sent, was_open):
    original = dict(asked)
    assert _limit_output(asked, 100) == (sent, was_open)
    assert asked == original
    assert _limit_output(asked, None) == (asked, False)


def test_the_lower_limit_counts():
    config = parse_config({
        "chat_api_key": "k",
        "backends": [{"name": "a", "base_url": "http://a/v1", "max_output_tokens": 1000},
                     {"name": "b", "base_url": "http://b/v1"}],
        "aliases": {"small": {"target": "a/m", "max_tokens": 10},
                    "large": {"target": "a/m", "max_tokens": 9999}, "plain": "b/m"}})
    a, b = config.backends["a"], config.backends["b"]
    assert config.output_limit("small", a) == 10
    assert config.output_limit("large", a) == 1000
    assert config.output_limit("a/m", a) == 1000
    assert config.output_limit("plain", b) is None
    for bad in (0, -5, "many", True):
        with pytest.raises(ConfigError):
            parse_config({"chat_api_key": "k", "backends": [
                {"name": "a", "base_url": "http://a/v1", "max_output_tokens": bad}]})


@pytest.mark.parametrize("path,body", (
    ("/v1/chat/completions", CHAT), ("/v1/completions", {"prompt": "x"})))
def test_limit_reaches_the_engine(rig, path, body):
    async def scenario():
        r = rig()
        await r.start(completions=True, max_output_tokens=100)
        try:
            resp = await r.client.post(path, headers=r.headers(), json={"model": "abyss/m", **body})
            assert resp.status == 200
            assert r.fake.requests[-1]["body"]["max_tokens"] == 100
        finally:
            await r.close()
    run(scenario())


def test_an_engine_that_refuses_the_added_limit_gets_the_request_without_it(rig):
    async def scenario():
        r = rig()
        seen = []
        chat = r.fake._chat

        async def picky(request):
            seen.append((await request.json()).get("max_tokens"))
            if seen[-1] is not None:
                return web.json_response({"error": {"message": "exceeds the context"}}, status=400)
            return await chat(request)

        r.fake._chat = picky
        await r.start(max_output_tokens=100)
        try:
            body = {"model": "abyss/m", **CHAT}
            resp = await r.client.post("/v1/chat/completions", headers=r.headers(), json=body)
            assert resp.status == 200 and seen == [100, None]
            # The client's own limit is its own problem: no second attempt.
            resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                       json={**body, "max_tokens": 50})
            assert resp.status == 400 and seen == [100, None, 50]
        finally:
            await r.close()
    run(scenario())
