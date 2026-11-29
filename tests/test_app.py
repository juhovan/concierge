from __future__ import annotations

import asyncio
import dataclasses
import json

from conftest import BG_KEY, CHAT_KEY, Rig, run

MESSAGES = [{"role": "user", "content": "hi"}]


def chat_body(**overrides) -> dict:
    body = {"model": "abyss/fake-model", "messages": MESSAGES, "stream": False}
    body.update(overrides)
    return body


def test_health_is_open_and_reports_backends(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.get("/healthz")
            assert response.status == 200
            assert await response.json() == {"status": "ok", "backends": ["abyss"]}
        finally:
            await r.close()

    run(scenario())


def test_auth_rejects_missing_wrong_and_cross_lane_tokens(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body())
            assert response.status == 401
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers={"Authorization": "Bearer nope"})
            assert response.status == 401
            response = await r.client.post("/bg/v1/chat/completions", json=chat_body(),
                                           headers=r.headers(CHAT_KEY))
            assert response.status == 401
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=r.headers(BG_KEY))
            assert response.status == 401
            # Unknown paths are authenticated before the 404.
            response = await r.client.get("/v1/nope")
            assert response.status == 401
            response = await r.client.get("/v1/nope", headers=r.headers())
            assert response.status == 404
        finally:
            await r.close()

    run(scenario())


def test_x_priority_background_selects_the_background_lane(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers={**r.headers(BG_KEY), "X-Priority": "background"})
            assert response.status == 200
            assert (await response.json())["choices"][0]["message"]["content"] == "Q"
        finally:
            await r.close()

    run(scenario())


def test_models_are_merged_prefixed_and_cached(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            data = (await response.json())["data"]
            assert [m["id"] for m in data] == ["abyss/fake-model", "abyss/other-model"]
            assert all(m["owned_by"] == "abyss" and m["object"] == "model" for m in data)

            response = await r.client.get("/bg/v1/models", headers=r.headers(BG_KEY))
            assert response.status == 200
            assert r.fake.models_hits == 1  # second request served from the cache
        finally:
            await r.close()

    run(scenario())


def test_models_serve_stale_on_upstream_failure(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            await r.client.get("/v1/models", headers=r.headers())
            await r.upstream.close()  # discovery fails; the cache still answers
            r.upstream = None
            r.router.app["config"] = dataclasses.replace(r.config, models_cache_seconds=0)
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            assert [m["id"] for m in (await response.json())["data"]] == [
                "abyss/fake-model", "abyss/other-model"]
        finally:
            await r.close()

    run(scenario())


def test_prefix_and_bare_model_routing(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(), headers=r.headers())
            assert response.status == 200
            payload = await response.json()
            assert payload["object"] == "chat.completion"
            assert payload["model"] == "abyss/fake-model"
            assert payload["choices"][0]["message"] == {"role": "assistant", "content": "Q"}
            assert payload["choices"][0]["finish_reason"] == "stop"
            upstream = r.fake.requests[-1]["body"]
            assert upstream["model"] == "fake-model"
            assert upstream["stream"] is True  # always streamed, even for a JSON client

            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="fake-model"), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "fake-model"
        finally:
            await r.close()

    run(scenario())


def test_host_header_reaches_the_upstream(rig):
    async def scenario():
        r = rig()
        await r.start(host_header="vllm.24-7.fi")
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["headers"]["Host"] == "vllm.24-7.fi"
        finally:
            await r.close()

    run(scenario())


def test_streaming_response_has_one_id_model_and_done(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(stream=True), headers=r.headers())
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/event-stream")
            assert response.headers["X-Accel-Buffering"] == "no"
            text = await response.text()
            assert text.endswith("data: [DONE]\n\n")
            events = r.sse_events(text)
            assert [e["choices"][0]["delta"].get("content") for e in events] == [None, "Q", None]
            assert len({e["id"] for e in events}) == 1
            assert all(e["model"] == "abyss/fake-model" for e in events)
        finally:
            await r.close()

    run(scenario())


def test_completions_is_404_when_the_backend_does_not_serve_it(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/completions",
                                           json={"model": "abyss/fake-model", "prompt": "x"},
                                           headers=r.headers())
            assert response.status == 404
            assert (await response.json())["error"]["type"] == "not_found_error"
            assert r.fake.requests == []
        finally:
            await r.close()

    run(scenario())


def test_completions_passthrough_when_the_backend_serves_it(rig):
    async def scenario():
        r = rig()
        await r.start(completions=True)
        try:
            response = await r.client.post("/v1/completions",
                                           json={"model": "abyss/fake-model", "prompt": "x"},
                                           headers=r.headers())
            assert response.status == 200
            assert (await response.json())["choices"][0]["text"] == "done"
            upstream = r.fake.requests[-1]
            assert upstream["body"]["model"] == "fake-model"
            assert upstream["body"].get("stream") is None  # the client's flag is passed through untouched
            assert upstream["headers"]["Accept"] == "application/json"
        finally:
            await r.close()

    run(scenario())


ALIAS_CONFIG = {"aliases": {"architect": "abyss/fake-model", "grunt": "abyss/other-model"}}


def test_alias_resolves_to_target_backend_and_model(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="architect"), headers=r.headers())
            assert response.status == 200
            payload = await response.json()
            # The client keeps its own name; the upstream sees the target model.
            assert payload["model"] == "architect"
            assert payload["choices"][0]["message"] == {"role": "assistant", "content": "Q"}
            assert r.fake.requests[-1]["body"]["model"] == "fake-model"
        finally:
            await r.close()

    run(scenario())


def test_alias_works_on_the_background_lane_and_completions(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(aliases=ALIAS_CONFIG["aliases"]), completions=True)
        try:
            response = await r.client.post("/bg/v1/chat/completions",
                                           json=chat_body(model="grunt"), headers=r.headers(BG_KEY))
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "other-model"
            assert r.fake.requests[-1]["body"]["strata_resume"] is True  # bg lane rules apply
            response = await r.client.post("/v1/completions",
                                           json={"model": "grunt", "prompt": "x"},
                                           headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "other-model"
        finally:
            await r.close()

    run(scenario())


def test_models_advertises_aliases_next_to_raw_ids(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            data = (await response.json())["data"]
            assert [m["id"] for m in data] == ["abyss/fake-model", "abyss/other-model",
                                               "architect", "grunt"]
            alias_items = [m for m in data if m["owned_by"] == "concierge"]
            assert {m["id"] for m in alias_items} == {"architect", "grunt"}
            assert all(m["object"] == "model" for m in data)
        finally:
            await r.close()

    run(scenario())


def test_models_lists_raw_id_and_its_alias_exactly_once(rig):
    async def scenario():
        r = rig()
        # `architect` targets abyss/fake-model: the listing carries the raw id
        # once (owned_by the backend) and the alias once (owned_by concierge),
        # never a second raw-looking copy of the alias target.
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            await r.client.get("/v1/models", headers=r.headers())
            r.router.app["models"]._at = float("-inf")  # force a fresh merge
            response = await r.client.get("/v1/models", headers=r.headers())
            ids = [m["id"] for m in (await response.json())["data"]]
            assert ids.count("abyss/fake-model") == 1
            assert ids.count("architect") == 1
            assert len(ids) == len(set(ids))
        finally:
            await r.close()

    run(scenario())


def test_unknown_alias_is_404_listing_available_names(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="nobody"), headers=r.headers())
            assert response.status == 404
            error = (await response.json())["error"]
            assert error["type"] == "not_found_error"
            assert "architect" in error["message"] and "grunt" in error["message"]
            assert r.fake.requests == []  # rejected before routing

            response = await r.client.post("/v1/completions",
                                           json={"model": "nobody", "prompt": "x"},
                                           headers=r.headers())
            assert response.status == 404
            assert r.fake.requests == []
        finally:
            await r.close()

    run(scenario())


def test_alias_to_a_model_the_backend_does_not_offer_still_routes(rig):
    async def scenario():
        r = rig()
        # `ghost-model` is absent from the fake upstream's /v1/models.
        await r.start(config_overrides={"aliases": {"ghost": "abyss/ghost-model"}})
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="ghost"), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "ghost-model"
        finally:
            await r.close()

    run(scenario())


def test_bare_model_without_aliases_still_reaches_the_default_backend(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="bare-model"), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "bare-model"
        finally:
            await r.close()

    run(scenario())


def test_preemption_cancels_resumes_and_splices_the_background_stream(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            bg_headers = {**r.headers(BG_KEY), "X-Claude-Code-Session-Id": "sess-1"}

            async def background():
                response = await r.client.post(
                    "/bg/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=bg_headers, timeout=15)
                assert response.status == 200
                return await response.text()

            bg_task = asyncio.create_task(background())
            await asyncio.wait_for(r.fake.produced.wait(), 5)

            chat = await r.client.post("/v1/chat/completions",
                                       json=chat_body(stream=True, x_test_mode="quick"),
                                       headers=r.headers(), timeout=15)
            chat_text = await chat.text()
            bg_text = await asyncio.wait_for(bg_task, 15)

            # The chat ran and finished while the background job was parked.
            assert "data: [DONE]" in chat_text
            assert [e["choices"][0]["delta"].get("content") for e in r.sse_events(chat_text)] == [None, "Q", None]

            # The background stream is one continuous response: A (first segment)
            # then B and C (resumed segment), one id, one DONE.
            assert bg_text.count("data: [DONE]") == 1
            events = r.sse_events(bg_text)
            assert [e["choices"][0]["delta"].get("content") for e in events] == [None, "A", "B", "C", None]
            assert len({e["id"] for e in events}) == 1
            assert all(e["model"] == "abyss/fake-model" for e in events)

            # The first background job was cancelled by id.
            assert r.fake.cancelled == ["job-1"]

            # Upstream request order is not guaranteed (separate pooled connections),
            # so identify each request by its shape.
            items = r.fake.requests
            first_bg = next(i for i in items if i["body"].get("x_test_mode") == "stall"
                            and len(i["body"]["messages"]) == 1)
            chat_request = next(i for i in items if i["body"].get("x_test_mode") == "quick")
            resumed_item = next(i for i in items if len(i["body"]["messages"]) == 2)
            assert first_bg["body"]["strata_resume"] is True  # bg: cancelable from the first segment
            assert "strata_resume" not in chat_request["body"]  # the chat, even on a resumable backend
            assert resumed_item["body"]["strata_resume"] is True
            assert resumed_item["body"]["messages"] == MESSAGES + [{"role": "assistant", "content": "A"}]
            assert resumed_item["headers"]["X-Claude-Code-Session-Id"] == "sess-1"
        finally:
            await r.close()

    run(scenario())
