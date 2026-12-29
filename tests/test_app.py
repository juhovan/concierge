from __future__ import annotations

import asyncio
import dataclasses
import html
import json
import shlex
import aiohttp

from conftest import BG_KEY, CHAT_KEY, Rig, run

from concierge.app import _discovery_metadata
from concierge.config import parse_config

MESSAGES = [{"role": "user", "content": "hi"}]


def raw_yaml(**overrides) -> dict:
    """Minimal parse_config input with one abyss backend."""
    values = {
        "chat_api_key": "chat",
        "backends": [{"name": "abyss", "base_url": "http://abyss:8082/v1"}],
    }
    values.update(overrides)
    return values


def chat_body(**overrides) -> dict:
    body = {"model": "abyss/fake-model", "messages": MESSAGES, "stream": False}
    body.update(overrides)
    return body


async def counters_of(r) -> dict:
    response = await r.client.get("/stats", headers=r.headers())
    return (await response.json())["requests"]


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
            # The engine's real context window survives the rebuild.
            by_id = {m["id"]: m for m in data}
            assert by_id["abyss/fake-model"]["max_model_len"] == 270336
            assert "max_model_len" not in by_id["abyss/other-model"]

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


def test_non_streaming_reply_carries_tool_calls(rig):
    # concierge always streams upstream and rebuilds a non-streaming reply from
    # the deltas; the tool call the model made must survive that rebuild, or the
    # client sees finish_reason "tool_calls" with no tool call (the bug).
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(x_test_tool_calls=[
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": ""}},
                    {"index": 0, "function": {"arguments": "{\"city\": \"Helsinki\"}"}},
                ]),
                headers=r.headers())
            assert response.status == 200
            data = await response.json()
            choice = data["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            assert choice["message"]["tool_calls"] == [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather",
                              "arguments": "{\"city\": \"Helsinki\"}"}}]
        finally:
            await r.close()

    run(scenario())


def test_body_above_the_old_1mib_default_is_accepted_under_the_configured_cap(rig):
    """A ~1.2 MiB transcript would have hit aiohttp's built-in 1 MiB
    `client_max_size` (413 "Maximum request body size 1048576 exceeded.")
    before this fix; with `max_request_body_mb` in play it is accepted."""
    async def scenario():
        r = rig()
        await r.start(config_overrides={"max_request_body_mb": 16})
        try:
            body = chat_body(messages=[{"role": "user",
                                        "content": "x" * (1200 * 1024)}])
            response = await r.client.post("/v1/chat/completions", json=body,
                                           headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["messages"][0]["content"] == "x" * (1200 * 1024)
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


def test_alias_advertises_its_configured_context(rig):
    async def scenario():
        r = rig()
        # Full YAML form through the parser: the mapping carries the context,
        # the string form stays context-free.
        parsed = parse_config(raw_yaml(aliases={
            "architect": {"target": "abyss/fake-model", "context": 270336},
            "grunt": "abyss/other-model",
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_context": parsed.alias_context})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["architect"]["owned_by"] == "concierge"
            assert by_id["architect"]["max_model_len"] == 270336
            assert "max_model_len" not in by_id["grunt"]
            # The mapping form routes exactly like the string form.
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="architect"), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "fake-model"
        finally:
            await r.close()

    run(scenario())



def test_alias_advertises_the_target_engine_context(rig):
    async def scenario():
        r = rig()
        # `architect` targets abyss/fake-model: the engine row for that id
        # carries max_model_len, so the alias row advertises it without any
        # explicit context. `grunt` targets other-model, whose row does not:
        # no max_model_len is emitted for it.
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["architect"]["max_model_len"] == 270336
            assert "max_model_len" not in by_id["grunt"]
        finally:
            await r.close()

    run(scenario())


def test_alias_explicit_context_wins_over_the_target_engine_context(rig):
    async def scenario():
        r = rig()
        parsed = parse_config(raw_yaml(aliases={
            "architect": {"target": "abyss/fake-model", "context": 4096},
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_context": parsed.alias_context})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["architect"]["max_model_len"] == 4096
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


def test_discovery_metadata_filters_secrets_and_preserves_operational_metadata():
    model = _discovery_metadata({
        "id": "m",
        "config": {"hidden": 1},
        "apiKey": "SECRET",
        "accessToken": "SECRET2",
        "clientSecret": "SECRET3",
        "pricing": {"prompt": 1, "completion": 2, "api_key": "SECRET"},
        "basalt": {"gpus": 2, "gpu_ids": [0, 1], "kv": "nvfp4"},
        "future": {"visible": True, "config": {"hidden": 2}},
    })
    assert model["pricing"] == {"prompt": 1, "completion": 2}
    assert model["metadata"] == {
        "basalt": {"gpus": 2, "gpu_ids": [0, 1], "kv": "nvfp4"},
        "future": {"visible": True},
    }


def test_discovery_metadata_filters_compound_credentials_and_nested_lists():
    model = _discovery_metadata({
        "id": "m",
        "apikey": "SECRET",
        "APIKey": "SECRET2",
        "accesstoken": "SECRET3",
        "clientsecret": "SECRET4",
        "privatekey": "SECRET5",
        "authorizationHeader": "SECRET6",
        "X-Authorization": "SECRET7",
        "passwordHash": "SECRET8",
        "credentialHeader": "SECRET9",
        "secretName": "SECRET10",
        "keyName": "SECRET11",
        "passwordhash": "SECRET12",
        "authorizationheader": "SECRET13",
        "credentialheader": "SECRET14",
        "privatekeyid": "SECRET15",
        "clientsecretvalue": "SECRET16",
        "mypassword": "SECRET17",
        "xauthorization": "SECRET18",
        "authorizationcode": "SECRET19",
        "authkey": "SECRET20",
        "signingkey": "SECRET21",
        "encryptionkey": "SECRET22",
        "masterkey": "SECRET23",
        "sessionkey": "SECRET24",
        "sharedkey": "SECRET25",
        "monkey": "harmless",
        "keyboard": "harmless",
        "architecture": {"input_modalities": [{"api_key": "SECRET"}, "text"]},
        "reasoning": {"supported_efforts": [{"clientSecret": "SECRET"}, "high"]},
    })
    assert model["input_modalities"] == ["text"]
    assert model["supported_reasoning_levels"] == ["high"]
    assert model["metadata"] == {"monkey": "harmless", "keyboard": "harmless"}


def test_discovery_metadata_null_context_uses_meta_fallback():
    model = _discovery_metadata({"id": "m", "max_model_len": None,
                                 "meta": {"n_ctx": 4096, "config": {"hidden": 1}}})
    assert model["max_model_len"] == 4096
    assert "metadata" not in model


def test_discovery_normalizes_capabilities_and_aliases_inherit_them(rig):
    async def scenario():
        r = rig()
        r.fake.basalt_discovery = True
        parsed = parse_config(raw_yaml(
            aliases={"thinker": {"target": "abyss/fake-model"},
                     "plain": {"target": "abyss/fake-model", "reasoning": False,
                               "input_modalities": ["text"]}},
        ))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_context": parsed.alias_context,
                                        "alias_reasoning": parsed.alias_reasoning})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            raw = by_id["abyss/fake-model"]
            assert raw["input_modalities"] == ["text", "image", "video"]
            assert raw["reasoning"] is True
            assert raw["supported_reasoning_levels"] == ["none", "max", "high", "low"]
            assert raw["default_reasoning_level"] == "high"
            assert raw["max_model_len"] == 1048576
            assert raw["metadata"]["future_capability"] == {"enabled": True}
            assert raw["metadata"]["status"] == {"value": "loaded"}
            assert raw["metadata"]["source"] == "preset"
            assert "basalt" not in raw and "api_key" not in raw
            assert "architecture" not in raw and "reasoning" not in raw["metadata"]
            assert "nested_token" not in raw["metadata"]["future_capability"]
            inherited = by_id["thinker"]
            assert inherited["input_modalities"] == raw["input_modalities"]
            assert inherited["supported_reasoning_levels"] == raw["supported_reasoning_levels"]
            assert inherited["max_model_len"] == raw["max_model_len"]
            overridden = by_id["plain"]
            assert overridden["reasoning"] is False
            assert overridden["input_modalities"] == ["text"]
            assert "supported_reasoning_levels" not in overridden
            assert "default_reasoning_level" not in overridden
        finally:
            await r.close()

    run(scenario())


def test_alias_advertises_reasoning_capabilities(rig):
    async def scenario():
        r = rig()
        # Full YAML form through the parser: the mapping carries the
        # capability keys, the string form stays bare.
        parsed = parse_config(raw_yaml(aliases={
            "thinker": {"target": "abyss/fake-model", "reasoning": True,
                        "levels": ["low", "high", "xhigh"], "accepts_none": True},
            "grunt": "abyss/other-model",
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_reasoning": parsed.alias_reasoning})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            assert response.status == 200
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["thinker"]["reasoning"] is True
            assert by_id["thinker"]["supported_reasoning_levels"] == [
                "none", "low", "high", "xhigh"]
            assert "supported_reasoning_levels" not in by_id["grunt"]
            assert "reasoning" not in by_id["grunt"]
            # Raw backend rows keep passing through bare.
            assert "reasoning" not in by_id["abyss/fake-model"]
            # The capability metadata does not affect routing.
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(model="thinker"), headers=r.headers())
            assert response.status == 200
            assert r.fake.requests[-1]["body"]["model"] == "fake-model"
        finally:
            await r.close()

    run(scenario())


def test_alias_advertises_the_extended_capability_keys(rig):
    async def scenario():
        r = rig()
        parsed = parse_config(raw_yaml(aliases={
            "thinker": {"target": "abyss/fake-model", "reasoning": True,
                        "levels": ["low", "high"], "default_level": "high",
                        "reasoning_required": True,
                        "input_modalities": ["text", "image"],
                        "pricing": {"input": 0.000003, "output": 0.000015},
                        "max_tokens": 4096},
            "grunt": "abyss/other-model",
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_reasoning": parsed.alias_reasoning})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            row = by_id["thinker"]
            assert row["reasoning"] is True
            assert row["supported_reasoning_levels"] == ["low", "high"]
            assert row["default_reasoning_level"] == "high"
            assert row["reasoning_required"] is True
            assert row["input_modalities"] == ["text", "image"]
            assert row["pricing"] == {"prompt": 0.000003, "completion": 0.000015}
            assert row["max_tokens"] == 4096
            # The string alias stays bare, and every extended key is absent.
            for key in ("reasoning", "supported_reasoning_levels",
                        "default_reasoning_level", "reasoning_required",
                        "input_modalities", "pricing", "max_tokens"):
                assert key not in by_id["grunt"]
        finally:
            await r.close()

    run(scenario())


def test_alias_reasoning_false_advertises_the_negative_flag(rig):
    async def scenario():
        r = rig()
        parsed = parse_config(raw_yaml(aliases={
            "dumb": {"target": "abyss/fake-model", "reasoning": False},
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_reasoning": parsed.alias_reasoning})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["dumb"]["reasoning"] is False
            assert "supported_reasoning_levels" not in by_id["dumb"]
        finally:
            await r.close()

    run(scenario())


def test_alias_reasoning_only_flag_advertises_no_ladder(rig):
    async def scenario():
        r = rig()
        parsed = parse_config(raw_yaml(aliases={
            "thinker": {"target": "abyss/fake-model", "reasoning": True},
        }))
        await r.start(config_overrides={"aliases": parsed.aliases,
                                        "alias_reasoning": parsed.alias_reasoning})
        try:
            response = await r.client.get("/v1/models", headers=r.headers())
            by_id = {m["id"]: m for m in (await response.json())["data"]}
            assert by_id["thinker"]["reasoning"] is True
            assert "supported_reasoning_levels" not in by_id["thinker"]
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


def test_landing_page_lists_endpoints_aliases_and_backends(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides={"aliases": ALIAS_CONFIG["aliases"],
                                         "priorities": (2, 4)})
        try:
            response = await r.client.get("/", headers=r.headers())
            assert response.status == 200
            assert response.content_type == "text/html"
            page = await response.text()
            for path in ("/v1/models", "/v1/chat/completions", "/v1/completions",
                         "/p2/v1/chat/completions", "/p4/v1",
                         "/healthz", "/stats"):
                assert path in page
            # The level paths render in the note; unexposed levels render
            # nowhere — no /p1/, /p3/, /p5/ anywhere on the page.
            for level in (2, 4):
                assert f"/p{level}/…" in page
            for unexposed in ("/p1/", "/p3/", "/p5/"):
                assert unexposed not in page
            assert "architect" in page and "grunt" in page
            assert "abyss" in page
        finally:
            await r.close()

    run(scenario())


def directions_block(page: str) -> str:
    """The text of the `Use from an agent` block, unescaped — what the copy
    button puts on the clipboard."""
    marker = '<code id="agent-dirs">'
    start = page.index(marker) + len(marker)
    return html.unescape(page[start:page.index("</code></pre>", start)])


def test_landing_page_carries_a_paste_ready_agent_directions_block(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/", headers=r.headers())
            page = await response.text()
            assert "<h2>Use from an agent</h2>" in page
            # An agent should hit it first: after the endpoint table, before
            # the alias table.
            assert (page.index("/v1/chat/completions</code>")
                    < page.index("<h2>Use from an agent</h2>")
                    < page.index("<h2>Model aliases</h2>"))
            origin = str(r.client.make_url("/").origin())
            block = directions_block(page)
            for line in (f"{origin}/v1", "$LLM_TOKEN", "X-Priority", "p<level>"):
                assert line in block, line
            # Every configured alias, as an aligned `name -> target` line.
            width = max(len(name) for name in ALIAS_CONFIG["aliases"])
            for name, target in ALIAS_CONFIG["aliases"].items():
                assert f"#   {name:<{width}} -> {target}" in block, name
            # Abyss is cancel-capable and preemptable, so the block may say so.
            assert "preempts running worse-priority work" in block
            assert "abyss" in block
            # Progressive enhancement: a copy button, and a <pre> that stands
            # on its own.
            assert 'id="copy-dirs"' in page
            assert 'navigator.clipboard.writeText' in page
        finally:
            await r.close()

    run(scenario())


def test_directions_block_escapes_a_hostile_alias(rig):
    async def scenario():
        r = rig()
        hostile = "<img src=x onerror=alert(1)>"
        await r.start(config_overrides={"aliases": {hostile: f"abyss/{hostile}"}})
        try:
            response = await r.client.get("/", headers=r.headers())
            page = await response.text()
            assert "<img src=x" not in page  # raw anywhere, in or out of the block
            block = directions_block(page)
            assert f"{hostile} -> abyss/{hostile}" in block  # readable as text
            assert f"&lt;img src=x onerror=alert(1)&gt;" in page
            assert "<script>alert(1)</script>" not in page
        finally:
            await r.close()

    run(scenario())


def test_directions_block_survives_a_quote_and_newline_in_an_alias(rig):
    async def scenario():
        r = rig()
        hostile = 'a"b\nINJECTED'
        await r.start(config_overrides={"aliases": {hostile: "abyss/m1"}})
        try:
            response = await r.client.get("/", headers=r.headers())
            block = directions_block(await response.text())
            # One line per entry: the alias newline cannot inject a bare line,
            # and its quote cannot break the curl -d payload.
            assert all(line.startswith("#") for line in block.splitlines())
            payload_lines = [line for line in block.splitlines() if " -d " in line]
            assert len(payload_lines) == 1
            body = json.loads(shlex.split(payload_lines[0].split(" -d ", 1)[1])[0])
            assert body["model"] == hostile
            assert body["messages"] == [{"role": "user", "content": "hi"}]
        finally:
            await r.close()

    run(scenario())


def test_directions_block_documents_raw_ids_when_no_alias_is_configured(rig):
    async def scenario():
        r = rig()
        await r.start()  # conftest default: aliases = {}
        try:
            response = await r.client.get("/", headers=r.headers())
            page = await response.text()
            block = directions_block(page)
            assert "no aliases configured" in block
            assert "<backend>/<model>" in block
            assert "routes to abyss" in block  # the default backend, by name
            assert "abyss/<model>" in block  # the curl example is usable too
        finally:
            await r.close()

    run(scenario())


def test_no_configured_key_appears_on_the_landing_page(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/", headers=r.headers())
            page = await response.text()
            for key in (CHAT_KEY, BG_KEY):
                assert key not in page
            assert "$LLM_TOKEN" in directions_block(page)  # placeholder only
        finally:
            await r.close()

    run(scenario())


def test_directions_block_urls_follow_the_request_origin(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/", headers=r.headers())
            block = directions_block(await response.text())
            origin = str(r.client.make_url("/").origin())
            assert origin.startswith("http://127.0.0.1:")
            assert origin in block
            # No deployed hostname baked into the source of the page.
            assert "llm.24-7.fi" not in block

            # Behind the TLS proxy the Host header carries the public name and
            # X-Forwarded-Proto the public scheme; both must show up.
            response = await r.client.get("/", headers={
                **r.headers(), "Host": "llm.24-7.fi", "X-Forwarded-Proto": "https"})
            block = directions_block(await response.text())
            assert "https://llm.24-7.fi/v1" in block
            assert "https://llm.24-7.fi/p<level>/v1" in block
            assert origin not in block
        finally:
            await r.close()

    run(scenario())


def test_landing_page_and_stats_require_the_bearer_token(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            for path in ("/", "/stats"):
                response = await r.client.get(path)
                assert response.status == 401
                response = await r.client.get(path, headers={"Authorization": "Bearer nope"})
                assert response.status == 401
                response = await r.client.get(path, headers=r.headers())
                assert response.status == 200
        finally:
            await r.close()

    run(scenario())


EXPECTED_BACKEND_KEYS = {"name", "base_url", "limit", "cancel", "resume", "preempt",
                         "pause_bg_during_chat", "completions", "running", "queues",
                         "by_priority", "by_key", "bg_paused"}
EXPECTED_REQUEST_KEYS = {"accepted_chat", "accepted_bg", "finished_ok", "failed_upstream",
                         "abandoned_client", "preemptions", "resumptions",
                         "accepted_p1", "accepted_p2", "accepted_p3", "accepted_p4",
                         "accepted_p5"}
EXPECTED_BY_PRIORITY = {str(level): {"in_flight", "queued"} for level in (1, 2, 3, 4, 5)}


def test_stats_shape_matches_the_landing_page_contract(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(ALIAS_CONFIG))
        try:
            response = await r.client.get("/stats", headers=r.headers())
            assert response.status == 200
            stats = await response.json()
            assert set(stats) == {"version", "uptime_seconds", "requests", "by_priority",
                                 "by_key", "by_user_agent", "sessions", "backends",
                                 "aliases"}
            assert stats["sessions"] == {}  # no session-attributed traffic yet
            assert stats["version"]
            assert stats["uptime_seconds"] >= 0
            assert set(stats["requests"]) == EXPECTED_REQUEST_KEYS
            assert all(isinstance(v, int) for v in stats["requests"].values())
            assert stats["aliases"] == ALIAS_CONFIG["aliases"]
            assert len(stats["backends"]) == 1
            backend = stats["backends"][0]
            assert set(backend) == EXPECTED_BACKEND_KEYS
            assert backend["name"] == "abyss" and backend["limit"] == 1
            assert backend["cancel"] == "strata_cancel"
            assert backend["running"] == []
            assert backend["queues"] == {"resume": 0}
            assert (set(backend["by_priority"]) == set(EXPECTED_BY_PRIORITY)
                    and all(set(v) == EXPECTED_BY_PRIORITY[k]
                            for k, v in backend["by_priority"].items()))
            assert all(set(v) == {"in_flight", "queued"} for v in backend["by_key"].values())
        finally:
            await r.close()

    run(scenario())


def test_stats_counters_move_with_requests(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            async def counters():
                response = await r.client.get("/stats", headers=r.headers())
                return (await response.json())["requests"]

            before = await counters()
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=r.headers())
            assert response.status == 200
            after = await counters()
            assert after["accepted_chat"] == before["accepted_chat"] + 1
            assert after["finished_ok"] == before["finished_ok"] + 1
            assert after["accepted_bg"] == before["accepted_bg"]
            assert after["preemptions"] == before["preemptions"]
        finally:
            await r.close()

    run(scenario())


def test_preempted_background_job_counts_one_preemption(rig):
    """Same fixture as the preempt/resume seam test: counters move exactly once."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            async def counters():
                response = await r.client.get("/stats", headers=r.headers())
                return (await response.json())["requests"]

            bg_headers = {**r.headers(BG_KEY), "X-Claude-Code-Session-Id": "sess-1"}

            async def background():
                response = await r.client.post(
                    "/bg/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=bg_headers, timeout=15)
                return await response.text()

            bg_task = asyncio.create_task(background())
            await asyncio.wait_for(r.fake.produced.wait(), 5)

            chat = await r.client.post("/v1/chat/completions",
                                       json=chat_body(), headers=r.headers(), timeout=15)
            assert chat.status == 200
            await asyncio.wait_for(bg_task, 15)

            stats = await counters()
            assert stats["preemptions"] == 1
            assert stats["resumptions"] == 1
            assert stats["accepted_chat"] == 1
            assert stats["accepted_bg"] == 1
            assert stats["finished_ok"] == 2  # the chat and the spliced background job
            assert stats["failed_upstream"] == 0
            assert stats["abandoned_client"] == 0
        finally:
            await r.close()

    run(scenario())


def test_snapshot_reports_queue_depth_while_the_upstream_is_busy(rig):
    """A stalled background job holds the only slot; a queued chat stays parked.

    `preempt=False` keeps the preempt/resume dance out of the way so the queue
    depth is stable while the fake upstream blocks on its gate.
    """
    async def scenario():
        r = rig()
        await r.start(preempt=False)
        try:
            bg_headers = {**r.headers(BG_KEY), "X-Claude-Code-Session-Id": "sess-1"}

            async def background():
                response = await r.client.post(
                    "/bg/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=bg_headers, timeout=15)
                return await response.text()

            bg_task = asyncio.create_task(background())
            await asyncio.wait_for(r.fake.produced.wait(), 5)

            scheduler = r.router.app["schedulers"]["abyss"]
            # `produced` means the fake wrote token A; concierge flips `started`
            # only after it reads that chunk, so wait for the scheduler to see it.
            while not scheduler.snapshot()["running"][0]["started"]:
                await asyncio.sleep(0.01)
            snap = scheduler.snapshot()
            assert len(snap["running"]) == 1
            assert snap["running"][0]["lane"] == "bg"
            assert snap["running"][0]["priority"] == 5
            assert snap["running"][0]["model"] == "abyss/fake-model"
            assert snap["running"][0]["started"] is True
            assert snap["queues"] == {"resume": 0}
            assert snap["by_priority"]["5"] == {"in_flight": 1, "queued": 0}

            chat_task = asyncio.create_task(
                r.client.post("/v1/chat/completions", json=chat_body(),
                              headers=r.headers(), timeout=15))
            while scheduler.snapshot()["by_priority"]["1"]["queued"] != 1:
                await asyncio.sleep(0.01)
            snap = scheduler.snapshot()
            assert snap["by_priority"] == {"1": {"in_flight": 0, "queued": 1},
                                           "5": {"in_flight": 1, "queued": 0},
                                           **{str(level): {"in_flight": 0, "queued": 0}
                                              for level in (2, 3, 4)}}
            assert len(snap["running"]) == 1

            r.fake.gate.set()  # the stalled job runs to its end, then the chat runs
            response = await asyncio.wait_for(chat_task, 15)
            assert response.status == 200
            await asyncio.wait_for(bg_task, 15)
            snap = scheduler.snapshot()
            assert snap["running"] == []
            assert snap["queues"] == {"resume": 0}
            assert snap["by_priority"]["1"] == {"in_flight": 0, "queued": 0}
        finally:
            await r.close()

    run(scenario())


def test_upstream_error_finishes_as_failed_upstream(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions",
                                           json=chat_body(x_test_mode="error500"),
                                           headers=r.headers())
            assert response.status == 500
            error = (await response.json())["error"]
            assert error["message"] == "boom"
            assert error["type"] == "upstream_error"

            stats = await counters_of(r)
            assert stats["failed_upstream"] == 1
            assert stats["finished_ok"] == 0
            assert stats["abandoned_client"] == 0
        finally:
            await r.close()

    run(scenario())


def test_client_disconnect_midstream_finishes_as_abandoned(rig):
    """The stall mode blocks the upstream after one chunk; the client session
    is closed outright, and the app notices through a failed keep-alive write
    (ClientGone -> job.abandoned) within heartbeat_seconds.

    Seam in the test, not the app: aiohttp's TestServer forces
    handler_cancellation=True, which cancels the handler coroutine the moment
    the connection dies — the notice path production never takes (web.run_app
    defaults it to False). Flipping the runner back to the production default
    exercises the real ClientGone path.
    """
    async def scenario():
        r = rig()
        await r.start()
        r.router.runner.server.handler_cancellation = False
        try:
            async with aiohttp.ClientSession() as sess:
                response = await sess.post(r.client.make_url("/v1/chat/completions"),
                                           json=chat_body(stream=True, x_test_mode="stall"),
                                           headers=r.headers(), timeout=aiohttp.ClientTimeout(total=15))
                assert response.status == 200
                first = await response.content.readuntil(b"\n\n")
                assert first.startswith(b"data: ")
            # The with-block closed the session: the connection is gone.

            loop = asyncio.get_running_loop()
            deadline = loop.time() + 10
            while True:
                stats = await counters_of(r)
                if stats["abandoned_client"] == 1:
                    break
                if loop.time() > deadline:
                    raise AssertionError("abandoned_client never moved")
                await asyncio.sleep(0.02)
            assert stats["accepted_chat"] == 1
            assert stats["finished_ok"] == 0
            assert stats["failed_upstream"] == 0
        finally:
            await r.close()

    run(scenario())


THREE_SLOTS = dict(limit=3, cancel="none", resume=False, preempt=False)


async def stats_backends_of(r) -> dict:
    response = await r.client.get("/stats", headers=r.headers())
    return (await response.json())["backends"][0]


def stall_chat_task(r) -> "asyncio.Task":
    """A chat the fake upstream holds open after one token (gate keeps it there)."""
    return asyncio.create_task(
        r.client.post("/v1/chat/completions",
                      json=chat_body(stream=True, x_test_mode="stall"),
                      headers=r.headers(), timeout=15))


def bg_task(r, **overrides):
    return asyncio.create_task(
        r.client.post("/bg/v1/chat/completions", json=chat_body(**overrides),
                      headers=r.headers(BG_KEY), timeout=15))


def test_background_submissions_wait_while_a_chat_holds_a_two_slot_backend(rig):
    """pause_bg_during_chat on (the default): a free slot does not mean a bg slot."""
    async def scenario():
        r = rig()
        await r.start(**THREE_SLOTS)
        try:
            chat_task = stall_chat_task(r)
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            first, second = bg_task(r, messages=[{"role": "user", "content": "x" * 1000}]), \
                bg_task(r, messages=[{"role": "user", "content": "x" * 1000}])

            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5
            while len(r.fake.requests) != 1:
                if loop.time() > deadline:
                    raise AssertionError(f"bg reached the upstream: {r.fake.requests}")
                await asyncio.sleep(0.01)
            # Give the scheduler every chance to admit them anyway.
            await asyncio.sleep(0.2)
            assert len(r.fake.requests) == 1, "a new bg job was admitted beside the chat"
            assert not first.done() and not second.done()

            stats = await stats_backends_of(r)
            assert stats["pause_bg_during_chat"] is True
            assert stats["bg_paused"] is True
            assert stats["queues"] == {"resume": 0}
            assert stats["by_priority"]["1"]["in_flight"] == 1
            assert stats["by_priority"]["5"]["queued"] == 2
            assert [j["priority"] for j in stats["running"]] == [1]
            assert [j["lane"] for j in stats["running"]] == ["chat"]

            r.fake.gate.set()  # the chat ends; only now may the bg queue drain
            assert (await asyncio.wait_for(chat_task, 15)).status == 200
            assert (await asyncio.wait_for(first, 15)).status == 200
            assert (await asyncio.wait_for(second, 15)).status == 200
            assert len(r.fake.requests) == 3
            assert (await stats_backends_of(r))["bg_paused"] is False
        finally:
            await r.close()

    run(scenario())


def test_short_background_runs_beside_running_chat_by_default(rig):
    async def scenario():
        r = rig()
        await r.start(**THREE_SLOTS)
        try:
            chat_task = stall_chat_task(r)
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            background = bg_task(r, messages=[{"role": "user", "content": "short"}])
            assert (await asyncio.wait_for(background, 5)).status == 200
            running = r.router.app["schedulers"]["abyss"].snapshot()["running"]
            assert [job["priority"] for job in running] == [1]
            assert len(r.fake.requests) == 2
            r.fake.gate.set()
            assert (await asyncio.wait_for(chat_task, 15)).status == 200
        finally:
            await r.close()

    run(scenario())


def test_pause_bg_during_chat_false_runs_background_alongside_the_chat(rig):
    """The flag off bypasses the wait; p5 jobs run sequentially beside the chat."""
    async def scenario():
        r = rig()
        await r.start(pause_bg_during_chat=False, **THREE_SLOTS)
        try:
            chat_task = stall_chat_task(r)
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            first, second = bg_task(r), bg_task(r)

            # Each p5 may use the single lower-priority place in turn while
            # p1 remains running; they need not run concurrently with each other.
            assert (await asyncio.wait_for(first, 15)).status == 200
            assert (await asyncio.wait_for(second, 15)).status == 200
            running = r.router.app["schedulers"]["abyss"].snapshot()["running"]
            assert [j["lane"] for j in running] == ["chat"]
            assert len(r.fake.requests) == 3

            stats = await stats_backends_of(r)
            assert stats["pause_bg_during_chat"] is False
            assert stats["bg_paused"] is False
            assert stats["queues"] == {"resume": 0}
            assert stats["by_priority"] == {
                "1": {"in_flight": 1, "queued": 0},
                **{str(level): {"in_flight": 0, "queued": 0} for level in (2, 3, 4, 5)}}

            r.fake.gate.set()
            assert (await asyncio.wait_for(chat_task, 15)).status == 200
        finally:
            await r.close()

    run(scenario())


def test_a_queued_background_job_starts_on_the_release_that_frees_the_chat(rig):
    """The wake is the scheduler's condition, not a poll tick: no sleep needed."""
    async def scenario():
        r = rig()
        # A long heartbeat so no timer of ours can be blamed for the wake:
        # `_loop` parks on `_cond.wait()`, so an admission that lands
        # immediately can only come from the release notification.
        await r.start(heartbeat_seconds=60.0, **THREE_SLOTS)
        try:
            chat_task = stall_chat_task(r)
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            job = bg_task(r, messages=[{"role": "user", "content": "x" * 1000}])
            scheduler = r.router.app["schedulers"]["abyss"]
            while scheduler.snapshot()["by_priority"]["5"]["queued"] != 1:
                await asyncio.sleep(0.01)
            assert scheduler.snapshot()["bg_paused"] is True

            loop = asyncio.get_running_loop()
            started = loop.time()
            r.fake.gate.set()
            response = await asyncio.wait_for(job, 5)
            assert response.status == 200
            assert loop.time() - started < 5.0  # far below the 60 s heartbeat
            await chat_task
        finally:
            await r.close()

    run(scenario())


def test_single_slot_backend_serialises_a_new_background_job_behind_the_chat(rig):
    """limit 1 with preemption available: the gate is a no-op, never a deadlock."""
    async def scenario():
        r = rig()  # the standard single-slot strata_cancel/preempt fake
        await r.start()
        try:
            chat_task = stall_chat_task(r)
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            job = bg_task(r, messages=[{"role": "user", "content": "x" * 1000}])
            scheduler = r.router.app["schedulers"]["abyss"]
            while scheduler.snapshot()["by_priority"]["5"]["queued"] != 1:
                await asyncio.sleep(0.01)
            assert scheduler.snapshot()["bg_paused"] is True
            assert len(scheduler.snapshot()["running"]) == 1

            r.fake.gate.set()
            assert (await asyncio.wait_for(chat_task, 15)).status == 200
            # Only now does the queued bg job get its turn, and it still gets it.
            assert (await asyncio.wait_for(job, 15)).status == 200
            assert len(r.fake.requests) == 2
            assert scheduler.snapshot()["queues"] == {"resume": 0}
        finally:
            await r.close()

    run(scenario())
