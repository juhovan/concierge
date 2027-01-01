"""`GET /metrics`: usage, speed and label bounds, scraped over HTTP."""

from __future__ import annotations

import asyncio
import json

from prometheus_client.parser import text_string_to_metric_families

from concierge.config import ApiKey, parse_config
from concierge.metrics import OTHER, BoundedLabel, client_name
from concierge.sse import has_output
from conftest import run

USAGE = {"prompt_tokens": 1000, "completion_tokens": 80, "total_tokens": 1080,
         "prompt_tokens_details": {"cached_tokens": 900},
         "completion_tokens_details": {"reasoning_tokens": 30}}


def chat(**extra) -> dict:
    return {"model": "abyss/fake-model", "messages": [{"role": "user", "content": "hi"}], **extra}


async def scrape(r) -> dict[tuple, float]:
    resp = await r.client.get("/metrics", headers=r.headers())
    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("text/plain; version=")
    return {(sample.name, *sorted(sample.labels.items())): sample.value
            for family in text_string_to_metric_families(await resp.text())
            for sample in family.samples}


def value(series: dict[tuple, float], name: str, **labels) -> float:
    """The sum of a metric's samples that carry all the given labels."""
    return sum(v for key, v in series.items()
               if key[0] == f"concierge_{name}" and set(labels.items()) <= set(key[1:]))


def scenario(rig, body, **start):
    """Run `body(r)` against a started rig."""
    async def go():
        r = rig()
        await r.start(**start)
        try:
            await body(r)
        finally:
            await r.close()
    run(go())


def test_tokens_outcome_and_labels(rig):
    async def body(r):
        headers = {**r.headers(), "User-Agent": "omp/19.4.0 (linux)", "X-Priority": "2"}
        for stream in (True, False):
            resp = await r.client.post("/v1/chat/completions", headers=headers,
                                       json=chat(stream=stream, x_test_usage=USAGE))
            await resp.read()
        series = await scrape(r)
        who = dict(backend="abyss", model="fake-model", key="chat", client="omp", priority="2")
        assert value(series, "requests_total", outcome="ok", **who) == 2
        assert value(series, "prompt_tokens_total", **who) == 2000
        assert value(series, "cached_prompt_tokens_total", **who) == 1800
        assert value(series, "completion_tokens_total", **who) == 160
        assert value(series, "reasoning_tokens_total", **who) == 60
        assert value(series, "finish_reasons_total", reason="stop") == 2
        assert value(series, "record_completion_tokens", model="fake-model") == 80
        assert value(series, "record_prompt_tokens", model="fake-model") == 1000
        assert value(series, "request_completion_tokens_count") == 2
        assert value(series, "time_to_first_token_seconds_count", priority="2") == 2
        assert value(series, "uncounted_segments_total") == 0
    scenario(rig, body)


def test_series_exist_at_zero_while_the_first_request_runs(rig):
    async def body(r):
        task = asyncio.create_task(r.client.post(
            "/v1/chat/completions", headers=r.headers(),
            json=chat(model="grunt", x_test_delay=0.5, x_test_usage=USAGE)))
        await asyncio.sleep(0.2)
        series = await scrape(r)
        born = [key for key in series
                if key[0] == "concierge_completion_tokens_total" and ("model", "fake-model") in key]
        assert len(born) == 1 and series[born[0]] == 0
        assert value(series, "requests_running", backend="abyss") == 1
        await (await task).read()
        assert value(await scrape(r), "completion_tokens_total") == 80
    scenario(rig, body, config_overrides={"aliases": {"grunt": "abyss/fake-model"}})


def test_speed_is_measured_from_the_first_output(rig):
    async def body(r):
        # Resumed segments of the fake emit two tokens, 1.1 s apart.
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "A"}]
        resp = await r.client.post(
            "/v1/chat/completions", headers={**r.headers(), "X-Priority": "5"},
            json=chat(messages=messages, strata_resume=True, x_test_delay=1.1, x_test_usage=USAGE))
        await resp.read()
        series = await scrape(r)
        seconds = value(series, "decode_seconds_total", model="fake-model")
        assert 1.0 <= seconds < 2
        speed = value(series, "record_output_tokens_per_second", model="fake-model")
        assert abs(speed - 80 / seconds) < 0.01
        assert value(series, "request_output_tokens_per_second_count") == 1
    scenario(rig, body)


def test_a_burst_is_not_a_speed_record(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(x_test_usage=USAGE))
        await resp.read()
        series = await scrape(r)
        assert value(series, "completion_tokens_total") == 80
        assert value(series, "request_output_tokens_per_second_count") == 0
        assert value(series, "record_output_tokens_per_second") == 0
    scenario(rig, body)


def test_non_streaming_requests_ask_for_usage_and_return_it(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(x_test_usage=USAGE, stream_options={"x": 1}))
        assert (await resp.json())["usage"] == USAGE
        assert r.fake.requests[-1]["body"]["stream_options"] == {"x": 1, "include_usage": True}
    scenario(rig, body)


def test_streams_are_left_alone_by_default(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(stream=True, x_test_usage=USAGE))
        events = r.sse_events(await resp.text())
        assert "stream_options" not in r.fake.requests[-1]["body"]
        assert [e["usage"] for e in events if e.get("usage")] == [USAGE]
    scenario(rig, body)


def test_request_usage_asks_and_hides_the_chunk_from_the_client(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(stream=True, x_test_usage=USAGE))
        events = r.sse_events(await resp.text())
        assert r.fake.requests[-1]["body"]["stream_options"] == {"include_usage": True}
        assert not any(e.get("usage") for e in events)
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        # A client that asked itself still gets its chunk.
        resp = await r.client.post(
            "/v1/chat/completions", headers=r.headers(),
            json=chat(stream=True, x_test_usage=USAGE, stream_options={"include_usage": True}))
        assert any(e.get("usage") for e in r.sse_events(await resp.text()))
        assert value(await scrape(r), "completion_tokens_total") == 160
    scenario(rig, body, request_usage=True)


def test_missing_usage_is_visible(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(), json=chat())
        await resp.read()
        series = await scrape(r)
        assert value(series, "requests_total", outcome="ok") == 1
        assert value(series, "uncounted_segments_total", cause="ok") == 1
    scenario(rig, body)


def test_preempted_request_counts_once_and_reports_the_lost_segment(rig):
    async def body(r):
        low = asyncio.create_task(r.client.post(
            "/v1/chat/completions", headers={**r.headers(), "X-Priority": "5"},
            json=chat(stream=True, x_test_mode="stall", x_test_usage=USAGE)))
        await asyncio.wait_for(r.fake.produced.wait(), 5)
        high = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(x_test_usage=USAGE))
        await high.read()
        await (await low).read()
        series = await scrape(r)
        assert value(series, "requests_total", outcome="ok", priority="5") == 1
        assert value(series, "completion_tokens_total", priority="5") == 80
        assert value(series, "uncounted_segments_total", cause="preempted") == 1
        assert value(series, "uncounted_segments_total") == 1
        assert value(series, "preemptions_total", backend="abyss") == 1
        assert value(series, "resumptions_total") == 1
    scenario(rig, body)


def test_failures_and_rejections_are_separate(rig):
    async def body(r):
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(model="abyss/typo", x_test_mode="error500"))
        assert resp.status == 500
        await r.client.post("/v1/chat/completions", headers=r.headers("wrong"), json=chat())
        await r.client.post("/v1/chat/completions", headers=r.headers(), data=b"{")
        await r.client.get("/nowhere", headers=r.headers())
        series = await scrape(r)
        assert value(series, "requests_total", outcome="failed") == 1
        assert value(series, "upstream_errors_total", backend="abyss", status="500") == 1
        # No engine answered for this name, so it is not a label.
        assert value(series, "requests_total", model=OTHER, outcome="failed") == 1
        assert value(series, "uncounted_segments_total") == 0
        for status in ("400", "401", "404"):
            assert value(series, "rejected_requests_total", status=status) == 1
        assert value(series, "rejected_requests_total", status="500") == 0
    scenario(rig, body)


def test_tool_calls_by_name(rig):
    async def body(r):
        deltas = [{"index": 0, "id": "a", "function": {"name": "bash", "arguments": "{"}},
                  {"index": 0, "function": {"arguments": "}"}},
                  {"index": 1, "id": "b", "function": {"name": "read", "arguments": "{}"}}]
        resp = await r.client.post("/v1/chat/completions", headers=r.headers(),
                                   json=chat(stream=True, x_test_tool_calls=deltas))
        await resp.read()
        series = await scrape(r)
        assert value(series, "tool_calls_total", tool="bash") == 1
        assert value(series, "tool_calls_total", tool="read") == 1
        assert value(series, "finish_reasons_total", reason="tool_calls") == 1
    scenario(rig, body)


def test_legacy_completions_are_counted(rig):
    async def body(r):
        resp = await r.client.post(
            "/v1/completions", headers=r.headers(),
            json={"model": "abyss/fake-model", "prompt": "x", "usage": USAGE})
        assert resp.status == 200
        series = await scrape(r)
        assert value(series, "completion_tokens_total", model="fake-model") == 80
        assert value(series, "finish_reasons_total", reason="stop") == 1
    scenario(rig, body, completions=True)


def test_occupancy_and_sessions(rig):
    async def body(r):
        headers = {**r.headers(), "X-Session-Id": "s1"}
        await asyncio.gather(*(r.client.post(
            "/v1/chat/completions", headers=headers, json=chat(x_test_delay=0.4)) for _ in range(2)))
        series = await scrape(r)
        busy = value(series, "busy_seconds_total", backend="abyss")
        slots = value(series, "slot_seconds_total", backend="abyss")
        assert 0.4 <= busy < 0.7
        assert 1.7 * busy < slots <= 2 * busy
        assert value(series, "slots", backend="abyss") == 2
        assert value(series, "sessions_total") == 1
        again = await scrape(r)  # idle time is not busy time
        assert value(again, "busy_seconds_total", backend="abyss") == busy
        assert "s1" not in json.dumps([list(map(str, key)) for key in series])
    scenario(rig, body, limit=2)


def test_metrics_need_the_token_and_never_show_it(rig):
    async def body(r):
        assert (await r.client.get("/metrics")).status == 401
        resp = await r.client.post("/v1/chat/completions", headers=r.headers("s3cret-value"),
                                   json=chat())
        assert resp.status == 200
        text = await (await r.client.get("/metrics", headers=r.headers("s3cret-value"))).text()
        assert 'key="laptop"' in text
        assert "s3cret-value" not in text
    scenario(rig, body, config_overrides={
        "api_keys": (ApiKey(name="laptop", key="s3cret-value", priority=3),)})


def test_bounded_label_folds_the_overflow():
    label = BoundedLabel(2, ("known",))
    assert [label(v) for v in ("a", "b", "a", "known")] == ["a", OTHER, "a", "known"]


def test_client_name():
    assert client_name("", "omp/19.4.0") == "omp"
    assert client_name("", "AsyncOpenAI/Python 2.1") == "AsyncOpenAI"
    assert client_name("hermes", "AsyncOpenAI/Python 2.1") == "hermes"
    assert client_name("", "") == "unknown"


def test_has_output():
    def chunk(**delta):
        return {"choices": [{"delta": delta}]}
    assert has_output(chunk(content="a")) and has_output(chunk(reasoning="a"))
    assert not has_output(chunk(role="assistant", content=""))
    assert not has_output({"choices": [], "usage": {}})


def test_request_usage_option():
    def backend(**extra):
        return parse_config({"chat_api_key": "k", "backends": [
            {"name": "a", "base_url": "http://a/v1", **extra}]}).backends["a"]
    assert backend().request_usage is False
    assert backend(request_usage=True).request_usage is True
