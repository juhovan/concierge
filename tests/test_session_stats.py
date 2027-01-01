"""Per-session / per-flow usage stats keyed by request headers: header
resolution and sanitization, aggregation for streaming and non-streaming
requests, the timing/throughput math, the est_saved_s lane estimate, and
retention bounds — end to end over HTTP, plus registry unit tests."""

from __future__ import annotations

import asyncio

from conftest import BG_KEY, CHAT_KEY, Rig, run

from concierge.session_stats import (MAX_FLOWS_PER_SESSION, MAX_SESSIONS,
                                     SESSION_TTL_S, SessionStats)

MESSAGES = [{"role": "user", "content": "hi"}]

# The per-session shape: metric sums plus the derived display fields; the
# session row additionally carries the live in-flight/queued and the nested
# flows map (app._global_by_session merges the live counts in).
FLOW_METRIC_KEYS = {
    "accepted", "ok", "failed", "abandoned", "preempted", "resumed",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "wait_s", "wait_count", "resume_wait_s", "run_s", "wall_s",
    "tokens_per_s", "priorities", "est_saved_s",
}
SESSION_METRIC_KEYS = FLOW_METRIC_KEYS | {"in_flight", "queued", "flows"}


def chat_body(**overrides) -> dict:
    body = {"model": "abyss/fake-model", "messages": MESSAGES, "stream": False}
    body.update(overrides)
    return body


def auth(key: str = CHAT_KEY, **headers) -> dict:
    return {"Authorization": f"Bearer {key}", **headers}


async def sessions_of(r) -> dict:
    response = await r.client.get("/stats", headers=auth())
    return (await response.json())["sessions"]


# ------------------------------------------------------------- header rules


def test_session_id_falls_back_to_the_claude_code_header(rig):
    """`X-Session-Id` attributes; without it the session slot header Claude
    Code already sends attributes the traffic; explicit wins over the
    fallback; requests with neither stay out of the session map."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(**{"X-Session-Id": "sess-a"}))
            assert response.status == 200
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(**{"X-Claude-Code-Session-Id": "cc-1"}))
            assert response.status == 200
            response = await r.client.post(
                "/v1/chat/completions", json=chat_body(),
                headers=auth(**{"X-Session-Id": "explicit",
                                "X-Claude-Code-Session-Id": "cc-1"}))
            assert response.status == 200
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth())
            assert response.status == 200

            sessions = await sessions_of(r)
            assert set(sessions) == {"sess-a", "cc-1", "explicit"}
            # The cc-1 fallback bucket counted only the two cc-1 requests; the
            # explicit header outranked it on the third.
            assert sessions["cc-1"]["accepted"] == 1
            assert sessions["explicit"]["accepted"] == 1
            assert sessions["sess-a"]["accepted"] == 1
        finally:
            await r.close()

    run(scenario())


def test_ids_are_sanitized_and_truncated_like_other_labels(rig):
    """Control characters collapse to spaces, the label truncates at 120
    chars, and a hostile id is escaped on the landing page and never breaks
    /stats. (The client library itself refuses to send raw control characters
    in a header, so the capture-time collapse is unit-tested below.)"""
    hostile = "ev<script>x</script>INJECTED   tail"
    long_id = "s" * 200
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(**{"X-Session-Id": hostile}))
            assert response.status == 200
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(**{"X-Session-Id": long_id}))
            assert response.status == 200

            sessions = await sessions_of(r)
            # The sanitizer collapsed the runs of spaces to single ones.
            assert "ev<script>x</script>INJECTED tail" in sessions
            assert long_id[:120] in sessions
            assert all(len(key) <= 120 for key in sessions)

            page = await r.client.get("/", headers=auth())
            text = await page.text()
            assert "<script>x</script>" not in text  # escaped everywhere on the page
            assert "&lt;script&gt;" in text
            assert "INJECTED" in text  # the flattened label is displayed, escaped
        finally:
            await r.close()

    run(scenario())


def test_label_sanitizer_collapses_control_characters():
    """The capture-time rule every display label rides: whitespace and
    control characters (CR/LF would forge log lines) collapse to single
    spaces, the result truncates at the limit."""
    from concierge.app import _client_label
    assert _client_label("a\x00b\x1bc\td\nue\r\ve\x7ff", 120) == "a b c d ue e f"
    assert _client_label("x" * 200, 120) == "x" * 120
    assert _client_label(None, 120) == ""
    assert _client_label("  pad  ", 120) == "pad"


# ------------------------------------------------------------- aggregation


def test_streaming_and_non_streaming_aggregate_tokens_and_timing(rig):
    """One session, two flows: a streaming and a non-streaming request. The
    fake reports no usage, so token sums stay 0 and tokens_per_s is the
    divide-by-zero guard; wait/run/wall still accrue (the slow fake mode
    makes the generation part measurable)."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(stream=True, x_test_delay=0.25),
                headers=auth(**{"X-Session-Id": "s1", "X-Flow-Id": "f-stream"}))
            assert response.status == 200
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(stream=False, x_test_delay=0.25),
                headers=auth(**{"X-Session-Id": "s1", "X-Flow-Id": "f-json"}))
            assert response.status == 200

            sessions = await sessions_of(r)
            session = sessions["s1"]
            assert set(session) == SESSION_METRIC_KEYS
            assert session["accepted"] == 2 and session["ok"] == 2
            assert session["failed"] == 0 and session["abandoned"] == 0
            assert session["wait_count"] == 2
            assert session["run_s"] > 0 and session["wall_s"] > 0
            assert session["tokens_per_s"] == 0.0  # no usage reported: guarded
            assert session["priorities"] == {"1": 2}  # chat identity default
            assert set(session["flows"]) == {"f-stream", "f-json"}
            for flow in session["flows"].values():
                assert flow["accepted"] == 1 and flow["ok"] == 1
                assert set(flow) == FLOW_METRIC_KEYS
            # Session totals are the sums of the flows.
            assert session["wait_s"] >= sum(f["wait_s"] for f in session["flows"].values())
        finally:
            await r.close()

    run(scenario())


def test_session_totals_match_the_sum_of_their_flows(rig):
    """The reviewer's regression: two finished requests in the SAME flow.
    Every session metric equals the sum of its flow buckets — the flow
    buckets are per-request contributions, and the session adds each
    finished request's own values once (never re-folding the flow's
    cumulative sums on top)."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            for i in range(2):
                response = await r.client.post(
                    "/v1/chat/completions",
                    json=chat_body(x_test_usage={"prompt_tokens": 10,
                                                  "completion_tokens": 20,
                                                  "total_tokens": 30}),
                    headers=auth(**{"X-Session-Id": "sum-sess", "X-Flow-Id": "f1"}))
                assert response.status == 200

            sessions = await sessions_of(r)
            session = sessions["sum-sess"]
            assert set(session["flows"]) == {"f1"}
            flow = session["flows"]["f1"]
            for key in FLOW_METRIC_KEYS - {"tokens_per_s", "priorities"}:
                assert session[key] == flow[key], key
            # Concrete numbers, the reviewer's repro: 2 finished requests,
            # 10+20 tokens each -> prompt 20, completion 40, total 60.
            assert session["accepted"] == 2 and session["ok"] == 2
            assert session["prompt_tokens"] == 20
            assert session["completion_tokens"] == 40
            assert session["total_tokens"] == 60
            assert session["priorities"] == {"1": 2}
        finally:
            await r.close()

    run(scenario())


def test_accepted_is_visible_while_a_request_is_in_flight(rig):
    """The reviewer's second repro: with one request running, the session
    row shows accepted 1 (not 0) beside its flow's 1; the live in-flight
    count rides alongside."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            async def slow_request():
                response = await r.client.post(
                    "/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=auth(**{"X-Session-Id": "live-sess",
                                    "X-Flow-Id": "live-flow"}),
                    timeout=15)
                assert response.status == 200
                return await response.text()

            task = asyncio.create_task(slow_request())
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            stats = await (await r.client.get("/stats", headers=auth())).json()
            session = stats["sessions"]["live-sess"]
            assert session["accepted"] == 1
            assert session["in_flight"] == 1
            flow = session["flows"]["live-flow"]
            assert flow["accepted"] == 1
            # Nothing has finished yet: no outcome counts.
            assert session["ok"] == 0 and session["failed"] == 0
            # Let the stalled job finish for a clean shutdown.
            r.fake.gate.set()
            assert (await asyncio.wait_for(task, 15)).count("data: [DONE]") == 1
        finally:
            await r.close()

    run(scenario())


def test_requests_without_a_session_id_stay_in_the_global_counters(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth())
            assert response.status == 200
            sessions = await sessions_of(r)
            assert sessions == {}
            stats = await (await r.client.get("/stats", headers=auth())).json()
            assert stats["requests"]["finished_ok"] == 1
        finally:
            await r.close()

    run(scenario())


def test_chat_usage_chunk_folds_into_session_tokens(rig):
    """End to end: the fake emits a usage chunk, the accumulator keeps it,
    and _record_finished folds it into the registry's token counters —
    streaming and non-streaming alike, with tokens_per_s derived from the
    measured run (the slow mode makes it measurable)."""
    usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(stream=True, x_test_delay=0.25, x_test_usage=usage),
                headers=auth(**{"X-Session-Id": "usage-sess",
                                 "X-Flow-Id": "usage-flow"}))
            assert response.status == 200
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(x_test_usage=usage),
                headers=auth(**{"X-Session-Id": "usage-sess",
                                 "X-Flow-Id": "usage-flow"}))
            assert response.status == 200

            sessions = await sessions_of(r)
            session = sessions["usage-sess"]
            flow = session["flows"]["usage-flow"]
            assert session["prompt_tokens"] == 14
            assert session["completion_tokens"] == 6
            assert session["total_tokens"] == 20
            assert flow["prompt_tokens"] == 14
            assert flow["completion_tokens"] == 6
            # The delayed stream makes the run measurable, so the derived
            # throughput is a real figure, not the guard.
            assert session["run_s"] > 0
            assert session["tokens_per_s"] > 0
        finally:
            await r.close()

    run(scenario())


def test_failed_and_abandoned_requests_count_their_outcome(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post(
                "/v1/chat/completions",
                json=chat_body(x_test_mode="error500"),
                headers=auth(**{"X-Session-Id": "s-err"}))
            assert response.status == 500  # the upstream status passes through
            sessions = await sessions_of(r)
            assert sessions["s-err"]["failed"] == 1
            assert sessions["s-err"]["ok"] == 0
            assert sessions["s-err"]["accepted"] == 1
        finally:
            await r.close()

    run(scenario())


def test_preemption_and_resume_are_counted_per_session(rig):
    """A bg job preempted by a chat job: the session of the bg job carries
    preempted/resumed counts; the chat's own session carries neither."""
    async def scenario():
        r = rig()
        await r.start()  # limit 1, pause gate on, chat default p1, bg default p5
        try:
            async def background():
                response = await r.client.post(
                    "/bg/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=auth(BG_KEY, **{"X-Session-Id": "bg-sess"}), timeout=15)
                assert response.status == 200
                return await response.text()

            bg_task = asyncio.create_task(background())
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            # The chat is awaited directly: on a single-slot backend the bg
            # job resumes only after the chat's handler returns, so a
            # concurrent gather would deadlock.
            chat = await r.client.post("/v1/chat/completions",
                                        json=chat_body(stream=True, x_test_mode="quick"),
                                        headers=auth(CHAT_KEY, **{"X-Session-Id": "chat-sess"}),
                                        timeout=15)
            assert chat.status == 200
            bg_text = await asyncio.wait_for(bg_task, 15)
            assert bg_text.count("data: [DONE]") == 1
            r.fake.produced.clear()
            r.fake.gate.clear()

            sessions = await sessions_of(r)
            bg_session = sessions["bg-sess"]
            assert bg_session["preempted"] == 1
            assert bg_session["resumed"] == 1
            assert bg_session["ok"] == 1
            assert bg_session["wait_count"] == 2  # queued once, re-queued after preemption
            chat_session = sessions["chat-sess"]
            assert chat_session["preempted"] == 0
            assert chat_session["resumed"] == 0
        finally:
            await r.close()

    run(scenario())


# ------------------------------------------------------------------ est_saved


class _Job:
    """Enough of a Job for the registry's finish(): ids, timing sums, the
    resolved priority and the key default."""

    def __init__(self, priority=3, key_priority=3, wait_s=0.0, wait_count=1,
                 run_s=0.0, submitted_at=0.0, resume_count=0, preempt_count=0):
        self.priority = priority
        self.key_priority = key_priority
        self.wait_s = wait_s
        self.wait_count = wait_count
        self.resume_wait_s = 0.0
        self.run_s = run_s
        self.submitted_at = submitted_at
        self.resume_count = resume_count
        self.preempt_count = preempt_count
        self.usage_prompt_tokens = 0
        self.usage_completion_tokens = 0
        self.usage_total_tokens = 0
        self.error = None
        self.abandoned = False


def test_est_saved_boosted_vs_not():
    """Boosted requests (level better than the key default) accrue
    max(0, mean_wait[key_default] - actual_wait); the rest add 0. The
    baseline mean is global across every session (one engine, one queue)."""
    registry = SessionStats()
    # Baseline: two finished p=3 requests waiting 2 s each -> mean 2.0.
    registry.finish("base-1", "", _Job(priority=3, key_priority=3, wait_s=2.0), "ok")
    registry.finish("base-2", "", _Job(priority=3, key_priority=3, wait_s=2.0), "ok")
    assert registry.mean_wait(3) == 2.0

    # Boosted: key default 3, ran at level 1, waited 0.5 s -> saved 1.5 s.
    registry.finish("boosted", "", _Job(priority=1, key_priority=3, wait_s=0.5), "ok")
    # Not boosted: key default 1, ran at 1, waited 9 s -> saves nothing.
    registry.finish("plain", "", _Job(priority=1, key_priority=1, wait_s=9.0), "ok")
    # Boosted but waited longer than the baseline -> clamped at 0, never
    # negative.
    registry.finish("slow-boost", "", _Job(priority=1, key_priority=3, wait_s=2.5), "ok")

    sessions = registry.snapshot()
    assert sessions["boosted"]["est_saved_s"] == 1.5
    assert sessions["plain"]["est_saved_s"] == 0.0
    assert sessions["slow-boost"]["est_saved_s"] == 0.0
    # The baseline sessions themselves were not boosted: 0, never invented.
    assert sessions["base-1"]["est_saved_s"] == 0.0
    assert sessions["base-2"]["est_saved_s"] == 0.0


def test_snapshot_copies_the_priorities_dict():
    """The stored dict must not leak into the snapshot: mutating the
    snapshot's priorities must not change the registry's counters."""
    registry = SessionStats()
    registry.accept("s", "f", 2)
    registry.finish("s", "f", _Job(priority=2, key_priority=3), "ok")
    snap = registry.snapshot()["s"]
    snap["priorities"]["2"] = 99
    assert registry.sessions["s"]["priorities"] == {"2": 1}
    assert registry.snapshot()["s"]["priorities"] == {"2": 1}


def test_tokens_per_s_and_total_derivation():
    registry = SessionStats()
    job = _Job(priority=1, key_priority=1, run_s=4.0)
    job.usage_completion_tokens = 40
    job.usage_prompt_tokens = 10  # no total reported: derived
    registry.finish("s", "", job, "ok")
    session = registry.snapshot()["s"]
    assert session["total_tokens"] == 50
    assert session["tokens_per_s"] == 10.0
    assert session["run_s"] == 4.0


# ----------------------------------------------------------------- retention


def test_retention_cap_evicts_least_recently_active():
    registry = SessionStats(max_sessions=3)
    for name in ("a", "b", "c"):
        registry.accept(name, "", 1)
        registry.finish(name, "", _Job(priority=1, key_priority=1), "ok")
        # Distinct last_active per insert: bump a so it is the oldest.
        registry.sessions[name]["last_active"] -= 10
    registry.accept("d", "", 1)
    assert "a" not in registry.sessions  # LRU evicted
    assert set(registry.sessions) == {"b", "c", "d"}
    assert len(registry.sessions) <= 3


def test_retention_ttl_expires_idle_sessions():
    registry = SessionStats(ttl_s=100.0)
    registry.accept("stale", "", 1)
    registry.sessions["stale"]["last_active"] -= 200  # idle past the TTL
    registry.accept("fresh", "", 1)
    assert set(registry.snapshot()) == {"fresh"}


def test_flow_cap_evicts_oldest_flow_buckets():
    """One session id with unique flow ids cannot grow the map: at most
    `max_flows_per_session` buckets are kept, the least-recently-created
    first out; the session totals keep every request that ran under it."""
    registry = SessionStats(max_flows_per_session=3)
    for i in range(6):
        registry.accept("cap-sess", f"f{i}", 1)
        registry.finish("cap-sess", f"f{i}", _Job(priority=1, key_priority=1), "ok")
    session = registry.sessions["cap-sess"]
    assert len(session["flows"]) == 3
    assert set(session["flows"]) == {"f3", "f4", "f5"}
    # The session row itself is never dropped by the flow cap.
    assert registry.snapshot()["cap-sess"]["accepted"] == 6


def test_default_bounds_are_documented_constants():
    assert MAX_SESSIONS == 1000
    assert SESSION_TTL_S == 24 * 3600
    assert MAX_FLOWS_PER_SESSION == 100


# -------------------------------------------------------------- /stats shape


def test_stats_shape_has_sessions_beside_the_existing_keys(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.get("/stats", headers=auth())
            stats = await response.json()
            assert {"version", "uptime_seconds", "requests", "by_priority", "by_key",
                    "by_user_agent", "sessions", "backends", "aliases"} <= set(stats)
            assert stats["sessions"] == {}  # no traffic with ids yet
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(**{"X-Session-Id": "shape"}))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth())).json()
            assert set(stats["sessions"]["shape"]) == SESSION_METRIC_KEYS
            # Existing keys unchanged: the global counters still move.
            assert stats["requests"]["finished_ok"] == 1
        finally:
            await r.close()

    run(scenario())


def test_legacy_completions_endpoint_counts_usage_and_session(rig):
    """`/v1/completions` (non-streaming passthrough): a session id is
    tracked, the JSON answer's usage folds in, the upstream call is timed
    (run_s/tokens_per_s), and the wait is recorded (the queue is free, so
    the wait is ~0 and never negative)."""
    async def scenario():
        r = rig()
        await r.start(completions=True)
        try:
            response = await r.client.post(
                "/v1/completions",
                json={"model": "abyss/fake-model", "prompt": "hi",
                      "x_test_delay": 0.2,
                      "usage": {"prompt_tokens": 11, "completion_tokens": 5,
                               "total_tokens": 16}},
                headers=auth(**{"X-Session-Id": "legacy"}))
            assert response.status == 200
            sessions = await sessions_of(r)
            session = sessions["legacy"]
            assert session["accepted"] == 1
            assert session["ok"] == 1
            assert session["prompt_tokens"] == 11
            assert session["completion_tokens"] == 5
            assert session["total_tokens"] == 16
            assert session["wait_count"] == 1
            assert session["wait_s"] >= 0.0
            assert session["run_s"] > 0
            assert session["tokens_per_s"] > 0
        finally:
            await r.close()

    run(scenario())


def test_session_priorities_record_the_snap_level(rig):
    """A request naming a level the deployment does not expose runs at the
    snapped exposed level (the queue/global counters use), and the session
    stats record that level — not the pre-snap number."""
    async def scenario():
        r = rig()
        await r.start(config_overrides=dict(priorities=(1, 2, 5)))
        try:
            # Level 3 is not exposed: it snaps to 2 (nearest, ties favour the
            # better urgency).
            response = await r.client.post(
                "/v1/chat/completions", json=chat_body(),
                headers=auth(**{"X-Session-Id": "snap", "X-Priority": "3"}))
            assert response.status == 200
            sessions = await sessions_of(r)
            assert sessions["snap"]["priorities"] == {"2": 1}
            assert sessions["snap"]["accepted"] == 1
        finally:
            await r.close()

    run(scenario())
