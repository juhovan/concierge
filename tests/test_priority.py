"""Priority routing, strict admission under contest, preemption between levels,
named API keys and the no-leak rule — the level model end to end over HTTP."""

from __future__ import annotations

import asyncio
import json

from conftest import BG_KEY, CHAT_KEY, Rig, make_backend, make_config, run

from concierge.config import ApiKey

MESSAGES = [{"role": "user", "content": "hi"}]


def chat_body(**overrides) -> dict:
    body = {"model": "abyss/fake-model", "messages": MESSAGES, "stream": False}
    body.update(overrides)
    return body


def auth(key: str, **headers) -> dict:
    return {"Authorization": f"Bearer {key}", **headers}


# ------------------------------------------------------------------ routing


def test_priority_header_selects_the_level(rig):
    """Each accepted spelling lands the running job on its level; the fake
    holds the stalled request at the first token so the snapshot is observed
    while it runs, then the gate releases it."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            for raw, key, expected in [("1", CHAT_KEY, 1), ("2", CHAT_KEY, 2),
                                        ("3", CHAT_KEY, 3), ("4", CHAT_KEY, 4),
                                        ("5", CHAT_KEY, 5), (" 4 ", CHAT_KEY, 4),
                                        ("CHAT", CHAT_KEY, 1),
                                        # The legacy word picks the bg lane too, so
                                        # the shared-token rule wants the bg key.
                                        ("Background", BG_KEY, 5)]:
                task = asyncio.create_task(
                    r.client.post("/v1/chat/completions",
                                  json=chat_body(stream=True, x_test_mode="stall"),
                                  headers=auth(key, **{"X-Priority": raw}),
                                  timeout=15))
                await asyncio.wait_for(r.fake.produced.wait(), 5)
                running = r.router.app["schedulers"]["abyss"].snapshot()["running"]
                assert [job["priority"] for job in running] == [expected], raw
                r.fake.gate.set()
                assert (await asyncio.wait_for(task, 15)).status == 200
                r.fake.produced.clear()
                r.fake.gate.clear()
                r.fake.requests.clear()
        finally:
            await r.close()

    run(scenario())


def test_priority_defaults_path_and_key(rig):
    """Absent header: /bg path -> 5, the chat key's default -> 1; the legacy
    `background` word still registers the bg lane (strata_resume) on /v1."""
    async def scenario():
        r = rig()
        await r.start(pause_bg_during_chat=False, limit=2)
        try:
            response = await r.client.post("/bg/v1/chat/completions", json=chat_body(),
                                           headers=auth(BG_KEY))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["accepted_bg"] == 1
            assert stats["requests"]["accepted_p5"] == 1

            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(CHAT_KEY))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["accepted_p1"] == 1  # chat identity default

            # `X-Priority: background` on the normal path: level 5 AND the bg
            # lane registration (the request carries strata_resume upstream).
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth(BG_KEY, **{"X-Priority": "background"}))
            assert response.status == 200
            assert r.fake.requests[-1]["body"].get("strata_resume") is True
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["accepted_bg"] == 2
            assert stats["requests"]["accepted_p5"] == 2
        finally:
            await r.close()

    run(scenario())


def test_malformed_priority_header_is_400_after_auth(rig):
    async def scenario():
        r = rig()
        await r.start()
        try:
            for raw in ("foo", "0", "6", "1.5"):
                response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                               headers=auth(CHAT_KEY, **{"X-Priority": raw}))
                assert response.status == 400, raw
            # Auth precedence: a bad token with a bad header is still a 401.
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth("nope", **{"X-Priority": "foo"}))
            assert response.status == 401
        finally:
            await r.close()

    run(scenario())


# ------------------------------------------------------- strict admission


def test_waiting_higher_priority_takes_the_freed_slot_first(rig):
    """A running p=1 owns the engine; a p=2 submitted before a p=1 still
    waits behind it when the slot frees (pause gate on, as deployed)."""
    async def scenario():
        r = rig()
        await r.start(limit=2)
        try:
            blocker = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "1"}), timeout=15))
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            second = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(messages=[{"role": "user", "content": "p2"}]),
                              headers=auth(CHAT_KEY, **{"X-Priority": "2"}), timeout=15))
            third = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(messages=[{"role": "user", "content": "p3"}]),
                              headers=auth(CHAT_KEY, **{"X-Priority": "3"}), timeout=15))
            scheduler = r.router.app["schedulers"]["abyss"]
            while scheduler.snapshot()["by_priority"]["3"]["queued"] != 1:
                await asyncio.sleep(0.01)
            snap = scheduler.snapshot()
            assert snap["by_priority"]["2"]["queued"] == 1
            assert len(r.fake.requests) == 1  # the gate holds both off
            assert not second.done() and not third.done()

            r.fake.gate.set()
            assert (await asyncio.wait_for(blocker, 15)).status == 200
            assert (await asyncio.wait_for(second, 15)).status == 200
            assert (await asyncio.wait_for(third, 15)).status == 200
            contents = [request["body"]["messages"][-1]["content"]
                        for request in r.fake.requests]
            assert contents[:2] == ["hi", "p2"]  # the freed slot went to the best level
        finally:
            await r.close()

    run(scenario())


def test_p1_preempts_every_running_worse_level(rig):
    """With reserve capacity available, p1 preempts every worse running level."""
    async def scenario():
        r = rig()
        await r.start(limit=3, pause_bg_during_chat=False)  # strata cancel on
        try:
            victim5 = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "5"}), timeout=20))
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            scheduler = r.router.app["schedulers"]["abyss"]
            while not scheduler.snapshot()["running"][0]["started"]:
                await asyncio.sleep(0.01)
            r.fake.produced.clear()
            victim4 = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "4"}), timeout=20))
            while len(scheduler.snapshot()["running"]) != 2:
                await asyncio.sleep(0.01)

            # A waiting p=5 cannot evict anything and cannot take another
            # lower-priority place beside p4.
            waiter5 = asyncio.create_task(
                r.client.post("/v1/chat/completions", json=chat_body(),
                              headers=auth(CHAT_KEY, **{"X-Priority": "5"}), timeout=20))
            await asyncio.sleep(0.2)
            assert r.fake.cancelled == []
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["preemptions"] == 0

            # Fill the third slot with p1 first. The challenger then finds a
            # full backend and cancels every running worse level (job-1 = p5,
            # job-2 = p4), rather than merely taking the reserve slot.
            initial = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "1"}), timeout=20))
            while len(scheduler.snapshot()["running"]) != 3:
                await asyncio.sleep(0.01)
            challenger = asyncio.create_task(
                r.client.post("/v1/chat/completions", json=chat_body(),
                              headers=auth(CHAT_KEY, **{"X-Priority": "1"}), timeout=20))
            while len(set(r.fake.cancelled)) != 2:
                await asyncio.sleep(0.01)
            assert set(r.fake.cancelled) == {"job-1", "job-2"}
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["preemptions"] == 2  # one per victim, not per wake

            r.fake.gate.set()
            for task in (victim5, victim4, waiter5, initial, challenger):
                assert (await asyncio.wait_for(task, 20)).status == 200
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["resumptions"] == 2
        finally:
            await r.close()

    run(scenario())


# ---------------------------------------------------------------- named keys

CI_KEYS = (ApiKey(name="ci", key="secret-ci", priority=2, origins="build box"),
           ApiKey(name="laptop", key="secret-laptop", priority=4, origins=""))


def test_named_key_authenticates_and_attributes(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides={"api_keys": CI_KEYS})
        try:
            # Configured keys are listed from the start, at zero.
            stats = await (await r.client.get("/stats", headers=auth("secret-ci"))).json()
            assert stats["by_key"] == {
                "ci": {"in_flight": 0, "queued": 0, "accepted": 0,
                       "user_agent": "", "client_id": ""},
                "laptop": {"in_flight": 0, "queued": 0, "accepted": 0,
                           "user_agent": "", "client_id": ""}}

            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth("secret-ci"))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth("secret-ci"))).json()
            assert stats["requests"]["accepted_p2"] == 1  # the key's default level
            core = {k: v for k, v in stats["by_key"]["ci"].items()
                    if k not in ("user_agent", "client_id")}
            assert core == {"in_flight": 0, "queued": 0, "accepted": 1}
            # The header still overrides the key default.
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth("secret-laptop",
                                                        **{"X-Priority": "1"}))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth("secret-ci"))).json()
            assert stats["requests"]["accepted_p1"] == 1
            assert stats["by_key"]["laptop"]["accepted"] == 1

            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth("nope"))
            assert response.status == 401
            # With named keys configured the shared lane tokens keep working
            # as identities of their own (default priorities 1 and 5).
            response = await r.client.post("/bg/v1/chat/completions", json=chat_body(),
                                           headers=auth(BG_KEY))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert set(stats["by_key"]) == {"ci", "laptop", "bg"}  # GETs attribute nothing
            assert stats["by_key"]["bg"]["accepted"] == 1
        finally:
            await r.close()

    run(scenario())


def test_no_key_value_ever_leaks_to_stats_or_landing(rig):
    async def scenario():
        r = rig()
        await r.start(config_overrides={"api_keys": CI_KEYS})
        try:
            response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                           headers=auth("secret-ci"))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth("secret-ci"))).text()
            page = await (await r.client.get("/", headers=auth(CHAT_KEY))).text()
            for secret in ("secret-ci", "secret-laptop", CHAT_KEY, BG_KEY):
                assert secret not in stats, secret
                assert secret not in page, secret
            assert '"ci"' in stats and ">ci<" in page  # names, always names
            # The priority grid renders per level, in-flight / queued cells.
            assert 'id="b0-p2-in"' in page and 'id="b0-p2-q"' in page
            assert '<h2>Priorities</h2>' in page and '<h2>Keys</h2>' in page
        finally:
            await r.close()

    run(scenario())


def test_landing_priority_cells_track_live_state(rig):
    """Two running p=1 and one queued p=3 read exactly off the page while the
    fake holds the stalled pair."""
    async def scenario():
        r = rig()
        await r.start(limit=2)
        try:
            first = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "1"}), timeout=15))
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            scheduler = r.router.app["schedulers"]["abyss"]
            while not scheduler.snapshot()["running"][0]["started"]:
                await asyncio.sleep(0.01)
            r.fake.produced.clear()
            second = asyncio.create_task(
                r.client.post("/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "1"}), timeout=15))
            while len(scheduler.snapshot()["running"]) != 2:
                await asyncio.sleep(0.01)
            queued = asyncio.create_task(
                r.client.post("/v1/chat/completions", json=chat_body(),
                              headers=auth(CHAT_KEY, **{"X-Priority": "3"}), timeout=15))
            while scheduler.snapshot()["by_priority"]["3"]["queued"] != 1:
                await asyncio.sleep(0.01)

            page = await (await r.client.get("/", headers=auth(CHAT_KEY))).text()
            assert '<span id="b0-p1-in">2</span> / <span id="b0-p1-q">0</span>' in page
            assert '<span id="b0-p3-in">0</span> / <span id="b0-p3-q">1</span>' in page
            # The `all` totals row carries the ids the 5 s tick refreshes.
            assert '<span id="all-p1-in">2</span> / <span id="all-p1-q">0</span>' in page
            assert '<span id="all-p3-in">0</span> / <span id="all-p3-q">1</span>' in page
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["by_priority"]["1"] == {"in_flight": 2, "queued": 0}
            assert stats["by_priority"]["3"] == {"in_flight": 0, "queued": 1}
            assert stats["backends"][0]["by_key"]["chat"]["in_flight"] == 2

            r.fake.gate.set()
            for task in (first, second, queued):
                assert (await asyncio.wait_for(task, 15)).status == 200
        finally:
            await r.close()

    run(scenario())


# -------------------------------------------------------- origin tags (display only)


def test_origin_labels_show_up_in_stats_and_landing(rig):
    """User-Agent + X-Client-Id ride along as labels: the key's by_key entry
    carries the last-seen pair, and the by_user_agent rollup counts per tool
    even while callers still share one token."""
    async def scenario():
        r = rig()
        await r.start(config_overrides={"api_keys": CI_KEYS})
        try:
            response = await r.client.post(
                "/v1/chat/completions", json=chat_body(),
                headers=auth("secret-ci", **{"User-Agent": "claude-code/1.2 (build box)",
                                             "X-Client-Id": "dev-box-7"}))
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth("secret-ci"))).json()
            assert stats["by_user_agent"]["claude-code/1.2 (build box)"] == {
                "in_flight": 0, "queued": 0, "accepted": 1}
            assert stats["by_key"]["ci"]["user_agent"] == "claude-code/1.2 (build box)"
            assert stats["by_key"]["ci"]["client_id"] == "dev-box-7"
            page = await (await r.client.get("/", headers=auth(CHAT_KEY))).text()
            assert "<h2>Traffic by client</h2>" in page
            assert "claude-code/1.2 (build box)" in page and "dev-box-7" in page
        finally:
            await r.close()

    run(scenario())


def test_hostile_user_agent_is_escaped(rig):
    """Markup in the header reaches the page only as escaped text."""
    async def scenario():
        r = rig()
        await r.start(config_overrides={"api_keys": CI_KEYS})
        try:
            response = await r.client.post(
                "/v1/chat/completions", json=chat_body(),
                headers=auth("secret-ci", **{"User-Agent": "<img src=x onerror=alert(1)>",
                                             "X-Client-Id": 'z"><script>bad()</script>'}))
            assert response.status == 200
            page = await (await r.client.get("/", headers=auth(CHAT_KEY))).text()
            assert "<img src=x" not in page and "<script>bad()</script>" not in page
            assert "&lt;img src=x onerror=alert(1)&gt;" in page
        finally:
            await r.close()

    run(scenario())


def test_origin_labels_cannot_forge_a_line():
    """Capture flattens every control character (a newline in a label would
    split a log line or the one-line-per-entry page rows), and the renderer
    keeps its own escape discipline for whatever it is handed."""
    from concierge.app import _client_label
    from concierge.landing import render_index
    from concierge.scheduler import BackendScheduler

    assert _client_label("evil\nINJECTED\r\x01stuff", 200) == "evil INJECTED stuff"
    assert len(_client_label("u" * 300, 200)) == 200
    assert _client_label(None, 200) == ""

    backend = make_backend("http://127.0.0.1:1/v1")
    hostile = 'evil<img src=x onerror=alert(1)>\nINJECTED'
    page = render_index(make_config(backend), {"abyss": BackendScheduler(backend)},
                        {}, 0.0, "http://x",
                        by_user_agent={hostile: {"in_flight": 1, "queued": 0,
                                                 "accepted": 2}})
    assert "<img src=x" not in page
    # One row: markup escaped, the control character spelled out.
    assert "evil&lt;img src=x onerror=alert(1)&gt;\\x0aINJECTED" in page


def test_missing_user_agent_buckets_as_none(rig):
    """No User-Agent header is still traffic: it groups under "" and the
    page shows it as (none)."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.request(
                "POST", "/v1/chat/completions", json=chat_body(),
                headers=auth(CHAT_KEY), skip_auto_headers=["user-agent"])
            assert response.status == 200
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["by_user_agent"][""] == {"in_flight": 0, "queued": 0,
                                                  "accepted": 1}
            page = await (await r.client.get("/", headers=auth(CHAT_KEY))).text()
            assert "<code>(none)</code>" in page
        finally:
            await r.close()

    run(scenario())


def test_ua_bucket_map_is_bounded(rig):
    """A flood of distinct User-Agents cannot grow the rollup without limit:
    past MAX_UA_BUCKETS the oldest buckets make room, and /stats keeps
    answering."""
    from concierge.app import MAX_UA_BUCKETS

    async def scenario():
        r = rig()
        await r.start()
        try:
            for i in range(MAX_UA_BUCKETS + 5):
                response = await r.client.post("/v1/chat/completions", json=chat_body(),
                                               headers=auth(CHAT_KEY,
                                                            **{"User-Agent": f"flood-{i}"}))
                assert response.status == 200
            counters = r.router.app["ua_counters"]
            assert len(counters) == MAX_UA_BUCKETS
            assert "flood-0" not in counters and f"flood-{MAX_UA_BUCKETS + 4}" in counters
            response = await r.client.get("/stats", headers=auth(CHAT_KEY))
            assert response.status == 200
            stats = await response.json()
            assert len(stats["by_user_agent"]) == MAX_UA_BUCKETS
        finally:
            await r.close()

    run(scenario())



# ------------------------------------------------------- /p<N> path priorities


def test_path_prefix_selects_the_level(rig):
    """The /p<N>/… path spelling admits at level N: observed on the running
    job while the fake holds it at the first token."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            for level in r.config.priorities:
                r.fake.produced.clear()
                r.fake.gate.clear()
                r.fake.requests.clear()
                task = asyncio.create_task(
                    r.client.post(f"/p{level}/v1/chat/completions",
                                  json=chat_body(stream=True, x_test_mode="stall"),
                                  headers=auth(CHAT_KEY), timeout=15))
                # The fake stalls at the first token; the running list is
                # read once the job holds the slot (a fresh produced.set).
                await asyncio.wait_for(r.fake.produced.wait(), 5)
                running = r.router.app["schedulers"]["abyss"].snapshot()["running"]
                assert [job["priority"] for job in running] == [level]
                r.fake.gate.set()
                assert (await asyncio.wait_for(task, 15)).status == 200
                r.fake.produced.clear()
        finally:
            await r.close()

    run(scenario())


def test_header_beats_the_path_prefix(rig):
    """`X-Priority` outranks the path level: /p5 with header 2 runs at 2."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            task = asyncio.create_task(
                r.client.post("/p5/v1/chat/completions",
                              json=chat_body(stream=True, x_test_mode="stall"),
                              headers=auth(CHAT_KEY, **{"X-Priority": "2"}), timeout=15))
            await asyncio.wait_for(r.fake.produced.wait(), 5)
            running = r.router.app["schedulers"]["abyss"].snapshot()["running"]
            assert [job["priority"] for job in running] == [2]
            r.fake.gate.set()
            assert (await asyncio.wait_for(task, 15)).status == 200
        finally:
            await r.close()

    run(scenario())


def test_unexposed_path_level_is_404_after_auth(rig):
    """Levels outside the exposed set get no routes: authenticated callers
    read a 404, unauthenticated ones the usual 401 — never a silent
    fallback to another level."""
    async def scenario():
        r = rig()
        await r.start(config_overrides={"priorities": (1, 5)})
        try:
            response = await r.client.post("/p3/v1/chat/completions",
                                           json=chat_body())
            assert response.status == 401  # auth precedes the 404
            for method, path in (("GET", "/p3/v1/models"),
                                 ("POST", "/p3/v1/chat/completions"),
                                 ("POST", "/p3/v1/completions")):
                response = await r.client.request(method, path,
                                                 json=chat_body() if method == "POST" else None,
                                                 headers=auth(CHAT_KEY), timeout=15)
                assert response.status == 404, (method, path)
            # Exposed levels still answer.
            response = await r.client.get("/p5/v1/models", headers=auth(CHAT_KEY))
            assert response.status == 200
        finally:
            await r.close()

    run(scenario())


def test_legacy_bg_path_maps_to_level_5_and_keeps_counting(rig):
    """The deprecated /bg path is exactly /p5: same level, same splicing, but
    its counters still move accepted_bg (the frozen /stats keys)."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            response = await r.client.post("/bg/v1/chat/completions",
                                           json=chat_body(), headers=auth(BG_KEY))
            assert response.status == 200
            assert r.fake.requests[-1]["body"].get("strata_resume") is True
            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["accepted_bg"] == 1
            assert stats["requests"]["accepted_p5"] == 1
            assert stats["requests"]["accepted_chat"] == 0
        finally:
            await r.close()

    run(scenario())


def test_p5_path_registers_for_resume_and_splices_like_bg(rig):
    """The same preempt/resume dance as the legacy background job, but over
    the /p5 path spelling with the shared chat key: preemptible work below
    the best exposed level registers upstream (strata_resume) and resumes —
    the lane no longer decides, preemptibility does."""
    async def scenario():
        r = rig()
        await r.start()
        try:
            bg_headers = {**auth(CHAT_KEY), "X-Claude-Code-Session-Id": "sess-1"}

            async def background():
                response = await r.client.post(
                    "/p5/v1/chat/completions",
                    json=chat_body(stream=True, x_test_mode="stall"),
                    headers=bg_headers, timeout=15)
                assert response.status == 200
                return await response.text()

            bg_task = asyncio.create_task(background())
            await asyncio.wait_for(r.fake.produced.wait(), 5)

            chat = await r.client.post("/v1/chat/completions",
                                       json=chat_body(stream=True, x_test_mode="quick"),
                                       headers=auth(CHAT_KEY), timeout=15)
            chat_text = await chat.text()
            bg_text = await asyncio.wait_for(bg_task, 15)

            # The chat ran and finished while the p=5 job was parked.
            assert "data: [DONE]" in chat_text

            # One continuous response: A (first segment) then B and C (resumed
            # segment), one id, one DONE.
            assert bg_text.count("data: [DONE]") == 1
            events = r.sse_events(bg_text)
            assert [e["choices"][0]["delta"].get("content") for e in events] == [None, "A", "B", "C", None]
            assert len({e["id"] for e in events}) == 1

            # The first job was cancelled by id.
            assert r.fake.cancelled == ["job-1"]

            # Resume registration keyed on preemptibility: the first p=5
            # request carries strata_resume; the p=1 chat never does.
            items = r.fake.requests
            first_bg = next(i for i in items if i["body"].get("x_test_mode") == "stall"
                            and len(i["body"]["messages"]) == 1)
            chat_request = next(i for i in items if i["body"].get("x_test_mode") == "quick")
            resumed_item = next(i for i in items if len(i["body"]["messages"]) == 2)
            assert first_bg["body"]["strata_resume"] is True
            assert "strata_resume" not in chat_request["body"]
            assert resumed_item["body"]["strata_resume"] is True
            assert resumed_item["body"]["messages"] == MESSAGES + [{"role": "assistant", "content": "A"}]

            stats = await (await r.client.get("/stats", headers=auth(CHAT_KEY))).json()
            assert stats["requests"]["preemptions"] == 1
            assert stats["requests"]["resumptions"] == 1
        finally:
            await r.close()

    run(scenario())
