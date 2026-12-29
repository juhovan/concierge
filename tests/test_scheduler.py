from __future__ import annotations

import asyncio

from conftest import make_backend, run

from concierge.scheduler import BackendScheduler, Job


def job(lane: str, backend, resuming: bool = False, priority: int | None = None) -> Job:
    # lane keeps its original meaning (chat/bg registration); priority, when
    # not given explicitly, follows the lane the way the two-lane model did:
    # chat = 1, bg = 5.
    if priority is None:
        priority = 1 if lane == "chat" else 5
    item = Job(lane=lane, backend=backend,
               body={} if priority != 5 else {"messages": [{"content": "x" * 1000}]},
               model="m", upstream_model="m", session_header=None, priority=priority)
    item.resuming = resuming
    return item


async def wait_for(predicate, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


def test_chat_admitted_before_background():
    async def scenario():
        backend = make_backend("http://x/v1")
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            blocker = job("chat", backend)
            queued_bg = job("bg", backend)
            queued_chat = job("chat", backend)
            blocker_task = asyncio.create_task(scheduler.submit(blocker))
            await asyncio.wait_for(blocker.admit.wait(), 1)
            bg_task = asyncio.create_task(scheduler.submit(queued_bg))
            await asyncio.sleep(0.02)
            chat_task = asyncio.create_task(scheduler.submit(queued_chat))
            await asyncio.sleep(0.02)
            assert not queued_bg.admit.is_set() and not queued_chat.admit.is_set()

            await scheduler.release(blocker)
            await asyncio.wait_for(queued_chat.admit.wait(), 1)
            assert not queued_bg.admit.is_set()

            await scheduler.release(queued_chat)
            await asyncio.wait_for(queued_bg.admit.wait(), 1)
            await scheduler.release(queued_bg)
            await asyncio.gather(blocker_task, bg_task, chat_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_strict_priority_admission_between_levels():
    """A p=2 never runs ahead of a waiting p=1 — and a p=3 never ahead of p=2.

    pause_bg_during_chat off so the gate cannot stand in for the ordering:
    this tests the queue order itself, at a free-slot backend too."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=3, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            blocker = job("chat", backend)  # p1, takes one of three slots
            blocker_task = asyncio.create_task(scheduler.submit(blocker))
            await asyncio.wait_for(blocker.admit.wait(), 1)
            p3a = job("bg", backend, priority=3)
            p2 = job("bg", backend, priority=2)
            p3b = job("bg", backend, priority=3)
            tasks = [asyncio.create_task(scheduler.submit(item))
                     for item in (p3a, p2, p3b)]
            # The second free slot goes to the best waiting level: p2, even
            # though p3a submitted first.
            await asyncio.wait_for(p2.admit.wait(), 1)
            assert not p3a.admit.is_set() and not p3b.admit.is_set()

            await scheduler.release(blocker)
            # The freed slot: still nothing at p1 waits, so p3a (FIFO within
            # its level, submitted before p3b).
            await asyncio.wait_for(p3a.admit.wait(), 1)
            assert not p3b.admit.is_set()
            await scheduler.release(p3a)
            await scheduler.release(p2)
            await asyncio.wait_for(p3b.admit.wait(), 1)
            await scheduler.release(p3b)
            await asyncio.gather(blocker_task, *tasks)
        finally:
            await scheduler.stop()

    run(scenario())


def test_background_is_preempted_for_a_waiting_chat():
    async def scenario():
        backend = make_backend("http://x/v1")
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            running_bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(running_bg))
            await asyncio.wait_for(running_bg.admit.wait(), 1)
            # Preemption arms only after the job has a cancel id (first chunk).
            running_bg.started = True
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await wait_for(lambda: running_bg.preempt.is_set())
            assert not chat.admit.is_set()

            await scheduler.release(running_bg)
            await asyncio.wait_for(chat.admit.wait(), 1)
            await scheduler.release(chat)
            await asyncio.gather(bg_task, chat_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_priority_1_preempts_5_but_5_never_preempts_1():
    async def scenario():
        backend = make_backend("http://x/v1", limit=2, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            p5 = job("bg", backend)
            p1 = job("chat", backend)
            p5_task = asyncio.create_task(scheduler.submit(p5))
            await asyncio.wait_for(p5.admit.wait(), 1)
            p1_task = asyncio.create_task(scheduler.submit(p1))
            await asyncio.wait_for(p1.admit.wait(), 1)
            p5.started = True
            p1.started = True

            # A waiting p=5 cannot evict a running p=1 — nor anything at all,
            # since no running job sits strictly below it.
            p5b = job("bg", backend)
            p5b_task = asyncio.create_task(scheduler.submit(p5b))
            await asyncio.sleep(0.05)
            assert not p1.preempt.is_set() and not p5.preempt.is_set()

            # A waiting p=1 evicts the running p=5 (started, cancel-capable),
            # never its own kind.
            p1b = job("chat", backend)
            p1b_task = asyncio.create_task(scheduler.submit(p1b))
            await wait_for(lambda: p5.preempt.is_set())
            assert not p1.preempt.is_set()

            await scheduler.release(p5)
            await scheduler.release(p1)
            await scheduler.release(p1b)
            await scheduler.release(p5b)
            await asyncio.gather(p5_task, p1_task, p1b_task, p5b_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_resumed_jobs_are_admitted_before_queued_background():
    async def scenario():
        backend = make_backend("http://x/v1", limit=3)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            blocker = job("chat", backend)
            blocker_task = asyncio.create_task(scheduler.submit(blocker))
            await asyncio.wait_for(blocker.admit.wait(), 1)
            queued_bg = job("bg", backend)
            resumed = job("bg", backend, resuming=True)
            bg_task = asyncio.create_task(scheduler.submit(queued_bg))
            await asyncio.sleep(0.02)
            resume_task = asyncio.create_task(scheduler.submit(resumed))
            await asyncio.sleep(0.02)

            await scheduler.release(blocker)
            await asyncio.wait_for(resumed.admit.wait(), 1)
            assert not queued_bg.admit.is_set()
            await scheduler.release(resumed)
            await asyncio.wait_for(queued_bg.admit.wait(), 1)
            await scheduler.release(queued_bg)
            await asyncio.gather(blocker_task, bg_task, resume_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_a_preempted_job_is_requeued_not_admitted_on_resume():
    """The resumed segment reuses the job that was preempted (the router's `_run_job`).

    Its `admit` event is still set from the preempted segment, so without a clear
    at submit the waiter returns at once and the resumed background generation
    runs beside the chat that took the only slot; an admission after the release
    would then leak the slot.
    """
    async def scenario():
        backend = make_backend("http://x/v1")
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(bg))
            await asyncio.wait_for(bg.admit.wait(), 1)
            bg.started = True  # first chunk arrived: the cancel id exists
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await wait_for(lambda: bg.preempt.is_set())

            # The router's _run_job: the preempted segment releases, then the same
            # job is submitted again with resuming=True.
            await scheduler.release(bg)
            await asyncio.wait_for(chat.admit.wait(), 1)
            bg.preempt.clear()
            bg.resuming = True
            resume_task = asyncio.create_task(scheduler.submit(bg))
            await asyncio.sleep(0.02)

            # Queued behind the chat, not admitted beside it.
            assert list(scheduler._resume) == [bg]
            assert not bg.admit.is_set()
            assert bg not in scheduler._running

            await scheduler.release(chat)
            await asyncio.wait_for(bg.admit.wait(), 1)
            assert scheduler._running == [bg]  # the slot is held exactly once

            await scheduler.release(bg)
            assert scheduler._running == []
            await asyncio.gather(bg_task, chat_task, resume_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_unstarted_or_non_preemptable_background_is_not_preempted():
    async def scenario():
        backend = make_backend("http://x/v1")
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            running = job("bg", backend)
            task = asyncio.create_task(scheduler.submit(running))
            await asyncio.wait_for(running.admit.wait(), 1)
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.sleep(0.05)
            assert not running.preempt.is_set()  # started is False: no cancel id yet
            await scheduler.release(running)
            await asyncio.wait_for(chat.admit.wait(), 1)
            await scheduler.release(chat)
            await asyncio.gather(task, chat_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_preempt_disabled_backend_never_preempts():
    async def scenario():
        backend = make_backend("http://x/v1", preempt=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            running = job("bg", backend)
            task = asyncio.create_task(scheduler.submit(running))
            await asyncio.wait_for(running.admit.wait(), 1)
            running.started = True
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.sleep(0.05)
            assert not running.preempt.is_set()
            await scheduler.release(running)
            await asyncio.wait_for(chat.admit.wait(), 1)
            await scheduler.release(chat)
            await asyncio.gather(task, chat_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_top_priority_job_is_never_preemptable():
    async def scenario():
        backend = make_backend("http://x/v1")
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            top = job("bg", backend, priority=1)  # bg lane, but level 1
            task = asyncio.create_task(scheduler.submit(top))
            await asyncio.wait_for(top.admit.wait(), 1)
            top.started = True
            assert not top.preemptable  # level 1 is the floor: not a victim
            await scheduler.release(top)
            await asyncio.gather(task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_waiting_foreground_queue_keeps_priority_over_p5():
    async def scenario():
        backend = make_backend("http://x/v1", limit=4, bg_short_wait_seconds=0)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = job("chat", backend, priority=1)
            foreground_task = asyncio.create_task(scheduler.submit(foreground))
            await asyncio.wait_for(foreground.admit.wait(), 1)
            background = job("bg", backend, priority=5)
            background_task = asyncio.create_task(scheduler.submit(background))
            await asyncio.sleep(0.02)
            # The short p5 would otherwise be immediately eligible, but a
            # waiting p2 must retain its strict-priority place.
            waiting = job("bg", backend, priority=2)
            waiting_task = asyncio.create_task(scheduler.submit(waiting))
            await asyncio.sleep(0.03)
            assert not background.admit.is_set()
            assert not waiting.admit.is_set()  # pause gate holds p2 while p1 runs
            assert list(scheduler._q[5]) == [background]
            assert list(scheduler._q[2]) == [waiting]

            await scheduler.release(foreground)
            await asyncio.wait_for(waiting.admit.wait(), 1)
            assert not background.admit.is_set()
            await scheduler.release(waiting)
            await asyncio.wait_for(background.admit.wait(), 1)
            await scheduler.release(background)
            await asyncio.gather(foreground_task, background_task, waiting_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_new_background_jobs_wait_while_a_chat_runs():
    """`pause_bg_during_chat` (on by default) on a multi-slot engine."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=2)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.wait_for(chat.admit.wait(), 1)
            bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(bg))
            await asyncio.sleep(0.02)
            # A slot is free, and the bg job still waits: the chat owns the engine.
            assert not bg.admit.is_set()
            assert scheduler.snapshot()["bg_paused"] is True

            await scheduler.release(chat)
            await asyncio.wait_for(bg.admit.wait(), 1)  # woken by the release, not a poll
            assert scheduler.snapshot()["bg_paused"] is False
            await scheduler.release(bg)
            await asyncio.gather(chat_task, bg_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_the_pause_holds_new_bg_but_not_a_resumed_segment():
    """A resume retains priority, but still obeys the new reserve and one-lower rules."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=3)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.wait_for(chat.admit.wait(), 1)
            new_bg = job("bg", backend)
            resumed = job("bg", backend, resuming=True)
            bg_task = asyncio.create_task(scheduler.submit(new_bg))
            resume_task = asyncio.create_task(scheduler.submit(resumed))
            await asyncio.sleep(0.02)

            # p1 + one resumed p5 leaves the reserve slot unused; another p5 waits.
            await asyncio.wait_for(resumed.admit.wait(), 1)
            assert not new_bg.admit.is_set()
            assert list(scheduler._q[5]) == [new_bg]
            assert [item.priority for item in scheduler._running] == [1, 5]

            await scheduler.release(chat)
            # With p1 gone, the queued new p5 may join the resumed p5.
            await asyncio.wait_for(new_bg.admit.wait(), 1)
            assert len(scheduler._running) == 2
            for item in list(scheduler._running):
                await scheduler.release(item)
            await asyncio.gather(chat_task, bg_task, resume_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_pause_generalizes_to_running_middle_priority():
    """The generalized gate: a running p=2 holds new p=3..5 submissions but
    admits p=1 beside it; the held p=3 must not preempt the running p=2."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=2)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            p2 = job("bg", backend, priority=2)
            p2_task = asyncio.create_task(scheduler.submit(p2))
            await asyncio.wait_for(p2.admit.wait(), 1)
            p2.started = True
            p3 = job("bg", backend, priority=3)
            p3_task = asyncio.create_task(scheduler.submit(p3))
            await asyncio.sleep(0.02)
            assert not p3.admit.is_set()          # gate: below the running level
            assert not p2.preempt.is_set()        # a gated job does not preempt
            assert scheduler.snapshot()["bg_paused"] is True

            p1 = job("bg", backend, priority=1)
            p1_task = asyncio.create_task(scheduler.submit(p1))
            # At/above the gate flows into the free slot immediately.
            await asyncio.wait_for(p1.admit.wait(), 1)

            await scheduler.release(p1)
            await scheduler.release(p2)
            await asyncio.wait_for(p3.admit.wait(), 1)
            await scheduler.release(p3)
            await asyncio.gather(p2_task, p3_task, p1_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_pause_disabled_admits_background_beside_a_chat():
    async def scenario():
        backend = make_backend("http://x/v1", limit=3, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.wait_for(chat.admit.wait(), 1)
            bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(bg))
            await asyncio.wait_for(bg.admit.wait(), 1)  # no wait threshold
            assert scheduler.snapshot()["bg_paused"] is False
            second = job("bg", backend)
            second_task = asyncio.create_task(scheduler.submit(second))
            await asyncio.sleep(0.02)
            assert not second.admit.is_set()  # one background beside foreground
            await scheduler.release(bg)
            await asyncio.wait_for(second.admit.wait(), 1)
            await scheduler.release(second)
            await scheduler.release(chat)
            await asyncio.gather(chat_task, bg_task, second_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_single_slot_backend_never_deadlocks_on_the_pause():
    """limit 1: the gate is a no-op, and bg is still admitted once no chat runs."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=1)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            bg_first = job("bg", backend)
            first_task = asyncio.create_task(scheduler.submit(bg_first))
            await asyncio.wait_for(bg_first.admit.wait(), 1)
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.sleep(0.02)
            queued_bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(queued_bg))
            await asyncio.sleep(0.02)
            assert not chat.admit.is_set() and not queued_bg.admit.is_set()

            await scheduler.release(bg_first)
            await asyncio.wait_for(chat.admit.wait(), 1)  # the chat never waits on bg
            await scheduler.release(chat)
            await asyncio.wait_for(queued_bg.admit.wait(), 1)
            await scheduler.release(queued_bg)
            await asyncio.gather(first_task, chat_task, bg_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_limit_is_shared_across_priorities():
    async def scenario():
        backend = make_backend("http://x/v1", limit=3, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            jobs = [job("bg", backend, priority=level) for level in (1, 2, 3, 4, 5)]
            tasks = [asyncio.create_task(scheduler.submit(item)) for item in jobs]
            await asyncio.wait_for(jobs[0].admit.wait(), 1)
            await asyncio.wait_for(jobs[1].admit.wait(), 1)
            await asyncio.sleep(0.05)
            assert len(scheduler._running) == 2  # p1 + p2; the reserve is intact
            snap = scheduler.snapshot()
            assert snap["by_priority"] == {
                "1": {"in_flight": 1, "queued": 0},
                "2": {"in_flight": 1, "queued": 0},
                "3": {"in_flight": 0, "queued": 1},
                "4": {"in_flight": 0, "queued": 1},
                "5": {"in_flight": 0, "queued": 1},
            }
            # p3 is below the running p2 while p1 also runs: the one-lower
            # rule blocks it until one of those better jobs releases.
            assert not jobs[2].admit.is_set()
            for item in list(scheduler._running):
                await scheduler.release(item)
            for item in jobs[2:]:
                await asyncio.wait_for(item.admit.wait(), 1)
                await scheduler.release(item)
            await asyncio.gather(*tasks)
        finally:
            await scheduler.stop()

    run(scenario())


def test_p1_can_fill_all_slots_but_lower_priorities_leave_one_free():
    async def scenario():
        backend = make_backend("http://x/v1", limit=4, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = [job("chat", backend, priority=1) for _ in range(4)]
            # Equal-priority lower jobs may share the three non-reserved slots;
            # mixed lower priorities are constrained by the best running job.
            lower = [job("bg", backend, priority=2) for _ in range(4)]
            tasks = [asyncio.create_task(scheduler.submit(item))
                     for item in foreground + lower]
            await asyncio.sleep(0.05)
            assert [item.priority for item in scheduler._running] == [1, 1, 1, 1]
            assert all(not item.admit.is_set() for item in lower)
            for item in foreground:
                await scheduler.release(item)
            # Three lower-priority jobs fill the three non-reserved slots.
            for item in lower[:3]:
                await asyncio.wait_for(item.admit.wait(), 1)
            await asyncio.sleep(0.02)
            assert not lower[3].admit.is_set()
            assert len(scheduler._running) == 3
            for item in list(scheduler._running):
                await scheduler.release(item)
            await asyncio.wait_for(lower[3].admit.wait(), 1)
            await scheduler.release(lower[3])
            await asyncio.gather(*tasks)
        finally:
            await scheduler.stop()

    run(scenario())


def test_one_lower_priority_job_beside_foreground_includes_resumes():
    async def scenario():
        backend = make_backend("http://x/v1", limit=4, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = job("chat", backend, priority=1)
            first = job("bg", backend, priority=5)
            resumed = job("bg", backend, priority=5, resuming=True)
            second = job("bg", backend, priority=5)
            foreground_task = asyncio.create_task(scheduler.submit(foreground))
            await asyncio.wait_for(foreground.admit.wait(), 1)
            first_task = asyncio.create_task(scheduler.submit(first))
            await asyncio.wait_for(first.admit.wait(), 1)
            resumed_task = asyncio.create_task(scheduler.submit(resumed))
            second_task = asyncio.create_task(scheduler.submit(second))
            await asyncio.sleep(0.03)
            # p1 + the pre-existing p5 already consume the one lower-priority
            # place. Neither the resumed segment nor a new p5 may join them.
            assert not resumed.admit.is_set()
            assert not second.admit.is_set()
            assert [item.priority for item in scheduler._running] == [1, 5]

            # Releasing the pre-existing p5 lets exactly one replacement run
            # beside p1; the other p5 remains blocked.
            await scheduler.release(first)
            await asyncio.wait_for(resumed.admit.wait(), 1)
            await asyncio.sleep(0.02)
            assert not second.admit.is_set()
            assert [item.priority for item in scheduler._running] == [1, 5]
            await scheduler.release(resumed)
            await asyncio.wait_for(second.admit.wait(), 1)
            await scheduler.release(second)
            await asyncio.gather(foreground_task, first_task, resumed_task, second_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_limit_four_reserve_blocks_low_priority_but_allows_p1():
    backend = make_backend("http://x/v1", limit=4, pause_bg_during_chat=False)
    scheduler = BackendScheduler(backend)
    scheduler._running = [job("bg", backend, priority=5) for _ in range(3)]
    low = job("bg", backend, priority=5)
    middle = job("bg", backend, priority=3)
    scheduler._q[5].append(low)
    scheduler._q[3].append(middle)

    # Both the middle-priority and lowest-priority candidates see three
    # running jobs: one of four slots must remain available for p1.
    assert scheduler._pick() is None
    scheduler._q[3].clear()
    assert scheduler._pick() is None
    assert not scheduler._can_admit(low)
    assert not scheduler._can_admit(middle)

    # p1 ignores the reserve and can take the fourth slot.
    foreground = job("chat", backend, priority=1)
    scheduler._q[1].append(foreground)
    assert scheduler._pick() is foreground
    assert scheduler._can_admit(foreground)


def test_limit_one_admission_is_not_blocked_by_reserve():
    backend = make_backend("http://x/v1", limit=1, pause_bg_during_chat=False)
    scheduler = BackendScheduler(backend)
    background = job("bg", backend, priority=5)
    scheduler._q[5].append(background)
    assert scheduler._pick() is background


def test_delayed_p5_still_cannot_consume_reserved_slot():
    backend = make_backend("http://x/v1", limit=4, bg_wait_base_seconds=0.01,
                           bg_short_wait_seconds=100)
    scheduler = BackendScheduler(backend)
    scheduler._running = [job("chat", backend, priority=1) for _ in range(3)]
    background = job("bg", backend, priority=5)
    background.queued_at = 0.0
    scheduler._q[5].append(background)

    # The long-prompt wait has elapsed, but three running jobs already fill
    # all non-reserved capacity.
    assert scheduler._background_due(background, 1.0)
    assert scheduler._pick_background(1.0) is None
    assert list(scheduler._q[5]) == [background]


def test_resumed_p5_cannot_consume_reserved_slot():
    backend = make_backend("http://x/v1", limit=4, pause_bg_during_chat=False)
    scheduler = BackendScheduler(backend)
    scheduler._running = [job("bg", backend, priority=5) for _ in range(3)]
    resumed = job("bg", backend, priority=5, resuming=True)
    scheduler._resume.append(resumed)

    assert scheduler._pick() is None
    assert list(scheduler._resume) == [resumed]


def test_preemption_is_skipped_when_reserve_would_still_block():
    backend = make_backend("http://x/v1", limit=4, pause_bg_during_chat=False)
    scheduler = BackendScheduler(backend)
    running = [job("bg", backend, priority=2) for _ in range(3)]
    running.append(job("bg", backend, priority=5))
    for item in running:
        item.started = True
    scheduler._running = running
    candidate = job("bg", backend, priority=2)
    scheduler._q[2].append(candidate)

    # Removing only the p5 victim would leave three p2 jobs running. At limit
    # four, non-p1 admission still needs one slot below that occupancy.
    scheduler._preempt_lower_priority()
    assert scheduler.preemptions == 0
    assert not running[-1].preempt.is_set()


def test_unexposed_levels_snap_to_the_nearest_exposed_one():
    async def scenario():
        backend = make_backend("http://x/v1", limit=1, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend, priorities=(1, 5))
        await scheduler.start()
        try:
            assert scheduler.level_for(3) == 1  # tie: better urgency wins
            assert scheduler.level_for(4) == 5
            p4 = job("bg", backend, priority=4)
            task = asyncio.create_task(scheduler.submit(p4))
            await asyncio.wait_for(p4.admit.wait(), 1)
            assert p4.priority == 5  # snapped at submit; stats see one key set
            assert set(scheduler.snapshot()["by_priority"]) == {"1", "5"}
            await scheduler.release(p4)
            await asyncio.gather(task)
        finally:
            await scheduler.stop()

    run(scenario())
