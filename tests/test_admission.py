from __future__ import annotations

import asyncio
import random
import time

from conftest import make_backend, run

from concierge.admission import (can_admit_priority, hold_seconds, prompt_char_count,
                                 prompt_length_class)
from concierge.scheduler import BackendScheduler, Job


def test_hold_doubles_per_better_job_and_short_prompts_have_their_own():
    assert [hold_seconds(n) for n in range(5)] == [0, 30, 60, 120, 240]
    assert hold_seconds(3, wait_base_seconds=7) == 28
    assert hold_seconds(3, short=True) == 0
    assert hold_seconds(3, short=True, short_wait_seconds=2) == 2
    assert hold_seconds(0, short=True, short_wait_seconds=2) == 0


def test_prompt_classification_handles_chat_completion_and_multimodal_bodies():
    assert prompt_char_count({"messages": [
        {"role": "user", "content": "abc"},
        {"role": "user", "content": [{"type": "text", "text": "de"},
                                     {"type": "image_url", "image_url": {"url": "x"*100}}]},
    ]}) == 5
    assert prompt_char_count({"prompt": "hello"}) == 5
    assert prompt_char_count({"prompt": [{"type": "text", "text": "hello"},
                                         {"type": "text", "text": " world"}]}) == 11
    assert prompt_length_class({"prompt": ["x" * 300]}) == "long"
    assert prompt_length_class({"messages": [{"content": "x"*300}], "max_tokens": 20}) == "short"
    assert prompt_length_class({"messages": [{"content": "x"*300}],
                                "max_completion_tokens": 300}) == "long"
    assert prompt_length_class({"messages": [{"content": "x"*300}],
                                "max_tokens": True}) == "long"


def test_priority_headroom_and_lower_priority_matrix():
    for slots in (1, 2, 4, 8):
        reserve = int(slots > 1)
        for running_count in range(slots + 1):
            running = [2] * running_count
            expected = (running_count < slots if slots == 1
                        else running_count < slots - reserve)
            assert can_admit_priority(total_slots=slots, priority=3,
                                      running_priorities=running) is expected
            assert can_admit_priority(total_slots=slots, priority=1,
                                      running_priorities=running) is (running_count < slots)

    # The best running priority determines which jobs count as lower priority.
    assert can_admit_priority(total_slots=4, priority=4, running_priorities=[1]) is True
    assert can_admit_priority(total_slots=4, priority=4, running_priorities=[1, 4]) is False
    assert can_admit_priority(total_slots=4, priority=4, running_priorities=[2, 3]) is False
    assert can_admit_priority(total_slots=4, priority=2, running_priorities=[2, 4]) is True
    assert can_admit_priority(total_slots=4, priority=4, running_priorities=[4, 5]) is True
    # Resumed jobs have no special status in this pure occupancy calculation.
    assert can_admit_priority(total_slots=4, priority=5, running_priorities=[1, 5]) is False


def make_job(backend, body=None):
    return Job(lane="bg", backend=backend, body=body or {"messages": [{"content": "x"*1000}]},
               model="m", upstream_model="m", session_header=None, priority=5)


def test_scheduler_admits_only_at_threshold_and_keeps_fifo():
    async def scenario():
        backend = make_backend("http://x/v1", limit=3, bg_short_wait_seconds=1,
                               bg_wait_base_seconds=0.1)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = make_job(backend, {"messages": [{"content": "foreground"}]})
            foreground.priority = 1
            task = asyncio.create_task(scheduler.submit(foreground))
            await asyncio.wait_for(foreground.admit.wait(), 1)
            first = make_job(backend)
            second = make_job(backend)
            tasks = [asyncio.create_task(scheduler.submit(item))
                     for item in (first, second)]
            await asyncio.sleep(0.02)
            assert not first.admit.is_set() and not second.admit.is_set()
            await asyncio.wait_for(first.admit.wait(), 1)
            assert not second.admit.is_set()
            await scheduler.release(first)
            await asyncio.wait_for(second.admit.wait(), 1)
            await scheduler.release(second)
            await scheduler.release(foreground)
            await asyncio.gather(task, *tasks)
        finally:
            await scheduler.stop()

    run(scenario())


def test_scheduler_short_prompt_is_immediate_and_background_is_capped():
    async def scenario():
        backend = make_backend("http://x/v1", limit=3, bg_short_wait_seconds=0)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = make_job(backend, {"messages": [{"content": "foreground"}]})
            foreground.priority = 1
            foreground_task = asyncio.create_task(scheduler.submit(foreground))
            await asyncio.wait_for(foreground.admit.wait(), 1)
            first = make_job(backend, {"messages": [{"content": "hi"}]})
            second = make_job(backend, {"messages": [{"content": "hello"}]})
            first_task = asyncio.create_task(scheduler.submit(first))
            await asyncio.wait_for(first.admit.wait(), 1)
            second_task = asyncio.create_task(scheduler.submit(second))
            await asyncio.sleep(0.03)
            assert not second.admit.is_set()
            assert [item.priority for item in scheduler._running] == [1, 5]
            await scheduler.release(first)
            await asyncio.wait_for(second.admit.wait(), 1)
            await scheduler.release(second)
            await scheduler.release(foreground)
            await asyncio.gather(foreground_task, first_task, second_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_scheduler_never_admits_background_beside_a_full_single_slot():
    async def scenario():
        backend = make_backend("http://x/v1", limit=1, bg_short_wait_seconds=0)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            foreground = make_job(backend)
            foreground.priority = 1
            task = asyncio.create_task(scheduler.submit(foreground))
            await asyncio.wait_for(foreground.admit.wait(), 1)
            background = make_job(backend, {"messages": [{"content": "hi"}]})
            bg_task = asyncio.create_task(scheduler.submit(background))
            await asyncio.sleep(0.03)
            assert not background.admit.is_set()
            await scheduler.release(foreground)
            await asyncio.wait_for(background.admit.wait(), 1)
            await scheduler.release(background)
            await asyncio.gather(task, bg_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_every_held_level_is_admitted_and_a_better_one_never_waits_longer():
    """p2-p4 used to wait for a running p1 to end, while p5 got in after its threshold."""
    async def admitted_after(priority: int) -> float:
        backend = make_backend("http://x/v1", limit=4, bg_wait_base_seconds=0.1)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            running = make_job(backend)
            running.priority = 1
            await scheduler.submit(running)
            await asyncio.wait_for(running.admit.wait(), 1)
            waiting = make_job(backend)
            waiting.priority = priority
            await scheduler.submit(waiting)
            await asyncio.wait_for(waiting.admit.wait(), 1)
            return time.monotonic() - waiting.queued_at
        finally:
            await scheduler.stop()

    waits = [run(admitted_after(priority)) for priority in (2, 3, 4, 5)]
    assert all(0.1 <= wait < 0.3 for wait in waits), waits


def test_random_schedules_keep_the_invariants():
    """Nobody overtakes a better level, the occupancy rules hold, all jobs finish."""
    async def scenario(seed: int):
        rng = random.Random(seed)
        backend = make_backend("http://x/v1", limit=rng.choice((1, 2, 4)), cancel="none",
                               resume=False, preempt=False, bg_wait_base_seconds=0.002)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        admitted: list[Job] = []
        pick = scheduler._pick

        def checked_pick():
            waiting = [item.priority for queue in scheduler._q.values() for item in queue]
            before = [item.priority for item in scheduler._running]
            picked = pick()
            if picked is not None:
                assert picked.priority == min(waiting)
                assert can_admit_priority(total_slots=backend.limit, priority=picked.priority,
                                          running_priorities=before)
                admitted.append(picked)
            return picked

        scheduler._pick = checked_pick

        async def client():
            await asyncio.sleep(rng.random() * 0.03)
            item = make_job(backend)
            item.priority = rng.randint(1, 5)
            await scheduler.submit(item)
            await item.admit.wait()
            await asyncio.sleep(rng.random() * 0.004)
            await scheduler.release(item)

        try:
            await asyncio.wait_for(asyncio.gather(*(client() for _ in range(40))), 20)
            assert len(admitted) == 40
            assert not scheduler._running and not scheduler._task.done()
        finally:
            await scheduler.stop()

    for seed in range(15):
        run(scenario(seed))
