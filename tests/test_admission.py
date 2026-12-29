from __future__ import annotations

import asyncio

from conftest import make_backend, run

from concierge.admission import (background_wait_threshold, can_admit_priority,
                                 prompt_char_count, prompt_length_class,
                                 should_admit_background)
from concierge.scheduler import BackendScheduler, Job


def decide(**overrides) -> bool:
    values = dict(total_slots=4, foreground_running=2, background_running=0,
                  wait_seconds=60, prompt_chars=1000, max_tokens=1000)
    values.update(overrides)
    return should_admit_background(**values)


def test_owner_matrix_generalizes_across_slot_counts():
    # The exact four-slot sketch: 2/1/3 foreground jobs need 60/30/120 seconds.
    for foreground, threshold in ((2, 60), (1, 30), (3, 120)):
        for wait, expected in ((threshold - 0.001, False),
                               (threshold, True),
                               (threshold + 0.001, True)):
            assert decide(foreground_running=foreground,
                          wait_seconds=wait) is expected
    # With no foreground work, a free slot admits without a background wait.
    assert decide(foreground_running=0, wait_seconds=0) is True
    # One slot busy has no free slot, regardless of wait or prompt size.
    assert decide(total_slots=1, foreground_running=1,
                  wait_seconds=10_000, prompt_chars=0) is False
    # General N: the base doubles for each additional foreground job.
    for slots in range(1, 9):
        for foreground in range(slots + 1):
            if foreground == slots:
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=10_000) is False
                continue
            threshold = background_wait_threshold(foreground)
            if foreground == 0:
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=0) is True
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=-0.001) is False
            else:
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=threshold - 0.001) is False
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=threshold) is True
                assert decide(total_slots=slots, foreground_running=foreground,
                              wait_seconds=threshold + 0.001) is True


def test_full_occupancy_background_cap_and_idle_fifo_capacity():
    assert decide(total_slots=4, foreground_running=4, wait_seconds=999) is False
    assert decide(total_slots=4, foreground_running=1,
                  background_running=1, wait_seconds=999) is False
    assert decide(total_slots=2, foreground_running=1,
                  background_running=0, wait_seconds=30) is True
    assert decide(total_slots=2, foreground_running=0,
                  background_running=1, wait_seconds=0) is True


def test_short_prompt_and_small_output_get_earlier_admission():
    for prompt_chars, max_tokens, expected in (
            (256, 1000, True), (257, 1000, False),
            (1000, 256, True), (1000, 257, False),
            (1000, None, False)):
        assert decide(wait_seconds=0, prompt_chars=prompt_chars,
                      max_tokens=max_tokens) is expected
    assert decide(wait_seconds=59.999, prompt_chars=1000) is False
    assert decide(wait_seconds=60, prompt_chars=1000) is True
    # A short prompt still cannot bypass the one-background cap or full limit.
    assert decide(short_wait_seconds=0, wait_seconds=0,
                  background_running=1) is False
    assert decide(short_wait_seconds=0, wait_seconds=0,
                  foreground_running=4) is False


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


def test_pure_function_is_deterministic_for_custom_thresholds():
    first = decide(wait_base_seconds=7, short_wait_seconds=2,
                   wait_seconds=28, foreground_running=3)
    second = decide(wait_base_seconds=7, short_wait_seconds=2,
                    wait_seconds=28, foreground_running=3)
    assert first is second is True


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
