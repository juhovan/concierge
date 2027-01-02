"""`quiet_seconds`, `fill_slots` and `prompt_reads_wait`: when work of a worse
priority may run around better work."""

from __future__ import annotations

import asyncio
import itertools
import time

import pytest
from conftest import make_backend, run

from concierge.prompts import Prompt, PromptMemory
from concierge.scheduler import BackendScheduler, Job

LONG = "x" * 1000
NUMBER = itertools.count()


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def job(backend, priority: int, *messages: dict, resuming: bool = False) -> Job:
    # Without messages: a long prompt that no other job has.
    item = Job(backend=backend, body={"messages": list(messages) or [user(f"{next(NUMBER)}{LONG}")]},
               model="m", upstream_model="m", session_header=None, priority=priority)
    item.resuming = resuming
    return item


def scenario(check, **overrides) -> None:
    async def body():
        backend = make_backend("http://x/v1", **overrides)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            await check(backend, scheduler)
        finally:
            await scheduler.stop()
    run(body())


async def admitted(item: Job, within: float = 1.0) -> bool:
    try:
        await asyncio.wait_for(item.admit.wait(), within)
    except TimeoutError:
        return False
    return True


async def start(scheduler, item: Job) -> Job:
    await scheduler.submit(item)
    assert await admitted(item)
    return item


async def finish(scheduler, item: Job) -> None:
    item.record_output(time.monotonic())
    await scheduler.release(item)


@pytest.mark.parametrize("resuming", [False, True])
def test_worse_work_waits_out_the_quiet_time(resuming):
    async def check(backend, scheduler):
        better = await start(scheduler, job(backend, 1))
        worse = job(backend, 5, resuming=resuming)
        await scheduler.submit(worse)
        await finish(scheduler, better)
        assert scheduler.bg_paused()
        assert not await admitted(worse, 0.15)
        assert await admitted(worse, 0.5)  # by itself, without another event
        assert not scheduler.bg_paused()
    scenario(check, limit=1, quiet_seconds=0.3)


def test_the_next_turn_finds_the_engine_free_and_restarts_the_quiet_time():
    async def check(backend, scheduler):
        turn = await start(scheduler, job(backend, 1))
        worse = job(backend, 5, resuming=True)
        await scheduler.submit(worse)
        for _ in range(3):
            await finish(scheduler, turn)
            await asyncio.sleep(0.15)
            turn = await start(scheduler, job(backend, 1))
        assert not worse.admit.is_set()
        assert scheduler.preemptions == 0
    scenario(check, limit=1, quiet_seconds=0.3)


def test_quiet_time_holds_only_worse_work():
    async def check(backend, scheduler):
        await finish(scheduler, await start(scheduler, job(backend, 3)))
        same = job(backend, 3)
        await scheduler.submit(same)
        assert await admitted(same, 0.1)
        await finish(scheduler, same)
        better = job(backend, 2)
        await scheduler.submit(better)
        assert await admitted(better, 0.1)
    scenario(check, limit=1, quiet_seconds=5)


def test_a_preempted_segment_starts_no_quiet_time():
    async def check(backend, scheduler):
        cut = await start(scheduler, job(backend, 3))
        cut.preempted = True
        await scheduler.release(cut)
        worse = job(backend, 5)
        await scheduler.submit(worse)
        assert await admitted(worse, 0.1)
    scenario(check, limit=1, quiet_seconds=5)


def test_held_work_does_not_preempt():
    async def check(backend, scheduler):
        scheduler._ended[1] = time.monotonic()
        running = job(backend, 5)
        running.started = True
        scheduler._running.append(running)
        running.scheduler = scheduler
        middle = job(backend, 3)
        await scheduler.submit(middle)
        await asyncio.sleep(0.1)
        assert not running.preempt.is_set()
        await asyncio.sleep(0.3)  # the quiet time is over: now it may
        assert running.preempt.is_set()
    scenario(check, limit=1, quiet_seconds=0.3)


def test_a_hold_that_ends_between_two_looks_is_not_lost():
    """Whatever instant a step looks at, a waiting job starts or gets a wake-up."""
    async def check(backend, scheduler):
        worse = job(backend, 5)
        scheduler._ended[1] = 100.0
        scheduler._q[5].append(worse)
        end = 100.0 + backend.quiet_seconds
        assert scheduler._pick(end - 1e-6) is None
        assert scheduler._wake_at(end - 1e-6) == end
        assert scheduler._pick(end) is worse
    async def body():
        backend = make_backend("http://x/v1", limit=1, quiet_seconds=5)
        await check(backend, BackendScheduler(backend))
    run(body())


def test_fill_slots_uses_every_slot_at_any_level():
    async def check(backend, scheduler):
        for priority in (5, 5, 5, 5):
            await start(scheduler, job(backend, priority))
        waiting = job(backend, 5)
        await scheduler.submit(waiting)
        best = job(backend, 1)
        await scheduler.submit(best)
        assert not await admitted(best, 0.05)
        await finish(scheduler, scheduler._running[0])
        assert await admitted(best) and not waiting.admit.is_set()
    scenario(check, limit=4, cancel="none", resume=False, preempt=False, fill_slots=True)


SHARED = dict(limit=4, cancel="none", resume=False, preempt=False,
              fill_slots=True, prompt_reads_wait=True)


def test_a_long_read_waits_for_better_work_however_long_it_takes():
    async def check(backend, scheduler):
        better = await start(scheduler, job(backend, 1))
        worse = job(backend, 5)
        await scheduler.submit(worse)
        assert not await admitted(worse, 0.2)
        await finish(scheduler, better)
        assert not await admitted(worse, 0.05)
        assert await admitted(worse)
    scenario(check, **SHARED, quiet_seconds=0.15, bg_wait_base_seconds=0)


def test_a_small_output_limit_does_not_make_a_long_read_short():
    async def check(backend, scheduler):
        await start(scheduler, job(backend, 1))
        worse = job(backend, 5)
        worse.body["max_tokens"] = 1
        await scheduler.submit(worse)
        assert not await admitted(worse, 0.05)
    scenario(check, **SHARED)


def test_a_next_turn_with_little_to_read_joins_better_work():
    async def check(backend, scheduler):
        turns = [user(LONG)]
        await finish(scheduler, await start(scheduler, job(backend, 5, *turns)))
        await start(scheduler, job(backend, 1))
        small = job(backend, 5, *turns, assistant(LONG), user("go on"))
        large = job(backend, 5, *turns, assistant(LONG), user(LONG))
        await scheduler.submit(large)
        await scheduler.submit(small)
        assert await admitted(small, 0.1)  # past the held one before it
        assert not large.admit.is_set()
    scenario(check, **SHARED, quiet_seconds=5)


def test_held_work_keeps_its_place_in_line():
    async def check(backend, scheduler):
        better = await start(scheduler, job(backend, 1))
        first, second = job(backend, 5), job(backend, 5)
        await scheduler.submit(first)
        await scheduler.submit(second)
        for _ in range(3):
            await start(scheduler, job(backend, 1))
        await finish(scheduler, better)
        for running in list(scheduler._running[:-1]):
            scheduler._running.remove(running)
        await finish(scheduler, scheduler._running[0])
        assert await admitted(first) and await admitted(second)
        assert scheduler._running.index(first) < scheduler._running.index(second)
    scenario(check, **SHARED)


def unread(memory: PromptMemory, *messages: dict, tools=None) -> float:
    return memory.unread_chars(Prompt({"messages": list(messages), "tools": tools}, "m"))


def test_prompt_memory():
    memory = PromptMemory(conversations=2)
    first = [user(LONG), assistant(LONG), user(LONG)]
    assert unread(memory, *first) > 3000
    memory.remember(Prompt({"messages": first}, "m"))
    assert unread(memory, *first) == 0
    assert unread(memory, *first, assistant(LONG)) == 0
    assert unread(memory, *first, assistant(LONG), user("hi")) < 50
    # Only the answer itself is known, not a later one.
    assert unread(memory, *first, assistant("a"), user("b"), assistant(LONG)) > 1000
    # A changed start is a new prompt: an edited message, other tools.
    assert unread(memory, user("y" + LONG), *first[1:]) > 3000
    assert unread(memory, *first, tools=[{"name": "t"}]) > 3000
    picture = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}
    assert unread(memory, *first, assistant("a"), picture) == float("inf")


def test_prompt_memory_keeps_one_entry_per_conversation():
    memory = PromptMemory(conversations=2)
    chat = [user("a")]
    for turn in range(5):
        memory.remember(Prompt({"messages": chat}, "m"))
        chat = [*chat, assistant("b"), user(f"c{turn}")]
    assert len(memory._read) == 1
    for name in ("d", "e"):
        memory.remember(Prompt({"messages": [user(name)]}, "m"))
    assert unread(memory, user("d")) == 0 and unread(memory, *chat[:-2]) > 0


def test_prompt_survives_odd_bodies():
    for body in ({}, {"messages": None}, {"messages": ["x", 1]}, {"prompt": ["a", "b"]},
                 {"messages": [user("\ud800")]}):
        assert PromptMemory().unread_chars(Prompt(body, "m")) >= 0
