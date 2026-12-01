from __future__ import annotations

import asyncio

from conftest import make_backend, run

from concierge.scheduler import BackendScheduler, Job


def job(lane: str, backend, resuming: bool = False) -> Job:
    item = Job(lane=lane, backend=backend, body={}, model="m", upstream_model="m",
               session_header=None)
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


def test_resumed_jobs_are_admitted_before_queued_background():
    async def scenario():
        backend = make_backend("http://x/v1")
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
    """The named decision: a resume finishes work that already started."""
    async def scenario():
        backend = make_backend("http://x/v1", limit=2)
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

            # The free second slot goes to the resumed segment, never to the new bg job.
            await asyncio.wait_for(resumed.admit.wait(), 1)
            assert not new_bg.admit.is_set()
            assert list(scheduler._bg) == [new_bg]

            await scheduler.release(resumed)
            await scheduler.release(chat)
            await asyncio.wait_for(new_bg.admit.wait(), 1)
            await scheduler.release(new_bg)
            await asyncio.gather(chat_task, bg_task, resume_task)
        finally:
            await scheduler.stop()

    run(scenario())


def test_pause_disabled_admits_background_beside_a_chat():
    async def scenario():
        backend = make_backend("http://x/v1", limit=2, pause_bg_during_chat=False)
        scheduler = BackendScheduler(backend)
        await scheduler.start()
        try:
            chat = job("chat", backend)
            chat_task = asyncio.create_task(scheduler.submit(chat))
            await asyncio.wait_for(chat.admit.wait(), 1)
            bg = job("bg", backend)
            bg_task = asyncio.create_task(scheduler.submit(bg))
            await asyncio.wait_for(bg.admit.wait(), 1)  # the old behaviour
            assert scheduler.snapshot()["bg_paused"] is False
            await scheduler.release(bg)
            await scheduler.release(chat)
            await asyncio.gather(chat_task, bg_task)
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
