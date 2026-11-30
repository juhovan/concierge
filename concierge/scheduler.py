"""Per-backend admission control: in-flight limit, chat-before-background, preemption."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque

from .config import Backend
from .sse import Accumulator


class Job:
    """One client request. Background jobs may be preempted and resumed in place."""

    def __init__(self, lane: str, backend: Backend, body: dict, model: str, upstream_model: str,
                 session_header: str | None) -> None:
        self.lane = lane
        self.backend = backend
        self.body = body
        self.model = model
        self.upstream_model = upstream_model
        self.session_header = session_header
        self.completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.accum = Accumulator()
        self.admit = asyncio.Event()
        self.preempt = asyncio.Event()
        self.scheduler: BackendScheduler | None = None
        self.resuming = False
        self.started = False          # first upstream chunk seen: the cancel id exists
        self.jid: str | None = None
        self.preempted = False
        self.segment_finished = False
        self.saw_done = False
        self.role_skipped = False
        self.abandoned = False
        self.failed_sent = False
        self.error: tuple[int, object] | None = None

    @property
    def preemptable(self) -> bool:
        return (
            self.lane == "bg"
            and self.backend.preempt
            and self.backend.can_cancel
            and self.started
            and not self.accum.tool_calls
            and not self.segment_finished
        )


class BackendScheduler:
    """Admits jobs to one backend.

    Order: chat, resumed background, queued background. When every slot is busy
    with preemptable background work, a waiting chat preempts one.
    """

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self._cond = asyncio.Condition()
        self._running: list[Job] = []
        self._chat: deque[Job] = deque()
        self._resume: deque[Job] = deque()
        self._bg: deque[Job] = deque()
        self._task: asyncio.Task | None = None
        self.preemptions = 0  # preempt.set() triggers; the landing page counter

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name=f"concierge-sched-{self.backend.name}")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def submit(self, job: Job) -> None:
        """Queue the job. The caller waits on `job.admit` (or a heartbeat loop)."""
        # A resumed segment reuses the job object, whose `admit` is still set from
        # the segment that was preempted. Clear it before queueing, or the waiter
        # returns at once and the segment runs beside the chat that took the slot
        # (and an admission after release leaks the slot).
        job.admit.clear()
        job.scheduler = self
        async with self._cond:
            if job.resuming:
                self._resume.append(job)
            elif job.lane == "chat":
                self._chat.append(job)
            else:
                self._bg.append(job)
            self._cond.notify_all()

    async def release(self, job: Job) -> None:
        async with self._cond:
            if job in self._running:
                self._running.remove(job)
            self._cond.notify_all()

    async def wake(self) -> None:
        """A job reached its first token; re-evaluate preemption."""
        async with self._cond:
            self._cond.notify_all()

    async def _loop(self) -> None:
        async with self._cond:
            while True:
                self._preempt_background()
                if len(self._running) < self.backend.limit:
                    job = self._pick()
                    if job is not None:
                        self._running.append(job)
                        job.admit.set()
                        continue
                await self._cond.wait()

    def _preempt_background(self) -> None:
        if not self._chat:
            return
        if len(self._running) < self.backend.limit:
            return
        for job in self._running:
            if job.preemptable and not job.preempt.is_set():
                job.preempt.set()
                self.preemptions += 1  # counted once per trigger, on the set() transition

    def snapshot(self) -> dict:
        """Current running jobs and queue depths; no lock — the event loop reads
        these fields between scheduler steps, which is fine for a status page."""
        return {
            "running": [
                {"model": job.model, "lane": job.lane, "preempted": job.preempted,
                 "resuming": job.resuming, "started": job.started}
                for job in self._running
            ],
            "queues": {"chat": len(self._chat), "resume": len(self._resume),
                       "bg": len(self._bg)},
        }

    def _pick(self) -> Job | None:
        for queue in (self._chat, self._resume, self._bg):
            if queue:
                return queue.popleft()
        return None
