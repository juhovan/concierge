"""Per-backend admission control: in-flight limit, priority-ordered admission, preemption.

Priority model: one queue per exposed priority level (1 = highest, 5 =
lowest; `Config.priorities` selects which levels exist). Admission is
strictly by level — a job at priority `p` is never admitted ahead of a
waiting job at a strictly higher priority — and `limit` is shared across all
levels. A waiting job at `p` may preempt running jobs at strictly lower
priorities (higher numbers) on a cancel-capable backend; resumed segments
keep their queue position, subject to the same admission rules (see `_pick`).
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator

from .admission import can_admit_priority, hold_seconds, prompt_length_class
from .config import DEFAULT_PRIORITIES, Backend
from .prompts import Prompt, PromptMemory
from .sse import Accumulator


class Job:
    """One client request. Jobs below the top priority may be preempted and
    resumed in place; `priority` (1 = highest) is resolved per request in the
    auth middleware (header > `/p<N>` path level > key default), `key_name`
    attributes it to the named API key that authenticated it."""

    def __init__(self, backend: Backend, body: dict, model: str, upstream_model: str,
                 session_header: str | None, priority: int = 3,
                 key_name: str | None = None,
                 user_agent: str = "", client_id: str = "",
                 session_id: str = "", flow_id: str = "") -> None:
        self.priority = priority
        self.key_name = key_name
        # Display-only origin tags (truncated request headers, captured in the
        # middleware): never auth, never priority, only traffic labelling.
        self.user_agent = user_agent
        self.client_id = client_id
        # Display-only per-session/flow labels for the session stats registry
        # (app.session_stats). "" = the client sent no id; such requests stay
        # in the global counters only.
        self.session_id = session_id
        self.flow_id = flow_id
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
        self.prompt: Prompt | None = None  # set by the scheduler when it needs it
        self.failed_sent = False
        self.error: tuple[int, object] | None = None
        # Whether the client's connection is gone; the handler sets it.
        self.disconnected: Callable[[], bool] = lambda: False
        self.output_limit: int | None = None  # see Config.output_limit
        self.hide_usage = False  # concierge, not the client, asked for stream usage
        # Per-request session-stats counters: how many times this request was
        # preempted mid-answer and resumed after it (segment counts; the
        # global `preemptions` counter stays scheduler-trigger based).
        self.preempt_count = 0
        self.resume_count = 0
        # Timing/tokens for the session stats, filled as the request
        # progresses. Wall clock (time.monotonic), seconds.
        self.submitted_at: float = 0.0  # accepted by the handler
        self.queued_at: float = 0.0     # entered the queue, before the current submit
        self.segment_started_at: float | None = None  # first token of the current segment
        self.wait_s: float = 0.0           # submitted -> admitted, all segments
        self.wait_count: int = 0           # queue waits, incl. re-queue after preemption
        self._waiting = False              # currently queued (wait clock running)
        self.resume_wait_s: float = 0.0    # the waiting part of resumed segments
        self.run_s: float = 0.0            # actively generating, all segments
        self.usage_prompt_tokens: int = 0
        self.usage_completion_tokens: int = 0
        self.usage_total_tokens: int = 0
        # Output clocks for /metrics, time.monotonic(). Unlike
        # `segment_started_at` they start at real output, not at the first chunk.
        self.admitted_at: float | None = None        # first slot
        self.first_output_at: float | None = None    # first output of the request
        self.segment_output_at: float | None = None  # first output of the current segment
        self.last_output_at: float | None = None

    def record_output(self, now: float) -> None:
        """A chunk with generated output arrived."""
        if self.first_output_at is None:
            self.first_output_at = now
        if self.segment_output_at is None:
            self.segment_output_at = now
        self.last_output_at = now

    def record_admit(self, now: float) -> None:
        """The job was admitted to a slot; account the wait just ended. The
        wait runs from the last queue entry (`queued_at`, set before every
        submit, including a re-queue after preemption)."""
        if self.admitted_at is None:
            self.admitted_at = now
        if not self._waiting:
            return
        self._waiting = False
        segment_wait = max(0.0, now - self.queued_at)
        self.wait_s += segment_wait
        self.wait_count += 1
        if self.resuming:
            self.resume_wait_s += segment_wait

    def record_requeue(self) -> None:
        """A resumed segment re-enters the queue: a second wait starts."""
        self._waiting = True

    def record_generate(self, now: float) -> None:
        """The segment reached its first upstream token: generation starts."""
        self.segment_started_at = now

    def record_segment_end(self, now: float) -> None:
        """A segment ended (finish, failure, preemption or abandon); account
        the generating part just ended."""
        if self.segment_started_at is not None:
            self.run_s += max(0.0, now - self.segment_started_at)
            self.segment_started_at = None

    @property
    def preemptable(self) -> bool:
        # Never the top exposed level (the scheduler's floor, set at submit),
        # and the engine must be able to cancel a segment in flight.
        return (
            self.priority > self.priority_floor
            and self.backend.preempt
            and self.backend.can_cancel
            and self.started
            and not self.accum.tool_calls
            and not self.segment_finished
        )

    @property
    def priority_floor(self) -> int:
        """The best exposed level of the scheduler this job was submitted to
        (1 before submit). A job below it is preemptible — the axis resume
        registration keys on (see upstream._run_segment)."""
        return self.scheduler.floor if self.scheduler is not None else 1


class BackendScheduler:
    """Admits jobs to one backend.

    Order: strictly by priority level (lowest number first), and within a level
    resumed segments before new jobs, because their client has already seen
    part of the answer. A resumed segment must never come before the job that
    preempted it: it would take the slot back and be preempted again, forever.
    `limit` counts slots across all levels.

    Every admission below p1 must leave one slot free when the backend limit
    permits; p1 can use every slot. If any running job has a better priority,
    at most one lower-priority job may run concurrently, including resumed
    segments.

    With `backend.pause_bg_during_chat` (the default) a new job does not join a
    running job of a better priority at once, even into a free slot: it first
    waits `admission.hold_seconds`. The rule is the same for every level, and a
    better level never waits longer than a worse one. The hold only concerns
    *new* jobs below what is running: jobs already generating are not stopped
    (that is the `preempt` path), and resumed segments are not held.

    Two settings hold work back harder, resumed segments included. With
    `backend.quiet_seconds`, worse work also stays away for that long after a
    better job ended: the next turn of its conversation usually follows at
    once, and would have to wait for the prompt read just started. With
    `backend.prompt_reads_wait`, it does not join better work at all. On a
    backend with several slots neither concerns a job whose prompt the engine
    has mostly read already (see `prompts.PromptMemory`).

    `backend.fill_slots` lifts the free slot and the one-lower rule.

    Preemption: when every slot is busy, the best level that has a waiting
    *new* job (never the resume queue — a resumed segment is continuing work,
    not competing for an engine, and the old scheduler never preempted for it)
    — provided the pause gate and the general admission predicate allow it —
    preempts every running job of a strictly worse priority, on a
    cancel-capable backend. A job the gate holds back does not preempt: its
    victim's slot would go straight to it, which would defeat the gate — the
    gate's whole point is that this work waits while better-priority work
    runs. Preemption is likewise skipped when the reservation or one-lower
    rule would still block the candidate after all selected victims release.
    """

    def __init__(self, backend: Backend, priorities: tuple[int, ...] = DEFAULT_PRIORITIES) -> None:
        self.backend = backend
        self.levels: tuple[int, ...] = tuple(sorted(priorities))
        self._cond = asyncio.Condition()
        self._running: list[Job] = []
        self._q: dict[int, deque[Job]] = {level: deque() for level in self.levels}
        self._resume: dict[int, deque[Job]] = {level: deque() for level in self.levels}
        self._task: asyncio.Task | None = None
        self.preemptions = 0  # preempt.set() triggers; the landing page counter
        self._occupancy_at = time.monotonic()
        self._busy_s = 0.0  # time with at least one running job
        self._slot_s = 0.0  # the same, times the number of running jobs
        self._ended: dict[int, float] = {}  # when a job of each level last ended
        self._prompts = PromptMemory()
        # With one slot nothing runs beside anything, and the hold is for all.
        self._compares_prompts = backend.limit > 1 and (
            backend.prompt_reads_wait or backend.quiet_seconds > 0)

    @property
    def floor(self) -> int:
        """The best (lowest number) exposed priority level."""
        return self.levels[0]

    def level_for(self, priority: int) -> int:
        """The exposed level nearest `priority` (ties favour the better
        urgency). A request may name a level this deployment does not expose;
        snapping keeps admission, stats and queues on one set of keys."""
        return min(self.levels, key=lambda level: (abs(level - priority), level))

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
        # returns at once and the segment runs beside the job that took the slot
        # (and an admission after release leaks the slot).
        job.admit.clear()
        job.scheduler = self
        job.priority = self.level_for(job.priority)
        if self._compares_prompts and job.prompt is None:
            job.prompt = Prompt(job.body, job.upstream_model)
        async with self._cond:
            if not job._waiting:
                # Direct scheduler users do not go through the router's wait
                # accounting setup; start the same wait clock here. Router
                # callers have already started it immediately before submit.
                job.queued_at = time.monotonic()
                job.record_requeue()
            if job.resuming:
                self._resume[job.priority].append(job)
            else:
                self._q[job.priority].append(job)
            self._cond.notify_all()

    async def withdraw(self, job: Job) -> bool:
        """Take a job whose client left out of its queue. False when it is not
        queued (any more): it may just have been given a slot."""
        async with self._cond:
            for queue in (*self._resume.values(), *self._q.values()):
                if job in queue:
                    queue.remove(job)
                    self._cond.notify_all()  # the next in line may be eligible
                    return True
        return False

    async def release(self, job: Job) -> None:
        async with self._cond:
            if job in self._running:
                self.occupancy()
                self._running.remove(job)
                if not job.preempted:
                    self._ended[job.priority] = time.monotonic()
                if job.prompt is not None and job.first_output_at is not None:
                    self._prompts.remember(job.prompt)
            self._cond.notify_all()

    def occupancy(self) -> tuple[float, float]:
        """Lifetime (busy seconds, slot seconds), brought up to date. Called
        before every change to `_running`, and by the metrics at scrape time."""
        now = time.monotonic()
        elapsed, self._occupancy_at = now - self._occupancy_at, now
        if self._running:
            self._busy_s += elapsed
            self._slot_s += elapsed * len(self._running)
        return self._busy_s, self._slot_s

    async def wake(self) -> None:
        """A job reached its first token; re-evaluate preemption."""
        async with self._cond:
            self._cond.notify_all()

    def _can_admit(self, job: Job,
                   running: list[Job] | None = None) -> bool:
        """Capacity, priority headroom and lower-priority occupancy for a job."""
        if running is None:
            running = self._running
        return can_admit_priority(
            total_slots=self.backend.limit, priority=job.priority,
            running_priorities=(item.priority for item in running),
            fill_slots=self.backend.fill_slots)

    async def _loop(self) -> None:
        async with self._cond:
            while True:
                # One reading for the whole step: a hold that ends between two
                # readings would neither admit its job nor set the wake-up.
                now = time.monotonic()
                self._preempt_lower_priority(now)
                if len(self._running) < self.backend.limit:
                    job = self._pick(now)
                    if job is not None:
                        self.occupancy()
                        self._running.append(job)
                        job.admit.set()
                        continue
                # A held job may become eligible without a release or a new
                # submission. Wake exactly then; no polling tick.
                wake_at = self._wake_at(now)
                timeout = None
                if wake_at is not None:
                    timeout = max(0.0, wake_at - time.monotonic())
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout)
                except TimeoutError:
                    pass

    def _in_line(self) -> Iterator[Job]:
        """The jobs that may be next, best first: strictly by level, and within
        a level the resumed segments first. That is the head of the line alone,
        which nobody overtakes. With `prompt_reads_wait` it is everybody: a job
        held until better work ends must not keep the slots from the others."""
        for level in self.levels:
            for queue in (self._resume[level], self._q[level]):
                for job in queue:
                    yield job
                    if not self.backend.prompt_reads_wait:
                        return

    def _hold(self, job: Job) -> float:
        """Seconds a new job has to wait in total beside the better-priority
        jobs running now; 0 when nothing holds it. A running resumed segment
        holds back only the lowest level."""
        if not self.backend.pause_bg_during_chat:
            return 0.0
        lowest = job.priority == self.levels[-1]
        better = sum(running.priority < job.priority and (lowest or not running.resuming)
                     for running in self._running)
        if not better:
            return 0.0
        short = prompt_length_class(
            job.body, short_prompt_chars=self.backend.short_prompt_chars,
            short_max_tokens=self.backend.short_max_tokens) == "short"
        return hold_seconds(better, short=short,
                            wait_base_seconds=self.backend.bg_wait_base_seconds,
                            short_wait_seconds=self.backend.bg_short_wait_seconds)

    def _quiet_until(self, priority: int) -> float:
        """When the quiet time after the last better job ends."""
        return max((ended + self.backend.quiet_seconds
                    for level, ended in self._ended.items() if level < priority), default=0.0)

    def _held_until(self, job: Job) -> float:
        """The time.monotonic() from which the job may start, as far as better
        work is concerned; infinity while it waits for a better job to end."""
        backend = self.backend
        until = 0.0
        if job.prompt is None or self._prompts.unread_chars(job.prompt) > backend.short_prompt_chars:
            if backend.prompt_reads_wait and any(running.priority < job.priority
                                                 for running in self._running):
                return math.inf
            until = self._quiet_until(job.priority)
        if backend.prompt_reads_wait or job.resuming:
            return until
        return max(until, job.queued_at + self._hold(job))

    def _wake_at(self, now: float) -> float | None:
        """When the next hold in line ends, if time alone ends one."""
        return min((until for until in map(self._held_until, self._in_line())
                    if now < until < math.inf), default=None)

    def _pause_floor(self) -> int | None:
        """The best priority among running new jobs; strictly worse new jobs are
        held for a while and do not preempt (see the class docstring). None when
        nothing holds."""
        if not self.backend.pause_bg_during_chat:
            return None
        running = [job.priority for job in self._running if not job.resuming]
        return min(running) if running else None

    def bg_paused(self) -> bool:
        """Whether a job of the worst exposed level would be held, because a
        running new job is better or one has just ended."""
        gate = self._pause_floor()
        if gate is not None and gate < self.levels[-1]:
            return True
        return time.monotonic() < self._quiet_until(self.levels[-1])

    def _waiting_level(self, gate: int | None) -> int | None:
        """Best level with a waiting (new, not resumed) job that the pause
        gate does not hold back."""
        for level in self.levels:
            if gate is not None and level > gate:
                break
            if self._q[level]:
                return level
        return None

    def _preempt_lower_priority(self, now: float) -> None:
        if len(self._running) < self.backend.limit:
            return
        waiting = self._waiting_level(self._pause_floor())
        if waiting is None:
            return
        candidate = self._q[waiting][0]
        victims = sorted((job for job in self._running
                          if job.preemptable and not job.preempt.is_set()
                          and job.priority > waiting),
                         key=lambda job: -job.priority)
        if not victims:
            return
        # Do not cancel work when the reserve or one-lower rule would still
        # prevent the waiting candidate from taking the released capacity.
        remaining = [job for job in self._running if job not in victims]
        if not self._can_admit(candidate, remaining):
            return
        if self._held_until(candidate) > now:
            return  # the slot would stay empty until the candidate may start
        # Preempt every eligible victim, least urgent first.
        for victim in victims:
            victim.preempt.set()
            self.preemptions += 1  # counted once per trigger, on the set() transition

    def snapshot(self) -> dict:
        """Current running jobs, per-priority in-flight/queued depths, and
        whether the pause gate is holding; no lock — the event loop reads
        these fields between scheduler steps, which is fine for a status
        page."""
        by_priority: dict[str, dict[str, int]] = {
            str(level): {"in_flight": sum(job.priority == level for job in self._running),
                         "queued": len(self._q[level])}
            for level in self.levels
        }
        by_key: dict[str, dict[str, int]] = {}
        by_user_agent: dict[str, dict[str, int]] = {}
        by_session: dict[str, dict[str, int]] = {}

        def tally(job: Job, field: str) -> None:
            entry = by_key.setdefault(job.key_name or "?", {"in_flight": 0, "queued": 0})
            entry[field] += 1
            bucket = by_user_agent.setdefault(job.user_agent, {"in_flight": 0, "queued": 0})
            bucket[field] += 1
            if job.session_id:
                session_bucket = by_session.setdefault(job.session_id,
                                                      {"in_flight": 0, "queued": 0})
                session_bucket[field] += 1

        for job in self._running:
            tally(job, "in_flight")
        for queue in self._q.values():
            for job in queue:
                tally(job, "queued")
        return {
            "running": [
                {"model": job.model, "priority": job.priority,
                 "key": job.key_name, "preempted": job.preempted,
                 "resuming": job.resuming, "started": job.started}
                for job in self._running
            ],
            # The resume queue is not a priority level: it is the preempt/resume
            # seam, and it keeps its own counter exactly as the landing page had.
            "queues": {"resume": sum(map(len, self._resume.values()))},
            "by_priority": by_priority,
            "by_key": by_key,
            "by_user_agent": by_user_agent,
            "by_session": by_session,
            "bg_paused": self.bg_paused(),
        }

    def _pick(self, now: float) -> Job | None:
        """Take the next job in line that may run now."""
        for job in self._in_line():
            if not self._can_admit(job):
                return None
            if self._held_until(job) <= now:
                (self._resume if job.resuming else self._q)[job.priority].remove(job)
                return job
        return None
