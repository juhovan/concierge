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
import time
import uuid
from collections import deque

from .admission import (background_wait_threshold, can_admit_priority,
                       prompt_char_count, prompt_length_class, request_max_tokens,
                       should_admit_background)
from .config import DEFAULT_PRIORITIES, Backend
from .sse import Accumulator


class Job:
    """One client request. Jobs below the top priority may be preempted and
    resumed in place; `priority` (1 = highest) is resolved per request in the
    auth middleware (header > `/p<N>` path level > key default), `key_name`
    attributes it to the named API key that authenticated it."""

    def __init__(self, lane: str, backend: Backend, body: dict, model: str, upstream_model: str,
                 session_header: str | None, priority: int = 3,
                 key_name: str | None = None,
                 user_agent: str = "", client_id: str = "",
                 session_id: str = "", flow_id: str = "",
                 key_priority: int = 3) -> None:
        self.lane = lane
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
        # The key default before any header/path override: the baseline the
        # session stats compare against for `est_saved_s`.
        self.key_priority = key_priority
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
        self.hide_usage = False  # concierge, not the client, asked for stream usage
        # Per-request session-stats counters: how many times this request was
        # preempted mid-answer and resumed after it (segment counts; the
        # global `preemptions` counter stays scheduler-trigger based).
        self.preempt_count = 0
        self.resume_count = 0
        # Timing/tokens for the session stats (app.py), filled as the request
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
        registration keys on (see app._run_segment)."""
        return self.scheduler.floor if self.scheduler is not None else 1


class BackendScheduler:
    """Admits jobs to one backend.

    Order: strictly by priority level (lowest number first), with the resumed
    queue sitting directly below the top queue: a resumed segment continues an
    answer the client has already seen part of, so — exactly like the old
    chat > resume > bg order — it keeps flowing at a high priority instead of
    queueing with new submissions. `limit` counts slots across all levels.

    With `backend.pause_bg_during_chat` (the default) the generalization of
    "a running chat holds back new background submissions" is: while any new
    job at priority `p` occupies a slot, no *new* submission at a strictly
    worse level (higher number) is admitted on this backend, even into a free
    slot; at/better levels retain their queue priority, but the general
    reserve and one-lower rules still apply. A job can never wait behind the
    gate for its own level or a better one. When the best running job sits at
    the top level this is precisely the old "pause bg while a chat runs". The
    original preemption limits carry over: jobs already
    generating are not stopped (that is the `preempt` path, and a running job
    already holds its slot — pausing it wins nothing), and the gate only ever
    holds back work strictly below what is running, so it cannot deadlock; at
    the top floor the scan is uncut and with `limit: 1` it is a no-op.

    Every admission below p1 must leave one slot free when the backend limit
    permits; p1 can use every slot. If any running job has a better priority,
    at most one lower-priority job may run concurrently, including resumed
    segments.

    With `pause_bg_during_chat` enabled, new jobs at the lowest exposed level
    additionally wait for the dynamic threshold in `admission.py`. That wait
    rule is additional to the p1 carve-out and capacity invariants, which
    apply to every admission path, not just newly submitted p5 jobs.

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
        self._resume: deque[Job] = deque()
        self._task: asyncio.Task | None = None
        self.preemptions = 0  # preempt.set() triggers; the landing page counter
        self._occupancy_at = time.monotonic()
        self._busy_s = 0.0  # time with at least one running job
        self._slot_s = 0.0  # the same, times the number of running jobs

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
        async with self._cond:
            if not job._waiting:
                # Direct scheduler users do not go through the router's wait
                # accounting setup; start the same wait clock here. Router
                # callers have already started it immediately before submit.
                job.queued_at = time.monotonic()
                job.record_requeue()
            if job.resuming:
                self._resume.append(job)
            else:
                self._q[job.priority].append(job)
            self._cond.notify_all()

    async def release(self, job: Job) -> None:
        async with self._cond:
            if job in self._running:
                self.occupancy()
                self._running.remove(job)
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
            running_priorities=(item.priority for item in running))

    async def _loop(self) -> None:
        async with self._cond:
            while True:
                self._preempt_lower_priority()
                if len(self._running) < self.backend.limit:
                    job = self._pick()
                    if job is not None:
                        self.occupancy()
                        self._running.append(job)
                        job.admit.set()
                        continue
                # A queued p5 head may become eligible without a release or a
                # new submission. Wake at its exact threshold; no polling tick.
                wake_at = self._background_wake_at()
                timeout = None
                if wake_at is not None:
                    timeout = max(0.0, wake_at - time.monotonic())
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout)
                except TimeoutError:
                    pass

    def _background_wake_at(self) -> float | None:
        """The next time the p5 head's wait threshold can change, if any."""
        if (not self.backend.pause_bg_during_chat
                or not self._q[self.levels[-1]] or not self._running):
            return None
        # A queued foreground job or resumed segment retains priority over
        # p5; its own admission/release will wake the scheduler.
        if self._resume or any(self._q[level] for level in self.levels[:-1]):
            return None
        foreground = [job for job in self._running
                      if job.priority < self.levels[-1]]
        if not foreground:
            return None
        if not self._can_admit(self._q[self.levels[-1]][0]):
            return None
        head = self._q[self.levels[-1]][0]
        short = prompt_length_class(
            head.body, short_prompt_chars=self.backend.short_prompt_chars,
            short_max_tokens=self.backend.short_max_tokens) == "short"
        threshold = background_wait_threshold(
            len(foreground), short=short,
            wait_base_seconds=self.backend.bg_wait_base_seconds,
            short_wait_seconds=self.backend.bg_short_wait_seconds)
        if threshold <= 0:
            # Submission, release and foreground wakeups already cover an
            # immediately eligible head; avoid a zero-timeout busy loop if a
            # higher-priority queue temporarily blocks it.
            return None
        return head.queued_at + threshold

    def _pause_floor(self) -> int | None:
        """The best priority among running new jobs; while one runs, strictly
        worse levels are held off new submissions (see the class docstring).
        None when nothing gates."""
        if not self.backend.pause_bg_during_chat:
            return None
        running = [job.priority for job in self._running if not job.resuming]
        return min(running) if running else None

    def bg_paused(self) -> bool:
        """The pause gate is actively holding: a running new job sits at a
        level better than the worst exposed one, so strictly worse
        submissions are being kept off. Named for its origin (a chat held
        bg); with only the worst level running nothing can be held back, so
        it reads False exactly as the two-lane page did."""
        gate = self._pause_floor()
        return gate is not None and gate < self.levels[-1]

    def _waiting_level(self, gate: int | None) -> int | None:
        """Best level with a waiting (new, not resumed) job that the pause
        gate does not hold back."""
        for level in self.levels:
            if gate is not None and level > gate:
                break
            if self._q[level]:
                return level
        return None

    def _preempt_lower_priority(self) -> None:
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
        # Preempt every eligible victim (least urgent first), exactly as the
        # two-lane scheduler cancelled all running bg for a waiting chat.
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
                {"model": job.model, "lane": job.lane, "priority": job.priority,
                 "key": job.key_name, "preempted": job.preempted,
                 "resuming": job.resuming, "started": job.started}
                for job in self._running
            ],
            # The resume queue is not a priority level: it is the preempt/resume
            # seam, and it keeps its own counter exactly as the landing page had.
            "queues": {"resume": len(self._resume)},
            "by_priority": by_priority,
            "by_key": by_key,
            "by_user_agent": by_user_agent,
            "by_session": by_session,
            "bg_paused": self.bg_paused(),
        }

    def _background_due(self, job: Job, now: float) -> bool:
        """Apply the existing p5 wait threshold and FIFO prompt policy."""
        foreground_running = sum(running.priority < self.levels[-1]
                                 for running in self._running)
        background_running = sum(running.priority == self.levels[-1]
                                 for running in self._running)
        return should_admit_background(
            total_slots=self.backend.limit,
            foreground_running=foreground_running,
            background_running=background_running,
            # Disabling the pause opts out of waiting, not of the new
            # headroom and one-lower-priority invariants.
            wait_seconds=(float("inf") if not self.backend.pause_bg_during_chat
                          else max(0.0, now - job.queued_at)),
            prompt_chars=prompt_char_count(job.body),
            max_tokens=request_max_tokens(job.body),
            wait_base_seconds=self.backend.bg_wait_base_seconds,
            short_wait_seconds=self.backend.bg_short_wait_seconds,
            short_prompt_chars=self.backend.short_prompt_chars,
            short_max_tokens=self.backend.short_max_tokens)

    def _pick_queue(self, queue: deque[Job]) -> Job | None:
        """Remove a queue head only when the general admission rules allow it."""
        if not queue or not self._can_admit(queue[0]):
            return None
        return queue.popleft()

    def _pick_background(self, now: float) -> Job | None:
        """Pick the oldest eligible new lowest-level request, if one is due."""
        queue = self._q[self.levels[-1]]
        if not queue or not self._can_admit(queue[0]):
            return None
        if self._background_due(queue[0], now):
            return queue.popleft()
        return None

    def _pick(self) -> Job | None:
        # Strict priority order, with `_resume` directly below the top queue.
        # The pause gate cuts the scan at the best running level. Every
        # candidate, including a resumed segment, passes the general rules.
        gate = self._pause_floor()
        for level in self.levels[:-1]:
            if gate is not None and level > gate:
                break
            if self._q[level]:
                return self._pick_queue(self._q[level])
            if level == self.floor and self._resume:
                return self._pick_queue(self._resume)
        # With one exposed level there is no foreground lane: preserve the
        # original queue-before-resume order instead of skipping both queues.
        if self.floor == self.levels[-1]:
            if self._q[self.levels[-1]]:
                return self._pick_queue(self._q[self.levels[-1]])
            if self._resume:
                return self._pick_queue(self._resume)
            return None
        foreground = any(job.priority < self.levels[-1]
                         for job in self._running)
        if foreground:
            # A waiting foreground queue or resume retains priority over p5,
            # including when the pause gate prevents that queue from running.
            if self._resume or any(self._q[level] for level in self.levels[:-1]):
                return None
            return self._pick_background(time.monotonic())
        return self._pick_queue(self._q[self.levels[-1]])
