"""Per-backend admission control: in-flight limit, priority-ordered admission, preemption.

Priority model: one queue per exposed priority level (1 = highest, 5 =
lowest; `Config.priorities` selects which levels exist). Admission is
strictly by level — a job at priority `p` is never admitted ahead of a
waiting job at a strictly higher priority — and `limit` is shared across all
levels. A waiting job at `p` may preempt running jobs at strictly lower
priorities (higher numbers) on a cancel-capable backend; resumed segments
keep the high-priority carve-out they always had (see `_pick`).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque

from .admission import (background_wait_threshold, prompt_char_count,
                       prompt_length_class, request_max_tokens,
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

    def record_admit(self, now: float) -> None:
        """The job was admitted to a slot; account the wait just ended. The
        wait runs from the last queue entry (`queued_at`, set before every
        submit, including a re-queue after preemption)."""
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
    slot; at/better levels and resumed segments are never held, and a job can
    never wait behind the gate for its own level or a better one. When the
    best running job sits at the top level this is precisely the old "pause bg
    while a chat runs". The two original limits carry over: jobs already
    generating are not stopped (that is the `preempt` path, and a running job
    already holds its slot — pausing it wins nothing), and the gate only ever
    holds back work strictly below what is running, so it cannot deadlock; at
    the top floor the scan is uncut and with `limit: 1` it is a no-op.

    With `pause_bg_during_chat` enabled, new jobs at the lowest exposed level
    are the one exception: after the dynamic wait threshold in
    `admission.py`, the oldest eligible p5 job may take a free slot beside
    foreground work. The usual one-background-at-a-time and free-slot limits
    still apply; foreground queues and resumed segments keep their priority.

    Preemption: when every slot is busy, the best level that has a waiting
    *new* job (never the resume queue — a resumed segment is continuing work,
    not competing for an engine, and the old scheduler never preempted for it)
    — provided the pause gate does not hold it back — preempts every running
    job of a strictly worse priority, on a cancel-capable backend. A job the
    gate holds back does not preempt: its victim's slot would go straight to
    it, which would defeat the gate — the gate's whole point is that this work
    waits while better-priority work runs.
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
                self._running.remove(job)
            self._cond.notify_all()

    async def wake(self) -> None:
        """A job reached its first token; re-evaluate preemption."""
        async with self._cond:
            self._cond.notify_all()

    async def _loop(self) -> None:
        async with self._cond:
            while True:
                self._preempt_lower_priority()
                if len(self._running) < self.backend.limit:
                    job = self._pick()
                    if job is not None:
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
        background_running = sum(job.priority == self.levels[-1]
                                 for job in self._running)
        if len(self._running) >= self.backend.limit or background_running >= 1:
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
        victims = sorted((job for job in self._running
                          if job.preemptable and not job.preempt.is_set()
                          and job.priority > waiting),
                         key=lambda job: -job.priority)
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

    def _pick_background(self, now: float) -> Job | None:
        """Pick the oldest eligible new lowest-level request, if one is due."""
        queue = self._q[self.levels[-1]]
        if not queue:
            return None
        foreground = [job for job in self._running
                      if job.priority < self.levels[-1]]
        background_running = sum(job.priority == self.levels[-1]
                                 for job in self._running)
        head = queue[0]
        max_tokens = request_max_tokens(head.body)
        if should_admit_background(
                total_slots=self.backend.limit,
                foreground_running=len(foreground),
                background_running=background_running,
                # Disabling the pause opts out of waiting, not of the
                # bounded-concurrency guarantees.
                wait_seconds=(float("inf") if not self.backend.pause_bg_during_chat
                              else max(0.0, now - head.queued_at)),
                prompt_chars=prompt_char_count(head.body),
                max_tokens=max_tokens,
                wait_base_seconds=self.backend.bg_wait_base_seconds,
                short_wait_seconds=self.backend.bg_short_wait_seconds,
                short_prompt_chars=self.backend.short_prompt_chars,
                short_max_tokens=self.backend.short_max_tokens):
            return queue.popleft()
        return None

    def _pick(self) -> Job | None:
        # Strict priority order, `_resume` right below the top queue and never
        # gated (it finishes a segment that already started). The pause gate
        # cuts the scan short at the best running level, so a waiting job can
        # never be held by a strictly worse running job, and the gate can only
        # ever hold back work below what is already running (the gate is an
        # exposed level, so the scan always reaches the floor before the cut).
        gate = self._pause_floor()
        # Better levels and resumed segments keep their existing order. The
        # dynamic policy is considered only after those queues, for the new
        # lowest-level head; it never lets p5 overtake a waiting foreground
        # job or a resumed segment.
        for level in self.levels[:-1]:
            if gate is not None and level > gate:
                break
            if self._q[level]:
                return self._q[level].popleft()
            if level == self.floor and self._resume:
                return self._resume.popleft()
        # With one exposed level there is no foreground lane: preserve the
        # original queue-before-resume order instead of skipping both queues.
        if (self.floor == self.levels[-1] and self._resume
                and not self._q[self.levels[-1]]):
            return self._resume.popleft()
        foreground = any(job.priority < self.levels[-1]
                          for job in self._running)
        if foreground:
            if self._resume or any(self._q[level] for level in self.levels[:-1]):
                return None
            background = self._pick_background(time.monotonic())
            if background is not None:
                return background
            return None
        if self._q[self.levels[-1]]:
            return self._q[self.levels[-1]].popleft()
        return None
