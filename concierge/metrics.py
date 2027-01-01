"""Prometheus metrics for `GET /metrics`: who used which model, how much and how fast.

`/stats` answers "what is happening now" and forgets everything on a restart.
These series are meant to be scraped and kept, so that questions about a whole
year (tokens per model, the busiest day, the longest answer, the fastest
model) can be answered afterwards from the metrics store.

Labels have to stay few, because every distinct combination is a stored
series. `backend`, `key` and `priority` come from the config. The rest is
client- or model-controlled text, so it is bounded here: `model`, `client` and
`tool` each keep a limited number of distinct values and everything after that
is counted as `other`. Session and flow ids never become labels.

Token counts are the engine's own `usage`. An answer that ends without one (a
preempted segment, a client that left, an engine that reports none) cannot be
counted; `concierge_uncounted_segments_total` says how often that happened.
"""

from __future__ import annotations

import re
import time

from prometheus_client import (CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector,
                               disable_created_metrics, generate_latest)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.exposition import CONTENT_TYPE_LATEST

from . import __version__
from .config import Config
from .scheduler import BackendScheduler, Job

# One extra `_created` series per child would double the series count.
disable_created_metrics()

OTHER = "other"
MAX_MODELS = 100
MAX_CLIENTS = 50
MAX_TOOLS = 200

# Below this an answer is too short for a meaningful speed: a few tokens that
# arrive in one network read look like thousands of tokens per second.
MIN_SPEED_TOKENS = 50
MIN_SPEED_SECONDS = 1.0

FINISH_REASONS = frozenset(
    {"stop", "length", "tool_calls", "function_call", "content_filter", "none"})

_REQUEST = ("backend", "model", "key", "client", "priority")
_MODEL = ("backend", "model")

_WAIT_BUCKETS = (0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600, 1800)
_DURATION_BUCKETS = (1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600)
_PROMPT_BUCKETS = (100, 1_000, 5_000, 10_000, 20_000, 50_000, 100_000, 150_000,
                   200_000, 300_000, 500_000, 1_000_000)
_COMPLETION_BUCKETS = (10, 50, 100, 250, 500, 1_000, 2_000, 5_000, 10_000, 20_000,
                       50_000, 100_000, 500_000)
_SPEED_BUCKETS = (5, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150, 200, 250, 300, 400, 600)


class BoundedLabel:
    """At most `limit` distinct values of a label; later ones become `other`."""

    def __init__(self, limit: int, known: tuple[str, ...] = ()) -> None:
        self.limit = limit
        self.values: set[str] = set(known)

    def __call__(self, value: str) -> str:
        if value in self.values:
            return value
        if len(self.values) >= self.limit:
            return OTHER
        self.values.add(value)
        return value


def client_name(client_id: str, user_agent: str) -> str:
    """The tool behind a request: `X-Client-Id` if sent, else the User-Agent's
    product name without its version (`omp/19.4.0` -> `omp`), so that a client
    upgrade does not start a new series."""
    name = client_id or re.split(r"[/\s(]", user_agent, maxsplit=1)[0]
    return name[:40] or "unknown"


def _count(value: object) -> int:
    """A token count from `usage`; anything but a positive integer is 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _detail(usage: dict, group: str, key: str) -> int:
    details = usage.get(group)
    return _count(details.get(key)) if isinstance(details, dict) else 0


class _SchedulerCollector:
    """Reads the live scheduler state at scrape time."""

    def __init__(self, schedulers: dict[str, BackendScheduler], app_counters: dict[str, int],
                 session_stats) -> None:
        self.schedulers = schedulers
        self.app_counters = app_counters
        self.session_stats = session_stats

    def collect(self):
        running = GaugeMetricFamily(
            "concierge_requests_running", "Requests that hold a slot.",
            labels=("backend", "priority"))
        queued = GaugeMetricFamily(
            "concierge_requests_queued",
            "Requests waiting for a slot; priority `resume` is preempted work waiting to continue.",
            labels=("backend", "priority"))
        slots = GaugeMetricFamily(
            "concierge_slots", "The backend's configured limit.", labels=("backend",))
        preemptions = CounterMetricFamily(
            "concierge_preemptions", "Preemptions triggered.", labels=("backend",))
        busy = CounterMetricFamily(
            "concierge_busy_seconds", "Time with at least one request holding a slot.",
            labels=("backend",))
        occupied = CounterMetricFamily(
            "concierge_slot_seconds",
            "Slot time used, all slots added up. Divided by busy seconds: mean parallelism.",
            labels=("backend",))
        for name, scheduler in self.schedulers.items():
            snapshot = scheduler.snapshot()
            for level, entry in snapshot["by_priority"].items():
                running.add_metric((name, level), entry["in_flight"])
                queued.add_metric((name, level), entry["queued"])
            queued.add_metric((name, "resume"), snapshot["queues"]["resume"])
            slots.add_metric((name,), scheduler.backend.limit)
            preemptions.add_metric((name,), scheduler.preemptions)
            busy_s, slot_s = scheduler.occupancy()
            busy.add_metric((name,), busy_s)
            occupied.add_metric((name,), slot_s)
        yield from (running, queued, slots, preemptions, busy, occupied)
        yield CounterMetricFamily(
            "concierge_resumptions", "Preempted requests put back in the queue to continue.",
            value=self.app_counters["resumptions"])
        yield CounterMetricFamily(
            "concierge_sessions",
            "Sessions first seen (X-Session-Id or X-Claude-Code-Session-Id). One that "
            "returns after the registry dropped it counts again.",
            value=self.session_stats.created)


class Metrics:
    """All series of one app, on their own registry."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self, config: Config, schedulers: dict[str, BackendScheduler],
                 app_counters: dict[str, int], session_stats) -> None:
        self.registry = registry = CollectorRegistry()
        # Alias targets are known to be real; any other model name is the
        # client's claim until the engine has answered for it.
        self._models = BoundedLabel(MAX_MODELS, tuple(
            target.split("/", 1)[1] for target in config.aliases.values()))
        self._clients = BoundedLabel(MAX_CLIENTS)
        self._tools = BoundedLabel(MAX_TOOLS)

        def counter(name: str, text: str, labels: tuple[str, ...]) -> Counter:
            return Counter(f"concierge_{name}", text, labels, registry=registry)

        def histogram(name: str, text: str, labels: tuple[str, ...], buckets) -> Histogram:
            return Histogram(f"concierge_{name}", text, labels, buckets=buckets, registry=registry)

        def record(name: str, text: str) -> Gauge:
            return Gauge(f"concierge_record_{name}", text + " Highest since the start.",
                         _MODEL, registry=registry)

        self.requests = counter(
            "requests", "Finished requests by outcome: ok, failed (upstream) or abandoned (client left).",
            _REQUEST + ("outcome",))
        self.prompt_tokens = counter(
            "prompt_tokens", "Input tokens, cached ones included.", _REQUEST)
        self.cached_tokens = counter(
            "cached_prompt_tokens", "Input tokens the engine took from its prompt cache.", _REQUEST)
        self.completion_tokens = counter(
            "completion_tokens", "Output tokens, reasoning included.", _REQUEST)
        self.reasoning_tokens = counter(
            "reasoning_tokens", "Output tokens spent on reasoning, where the engine reports them.", _REQUEST)
        self.decode_seconds = counter(
            "decode_seconds",
            "First to last output token of the answers in completion_tokens. "
            "completion_tokens / decode_seconds is the mean speed of one request.", _MODEL)
        self.uncounted = counter(
            "uncounted_segments",
            "Generations whose tokens are missing from the token counters, because no usage "
            "arrived: cause is preempted, abandoned, failed or ok.", _MODEL + ("cause",))
        self.finish_reasons = counter(
            "finish_reasons", "Successful answers by finish_reason; `none` if the engine "
            "ended the answer without one, which may mean it was cut off.", _MODEL + ("reason",))
        self.tool_calls = counter(
            "tool_calls", "Tool calls the model made, by tool name.", _MODEL + ("tool",))
        self.upstream_errors = counter(
            "upstream_errors", "Requests that failed upstream, by HTTP status (502 also covers "
            "connection errors and timeouts).", ("backend", "status"))
        self.rejected = counter(
            "rejected_requests", "Requests turned away before they reached a backend, by HTTP status.",
            ("status",))

        self.queue_wait = histogram(
            "queue_wait_seconds", "Time a request spent waiting for a slot, all waits added up.",
            ("backend", "priority"), _WAIT_BUCKETS)
        self.first_token = histogram(
            "time_to_first_token_seconds", "From accepted to the first output token, queueing included.",
            _MODEL + ("priority",), _WAIT_BUCKETS)
        self.prefill = histogram(
            "prefill_seconds", "From getting a slot to the first output token.", _MODEL, _WAIT_BUCKETS)
        self.duration = histogram(
            "request_duration_seconds", "From accepted to finished, successful requests only.", _MODEL, _DURATION_BUCKETS)
        self.prompt_size = histogram(
            "request_prompt_tokens", "Input tokens per request.", _MODEL, _PROMPT_BUCKETS)
        self.completion_size = histogram(
            "request_completion_tokens", "Output tokens per request.", _MODEL, _COMPLETION_BUCKETS)
        self.speed = histogram(
            "request_output_tokens_per_second",
            f"Decode speed of one request, for answers of at least {MIN_SPEED_TOKENS} tokens.",
            _MODEL, _SPEED_BUCKETS)

        # A histogram cannot give back the exact maximum. These keep it, and
        # max_over_time() on them survives restarts.
        self.record_prompt = record("prompt_tokens", "Largest input of one request.")
        self.record_completion = record("completion_tokens", "Longest answer.")
        self.record_speed = record("output_tokens_per_second", "Fastest answer.")
        self.record_duration = record("request_duration_seconds", "Longest request.")
        self._records: dict[tuple, float] = {}

        Gauge("concierge_build_info", "Always 1; the version is the label.", ("version",),
              registry=registry).labels(__version__).set(1)
        ProcessCollector(registry=registry)
        registry.register(_SchedulerCollector(schedulers, app_counters, session_stats))

    def render(self) -> bytes:
        return generate_latest(self.registry)

    # ------------------------------------------------------------- recording

    def reject(self, status: int) -> None:
        self.rejected.labels(str(status)).inc()

    def accept(self, job: Job, priority: int) -> None:
        """Create the request's counters at 0 before it runs. increase() and
        rate() cannot see the first value of a series that is born non-zero."""
        labels = self._request_labels(job, priority)
        self.requests.labels(*labels, "ok")
        for metric in (self.prompt_tokens, self.cached_tokens, self.completion_tokens,
                       self.reasoning_tokens):
            metric.labels(*labels)

    def finish(self, job: Job, outcome: str) -> None:
        """Record one finished request; `outcome` is ok, failed or abandoned."""
        now = time.monotonic()
        labels = self._request_labels(
            job, job.priority, served=outcome == "ok" or job.first_output_at is not None)
        model = labels[:2]
        backend, priority = labels[0], labels[-1]

        self.requests.labels(*labels, outcome).inc()
        if job.wait_count:
            self.queue_wait.labels(backend, priority).observe(job.wait_s)
        if job.first_output_at is not None:
            self.first_token.labels(*model, priority).observe(job.first_output_at - job.submitted_at)
            if job.admitted_at is not None and not job.preempt_count:
                self.prefill.labels(*model).observe(job.first_output_at - job.admitted_at)
        if outcome == "failed":
            status = job.error[0] if job.error is not None else 502
            self.upstream_errors.labels(backend, str(status)).inc()
        if outcome == "ok":
            duration = now - job.submitted_at
            self.duration.labels(*model).observe(duration)
            self._record(self.record_duration, model, duration)
            reason = str(job.accum.finish_reason or "none")
            self.finish_reasons.labels(
                *model, reason if reason in FINISH_REASONS else OTHER).inc()
            for name in job.accum.tool_names():
                self.tool_calls.labels(*model, self._tools(name[:64])).inc()

        if job.preempt_count:
            self.uncounted.labels(*model, "preempted").inc(job.preempt_count)
        usage = job.accum.usage
        if isinstance(usage, dict):
            self._count_usage(job, usage, labels)
        elif outcome == "ok" or job.segment_output_at is not None:
            self.uncounted.labels(*model, outcome).inc()

    def _count_usage(self, job: Job, usage: dict, labels: tuple[str, ...]) -> None:
        model = labels[:2]
        prompt = _count(usage.get("prompt_tokens"))
        completion = _count(usage.get("completion_tokens"))
        self.prompt_tokens.labels(*labels).inc(prompt)
        self.cached_tokens.labels(*labels).inc(
            min(prompt, _detail(usage, "prompt_tokens_details", "cached_tokens")))
        self.completion_tokens.labels(*labels).inc(completion)
        self.reasoning_tokens.labels(*labels).inc(
            _detail(usage, "completion_tokens_details", "reasoning_tokens"))
        self.prompt_size.labels(*model).observe(prompt)
        self.completion_size.labels(*model).observe(completion)
        self._record(self.record_prompt, model, prompt)
        self._record(self.record_completion, model, completion)
        if job.segment_output_at is None or job.last_output_at is None:
            return
        # `usage` covers the last upstream call only, and so does this clock.
        seconds = job.last_output_at - job.segment_output_at
        self.decode_seconds.labels(*model).inc(seconds)
        if completion >= MIN_SPEED_TOKENS and seconds >= MIN_SPEED_SECONDS:
            self.speed.labels(*model).observe(completion / seconds)
            self._record(self.record_speed, model, completion / seconds)

    # --------------------------------------------------------------- internal

    def _record(self, gauge: Gauge, labels: tuple[str, ...], value: float) -> None:
        key = (gauge, labels)
        if value > self._records.get(key, 0):
            self._records[key] = value
            gauge.labels(*labels).set(value)

    def _request_labels(self, job: Job, priority: int, served: bool = False) -> tuple[str, ...]:
        model = job.upstream_model
        if model not in self._models.values:
            # Only an engine that answered proves the name is real: a typo
            # must not use up one of the label's places.
            model = self._models(model) if served else OTHER
        client = self._clients(client_name(job.client_id, job.user_agent))
        return (job.backend.name, model, job.key_name or "unknown", client, str(priority))
