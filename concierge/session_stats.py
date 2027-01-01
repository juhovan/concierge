"""Per-session / per-flow usage stats, keyed by the display-only request
headers `X-Session-Id` (falling back to `X-Claude-Code-Session-Id`) and
`X-Flow-Id`.

The registry is a bounded map of session label -> accumulated counters. A
session holds the lifetime sums for everything that ran under it; a flow
(the optional `X-Flow-Id`, one conversation inside a session) holds the same
shape nested under `flows`. Requests without any id are not tracked at all:
they stay in the global counters.

Everything in here is display-only observability: the ids are attacker-
controlled labels, sanitized at capture (`_client_label`) and never used for
auth, priority or routing; no key values are ever recorded.

Retention keeps memory bounded under attacker-chosen ids: at most
`MAX_SESSIONS` sessions are tracked, entries idle for more than
`SESSION_TTL_S` are dropped on the next sweep, and over the cap the
least-recently-active sessions are evicted first. A session keeps at most
`MAX_FLOWS_PER_SESSION` flow buckets the same way (one session id with
unique flow ids cannot grow the map without limit).

`est_saved_s` estimates what a boosted request saved by running on a better
priority lane than its key's default, in seconds:

    est_saved_s = sum over boosted requests of
                 max(0, mean_wait[key_default] - actual_wait)

where `mean_wait[level]` is the rolling mean admission wait of finished
requests actually admitted at that level (all sessions, global), and
"boosted" means the request's actual level is strictly better (lower number)
than the key default it authenticated with. Non-boosted requests add 0.
Caveats: a small mean sample is noisy; queueing theory says the saving is
not the difference of raw waits alone (the lane's own queue depth matters);
and the estimate attributes the whole wait delta to the lane. It is a rough
guide — `wait_s` and the per-request raw numbers stay available for
recomputation.
"""

from __future__ import annotations

import time

# Retention bounds (constants, not config knobs — see README).
MAX_SESSIONS = 1000     # tracked sessions; LRU eviction beyond this
SESSION_TTL_S = 24 * 3600  # an entry idle this long is dropped on the next sweep
MAX_FLOWS_PER_SESSION = 100  # flow buckets per session; LRU eviction beyond this

# Metric keys in display order. `requests` counts per client request, not
# per upstream segment: a preempted-then-resumed job is one accepted, one
# finish (ok/failed/abandoned are mutually exclusive).
METRIC_INT_KEYS = ("accepted", "ok", "failed", "abandoned",
                   "preempted", "resumed",
                   "prompt_tokens", "completion_tokens", "total_tokens",
                   "wait_count")
METRIC_FLOAT_KEYS = ("wait_s", "resume_wait_s", "run_s", "wall_s", "est_saved_s")

# The rolling wait samples kept per priority level for est_saved_s.
WAIT_SAMPLES = 50


def _new_metrics() -> dict:
    entry: dict = {key: 0 for key in METRIC_INT_KEYS}
    entry.update({key: 0.0 for key in METRIC_FLOAT_KEYS})
    entry["priorities"] = {}
    return entry


class SessionStats:
    """Bounded registry of per-session / per-flow counters."""

    def __init__(self, max_sessions: int = MAX_SESSIONS,
                 ttl_s: float = SESSION_TTL_S,
                 max_flows_per_session: int = MAX_FLOWS_PER_SESSION) -> None:
        self.max_sessions = max_sessions
        self.ttl_s = ttl_s
        self.max_flows_per_session = max_flows_per_session
        self.sessions: dict[str, dict] = {}
        self.created = 0  # sessions ever added, for /metrics
        # Rolling admission waits of finished requests, per priority level,
        # for the est_saved_s baseline. Newest sample appended.
        self._waits: dict[int, list[float]] = {}

    # ------------------------------------------------------------- recording

    def accept(self, session_id: str, flow_id: str, priority: int) -> None:
        """Count an accepted request (a no-op without a session id). The
        session and its flow bucket each count the request exactly once —
        the flow's numbers are per-request contributions, and `finish()`
        adds the finished request's own values to both."""
        if not session_id:
            return
        session = self._entry(session_id)
        bucket = self._flow(session, flow_id)
        session["accepted"] += 1
        bucket["accepted"] += 1
        level = str(priority)
        bucket["priorities"][level] = bucket["priorities"].get(level, 0) + 1
        session["priorities"][level] = session["priorities"].get(level, 0) + 1

    def finish(self, session_id: str, flow_id: str, job, outcome: str) -> None:
        """Account one finished client request (ok / failed / abandoned).

        `outcome` is one of "ok", "failed", "abandoned" — mutually exclusive,
        exactly like the global counters. Token sums come from whatever usage
        the upstream reported (streaming final usage or a non-streaming
        answer); `total_tokens` is derived when the engine only reported the
        two halves.
        """
        if not session_id:
            return
        session = self._entry(session_id)
        bucket = self._flow(session, flow_id)
        # The saving must be estimated against the baseline BEFORE this
        # request's own wait sample joins the rolling mean (a boosted request
        # must not raise its own baseline).
        saving = self._boost_saving(job)
        for target in (bucket, session):
            target[outcome] += 1
            target["wait_s"] += job.wait_s
            # The job already counted its own admissions (record_admit, once
            # per queue wait); fold them in, do not add another.
            target["wait_count"] += job.wait_count
            target["resume_wait_s"] += job.resume_wait_s
            target["run_s"] += job.run_s
            target["wall_s"] += max(0.0, time.monotonic() - job.submitted_at)
            target["prompt_tokens"] += job.usage_prompt_tokens
            target["completion_tokens"] += job.usage_completion_tokens
            if job.usage_total_tokens:
                target["total_tokens"] += job.usage_total_tokens
            else:
                # Engines that report only the halves still get a total.
                target["total_tokens"] += (job.usage_prompt_tokens
                                           + job.usage_completion_tokens)
            target["est_saved_s"] += saving
            target["preempted"] += 1 if job.preempt_count else 0
            target["resumed"] += 1 if job.resume_count else 0
        self._sample_wait(job)
        session["last_active"] = time.monotonic()
        self._evict_flows(session)

    def _boost_saving(self, job) -> float:
        """est_saved_s for one finished request: what running on a better
        lane than the key default plausibly saved, in seconds (see the module
        docstring for the formula and its caveats). 0 when the request was
        not boosted, never generated a wait sample, or the baseline level has
        no finished requests to compare against yet."""
        if job.wait_count <= 0 or not job.priority or job.priority >= job.key_priority:
            return 0.0
        baseline = self.mean_wait(job.key_priority)
        if baseline is None:
            return 0.0
        return max(0.0, baseline - job.wait_s)

    def _sample_wait(self, job) -> None:
        """One rolling mean-wait sample per level the request actually ran
        at (the level the scheduler admitted it at, `job.priority` after the
        submit's level snap)."""
        if job.wait_count <= 0 or not job.priority:
            return
        samples = self._waits.setdefault(job.priority, [])
        samples.append(job.wait_s / job.wait_count)
        if len(samples) > WAIT_SAMPLES:
            del samples[:-WAIT_SAMPLES]

    # --------------------------------------------------------------- queries

    def mean_wait(self, level: int) -> float | None:
        """Rolling mean admission wait of finished requests at `level`, or
        None when none finished there yet."""
        samples = self._waits.get(level)
        if not samples:
            return None
        return sum(samples) / len(samples)

    def snapshot(self) -> dict:
        """`{session-id: {metrics..., in_flight, queued, flows: {flow-id:
        {metrics...}}}}`, least-recently-active last. Derived fields
        (`tokens_per_s`, rounded `wait_s`/`run_s`/`wall_s`/`est_saved_s`/
        `resume_wait_s`) are added to the copy; the stored entries stay raw
        sums so nothing double-counts across snapshots. Live in-flight/queued
        are merged in by the caller (app._global_by_session), which owns the
        scheduler snapshots."""
        self._sweep()
        result: dict[str, dict] = {}
        for session_id, entry in sorted(
                self.sessions.items(),
                key=lambda item: item[1].get("last_active", 0.0), reverse=True):
            # The internal bookkeeping key (last_active) never rides the
            # snapshot.
            row = {key: value for key, value in entry.items() if key != "last_active"}
            row["priorities"] = dict(row.get("priorities") or {})
            row["flows"] = {flow_id: _derive(dict(flow))
                            for flow_id, flow in entry["flows"].items()}
            result[session_id] = _derive(row)
        return result

    # --------------------------------------------------------------- internal

    def _entry(self, session_id: str) -> dict:
        session = self.sessions.get(session_id)
        if session is None:
            session = _new_metrics()
            session["flows"] = {}
            session["last_active"] = time.monotonic()
            self.sessions[session_id] = session
            self.created += 1
            self._evict()
        else:
            session["last_active"] = time.monotonic()
        return session

    def _flow(self, session: dict, flow_id: str) -> dict:
        # A request without X-Flow-Id lands in the session's unnamed flow
        # bucket (""), so every request of a tracked session is visible in
        # exactly one flow as well as in the session totals.
        bucket = session["flows"].get(flow_id)
        if bucket is None:
            bucket = _new_metrics()
            session["flows"][flow_id] = bucket
        return bucket

    def _evict_flows(self, session: dict) -> None:
        """Stay under the per-session flow cap: flow buckets carry no
        separate idle clock (they are accepted/finished at the same moments
        as their session), so the least-recently-created buckets go first.
        The session row itself is never evicted this way — the session's
        own totals keep every request that ever ran under it."""
        flows = session["flows"]
        while len(flows) > self.max_flows_per_session:
            oldest = next(iter(flows))  # dicts keep insertion order
            del flows[oldest]

    def _evict(self) -> None:
        """Stay under the cap: drop the least-recently-active entries (and
        anything past the idle TTL)."""
        now = time.monotonic()
        stale = [key for key, entry in self.sessions.items()
                 if now - entry.get("last_active", now) > self.ttl_s]
        for key in stale:
            del self.sessions[key]
        while len(self.sessions) > self.max_sessions:
            oldest = min(self.sessions,
                         key=lambda key: self.sessions[key].get("last_active", 0.0))
            del self.sessions[oldest]

    def _sweep(self) -> None:
        now = time.monotonic()
        for key in [key for key, entry in self.sessions.items()
                    if now - entry.get("last_active", now) > self.ttl_s]:
            del self.sessions[key]

def _derive(entry: dict) -> dict:
    """Copy with the derived display fields: seconds rounded to one decimal
    and `tokens_per_s` = completion_tokens / run_s (0 when no generation was
    measured — a divide-by-zero guard, not an error)."""
    for key in METRIC_FLOAT_KEYS:
        entry[key] = round(entry.get(key, 0.0), 1)
    run_s = entry.get("run_s") or 0.0
    entry["tokens_per_s"] = (round(entry.get("completion_tokens", 0) / run_s, 1)
                            if run_s > 0 else 0.0)
    return entry
