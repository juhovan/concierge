"""Counting requests, and the views `/stats` and the landing page show."""

from __future__ import annotations

import time

from aiohttp import web

from . import __version__
from .config import Config
from .landing import COUNTER_KEYS
from .scheduler import BackendScheduler, Job


def uptime(app: web.Application) -> float:
    return time.monotonic() - app["started"]


def counter_totals(app: web.Application) -> dict[str, int]:
    """App counters plus the scheduler-summed preemptions, in display order."""
    preempt = sum(s.preemptions for s in app["schedulers"].values())
    return {key: preempt if key == "preemptions" else app["counters"][key]
            for key in COUNTER_KEYS}


def count_finished(counters: dict[str, int], job: Job) -> None:
    # Mutually exclusive: an upstream error whose client vanished mid-error-write
    # is an abandoned client, not (also) an upstream failure.
    if job.abandoned:
        counters["abandoned_client"] += 1
    elif job.error is not None:
        counters["failed_upstream"] += 1
    else:
        counters["finished_ok"] += 1


def count_accepted(app: web.Application, job: Job, scheduler: BackendScheduler) -> None:
    """Accepted = passed validation and routing. In total, per priority level (`accepted_p<n>` for the exposed levels), per key
    name and per (truncated) User-Agent — the attribution counters. The
    priority recorded is the scheduler's level snap (the level the job
    actually runs at), matching the queue and stats. UA/client tags are
    display labels: the key that authenticated remains the only identity.
    Session/flow ids (when the client sent any) ride the bounded
    session-stats registry."""
    counters: dict[str, int] = app["counters"]
    counters["accepted"] += 1
    level = scheduler.level_for(job.priority)
    key = f"accepted_p{level}"
    if key in counters:
        counters[key] += 1
    key_counters: dict[str, int] = app["key_counters"]
    name = job.key_name or "?"
    key_counters[name] = key_counters.get(name, 0) + 1
    # Last request seen per key, for the status page's "who uses this key".
    app["key_labels"][name] = {"user_agent": job.user_agent, "client_id": job.client_id}
    _bump_ua(app, job.user_agent)
    app["metrics"].accept(job, level)
    if job.session_id:
        app["session_stats"].accept(job.session_id, job.flow_id, level)


def _fold_usage(job: Job, usage: dict) -> None:
    """Fold one upstream usage dict into the job's token counters
    (`job.usage_*`, what the session stats read). Best-effort: values that
    are not integers add nothing. The registry derives `total_tokens` from
    the halves when the engine reported only the halves."""
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    try:
        job.usage_prompt_tokens += int(prompt) if prompt else 0
        job.usage_completion_tokens += int(completion) if completion else 0
        job.usage_total_tokens += int(total) if total else 0
    except (TypeError, ValueError):
        return


def record_finished(app: web.Application, job: Job, outcome: str | None = None) -> None:
    """Account one finished request in the metrics and, if it has a session
    id, in the session-stats registry. `outcome` overrides the default
    derivation from the job (the legacy endpoint's outcome is a local
    variable, not a job field); the chat path derives it here, mutually
    exclusive like the global finish counters."""
    if outcome is None:
        if job.abandoned:
            outcome = "abandoned"
        elif job.error is not None:
            outcome = "failed"
        else:
            outcome = "ok"
    app["metrics"].finish(job, outcome)
    if not job.session_id:
        return
    # Both endpoints leave the upstream's usage in `job.accum.usage` (on a
    # stream the last usage chunk wins); fold it into the counters the
    # registry reads.
    if isinstance(job.accum.usage, dict):
        _fold_usage(job, job.accum.usage)
    app["session_stats"].finish(job.session_id, job.flow_id, job, outcome)


# The UA header is attacker-controlled free text, so its bucket map is
# bounded: at most this many distinct UAs are tracked, oldest-inserted first
# out (dicts keep insertion order; updating a live bucket does not save it —
# an attacker cannot pin the map with one hot UA anyway, and losing the
# counts of stale buckets costs only display history).
MAX_UA_BUCKETS = 200


def _bump_ua(app: web.Application, ua: str) -> None:
    ua_counters: dict[str, int] = app["ua_counters"]
    ua_counters[ua] = ua_counters.get(ua, 0) + 1
    while len(ua_counters) > MAX_UA_BUCKETS:
        ua_counters.pop(next(iter(ua_counters)))


def _global_by_priority(app: web.Application) -> dict[str, dict[str, int]]:
    """Live in-flight/queued per priority level, summed over all backends."""
    config: Config = app["config"]
    total = {str(level): {"in_flight": 0, "queued": 0} for level in config.priorities}
    for scheduler in app["schedulers"].values():
        for level, entry in scheduler.snapshot()["by_priority"].items():
            bucket = total.setdefault(level, {"in_flight": 0, "queued": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    return total


def global_by_key(app: web.Application) -> dict[str, dict[str, object]]:
    """Live in-flight/queued per key, lifetime accepted counts, and the
    last-seen display labels (User-Agent / X-Client-Id) for that key.

    Seeded from the configured identities, so the landing page lists the keys
    that exist before any of them has been used. The labels are capture-time
    sanitized strings; the key remains the only identity.
    """
    config: Config = app["config"]
    by_key: dict[str, dict[str, object]] = {key.name: {"in_flight": 0, "queued": 0,
                                                       "accepted": 0}
                                            for key in config.api_keys}
    for scheduler in app["schedulers"].values():
        for name, entry in scheduler.snapshot()["by_key"].items():
            bucket = by_key.setdefault(name, {"in_flight": 0, "queued": 0, "accepted": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for name, accepted in app["key_counters"].items():
        bucket = by_key.setdefault(name, {"in_flight": 0, "queued": 0, "accepted": 0})
        bucket["accepted"] += accepted
    labels: dict[str, dict[str, str]] = app["key_labels"]
    for name, row in by_key.items():
        label = labels.get(name, {"user_agent": "", "client_id": ""})
        row["user_agent"] = label["user_agent"]
        row["client_id"] = label["client_id"]
    return by_key


def global_by_user_agent(app: web.Application) -> dict[str, dict[str, int]]:
    """Live in-flight/queued plus lifetime accepted, grouped by the truncated
    User-Agent ("" when the client sent none). Display-only observability: a
    label is free text, never an identity, and per-tool visibility works even
    while everyone shares one token."""
    by_ua: dict[str, dict[str, int]] = {}
    for scheduler in app["schedulers"].values():
        for ua, entry in scheduler.snapshot()["by_user_agent"].items():
            bucket = by_ua.setdefault(ua, {"in_flight": 0, "queued": 0, "accepted": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for ua, accepted in app["ua_counters"].items():
        bucket = by_ua.setdefault(ua, {"in_flight": 0, "queued": 0, "accepted": 0})
        bucket["accepted"] += accepted
    return by_ua


def global_by_session(app: web.Application) -> dict[str, dict]:
    """The session-stats registry: per (session, flow) usage — requests,
    tokens, wait/run time and throughput —
    with live in-flight/queued merged in from the scheduler snapshots.
    Sessions appear only when a client sent `X-Session-Id` or
    `X-Claude-Code-Session-Id`; requests without an id stay in the global
    counters. The ids are sanitized display labels, never identities."""
    sessions = app["session_stats"].snapshot()
    live: dict[str, dict[str, int]] = {}
    for scheduler in app["schedulers"].values():
        for session_id, entry in scheduler.snapshot()["by_session"].items():
            bucket = live.setdefault(session_id, {"in_flight": 0, "queued": 0})
            bucket["in_flight"] += entry["in_flight"]
            bucket["queued"] += entry["queued"]
    for session_id, session in sessions.items():
        row = dict(session)
        entry = live.get(session_id, {"in_flight": 0, "queued": 0})
        row["in_flight"] = entry["in_flight"]
        row["queued"] = entry["queued"]
        sessions[session_id] = row
    return sessions


def stats_payload(app: web.Application) -> dict:
    """Machine-readable twin of the landing page."""
    config: Config = app["config"]
    schedulers: dict[str, BackendScheduler] = app["schedulers"]
    requests = counter_totals(app)
    for level in config.priorities:
        key = f"accepted_p{level}"
        if key in app["counters"]:
            requests[key] = app["counters"][key]
    backends = []
    for name in sorted(config.backends):
        backend = config.backends[name]
        snap = schedulers[name].snapshot()
        backends.append({
            "name": name,
            "base_url": backend.base_url,
            "limit": backend.limit,
            "cancel": backend.cancel,
            "resume": backend.resume,
            "preempt": backend.preempt,
            "pause_bg_during_chat": backend.pause_bg_during_chat,
            "completions": backend.completions,
            "running": snap["running"],
            "bg_paused": snap["bg_paused"],
            "queues": snap["queues"],
            "by_priority": snap["by_priority"],
            # Per-backend view is LIVE counts only; `accepted` is a lifetime
            # app counter, merged per backend it would double-count a key's
            # accepts across every backend (the global `by_key` owns it).
            "by_key": snap["by_key"],
        })
    return {
        "version": __version__,
        "uptime_seconds": round(uptime(app), 3),
        "requests": requests,
        "by_priority": _global_by_priority(app),
        "by_key": global_by_key(app),
        "by_user_agent": global_by_user_agent(app),
        "sessions": global_by_session(app),
        "backends": backends,
        "aliases": dict(config.aliases),
    }
