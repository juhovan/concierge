"""Server-rendered landing page: endpoints, aliases, per-backend state, live counters.

Self-contained HTML — stdlib string building only; no external assets, no CDN,
no build step. Every number is rendered server-side so the page is useful with
JavaScript disabled; the inline script then refreshes the cells marked by id
from `GET /stats`, the machine-readable twin of this page.
"""

from __future__ import annotations

import html
import json
import shlex
import unicodedata

from . import __version__
from .config import Config
from .scheduler import BackendScheduler

ENDPOINTS = [
    ("GET", "/v1/models", "Model list: raw <backend>/<model> ids plus every alias."),
    ("POST", "/v1/chat/completions", "Chat completion — stream or JSON."),
    ("POST", "/v1/completions", "Legacy completions; only on backends with completions: true."),
    ("GET", "/healthz", "Liveness; the only endpoint open without auth."),
    ("GET", "/stats", "Everything on this page as JSON."),
    ("GET", "/metrics", "Usage and speed per model, for Prometheus."),
]

# (label, counter key — identical in app["counters"] and /stats "requests")
# `finished_ok` / `failed_upstream` / `abandoned_client` count per CLIENT
# REQUEST, not per upstream segment: a preempted-then-resumed job is two
# upstream calls but exactly one finish. The legacy per-lane accepted
# counters (`LEGACY_ACCEPT_KEYS`) keep counting and ride `/stats` unchanged;
# the page shows only their sum.
COUNTERS = [
    ("Completions finished ok", "finished_ok"),
    ("Completions failed upstream", "failed_upstream"),
    ("Abandoned by client", "abandoned_client"),
    ("Preemptions triggered", "preemptions"),
    ("Resumptions started", "resumptions"),
]
LEGACY_ACCEPT_KEYS: tuple[str, ...] = ("accepted_chat", "accepted_bg")
COUNTER_KEYS: tuple[str, ...] = LEGACY_ACCEPT_KEYS + tuple(key for _, key in COUNTERS)

_STYLE = """
:root{color-scheme:light dark;--bg:#fbfbfa;--fg:#1b1b1b;--mut:#6a6a6a;--line:#d9d9d4;
      --code:#efefec;--accent:#0a6cff}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#d8dade;--mut:#9aa0a8;
      --line:#31363d;--code:#1e2228;--accent:#6ea8ff}}
body{margin:0 auto;padding:1.5rem;max-width:64rem;background:var(--bg);color:var(--fg);
     line-height:1.45}
h1{font-size:1.5rem;margin:0 0 .2rem}
h2{font-size:1.05rem;margin:1.6rem 0 .4rem}
table{border-collapse:collapse;margin:.3rem 0}
th,td{border:1px solid var(--line);padding:.28rem .55rem;text-align:left;vertical-align:top}
th{font-weight:600}
code,pre{background:var(--code);border-radius:4px}
code{padding:.05rem .25em}
pre{padding:.6rem .8rem;overflow-x:auto;border:1px solid var(--line)}
pre code{background:none;padding:0}
button{font:inherit;font-size:.8rem;padding:.1rem .55rem;border:1px solid var(--line);
       border-radius:4px;background:var(--code);color:var(--fg);cursor:pointer}
.mut{color:var(--mut)}
.ver{color:var(--mut);font-weight:400;font-size:1rem}
.num{text-align:right}
"""

# /stats is relative to the page ("stats" resolves to /stats from /), and the
# .origin spans get this page's origin so the curl examples are copy-pasteable
# on the deployed site. Every update is a no-op when an element is missing.
_SCRIPT = """
(function () {
  function put(id, v) { var e = document.getElementById(id); if (e) e.textContent = v; }
  function up(u) {
    var d = Math.floor(u), h = Math.floor(d / 3600), m = Math.floor(d % 3600 / 60);
    return (h ? h + "h " : "") + m + "m " + (d % 60) + "s";
  }
  document.querySelectorAll(".origin").forEach(function (e) { e.textContent = location.origin; });
  var copy = document.getElementById("copy-dirs");
  if (copy) {
    copy.disabled = !navigator.clipboard;
    copy.addEventListener("click", function () {
      var block = document.getElementById("agent-dirs");
      if (!block || !navigator.clipboard) return;
      navigator.clipboard.writeText(block.textContent).then(function () {
        copy.textContent = "Copied";
        setTimeout(function () { copy.textContent = "Copy block"; }, 1500);
      }).catch(function () {});
    });
  }
  function cell(v) { var td = document.createElement("td"); td.className = "num";
                     td.textContent = v; return td; }
  function tcell(v) { var td = document.createElement("td"); td.textContent = v;
                      return td; }
  function tick() {
    fetch("stats", { headers: { "Accept": "application/json" } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (s) {
        if (!s) return;
        put("uptime", up(s.uptime_seconds));
        for (var k in s.requests) put("c-" + k.replace(/_/g, "-"), s.requests[k]);
        put("c-accepted", (s.requests.accepted_chat || 0) + (s.requests.accepted_bg || 0));
        s.backends.forEach(function (b, i) {
          put("b" + i + "-running", b.running.length + " / " + b.limit);
          put("b" + i + "-resume", b.queues.resume);
          put("b" + i + "-pause", b.bg_paused ? "paused" : (b.pause_bg_during_chat ? "yes" : "no"));
          for (var level in (b.by_priority || {})) {
            var e = b.by_priority[level];
            put("b" + i + "-p" + level + "-in", e.in_flight);
            put("b" + i + "-p" + level + "-q", e.queued);
          }
        });
        for (var level in (s.by_priority || {})) {
          var g = s.by_priority[level];
          put("all-p" + level + "-in", g.in_flight);
          put("all-p" + level + "-q", g.queued);
        }
        var keys = document.getElementById("keys-body");
        if (keys) {
          keys.textContent = "";
          Object.keys(s.by_key || {}).sort().forEach(function (name) {
            var k = s.by_key[name], tr = document.createElement("tr");
            tr.appendChild(cell(name));
            tr.appendChild(cell(k.in_flight));
            tr.appendChild(cell(k.queued));
            tr.appendChild(cell(k.accepted));
            tr.appendChild(tcell(k.user_agent || ""));
            tr.appendChild(tcell(k.client_id || ""));
            keys.appendChild(tr);
          });
        }
        var uas = document.getElementById("ua-body");
        if (uas) {
          uas.textContent = "";
          Object.keys(s.by_user_agent || {}).sort().forEach(function (ua) {
            var u = s.by_user_agent[ua], tr = document.createElement("tr");
            tr.appendChild(tcell(ua || "(none)"));
            tr.appendChild(cell(u.in_flight));
            tr.appendChild(cell(u.queued));
            tr.appendChild(cell(u.accepted));
            uas.appendChild(tr);
          });
        }
        var ses = document.getElementById("sessions-body");
        if (ses) {
          ses.textContent = "";
          // /stats is a JSON object, so JavaScript enumerates integer-like
          // ids ("123") first: a refresh can reorder such ids against the
          // server-rendered newest-first order. Accepted — same sessions,
          // display order only.
          var ids = Object.keys(s.sessions || {}).slice(0, 10);
          ids.forEach(function (id) {
            var e = s.sessions[id], tr = document.createElement("tr");
            tr.appendChild(tcell(id || "(empty)"));
            tr.appendChild(cell(e.accepted));
            tr.appendChild(cell(e.total_tokens));
            tr.appendChild(cell(e.wait_s));
            tr.appendChild(cell(e.run_s));
            tr.appendChild(cell(e.tokens_per_s));
            tr.appendChild(cell(e.est_saved_s));
            tr.appendChild(cell(Object.keys(e.flows || {}).length));
            ses.appendChild(tr);
          });
        }
      })
      .catch(function () {});
  }
  setInterval(tick, 5000);
  tick();
})();
"""


def _e(value: object) -> str:
    return html.escape(str(value))


# Control characters would split the one-line-per-entry directions block, so
# an alias/backend name spells them out instead (`a"b\x0aINJECTED`).
_CONTROL = str.maketrans({chr(c): f"\\x{c:02x}" for c in [*range(0x20), 0x7F]})


def _flat(value: object) -> str:
    return str(value).translate(_CONTROL)


def _json_arg(body: dict) -> str:
    """Example `-d` argument: `json.dumps` keeps the payload valid JSON for
    any model name (quotes, newlines) and `shlex.quote` keeps it one shell
    word, so a hostile alias cannot break the curl example or add a line.
    """
    return shlex.quote(json.dumps(body))


def _width(text: str) -> int:
    """Columns `text` occupies in a terminal — a stdlib approximation of
    wcwidth (no dependency): combining marks take none, East-Asian Wide and
    Fullwidth take two. Only the cosmetic `->` alignment of the alias listing
    uses it; plain `len` misaligns that column on non-ASCII aliases.
    """
    return sum(0 if unicodedata.combining(c)
               else 2 if unicodedata.east_asian_width(c) in ("W", "F")
               else 1 for c in text)


def _uptime(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return (f"{hours}h " if hours else "") + f"{minutes}m {secs}s"


def _cap(flag: bool) -> str:
    return "yes" if flag else "no"


def _endpoints(config: Config) -> str:
    rows = "".join(
        f"<tr><td>{method}</td><td><code>{_e(path)}</code></td><td>{_e(what)}</td></tr>"
        for method, path, what in ENDPOINTS)
    level_paths = ", ".join(f"<code>/p{_e(level)}/…</code>" for level in config.priorities)
    return ("<table><tr><th></th><th>Path</th><th>What</th></tr>" + rows + "</table>"
            '<p class="mut">Priority: a level <code>'
            f'{_e(config.priorities[0])}</code>–<code>{_e(config.priorities[-1])}</code>'
            " (lowest number = highest), from the <code>X-Priority</code> header, "
            "the path prefix (" + level_paths + ") on the API paths "
            "(<code>/v1/models</code> and both completions endpoints), or the "
            "default of the API key used. The API paths, <code>/</code> and "
            "<code>/stats</code> all need <code>Authorization: Bearer …</code>; "
            "<code>/healthz</code> stays open.</p>")


def _directions(config: Config, origin: str) -> str:
    """One fenced, paste-ready directions block for a coding agent's config.

    Built from the live config — the priority levels, the real alias table,
    working examples — plus the origin of the request being answered, so what
    is copied works as-is on the deployed site or on a dev port. It NEVER
    contains a key value: only the `$LLM_TOKEN` placeholder. Operator input
    (alias names and targets) is escaped like everything else on the page, and
    control characters in it are spelled out (`_flat`) so no name can add a
    line to a block that agents read and copy line by line.
    """
    levels = ", ".join(str(level) for level in config.priorities)
    worst = config.priorities[-1]
    lines = [
        "# concierge - one OpenAI-compatible endpoint for the local engines.",
        f"#   priority: 1 (highest) .. 5 (lowest); exposed levels: {levels}",
        "#   set it with the X-Priority header, the path prefix",
        f"#   ({origin}/p<level>/v1/... routes at that level), or the key default.",
        "# Authenticate: Authorization: Bearer <your token>  (never the router's own key)",
        "#",
    ]
    # The priority promise, told straight: only a cancel-capable,
    # preempt-enabled backend interrupts a running lower-priority segment;
    # elsewhere a better-priority request still goes first but waits for the
    # next free slot.
    cancelable = sorted(_flat(name) for name, backend in config.backends.items()
                        if backend.can_cancel and backend.preempt)
    if cancelable:
        lines += [
            "# A better-priority request preempts running worse-priority work on the",
            f"#   engines that can cancel ({', '.join(cancelable)}); elsewhere it only queues.",
        ]
    else:
        lines += [
            "# No cancel-capable engine here, so running work is never interrupted:",
            "#   a better-priority request still goes first, but only for the next slot.",
        ]
    lines.append("#")
    if config.aliases:
        entries = [(_flat(name), _flat(target))
                   for name, target in sorted(config.aliases.items())]
        width = max(_width(name) for name, _ in entries)
        lines.append("# Models - use an alias or a full <backend>/<model> id.")
        for name, target in entries:
            # f"{name:<{width}}" pads by code points, not display columns;
            # pad by _width so CJK/combining aliases still align the arrow.
            pad = max(0, width - _width(name))
            lines.append(f"#   {name}{' ' * pad} -> {target}")
        lines.append("# A bare model name outside the aliases is a 404 by design.")
    else:
        lines += [
            "# Models - no aliases configured: address an engine as <backend>/<model>;",
            f"#   a bare name (no slash) routes to {_flat(config.default_backend)}.",
        ]
    example = sorted(config.aliases)[0] if config.aliases else f"{config.default_backend}/<model>"
    payload = {"model": example, "messages": [{"role": "user", "content": "hi"}]}
    lines += [
        "#",
        "# curl:",
        f'#   curl -s {origin}/v1/models -H "Authorization: Bearer $LLM_TOKEN"',
        f"#   curl -s {origin}/v1/chat/completions \\",
        '#     -H "Authorization: Bearer $LLM_TOKEN" -H "Content-Type: application/json" \\',
        "#     -H \"X-Priority: 1\" \\",
        f"#     -d {_json_arg(payload)}",
        "#   (or post the same body to /p<level>/v1/chat/completions for a",
        f"#    fixed level: the SDK base_url {origin}/p{worst}/v1 always admits at level {worst})",
        "#",
        "# Python (openai SDK):",
        f'#   client = OpenAI(base_url="{origin}/v1", api_key=os.environ["LLM_TOKEN"])',
    ]
    return ('<p class="mut">Paste this into an agent config or prompt. '
            '<button id="copy-dirs" type="button" title="Copy the whole block. '
            'Needs a secure context: when the browser blocks the clipboard '
            'API, select the text and copy it by hand.">Copy block</button></p>'
            f'<pre><code id="agent-dirs">{_e("\n".join(lines))}</code></pre>')


def _aliases(config: Config) -> str:
    if not config.aliases:
        return ('<p class="mut">No aliases configured: bare model ids fall through to '
                f"the default backend ({_e(config.default_backend)}).</p>")
    rows = "".join(
        f"<tr><td><code>{_e(name)}</code></td><td><code>{_e(target)}</code></td></tr>"
        for name, target in sorted(config.aliases.items()))
    return ("<table><tr><th>Alias</th><th>Backend / model</th></tr>" + rows + "</table>"
            '<p class="mut">A bare model name outside this list is a 404 — with aliases '
            "configured the no-slash namespace belongs to them. "
            "<code>&lt;backend&gt;/&lt;model&gt;</code> still addresses an engine "
            "directly.</p>")


def _backends(config: Config, schedulers: dict[str, BackendScheduler]) -> str:
    rows = []
    for i, name in enumerate(sorted(config.backends)):
        backend = config.backends[name]
        snap = schedulers[name].snapshot()
        # The flag, but "paused" while the gate is actually holding lower
        # levels back — the live state is what tells the operator the feature
        # is working.
        pause_cell = "paused" if snap["bg_paused"] else _cap(backend.pause_bg_during_chat)
        rows.append(
            "<tr>"
            f"<td><b>{_e(name)}</b></td>"
            f"<td><code>{_e(backend.base_url)}</code></td>"
            f'<td class="num">{backend.limit}</td>'
            f"<td>{_e(backend.cancel)}</td>"
            f"<td>{_cap(backend.resume)}</td>"
            f"<td>{_cap(backend.preempt)}</td>"
            f'<td id="b{i}-pause">{pause_cell}</td>'
            f"<td>{_cap(backend.completions)}</td>"
            f'<td class="num" id="b{i}-running">{len(snap["running"])} / {backend.limit}</td>'
            f'<td class="num" id="b{i}-resume">{snap["queues"]["resume"]}</td>'
            "</tr>")
    return ("<table><tr><th>Backend</th><th>Base URL</th><th>Limit</th><th>Cancel</th>"
            "<th>Resume</th><th>Preempt</th><th>Pause lower</th><th>Completions</th>"
            "<th>In-flight</th><th>Resumed queue</th></tr>"
            + "".join(rows) + "</table>"
            '<p class="mut">Resumed queue: jobs preempted mid-answer, waiting for their '
            "slot back (their per-level live count keeps the priority they came with). "
            "<i>Pause lower</i> is the per-backend hold-back setting; it reads "
            "<b>paused</b> while a running job holds back <i>new</i> submissions at strictly "
            "lower priorities (already-running jobs and resumed segments keep going).</p>")


_ZERO = {"in_flight": 0, "queued": 0}


def _priorities(config: Config, schedulers: dict[str, BackendScheduler]) -> str:
    """Per-backend in-flight / queued for every exposed priority level, plus
    the global rollup — the live view of the admission queues."""
    head = "".join(f"<th>p{_e(level)}</th>" for level in config.priorities)
    body = []
    for i, name in enumerate(sorted(config.backends)):
        snap = schedulers[name].snapshot()
        cells = []
        for level in config.priorities:
            entry = snap["by_priority"].get(str(level), {"in_flight": 0, "queued": 0})
            cells.append(f'<td class="num"><span id="b{i}-p{level}-in">{entry["in_flight"]}</span>'
                         f' / <span id="b{i}-p{level}-q">{entry["queued"]}</span></td>')
        body.append(f"<tr><td><b>{_e(name)}</b></td>" + "".join(cells) + "</tr>")
    totals: dict[str, dict[str, int]] = {}
    for snap in (schedulers[name].snapshot() for name in sorted(config.backends)):
        for level, entry in snap["by_priority"].items():
            acc = totals.setdefault(level, {"in_flight": 0, "queued": 0})
            acc["in_flight"] += entry["in_flight"]
            acc["queued"] += entry["queued"]
    total_cells = "".join(
        f'<td class="num"><span id="all-p{level}-in">'
        f'{totals.get(str(level), _ZERO)["in_flight"]}</span>'
        f' / <span id="all-p{level}-q">{totals.get(str(level), _ZERO)["queued"]}</span></td>'
        for level in config.priorities)
    rows = "".join(body) + f'<tr><td><b>all</b></td>{total_cells}</tr>'
    return ("<table><tr><th></th>" + head + "</tr>" + rows + "</table>"
            '<p class="mut">in-flight / queued per priority level, 1 = highest. A '
            "request's level comes from <code>X-Priority</code>, the "
            "<code>/p&lt;level&gt;/…</code> path prefix, or the API key's default.</p>")


def _keys(by_key: dict[str, dict]) -> str:
    """Attribution rows for the named keys (and the implicit chat/bg
    identities): name only, never a key value — and hostile names are escaped
    like everything else. The last two columns are the last-seen origin
    labels of that key's traffic (display strings, not identities)."""
    if not by_key:
        return ('<p class="mut">No traffic attributed to a key yet.</p>')
    rows = "".join(
        f'<tr><td><code>{_e(name)}</code></td>'
        f'<td class="num">{entry["in_flight"]}</td>'
        f'<td class="num">{entry["queued"]}</td>'
        f'<td class="num">{entry["accepted"]}</td>'
        f'<td>{_e(_flat(entry.get("user_agent", "")))}</td>'
        f'<td>{_e(_flat(entry.get("client_id", "")))}</td></tr>'
        for name, entry in sorted(by_key.items()))
    return ('<table id="keys"><tr><th>Key name</th><th>In-flight</th><th>Queued</th>'
            "<th>Accepted</th><th>User-Agent (last)</th><th>Client id (last)</th></tr>"
            f'<tbody id="keys-body">{rows}</tbody></table>'
            '<p class="mut">Requests attributed to the API key that authenticated them '
            "— behind a shared proxy token the key name is the only reliable origin. "
            "Key values are never shown.</p>")


def _traffic(by_ua: dict[str, dict]) -> str:
    """Traffic grouped by the truncated User-Agent header: per-tool
    visibility while callers still share one token. The header is
    attacker-controlled free text, so rows are control-flattened and escaped
    server-side (`(none)` = the client sent no User-Agent), and the JS
    refresh rebuilds them with textContent. Labels describe clients; keys
    remain the only identity."""
    if not by_ua:
        return '<p class="mut">No traffic attributed to a client yet.</p>'
    rows = "".join(
        f'<tr><td><code>{_e(_flat(ua)) if ua else "(none)"}</code></td>'
        f'<td class="num">{entry["in_flight"]}</td>'
        f'<td class="num">{entry["queued"]}</td>'
        f'<td class="num">{entry["accepted"]}</td></tr>'
        for ua, entry in sorted(by_ua.items()))
    return ('<table id="ua"><tr><th>Client (User-Agent)</th><th>In-flight</th>'
            "<th>Queued</th><th>Accepted</th></tr>"
            f'<tbody id="ua-body">{rows}</tbody></table>'
            "<p class=\"mut\">Best-effort labels from the request's <code>User-Agent</code> "
            "header (truncated, one line): which tool is knocking, not who is allowed.</p>")


def _requests(counters: dict[str, int], uptime_seconds: float) -> str:
    # The page shows one accepted total; the per-lane legacy counters behind
    # it keep counting and ride /stats unchanged.
    accepted = sum(counters.get(key, 0) for key in LEGACY_ACCEPT_KEYS)
    items = (f'<li>Accepted requests: <b id="c-accepted">{accepted}</b></li>'
             + "".join(
                 f'<li>{_e(label)}: <b id="c-{key.replace("_", "-")}">{counters.get(key, 0)}</b></li>'
                 for label, key in COUNTERS))
    return (f'<p>Uptime: <b id="uptime">{_uptime(uptime_seconds)}</b></p>'
            f"<ul>{items}</ul>")


def _curl(config: Config) -> str:
    model = sorted(config.aliases)[0] if config.aliases else f"{config.default_backend}/<model>"
    # Same construction as the directions block: valid JSON whatever the
    # alias holds, one shell word.
    payload = _json_arg({"model": model, "messages": [{"role": "user", "content": "hello"}],
                         "stream": True})
    chat = ('curl -sN \\\n'
            '  -H "Authorization: Bearer $CONCIERGE_API_KEY" \\\n'
            '  -H "Content-Type: application/json" \\\n'
            '  <span class="origin"></span>/v1/chat/completions \\\n'
            f"  -d {_e(payload)}")
    return ("<pre><code>" + chat + "</code></pre>"
            '<p class="mut">Paths are relative to this site — the script above fills in '
            "the full origin; replace <code>$CONCIERGE_API_KEY</code> with your token. "
            "Address a fixed priority level by prefixing the path with "
            "<code>/p&lt;level&gt;</code>, e.g. "
            f"<code>/p{config.priorities[0]}/v1/chat/completions</code>.</p>")


def _sessions(sessions: dict[str, dict], limit: int = 10) -> str:
    """Compact per-session usage table: the most recently active sessions
    (the registry hands them over newest-first), capped at `limit` rows.
    Session/flow ids are attacker-controlled header labels, so rows are
    control-flattened and escaped like every other cell; the JS refresh
    rebuilds them from /stats. The numbers are lifetime sums per session —
    see the README for the metric definitions and the est_saved_s caveat."""
    if not sessions:
        return ('<p class="mut">No session stats yet: they appear when a client '
                'sends <code>X-Session-Id</code> (or the Claude Code '
                '<code>X-Claude-Code-Session-Id</code> header) — display-only '
                'labels, never identities.</p>')
    rows = "".join(
        f'<tr><td><code>{_e(_flat(session_id)) or "(empty)"}</code></td>'
        f'<td class="num">{entry.get("accepted", 0)}</td>'
        f'<td class="num">{entry.get("total_tokens", 0)}</td>'
        f'<td class="num">{entry.get("wait_s", 0)}</td>'
        f'<td class="num">{entry.get("run_s", 0)}</td>'
        f'<td class="num">{entry.get("tokens_per_s", 0)}</td>'
        f'<td class="num">{entry.get("est_saved_s", 0)}</td>'
        f'<td class="num">{len(entry.get("flows") or {})}</td></tr>'
        for session_id, entry in list(sessions.items())[:limit])
    return ('<table id="sessions"><tr><th>Session</th><th>Requests</th>'
            "<th>Tokens</th><th>Wait s</th><th>Run s</th><th>Tokens/s</th>"
            "<th>Est. saved s</th><th>Flows</th></tr>"
            f'<tbody id="sessions-body">{rows}</tbody></table>'
            '<p class="mut">Per-session usage from the <code>X-Session-Id</code> / '
            '<code>X-Claude-Code-Session-Id</code> and <code>X-Flow-Id</code> '
            'headers (truncated, one line, display-only labels): requests, summed '
            'upstream tokens, admission wait, generation time, completion '
            'throughput, and the rough est_saved_s lane estimate (see README — '
            'an estimate, not a measurement). Flow-level detail is in '
            '<code>/stats</code>.</p>')


def render_index(config: Config, schedulers: dict[str, BackendScheduler],
                 counters: dict[str, int], uptime_seconds: float, origin: str,
                 by_key: dict[str, dict] | None = None,
                 by_user_agent: dict[str, dict] | None = None,
                 sessions: dict[str, dict] | None = None) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>concierge</title>
<style>{_STYLE}</style>
</head>
<body>
<h1>concierge <span class="ver">v{_e(__version__)}</span></h1>
<p class="mut">An OpenAI-compatible front door in front of local LLM engines: stable
model aliases, and priority admission (1 = highest .. 5 = lowest) — lower-priority
work is preempted and resumed, spliced into one continuous stream, on engines that
can cancel.</p>
<h2>Endpoints</h2>
{_endpoints(config)}
<h2>Use from an agent</h2>
{_directions(config, origin)}
<h2>Model aliases</h2>
{_aliases(config)}
<h2>Backends</h2>
{_backends(config, schedulers)}
<h2>Priorities</h2>
{_priorities(config, schedulers)}
<h2>Keys</h2>
{_keys(by_key or {})}
<h2>Traffic by client</h2>
{_traffic(by_user_agent or {})}
<h2>Traffic by session</h2>
{_sessions(sessions or {})}
<h2>Requests</h2>
{_requests(counters, uptime_seconds)}
<h2>Try it</h2>
{_curl(config)}
<p class="mut">The numbers above refresh every 5 s from <code>/stats</code>; they are
also rendered on load, so the page works without JavaScript. Informational only —
nothing here changes configuration or jobs.</p>
<script>{_SCRIPT}</script>
</body>
</html>
"""
