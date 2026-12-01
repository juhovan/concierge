"""Server-rendered landing page: endpoints, aliases, per-backend state, live counters.

Self-contained HTML — stdlib string building only; no external assets, no CDN,
no build step. Every number is rendered server-side so the page is useful with
JavaScript disabled; the inline script then refreshes the cells marked by id
from `GET /stats`, the machine-readable twin of this page.
"""

from __future__ import annotations

import html

from . import __version__
from .config import Config
from .scheduler import BackendScheduler

ENDPOINTS = [
    ("GET", "/v1/models", "Model list: raw <backend>/<model> ids plus every alias."),
    ("POST", "/v1/chat/completions", "Chat completion — stream or JSON."),
    ("POST", "/v1/completions", "Legacy completions; only on backends with completions: true."),
    ("GET", "/healthz", "Liveness; the only endpoint open without auth."),
    ("GET", "/stats", "Everything on this page as JSON."),
]

# (label, counter key — identical in app["counters"] and /stats "requests")
# `finished_ok` / `failed_upstream` / `abandoned_client` count per CLIENT
# REQUEST, not per upstream segment: a preempted-then-resumed job is two
# upstream calls but exactly one finish.
COUNTERS = [
    ("Accepted chat requests", "accepted_chat"),
    ("Accepted background requests", "accepted_bg"),
    ("Completions finished ok", "finished_ok"),
    ("Completions failed upstream", "failed_upstream"),
    ("Abandoned by client", "abandoned_client"),
    ("Preemptions triggered", "preemptions"),
    ("Resumptions started", "resumptions"),
]
COUNTER_KEYS: tuple[str, ...] = tuple(key for _, key in COUNTERS)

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
  function tick() {
    fetch("stats", { headers: { "Accept": "application/json" } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (s) {
        if (!s) return;
        put("uptime", up(s.uptime_seconds));
        for (var k in s.requests) put("c-" + k.replace(/_/g, "-"), s.requests[k]);
        s.backends.forEach(function (b, i) {
          put("b" + i + "-running", b.running.length + " / " + b.limit);
          put("b" + i + "-q-chat", b.queues.chat);
          put("b" + i + "-q-resume", b.queues.resume);
          put("b" + i + "-q-bg", b.queues.bg);
          put("b" + i + "-pause", b.bg_paused ? "paused" : (b.pause_bg_during_chat ? "yes" : "no"));
        });
      })
      .catch(function () {});
  }
  setInterval(tick, 5000);
  tick();
})();
"""


def _e(value: object) -> str:
    return html.escape(str(value))


def _uptime(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return (f"{hours}h " if hours else "") + f"{minutes}m {secs}s"


def _cap(flag: bool) -> str:
    return "yes" if flag else "no"


def _endpoints() -> str:
    rows = "".join(
        f"<tr><td>{method}</td><td><code>{_e(path)}</code></td><td>{_e(what)}</td></tr>"
        for method, path, what in ENDPOINTS)
    return ("<table><tr><th></th><th>Path</th><th>What</th></tr>" + rows + "</table>"
            '<p class="mut">Background lane: the same paths under <code>/bg/…</code> — '
            "<code>/bg/v1/models</code>, <code>/bg/v1/chat/completions</code>, "
            "<code>/bg/v1/completions</code> — or <code>X-Priority: background</code> on "
            "the normal paths. Every endpoint except <code>/healthz</code> needs "
            "<code>Authorization: Bearer …</code>.</p>")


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
        # The flag, but "paused" while the gate is actually holding bg back —
        # the live state is what tells the operator the feature is working.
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
            f'<td class="num" id="b{i}-q-chat">{snap["queues"]["chat"]}</td>'
            f'<td class="num" id="b{i}-q-resume">{snap["queues"]["resume"]}</td>'
            f'<td class="num" id="b{i}-q-bg">{snap["queues"]["bg"]}</td>'
            "</tr>")
    return ("<table><tr><th>Backend</th><th>Base URL</th><th>Limit</th><th>Cancel</th>"
            "<th>Resume</th><th>Preempt</th><th>Pause bg</th><th>Completions</th>"
            "<th>In-flight</th>"
            "<th>Chat queue</th><th>Resumed-bg queue</th><th>Queued-bg queue</th></tr>"
            + "".join(rows) + "</table>"
            '<p class="mut">Resumed-bg: background jobs preempted for a chat, waiting for '
            "their slot back; queued-bg: background jobs never started. "
            "<i>Pause bg</i> is the <code>pause_bg_during_chat</code> setting; it reads "
            "<b>paused</b> while a chat is in flight and new background jobs are held off "
            "(a job already generating keeps running, and so do resumed segments).</p>")


def _requests(counters: dict[str, int], uptime_seconds: float) -> str:
    items = "".join(
        f'<li>{_e(label)}: <b id="c-{key.replace("_", "-")}">{counters.get(key, 0)}</b></li>'
        for label, key in COUNTERS)
    return (f'<p>Uptime: <b id="uptime">{_uptime(uptime_seconds)}</b></p>'
            f"<ul>{items}</ul>")


def _curl(config: Config) -> str:
    model = sorted(config.aliases)[0] if config.aliases else f"{config.default_backend}/<model>"
    payload = ('{"model": "' + model + '", "messages": [{"role": "user", "content": "hello"}],'
               ' "stream": true}')
    chat = ('curl -sN \\\n'
            '  -H "Authorization: Bearer $CONCIERGE_API_KEY" \\\n'
            '  -H "Content-Type: application/json" \\\n'
            '  <span class="origin"></span>/v1/chat/completions \\\n'
            f"  -d '{_e(payload)}'")
    bg = ('curl -sN \\\n'
          '  -H "Authorization: Bearer $CONCIERGE_BG_KEY" \\\n'
          '  -H "Content-Type: application/json" \\\n'
          '  <span class="origin"></span>/bg/v1/chat/completions \\\n'
          f"  -d '{_e(payload)}'")
    return ("<pre><code>" + chat + "</code></pre>"
            '<p class="mut">Background job (yields the slot to chat, resumes after):</p>'
            "<pre><code>" + bg + "</code></pre>"
            '<p class="mut">Paths are relative to this site — the script above fills in '
            "the full origin; replace <code>$CONCIERGE_API_KEY</code> / "
            "<code>$CONCIERGE_BG_KEY</code> with the lane keys.</p>")


def render_index(config: Config, schedulers: dict[str, BackendScheduler],
                 counters: dict[str, int], uptime_seconds: float) -> str:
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
model aliases, and interactive chat that gets the slot — background work is preempted
and resumed, spliced into one continuous stream.</p>
<h2>Endpoints</h2>
{_endpoints()}
<h2>Model aliases</h2>
{_aliases(config)}
<h2>Backends</h2>
{_backends(config, schedulers)}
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
