# concierge

An OpenAI-compatible front door in front of several local LLM engines. Two
jobs:

1. **Stable model aliases** — clients ask for a generic name like
   `architect`; repointing that alias to another backend/model in the config
   changes nothing in the clients.
2. **Priority admission** — every request carries a level from 1 (highest)
   to 5 (lowest); on slow single-slot local models the better level gets the
   slot, and worse work can be preempted (engine cancel endpoint) and resumed
   later, spliced into one continuous client stream.

The app is aiohttp, single-file-per-concern, no database. Endpoints:

| Path | Priority |
|---|---|
| `POST /v1/chat/completions` | `X-Priority` header, else the API key's default |
| `POST /p<N>/v1/chat/completions` | the path prefix selects level `N` |

`GET /v1/models` and `POST /v1/completions` (only on backends that set
`completions: true`) exist in both spellings — plain and `/p<N>/…`. The
prefix is scoped to the API paths only: `/healthz`, `/` (landing page),
`/stats` and `/metrics` take no `/p<N>/` prefix. `GET /healthz` is open (no
auth), `GET /` plus `GET /stats` are the informational pair (see "Landing page
and stats"), and `GET /metrics` is for Prometheus (see "Prometheus metrics").

Only the exposed levels are routed under `/p<N>/`: a request on an
unexposed or unknown level prefix (`/p9/…` when the levels are 1..5) is a
**404**, never a silent fallback to another level.

## Model aliases

```yaml
aliases:
  architect: strata/qwen3.8-flash-next
  grunt: abyss/claude-haiku
```

An alias may also be a mapping with an optional `context` — the context
window (in tokens) advertised for that alias in `/v1/models`:

```yaml
aliases:
  qwen: {target: strata/Qwen3.8-Flash-Next, context: 270336}
```

- An alias target is `<backend>/<model>`. The backend part is validated at
  config load (it can never route); the model part is **not** checked against
  the engine's `/v1/models`.
- An alias mapping may also carry the capability metadata clients read per row in `/v1/models`: `reasoning: true` plus `levels` (allowed effort names, `low|medium|high|xhigh|max`), `default_level` (must be one of `levels`), `accepts_none`, `reasoning_required`, `input_modalities` (`text`, `image`), `pricing` (`{input, output}`, USD per token) and `max_tokens`. Each is emitted only when set — `supported_reasoning_levels` (with `"none"` first when `accepts_none`), `default_reasoning_level`, `reasoning_required`, `input_modalities`, `pricing` (mapped to OpenRouter's `prompt`/`completion` per-token keys for cost display), `max_tokens` (also enforced, see "Output limit") — so clients can derive the right effort ladder, context window, modalities, cost display and output cap without per-client overrides. `accepts_none` and `reasoning_required` require `levels` (they only matter alongside a ladder).
- **Resolution order:** an exact alias hit always resolves to its
  backend+model, with the usual preemption rules of that backend. The
  client keeps its own name everywhere (`response.model`, streamed chunks).
- **Unknown alias → 404** `not_found_error` listing the available alias names.
  Once `aliases` is configured, the *bare* (no-slash) model namespace belongs
  to the aliases: a bare unknown name is rejected instead of silently landing
  on `default_backend`. Model ids containing a slash (`Qwen/Qwen3-32B`) and
  explicit `<backend>/<model>` ids keep routing exactly as before. With no
  `aliases` configured at all, bare ids still fall through to
  `default_backend` (the pre-alias behaviour).
- **Alias target absent from the engine → still routed.** Discovery and
  routing are independent: a stale alias sends the request and the engine
  answers with its own error (e.g. model not found). Fail-open on purpose —
  discovery is cached/best-effort, and a `/v1/models` blip must not take the
  front door down.

### What `/v1/models` advertises

Merged raw ids **plus** the aliases. Raw backend models appear prefixed
(`abyss/deepseek-v4.1-flash`, `owned_by: <backend>`); each configured alias
appears as its own entry with `owned_by: concierge`. When the engine reports
`max_model_len` (vLLM does), it passes through to clients so they see the
real context window instead of falling back to their own default; an alias
advertises its configured `context` when set, and otherwise the target's
engine-reported `max_model_len` automatically. Clients
picking a model from the listing therefore see both the stable names and the
raw escape hatch; repointing an alias never removes an id clients might have
cached.

## Configuration

Plain YAML, same shape the old ansible template rendered. See
[`config.example.yml`](config.example.yml) for the full annotated version.
The file contains API keys: keep it out of git, mode `0600` **owned by
`65534:65534`** (the container's uid; see "Running locally") — `.dockerignore`
excludes `config.yml` so it can never bake into the image.

| Field | Meaning |
|---|---|
| `listen`, `port` | Bind address (default `0.0.0.0:8080`) |
| `chat_api_key` | Shared bearer token; its identity's default priority is 1; compared with `hmac.compare_digest`, never forwarded upstream |
| `priorities` | The exposed levels, a subset of `1..5` (default all five); `/p<N>/` routes and per-level queues exist for these levels only |
| `api_keys` | Named bearer tokens `{name, key, priority?, origins?}` for per-origin attribution; see "Named keys" |
| `aliases` | Stable name → `<backend>/<model>`, or a mapping carrying `{target, context?, reasoning?, levels?, default_level?, accepts_none?, reasoning_required?, input_modalities?, pricing?, max_tokens?}` (see above) |
| `default_backend` | Where a bare model id goes (only reachable when no alias claims it) |
| `models_cache_seconds` | `/v1/models` discovery cache (default 60; stale data is served when an engine is down) |
| `max_request_body_mb` | Largest accepted request body in MiB (default 16). aiohttp's built-in 1 MiB default 413-rejects long multimodal transcripts (a chat request with a few image attachments); bodies above the cap are still 413'd — keep it modest, concierge buffers request bodies in memory |
| `backends[].name` | Model-id prefix and `owned_by` value; unique |
| `backends[].base_url` | API root including `/v1`; `/models`, `/chat/completions`, `/completions`, `/strata/cancel` are appended |
| `backends[].api_key` | Sent upstream as `Authorization: Bearer …`; omit for a key-less engine |
| `backends[].host_header` | `Host` header sent upstream instead of the URL host (engines behind DNS-rebinding protection) |
| `backends[].limit` | Concurrent upstream requests admitted to this backend, **shared across all priorities**. p1 may use all slots; other priorities leave one slot free when `limit > 1` |
| `backends[].cancel` | `strata_cancel` enables `POST /v1/strata/cancel`; `none` is queue-only |
| `backends[].resume` | Re-send after preemption; requires `strata_cancel` |
| `backends[].preempt` | Defaults to `cancel == strata_cancel`; set `false` to keep running jobs untouched |
| `backends[].pause_bg_during_chat` | Default `true`: a new job waits a while before it joins a running job of a better priority ([the hold](docs/scheduling.md#the-hold-pause_bg_during_chat)) |
| `backends[].bg_wait_base_seconds` | How long a long prompt is held beside one job of a better priority (default 30 seconds); doubles for each further one |
| `backends[].bg_short_wait_seconds` | The same for a short request (default 0) |
| `backends[].short_prompt_chars` | Prompt text length at or below which a request is short (default 256 characters) |
| `backends[].short_max_tokens` | Requested output length at or below which a request is short (default 256 tokens) |
| `backends[].completions` | Serve legacy `/v1/completions` for this backend |
| `backends[].max_output_tokens` | The most output tokens one request may ask for (default: no limit); see "Output limit" |
| `backends[].request_usage` | Default `false`. Ask the engine for token usage on a stream even when the client did not, and keep the extra chunk from the client. Set it for engines that report no usage unasked (vLLM), or those streams are missing from the token metrics. Leave it off for Abyss and Basalt: they put usage on the finish chunk anyway, and Basalt moves it off that chunk when asked. Non-streaming requests always ask |
| `backends[].connect_timeout` / `read_timeout` / `heartbeat_seconds` | Per-backend overrides (defaults 10, 1800, 10; global defaults also accepted at top level) |

## Priorities

Every request resolves to one level from 1 (highest) to `MAX_PRIORITY` = 5,
first match:

1. **`X-Priority` header** — `1`..`5`. Malformed (`foo`, `0`, `9`) is a
   **400**, but only after auth succeeded (a wrong token still answers 401
   first).
2. **The `/p<N>/…` path prefix** — the same endpoint paths under a level
   prefix select that level. Only the exposed levels are routed, so an
   unexposed prefix 404s.
3. **The key's default** — a named key's configured `priority`, else the
   implicit shared identity's default.

Each backend runs at most `limit` requests at a time and has one queue per
level, served strictly by level. In short:

- Level 1 may use every slot; the others leave one free and run at most one job
  beside a better one.
- A new job waits a while (30 seconds by default) before it joins a running job
  of a better priority. Short requests do not wait.
- On an engine that can cancel, a waiting job takes the slot of worse running
  ones. Their answers continue afterwards in the same client stream.

[docs/scheduling.md](docs/scheduling.md) has the exact rules and limits. While a
job waits for a slot, a streaming client receives an SSE comment
(`: keep-alive`) every `heartbeat_seconds`.

## Named keys (`api_keys`)

`api_keys` is a list of `{name, key, priority?, origins?}` entries (defaults:
`priority: 3` — which must be one of the exposed levels — and an empty
free-text `origins`). Each named token authenticates on **any** path (they
are identities, not path guards) and its `name` then carries per-key
`in_flight` / `queued` / `accepted` counters in `/stats` and on the landing
page, so an operator can see which origin is loading the engines. Only names
are ever displayed — a key value appears nowhere in stats, errors, logs or
the landing page.

Without `api_keys`, the shared `chat_api_key` token guards the plain paths
at its identity's default priority (1).

## Output limit

A model that gets stuck can write until its context window is full. Set
`max_output_tokens` on a backend, or `max_tokens` on an alias, to stop that; if
both are set, the lower one counts.

Concierge lowers the request's `max_tokens` / `max_completion_tokens` to the
limit, and adds `max_tokens` when the client sent no limit, or `0` or `-1`,
which engines read as "no limit". The engine then ends the answer with
`finish_reason: length`. Reasoning counts as output, so leave room for it.

Some engines answer 400 when prompt and limit together exceed the context. If
the client had set no limit itself, concierge repeats the request without one;
the answer then ends where the context does. A resumed answer gets the limit
anew for the rest of it.

## Client disconnects

Concierge notices a client that left when it writes to it, and otherwise within
`heartbeat_seconds`, streaming or not.

- A waiting request leaves the queue.
- A running request's upstream connection is closed, which stops the engine. On
  a `strata_cancel` backend concierge also calls the cancel endpoint, if the
  engine has sent a job id by then.

## Landing page and stats

`GET /` is a self-contained HTML page (stdlib string building — no assets, no
CDN, no build step) and `GET /stats` is its machine-readable twin. Both are
informational only: no control surface, nothing on them changes config or
jobs.

The page shows:

- the endpoint table (`/v1/models`, both completion endpoints, `/healthz`,
  `/stats`) and the level-prefixed spelling `/p<N>/…` of the API paths;
- **Use from an agent**: one fenced, copy-paste-ready directions block — the
  URL, the bearer-token convention, every configured alias
  (`name -> backend/model`, or the `<backend>/<model>` fallback when there are
  none), a working curl and an openai-SDK line — meant to be pasted straight
  into a coding agent's config or prompt, with a copy button (the `<pre>` is
  fully usable without JS). It is generated from the live config at render
  time and **never contains a key value**, only a `$LLM_TOKEN` placeholder;
  the URLs carry the *request's own origin* (Host header, scheme from
  `X-Forwarded-Proto`), so they read correctly through the nginx site and on
  a dev port alike;
- the configured aliases (`alias → backend/model`) and the note that a bare
  model name outside them is a 404;
- per backend: `base_url`, `limit`, capabilities (cancel / resume / preempt /
  pause-lower / completions), in-flight vs limit, the resumed queue depth, and
  an in-flight / queued row per exposed priority; the pause column shows the
  setting and reads **paused** while running work holds worse-priority
  submissions;
- per named key: in-flight, queued and accepted requests — names only, never
  key values — plus the last-seen `User-Agent` / `X-Client-Id` labels of that
  key's traffic;
- **Traffic by client**: the same three counts grouped by the (truncated)
  `User-Agent` header, so per-tool visibility works while callers still
  share one token (`(none)` when the client sent none). These tags are
  display-only labels — attacker-controlled text, sanitized and escaped —
  never consulted for auth or priority; the key remains the only identity.
- **Traffic by session**: the ten most recently active `X-Session-Id`
  sessions with their request counts, summed tokens, admission wait,
  generation time, completion throughput and the rough `est_saved_s`
  lane estimate (see below); flow-level detail lives in `/stats`. Requests
  without a session id stay in the global counters only.
- live counters — accepted requests, finished ok / failed upstream / abandoned
  client, preemptions triggered, resumptions started — plus uptime (the
  per-level `accepted_p<n>` counters are `/stats`-only, not on the page);
- a copy-paste curl example.

Everything is rendered server-side, so the page works with JavaScript
disabled; a small inline script then refreshes the numbers from `/stats`
every ~5 s. `/stats` answers
`{version, uptime_seconds, requests: {accepted_chat, accepted_bg (legacy,
the old two-lane spelling), accepted_p1..accepted_p5, finished_ok,
failed_upstream, abandoned_client, preemptions, resumptions}, by_priority:
{"<level>": {in_flight, queued}}, by_key: {name: {in_flight, queued,
accepted, user_agent, client_id}}, by_user_agent: {"<user-agent>": {in_flight,
queued, accepted}}, sessions: {"<session-id>": {…session metrics…, flows:
{"<flow-id>": {…same metrics…}}}}, backends: [{name, base_url, limit, cancel,
resume, preempt, pause_bg_during_chat, completions, running: [{model, lane,
priority, key, preempted, resuming, started}], queues: {resume},
by_priority: {…}, by_key: {…}, bg_paused}], aliases: {…}}`.
`version` comes from `concierge.__version__`.

## Per-session usage stats (`X-Session-Id`)

Clients that want per-session visibility send two display-only headers:

- `X-Session-Id` — names the session. Without it, the session-slot header
  Claude Code already sends, `X-Claude-Code-Session-Id`, attributes the
  traffic with no client change; an explicit `X-Session-Id` wins. A request
  with neither stays in the global counters only — the session map holds
  only seen ids.
- `X-Flow-Id` — optionally splits a session into flows (one agent task, one
  conversation turn). Requests with a session id but no flow id land in the
  session's unnamed (`""`) flow bucket, so every tracked request appears in
  exactly one flow plus the session totals.

Both are sanitized exactly like `X-Client-Id`/`User-Agent` tags: control
characters collapse to single spaces, truncated to 120 characters, HTML-
escaped where rendered. They never affect auth, priority or routing, never
contain key values, and only ever appear as labels.

Every session and flow entry carries: `accepted`, `ok`, `failed`,
`abandoned` (mutually exclusive outcomes, like the global counters),
`preempted`/`resumed` (how many of its requests were preempted mid-answer
and resumed — per-request segment counts), summed `prompt_tokens` /
`completion_tokens` / `total_tokens` (derived from the halves when the
engine reports no total), `wait_s` + `wait_count` (total admission waiting
and how many queue waits it took, including re-queue after preemption),
`resume_wait_s`, `run_s` (actively generating), `wall_s` (accepted →
finished), `tokens_per_s` (`completion_tokens / run_s`, guarded against
divide-by-zero), `priorities` (accepts per priority level), and `est_saved_s`.
Session rows additionally carry live `in_flight`/`queued` and the nested
`flows` map.

**`est_saved_s` is an estimate, not a measurement.** For a request that ran
at a priority level better (lower) than its key's default, it adds
`max(0, mean_wait[default] - actual_wait)` — the gap between the rolling mean
admission wait of requests at the key's default level (last 50 finished
requests per level, global across sessions: one engine, one queue) and what
this request actually waited. It is not boosted (ran at or worse than the key
default), did not wait, or the baseline level has no samples yet: 0 — never
invented. Caveats: the baseline is a mean over whatever ran at that level,
not a controlled comparison; concurrency, model and prompt size dominate
real wait times. Treat it as a rough "the lane worked" indicator, not an SLA
number. On the legacy `/v1/completions` endpoint `run_s`/`tokens_per_s` are
measured from the whole upstream call (the endpoint parses no deltas, so
there is no first-token split), and its outcome is mapped onto the session
counters from the handler's own result (ok / failed / abandoned).

**Retention** (constants in `concierge/session_stats.py`, no config knobs):
at most `MAX_SESSIONS = 1000` sessions; a session idle longer than
`SESSION_TTL_S = 24 * 3600` is swept from the registry; over the cap the
least-recently-active sessions are evicted (LRU). Each session keeps at most
`MAX_FLOWS_PER_SESSION = 100` flow buckets, the least-recently-created first
out (flow buckets carry no separate idle clock — they are accepted and
finished at the same moments as their session), so one session id with
unique flow ids cannot grow the map without limit. Stats are process-local
and reset with the container.

**Auth:** `/`, `/stats` and `/metrics` sit behind the same bearer middleware as `/v1/*` —
only `/healthz` stays open. The nginx site injects concierge's own token for
browsers, so the page just works at `https://llm.24-7.fi/`, while direct
container-port access without a token returns 401.

## Prometheus metrics

`GET /metrics` serves usage and speed per model in the Prometheus text format,
behind the same bearer token as `/stats`. `/stats` shows the present and resets
with the container; these series are for keeping, so that a whole year can be
summed up later.

| Metric (`concierge_` prefix) | Labels | What it tells |
|---|---|---|
| `requests_total` | request labels, `outcome` | Requests: `ok`, `failed` (upstream), `abandoned` (client left) |
| `prompt_tokens_total`, `cached_prompt_tokens_total`, `completion_tokens_total`, `reasoning_tokens_total` | request labels | Tokens as the engine reported them. Prompt tokens include cached ones |
| `decode_seconds_total` | `backend`, `model` | First to last output token. `completion_tokens_total / decode_seconds_total` is the mean speed of one request |
| `uncounted_segments_total` | `backend`, `model`, `cause` | Generations missing from the token counters because no usage arrived |
| `finish_reasons_total` | `backend`, `model`, `reason` | `length` means an answer hit its limit |
| `tool_calls_total` | `backend`, `model`, `tool` | Which tools the models call |
| `upstream_errors_total`, `rejected_requests_total` | `status` (and `backend`) | Failed upstream / turned away before reaching a backend |
| `queue_wait_seconds` | `backend`, `priority` | Histogram: waiting for a slot |
| `time_to_first_token_seconds` | `backend`, `model`, `priority` | Histogram: what the user waited, queueing included |
| `prefill_seconds`, `request_duration_seconds`, `request_prompt_tokens`, `request_completion_tokens`, `request_output_tokens_per_second` | `backend`, `model` | Histograms per request |
| `record_prompt_tokens`, `record_completion_tokens`, `record_output_tokens_per_second`, `record_request_duration_seconds` | `backend`, `model` | The exact highest value since the start, which a histogram cannot give |
| `requests_running`, `requests_queued`, `slots` | `backend` (and `priority`) | Live load against the limit |
| `busy_seconds_total`, `slot_seconds_total` | `backend` | Time with any work, and slot time used; their ratio is the mean parallelism |
| `preemptions_total`, `resumptions_total`, `sessions_total` | `backend` on the first | Scheduling and sessions seen |

The request labels are `backend`, `model`, `key`, `client` and `priority`.
`model` is the engine's model, not the alias, so repointing an alias shows up
as a new model. `client` is `X-Client-Id`, or else the product name from the
`User-Agent` without its version (`omp/19.4.0` is `omp`). Generic SDK names such
as `OpenAI` or `AsyncOpenAI` say little, so tools built on an SDK should send
`X-Client-Id`.

Client-controlled labels are bounded: 100 models, 50 clients and 200 tool
names per process, then `other`. A model name outside the aliases is used as a
label only after an engine has answered for it. Session and flow ids are never
labels. Anyone who can read `/metrics` sees key, client and tool names.

A year in review:

```promql
# Tokens written per model
sum by (model) (increase(concierge_completion_tokens_total[1y]))
# Mean speed of one request per model
sum by (model) (increase(concierge_completion_tokens_total[1y]))
  / sum by (model) (increase(concierge_decode_seconds_total[1y]))
# The longest answer, exactly
max by (model) (max_over_time(concierge_record_completion_tokens[1y]))
# Hours with work, and the favourite tools
increase(concierge_busy_seconds_total[1y]) / 3600
topk(10, sum by (tool) (increase(concierge_tool_calls_total[1y])))
```

Know the limits. Only traffic through concierge is counted, not what reaches an
engine directly. Tokens are added when a request finishes, so a long answer
lands in one step. Tokens of preempted and abandoned generations are lost:
`uncounted_segments_total` counts them, and after a resume `completion_tokens`
covers the last segment only. Each request's series are created at 0 when it is
accepted, because `increase()` cannot see a series' first value; a request that
starts and finishes between two scrapes right after a restart can still be
missed.

## Running locally

```sh
cp config.example.yml config.yml   # fill in keys/backends; never commit this
chown 65534:65534 config.yml       # keep 0600, but hand it to the container uid
docker build -t concierge:local .
docker run --rm -p 8080:8080 \
  --cap-drop=ALL \
  -v "$PWD/config.yml:/app/config.yml:ro" \
  concierge:local
curl -s -H "Authorization: Bearer $(yq .chat_api_key config.yml)" \
  http://localhost:8080/v1/models | jq
```

The container runs as uid/gid `65534`, binds unprivileged 8080, and reads only
the read-only config mount, so `--cap-drop=ALL` with no `cap_add` is enough.
The `0600` config must be **owned by `65534:65534`** (`chown` above; root-owned
would mean `PermissionError` at startup — the bind mount keeps host ownership).
Reach engines over Docker networks the same way (the old deployment joined the
`abyss`, `strata` and `nginx` networks by container name).

## How the ansible role pins this image

The deploying role ships no application code — it runs the published image,
pinned by **tag plus digest** (house convention `v<VERSION>@sha256:...`):

```yaml
concierge_image: ghcr.io/juhovan/concierge:v0.2.0@sha256:<digest>
```

Release = push a `v<VERSION>` tag: `release.yml` first runs `ci.yml` via
`workflow_call` (a tag on a red commit cannot ship), then publishes
`ghcr.io/juhovan/concierge:v<version>` and `:latest` (the `v` is kept in the
image tag so the pin form matches the git tag; `:latest` only for
non-prerelease semver), then opens the GitHub Release for the tag (auto
notes, `--prerelease` for a `-rc` style tag). Take the digest from the push
(`docker buildx imagetools inspect ghcr.io/juhovan/concierge:v<version>`) and
pin it in the role's host vars. The operator supplies the runtime config file
(same shape as `config.example.yml`, secrets included) as a plain 0600 file
**owned by `65534:65534`** — the role must render it that way (`owner`/`group`
on the template task), or the container cannot read it at startup — mounted
read-only at `/app/config.yml`.

## Development

```sh
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
python -m pytest
```

`tests/` runs the router against an in-process fake OpenAI-style upstream:
discovery merge/caching/stale, alias resolution + listing + unknown-alias 404,
prefix routing, auth rejection (shared token and named keys), priority
resolution (header/path/key default, header precedence over the path prefix,
unknown level prefix 404, snapping to exposed levels, malformed header 400
after auth), strict level admission and the pause gate (a new
worse-priority submission waits while a better job runs on a multi-slot
backend, `false` restores free sharing, a resumed segment is never held, the
queued job starts on the release rather than on a timer, and a `limit: 1`
backend neither deadlocks nor lets a better job wait on worse work),
preemption of every running worse level for a waiting better one
(cancel/resume seam on the same job object, resume registration keyed to
preemptibility), non-streaming clients, the
`/v1/completions` 404 and its passthrough when `completions: true`, the
landing page and `/stats` (content, shape, per-priority and per-key stats,
counter movement, queue-depth snapshots, auth, no key-value leakage), and
the per-session stats registry (header resolution and the Claude Code
fallback, label sanitization/truncation/escaping, per-session and per-flow
aggregation for streaming and non-streaming requests, outcome accounting
including failures and preemption/resume counts, the wait/run/wall and
`tokens_per_s` math, `est_saved_s` boosted vs not and its clamping, LRU cap
and TTL eviction plus the per-session flow cap, the legacy endpoint's
timing/usage/outcome accounting, the priority-level snap recorded in
`priorities`, the `/stats` shape), and `/metrics` (token, speed, record,
queue and occupancy series, label bounds, usage injection and what the client
sees of it, preempted and failed requests, auth).

Renovate is enabled by [`renovate.json`](renovate.json) (house config, same
extends as trollaus/abyss-image): the `FROM python:3.13.18-slim` tag, the pins
in `pyproject.toml`, and the pinned action tags in `.github/workflows/`.

## Versioning

`v<MAJOR>.<MINOR>.<PATCH>` tags; the release publishes `:<version>` and
`:latest`. The version lives in `concierge/__init__.py` and must match the
tag.
