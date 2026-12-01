# concierge

An OpenAI-compatible front door in front of several local LLM engines. Two
jobs:

1. **Stable model aliases** — clients ask for a generic name like
   `architect`; repointing that alias to another backend/model in the config
   changes nothing in the clients.
2. **Interactive-chat priority** — on slow single-slot local models,
   interactive chat gets the slot; queued background work can be preempted
   (engine cancel endpoint) and resumed later, spliced into one continuous
   client stream.

The app is aiohttp, single-file-per-concern, no database. Endpoints:

| Lane | Path | Selection |
|---|---|---|
| chat | `POST /v1/chat/completions` | `X-Priority` absent or anything but `background` |
| background | `POST /bg/v1/chat/completions` | `/bg/` prefix, or `X-Priority: background` on the normal path |

Both lanes share `GET /v1/models` (and `/bg/v1/models`),
`POST /v1/completions` (only on backends that set `completions: true`),
`GET /healthz` (open, no auth), and the informational pair `GET /` (landing page)
plus `GET /stats` (see "Landing page and stats").

## Model aliases

```yaml
aliases:
  architect: strata/qwen3.8-flash-next
  grunt: abyss/claude-haiku
```

- An alias target is `<backend>/<model>`. The backend part is validated at
  config load (it can never route); the model part is **not** checked against
  the engine's `/v1/models`.
- **Resolution order:** an exact alias hit always resolves to its
  backend+model, with the usual lane/preemption rules of that backend. The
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
appears as its own entry with `owned_by: concierge`. Clients picking a model
from the listing therefore see both the stable names and the raw escape
hatch; repointing an alias never removes an id clients might have cached.

## Configuration

Plain YAML, same shape the old ansible template rendered. See
[`config.example.yml`](config.example.yml) for the full annotated version.
The file contains API keys: keep it out of git, mode `0600` **owned by
`65534:65534`** (the container's uid; see "Running locally") — `.dockerignore`
excludes `config.yml` so it can never bake into the image.

| Field | Meaning |
|---|---|
| `listen`, `port` | Bind address (default `0.0.0.0:8080`) |
| `chat_api_key` | Bearer token for the chat lane and `/v1/models`; compared with `hmac.compare_digest`, never forwarded upstream |
| `bg_api_key` | Bearer token for the background lane; defaults to `chat_api_key` |
| `aliases` | Stable name → `<backend>/<model>` (see above) |
| `default_backend` | Where a bare model id goes (only reachable when no alias claims it) |
| `models_cache_seconds` | `/v1/models` discovery cache (default 60; stale data is served when an engine is down) |
| `backends[].name` | Model-id prefix and `owned_by` value; unique |
| `backends[].base_url` | API root including `/v1`; `/models`, `/chat/completions`, `/completions`, `/strata/cancel` are appended |
| `backends[].api_key` | Sent upstream as `Authorization: Bearer …`; omit for a key-less engine |
| `backends[].host_header` | `Host` header sent upstream instead of the URL host (engines behind DNS-rebinding protection) |
| `backends[].limit` | Concurrent upstream requests admitted to this backend |
| `backends[].cancel` | `strata_cancel` enables `POST /v1/strata/cancel`; `none` is queue-only |
| `backends[].resume` | Re-send after preemption; requires `strata_cancel` |
| `backends[].preempt` | Defaults to `cancel == strata_cancel`; set `false` to keep background jobs running |
| `backends[].pause_bg_during_chat` | Default `true`: hold *new* background submissions while a chat is in flight on this backend (see "Pausing background submissions") |
| `backends[].completions` | Serve legacy `/v1/completions` for this backend |
| `backends[].connect_timeout` / `read_timeout` / `heartbeat_seconds` | Per-backend overrides (defaults 10, 1800, 10; global defaults also accepted at top level) |

## Lanes

Per backend there is an in-flight `limit` and one queue per lane. Admission
order: **chat, then resumed background, then queued background.** A queued
chat never waits behind background work; while every slot runs preemptable
background work, a waiting chat preempts one. And with
`pause_bg_during_chat` (default on) a *running* chat additionally holds the
queued-background lane entirely — see the next section.

Requests on the background lane (`/bg/...` or `X-Priority: background`)
authenticate against `bg_api_key`. While a job waits for a slot, a streaming
client receives an SSE comment (`: keep-alive`) every `heartbeat_seconds`.

## Pausing background submissions (`pause_bg_during_chat`)

Default `true`, per backend. While at least one **chat** job occupies a slot,
the scheduler admits nothing from the *new-submission* background queue on that
backend; the moment no chat is running the queue drains again. There is no
polling involved — admission rides the scheduler's condition variable, so the
first queued background job starts as part of the release of the last chat job.

**Why:** an interactive request on a multi-slot engine is latency-bound, not
throughput-bound. Two background segments sharing the engine with a chat split
both the KV/batch slots and the token rate, so the chat that could have streamed
at the engine's full tok/s answers noticeably slower. With the gate, a chat on a
`limit: 2` engine gets both slots to itself.

What is deliberately **not** paused:

- **Background jobs already generating** keep running. Stopping them needs an
  engine cancel endpoint (that is `preempt` + `strata_cancel`, below), and a job
  in flight already holds its slot — pausing it would win the chat nothing it has
  not already paid for.
- **The resume queue keeps being admitted.** A resumed segment finishes output
  the client has already seen part of, so it is not a new background submission;
  parking it would hold a partial answer for the whole length of the chat that
  took the slot. This is the decision to revisit if the tradeoff ever changes —
  it lives in `BackendScheduler._pick()` next to the gate, and flipping it means
  gating `_resume` there too.

Ordering is otherwise untouched (chat > resume > bg), and a chat is never delayed
by the pause because the chat queue is always picked first. On a `limit: 1`
backend the flag is a no-op — a running chat already fills the only slot — and a
background job is still admitted as soon as no chat runs. Single-slot
preemptable backends (abyss) keep using cancellation, exactly as before.

Set `pause_bg_during_chat: false` per backend to go back to background work
filling any free slot beside a chat.

## Preemption and resume

The router always requests `stream: true` upstream, even for a non-streaming
client: a non-streaming request has no cancel path. For the background lane on
a `resume` backend it also sends `strata_resume: true`, which makes the engine
(Strata/abyss) register the answer with a cancelable job id.

When a chat needs the last slot on such a backend:

1. The router `POST`s `{"id": "<jid>"}` to `/v1/strata/cancel`; the engine
   stops at the next token.
2. The router stops reading the upstream stream and releases the slot.
3. The chat runs.
4. The router re-sends the **original** request with the partial assistant
   turn appended (`content` and, when present, `reasoning_content`) and
   `strata_resume: true`, then forwards the new deltas into the same client
   stream. The client sees one continuous SSE response: one `id`, one
   `finish_reason`, one `[DONE]`.

**Limits — read these before trusting preemption:**

- It **arms only after the background segment's first SSE chunk**, because the
  cancel id comes from that chunk. A chat arriving during a long prefill waits
  for the whole prefill before the slot frees.
- It works **only on backends with `cancel: strata_cancel` support** (and
  `resume: true`). Elsewhere background work simply queues (`limit`), never
  preempted.
- A background job that already emitted a **tool call** is not preempted: a
  partial tool call cannot be replayed.
- The engine has no assistant-prefix/continue flag: the resumed generation is
  a **new assistant turn continuing the answer**, not a token-exact
  continuation of the interrupted sample. The seam is exact for tokens already
  sent (nothing duplicated or lost), but the continuation may read differently
  from what the model would have produced uninterrupted.
- Resume relies on the engine's conversation-slot prefix reuse. The router
  forwards `X-Claude-Code-Session-Id` unchanged across the resume so the
  re-sent prompt finds the same slot.

### Client disconnects

- Chat: the upstream connection is closed, which cancels the engine.
- Background: if a cancelable job id exists, the router `POST`s the cancel
  endpoint before giving up; without an id there is nothing to cancel.

## Landing page and stats

`GET /` is a self-contained HTML page (stdlib string building — no assets, no
CDN, no build step) and `GET /stats` is its machine-readable twin. Both are
informational only: no control surface, nothing on them changes config or
jobs.

The page shows:

- the endpoint table (`/v1/models`, both completion endpoints, the `/bg/…`
  background equivalents or `X-Priority: background`, `/healthz`, `/stats`);
- **Use from an agent**: one fenced, copy-paste-ready directions block — the
  two lane URLs, the bearer-token convention, every configured alias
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
  pause-bg / completions), in-flight vs limit, and the three queue depths (chat,
  resumed-bg, queued-bg). The pause column shows the setting and reads
  **paused** while a chat is in flight and new background jobs are being held;
- live counters — accepted per lane, finished ok / failed upstream /
  abandoned client, preemptions triggered, resumptions started — plus uptime;
- copy-paste curl examples for a chat and a background request.

Everything is rendered server-side, so the page works with JavaScript
disabled; a small inline script then refreshes the numbers from `/stats`
every ~5 s. `/stats` answers
`{version, uptime_seconds, requests: {accepted_chat, accepted_bg, finished_ok,
failed_upstream, abandoned_client, preemptions, resumptions}, backends: [{name,
base_url, limit, cancel, resume, preempt, pause_bg_during_chat, completions,
running: [{model, lane, preempted, resuming, started}], queues: {chat, resume,
bg}, bg_paused}], aliases: {…}}`.
`version` comes from `concierge.__version__`.

**Auth:** `/` and `/stats` sit behind the same bearer middleware as `/v1/*` —
only `/healthz` stays open. The nginx site injects concierge's own token for
browsers, so the page just works at `https://llm.24-7.fi/`, while direct
container-port access without a token returns 401.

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
non-prerelease semver). Take the digest from the push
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
prefix routing, auth rejection, lane priority, the preempt/cancel/resume seam
on the same job object, the `pause_bg_during_chat` gate (a new background
submission waits while a chat runs on a multi-slot backend, `false` restores
the old sharing, a resumed segment is never held, the queued job starts on the
release rather than on a timer, and a `limit: 1` backend neither deadlocks nor
lets a chat wait on background work), non-streaming clients, the
`/v1/completions` 404 and its passthrough when `completions: true`, the landing
page and `/stats` (content, shape, counter movement, queue-depth snapshots,
auth).

Renovate is enabled by [`renovate.json`](renovate.json) (house config, same
extends as trollaus/abyss-image): the `FROM python:3.13.18-slim` tag, the pins
in `pyproject.toml`, and the pinned action tags in `.github/workflows/`.

## Versioning

`v<MAJOR>.<MINOR>.<PATCH>` tags; the release publishes `:<version>` and
`:latest`. The version lives in `concierge/__init__.py` and must match the
tag.
