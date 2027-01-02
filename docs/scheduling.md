# Scheduling

How concierge decides which request runs, when, and what happens to work that
gets interrupted. The code is `concierge/scheduler.py` and
`concierge/admission.py`.

Each backend has its own `limit` of concurrent requests, shared by all
priorities, and one queue per exposed level (1 is the best, 5 the worst).

## Order

The queues are served strictly by level, first in first out within a level.
Nobody overtakes: if the next job in line may not run yet, everything behind it
waits too, a later short request included (except with
[`prompt_reads_wait`](#filling-the-slots-fill_slots-prompt_reads_wait)). Within a level,
resumed segments (see [Preemption and resume](#preemption-and-resume)) come
first, because their client has already seen part of the answer.

## Occupancy

- Level 1 may use every slot.
- Every other level leaves one slot free when `limit` is above 1, so that a
  level 1 request finds room at once.
- Beside a running job of a better priority, at most one worse job runs.

| Backend `limit` | Level 1 may use | Levels 2–5 may use |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 2 | 1 |
| 4 | 4 | 3 |

These rules hold for new and resumed jobs alike.

## The hold (`pause_bg_during_chat`)

Requests on one engine share its token rate, so a second request makes the
first one slower. A new job therefore does not join a running job of a better
priority at once. It is held first, even when a slot is free:

- **Long prompt:** `bg_wait_base_seconds`, doubled for each further job of a
  better priority. With the default of 30 that is 30 seconds beside one such
  job, 60 beside two and 120 beside three.
- **Short request:** `bg_short_wait_seconds`, by default 0. A request is short
  when its prompt has at most `short_prompt_chars` characters or it asks for at
  most `short_max_tokens` tokens (256 each by default).

After the hold the occupancy rules still apply. The rule is the same for every
level, so a better level never waits longer than a worse one.

Not held:

- Jobs that already generate. Stopping them is what preemption is for.
- Resumed segments. A running resumed segment also holds back only the lowest
  level.

On a backend with `limit: 1` the hold changes nothing, because the running job
fills the only slot. `pause_bg_during_chat: false` turns the hold off; the
occupancy rules stay.

There is no polling: the scheduler wakes when a job arrives, finishes or
produces its first output, and exactly when a hold ends.

## Quiet time (`quiet_seconds`)

An agent sends its next turn a moment after the last one ended. Worse work that
starts in that gap makes the turn wait: an engine may notice a cancel only when
it has read the whole prompt. On Abyss one 71,000-token background prompt cost
the chat 15 seconds a turn and never got further itself (2027-01-02: 30 of 33
attempts ended without a token).

With `quiet_seconds` above 0, worse work stays away for that long after a better
request ended, resumed segments included. Every better request starts the time
again. A preempted segment does not start it. Work of the same or a better
priority never waits.

Choose it longer than the usual gap between turns and not much longer than the
prompt read it avoids. On a backend with several slots, a request with little to
read (see below) does not wait.

## Filling the slots (`fill_slots`, `prompt_reads_wait`)

For engines that answer several requests faster together than one after another,
but stop all answers while they read a prompt.

- `fill_slots: true`: every level may use every slot, beside better work too.
  A level 1 request that finds all slots taken by worse work waits for the first
  one to end, unless the engine can cancel.
- `prompt_reads_wait: true`: a worse request with a prompt to read does not
  start while a better one runs, however long that takes. This replaces the
  hold. Requests behind a held one may pass it, and it keeps its place.

A request has little to read when at most `short_prompt_chars` characters are
new to the engine. Concierge cannot see the engine's cache, so it remembers the
last 16 conversations it sent and compares message by message; the answer to the
last turn counts as read. An edited history, other tools or a picture count as a
full read. `short_max_tokens` plays no part here: a small answer does not make a
long prompt cheap.

While better work never pauses for `quiet_seconds`, a held request waits all
that time. Streaming clients get keep-alives; a non-streaming client may run
into its own timeout.

## Preemption and resume

On a backend with `cancel: strata_cancel`, a waiting job can take the slot of
running jobs with a worse priority. Concierge always asks the engine for a
stream, also for non-streaming clients, and sends `strata_resume: true` for
every job below the best level, so that the engine gives the answer an id that
can be cancelled.

1. When every slot is taken and a better job waits, concierge cancels **every**
   running worse job (`POST /v1/strata/cancel`). It does not do so for a job
   that is held, or when the occupancy rules would still keep the waiting job
   out.
2. The engine stops at the next token and the slot is free.
3. The better job runs.
4. Concierge sends the interrupted request again, with the partial answer added
   as an assistant turn, and forwards the new text into the same client stream.
   The client sees one response with one `id`, one `finish_reason` and one
   `[DONE]`.

Limits:

- Preemption works only after the running job's first chunk, which carries the
  cancel id. A better request that arrives during a long prompt read waits for
  it to end.
- A job that has made a tool call is not preempted: half a tool call cannot be
  continued.
- The continuation is a new turn, not a token-exact continuation. Nothing is
  lost or repeated, but the text may differ from an uninterrupted answer.
- It relies on the engine's prompt cache to be fast. Concierge forwards
  `X-Claude-Code-Session-Id` unchanged so that the engine finds the same
  conversation.
