"""Who is asking and how urgent it is: bearer tokens, priorities, origin labels."""

from __future__ import annotations

import hmac
import re

from aiohttp import web

from .config import ApiKey, CHAT_IDENTITY_PRIORITY, Config, MAX_PRIORITY
from .errors import error_response


def _priority_header(raw: str | None) -> int | None:
    """`X-Priority` as a level, or None when the header does not decide.

    Absent or blank is "no header". Anything but `1`..`MAX_PRIORITY` raises —
    the request is a 400 rather than a silently different priority than the
    client asked for.
    """
    value = (raw or "").strip()
    if not value:
        return None
    try:
        level = int(value)
    except ValueError:
        raise ValueError(f"malformed X-Priority {raw!r}")
    if not 1 <= level <= MAX_PRIORITY:
        raise ValueError(f"X-Priority out of range 1..{MAX_PRIORITY}: {raw!r}")
    return level


def _same_token(presented: str, expected: str) -> bool:
    """Constant-time comparison. As bytes, because compare_digest refuses
    non-ASCII strings, and a header can hold any byte."""
    return hmac.compare_digest(presented.encode("utf-8", "surrogateescape"),
                               expected.encode("utf-8"))


def _identity(config: Config, token: str) -> ApiKey | None:
    """The configured identity a bearer token matches, or None.

    Constant-time against every candidate: named keys first, then the shared
    token (identity `chat`). Never logs or echoes the token.
    """
    for entry in config.api_keys:
        if _same_token(token, entry.key):
            return entry
    if _same_token(token, config.chat_api_key):
        return ApiKey(name="chat", key=config.chat_api_key, priority=CHAT_IDENTITY_PRIORITY)
    return None


# Display-only origin tags. `_client_label` is the capture-time sanitizer:
# whitespace (including CR/LF, which would forge lines in logs and split the
# one-line-per-entry landing blocks) collapses to single spaces, remaining
# control characters go with it, and the result is truncated. The value is
# still attacker-controlled free text, so html.escape stays mandatory at
# render — but no consumer has to repeat this part.
_LABEL = re.compile(r"[\x00-\x20\x7f]+")
_LEVEL_PREFIX = re.compile(r"/p([0-9]{1,9})/")


def _client_label(raw: str | None, limit: int) -> str:
    collapsed = _LABEL.sub(" ", (raw or "").strip())
    return collapsed[:limit].rstrip() if len(collapsed) > limit else collapsed


def _path_priority(path: str, levels: tuple[int, ...]) -> int | None:
    """The priority level a path prefix names, or None for no prefix.

    `/p<N>/` is level N. Only the exposed levels are ever routed (see
    `create_app`): `/p9/...` with levels 1..5 matches no route and 404s — an
    unexposed level never falls back silently. `/bg/` is the old name of the
    worst exposed level.
    """
    if path.startswith("/bg/"):
        return levels[-1]
    match = _LEVEL_PREFIX.match(path)
    return int(match[1]) if match else None


def make_auth_middleware(config: Config):
    """Bearer auth + priority resolution. Header validation precedes route
    matching: a malformed X-Priority answers 400 even where the path itself
    would 404, and an unknown /p<N>/ prefix is still authenticated first
    (401 without a token, 404 with one)."""

    @web.middleware
    async def auth(request: web.Request, handler):
        path = request.path
        if path == "/healthz":
            return await handler(request)
        header = request.headers.get("Authorization", "")
        token = header[7:] if header[:7].lower() == "bearer " else ""
        identity = _identity(config, token) if token else None
        if identity is None:
            return error_response(401, "invalid api key", type_="authentication_error")
        try:
            # Only authenticated callers learn their header was malformed.
            header_priority = _priority_header(request.headers.get("X-Priority"))
        except ValueError as exc:
            return error_response(400, str(exc))
        # Priority: header > path prefix > the key's default. A path prefix's
        # explicit intent beats a key default (that is what addressing a level
        # means); on the plain paths the key default is the point of named keys.
        path_priority = _path_priority(path, config.priorities)
        if header_priority is not None:
            priority = header_priority
        elif path_priority is not None:
            priority = path_priority
        else:
            priority = identity.priority
        request["priority"] = priority
        request["key_name"] = identity.name
        # What tool is knocking: best-effort labels, consulted for nothing
        # but the status page. Keys remain the only identity.
        request["user_agent"] = _client_label(request.headers.get("User-Agent"), 200)
        request["client_id"] = _client_label(request.headers.get("X-Client-Id"), 120)
        # Display-only session/flow labels for the session stats. `X-Session-Id`
        # names the session/flow; without it, the session slot header Claude
        # Code already sends attributes the traffic with no client change.
        # Empty = the client sent neither: such requests stay in the global
        # counters only. Sanitized like every other label; never auth, never
        # priority.
        request["session_id"] = _client_label(
            request.headers.get("X-Session-Id")
            or request.headers.get("X-Claude-Code-Session-Id"), 120)
        request["flow_id"] = _client_label(request.headers.get("X-Flow-Id"), 120)
        return await handler(request)

    return auth
