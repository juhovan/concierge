"""Configuration model and loader for concierge.

The runtime file is a plain YAML the operator supplies (see
`config.example.yml`); this module only validates it.

Priority levels (`priorities`, default 1..5 where 1 is the highest) and named
bearer keys (`api_keys`) are validated here; the auth middleware and
scheduler consume them.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger("concierge")

CANCEL_NONE = "none"
CANCEL_STRATA = "strata_cancel"
CANCELS = (CANCEL_NONE, CANCEL_STRATA)

MAX_PRIORITY = 5
DEFAULT_PRIORITIES: tuple[int, ...] = (1, 2, 3, 4, 5)
# Default priority of requests that use the shared `chat_api_key`.
CHAT_IDENTITY_PRIORITY = 1
# Largest accepted request body, MiB. aiohttp's default is 1 MiB, which
# rejects long multimodal transcripts with 413 "Maximum request body size
# 1048576 exceeded." before the request reaches a handler; the cap stays
# modest so a caller cannot stream arbitrarily large bodies into memory
# behind the router.
DEFAULT_MAX_REQUEST_BODY_MB = 16

# Dynamic admission of new work at the lowest exposed priority. The unit is
# seconds; these defaults implement the owner's 4-slot sketch (30s with one
# foreground job running, 60s with two, 120s with three).
DEFAULT_BG_WAIT_BASE_SECONDS = 30.0
DEFAULT_BG_SHORT_WAIT_SECONDS = 0.0
DEFAULT_SHORT_PROMPT_CHARS = 256
DEFAULT_SHORT_MAX_TOKENS = 256

# The effort names clients (OMP) accept in a reasoning ladder: `minimal` is
# deliberately absent — OMP's ladder filter drops unknown names, so accepting
# it here would be a silent no-op downstream. "none" is not a level: it is
# what `accepts_none` emits in `supported_reasoning_levels`.
REASONING_LEVELS = ("low", "medium", "high", "xhigh", "max")
INPUT_MODALITIES = ("text", "image")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Backend:
    name: str
    base_url: str
    api_key: str | None
    host_header: str | None
    limit: int
    cancel: str
    resume: bool
    completions: bool
    connect_timeout: float
    read_timeout: float
    preempt: bool
    pause_bg_during_chat: bool
    heartbeat_seconds: float
    bg_wait_base_seconds: float = DEFAULT_BG_WAIT_BASE_SECONDS
    bg_short_wait_seconds: float = DEFAULT_BG_SHORT_WAIT_SECONDS
    short_prompt_chars: int = DEFAULT_SHORT_PROMPT_CHARS
    short_max_tokens: int = DEFAULT_SHORT_MAX_TOKENS
    # Ask for token usage on streams whose client did not (see upstream._run_segment).
    request_usage: bool = False
    # Most output tokens one request may ask for; None is no limit.
    max_output_tokens: int | None = None
    # How long worse work stays away after a better request ended, because the
    # next turn of the same conversation usually follows at once.
    quiet_seconds: float = 0.0
    # Every priority may use every slot, beside better work too.
    fill_slots: bool = False
    # Worse work with a prompt to read does not start beside better work at all
    # (instead of after `bg_wait_base_seconds`).
    prompt_reads_wait: bool = False

    @property
    def can_cancel(self) -> bool:
        return self.cancel == CANCEL_STRATA

    def url(self, suffix: str) -> str:
        return self.base_url.rstrip("/") + suffix


@dataclass(frozen=True)
class ApiKey:
    """One named bearer token: requests authenticated with it are attributed
    to `name` in /stats and inherit `priority` unless the request overrides
    it with `X-Priority`. `origins` is a free-text label for the operator —
    it is only ever shown on the landing page, never used for routing."""

    name: str
    key: str
    priority: int
    origins: str = ""


@dataclass(frozen=True)
class Config:
    listen: str
    port: int
    default_backend: str
    chat_api_key: str
    models_cache_seconds: float
    backends: dict[str, Backend]
    aliases: dict[str, str]
    # Per-alias context window (tokens) advertised in /v1/models; empty when
    # no alias configures one.
    alias_context: dict[str, int] = field(default_factory=dict)
    # Per-alias reasoning capabilities advertised in /v1/models, only when
    # the alias declares them: {"reasoning": bool, "levels": [..],
    # "accepts_none": bool}. Empty for aliases configured without.
    alias_reasoning: dict[str, dict] = field(default_factory=dict)
    priorities: tuple[int, ...] = DEFAULT_PRIORITIES
    api_keys: tuple[ApiKey, ...] = ()
    # Largest accepted request body, in MiB (applied as aiohttp client_max_size).
    max_request_body_mb: int = DEFAULT_MAX_REQUEST_BODY_MB

    @property
    def max_request_body_bytes(self) -> int:
        """The cap in bytes, for `web.Application(client_max_size=...)`."""
        return self.max_request_body_mb * 1024 * 1024

    def backend_for(self, model: str) -> tuple[Backend, str]:
        """`<backend>/<model>` routes to that backend; anything else uses the default.

        A slash whose prefix is not a configured backend name is left alone: real
        model ids (Qwen/Qwen3, unsloth/...) contain slashes too.
        """
        if "/" in model:
            prefix, rest = model.split("/", 1)
            if prefix in self.backends:
                return self.backends[prefix], rest
        return self.backends[self.default_backend], model

    def resolve_model(self, model: str) -> tuple[Backend, str] | None:
        """Route `model`, honouring `aliases` first.

        Returns `(backend, upstream_model)`, or None when the name must be
        rejected as an unknown alias: an exact alias hit always resolves; a
        bare id (no slash) is the alias namespace once `aliases` is
        configured, so an unknown one is rejected instead of silently landing
        on `default_backend`. Everything else follows `backend_for`.

        Whether the alias target's model is currently offered by the backend's
        `/v1/models` is not checked: the request is routed and the engine
        answers for an absent model.
        """
        target = self.aliases.get(model)
        if target is not None:
            prefix, rest = target.split("/", 1)
            return self.backends[prefix], rest
        if "/" not in model and self.aliases:
            return None
        return self.backend_for(model)

    def output_limit(self, model: str, backend: Backend) -> int | None:
        """The output token limit for a request to `model`, as the client named
        it: the lower of the alias's `max_tokens` and the backend's
        `max_output_tokens`, or None."""
        limits = (self.alias_reasoning.get(model, {}).get("max_tokens"),
                  backend.max_output_tokens)
        return min((limit for limit in limits if limit is not None), default=None)

    def alias_names(self) -> str:
        """Available alias ids, for error messages."""
        return ", ".join(sorted(self.aliases)) or "(none)"


def _number(raw: dict, key: str, default: float, minimum: float = 0) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool):
        raise ConfigError(f"{key} must be a number, got {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{key} must be a number, got {value!r}") from exc
    if value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {value}")
    return value


def _positive_int(raw: dict, key: str, default: int, minimum: int = 1) -> int:
    """An integer knob: bools are not numbers here, and the value must clear
    `minimum`."""
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer, got {value!r}")
    if value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {value}")
    return value


def _flag(raw: dict, key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if isinstance(value, bool):
        return value
    # YAML quotes booleans easily, and bool("false") is True: accept only the
    # two literal spellings and reject anything else rather than silently
    # turning the feature on.
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ConfigError(f"{key} must be true or false, got {value!r}")


def _backend(raw: dict, defaults: dict) -> Backend:
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise ConfigError(f"backend without a name: {raw!r}")
    base_url = raw.get("base_url")
    if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
        raise ConfigError(f"backend {name}: base_url must be an http(s) URL")
    cancel = raw.get("cancel", CANCEL_NONE)
    if cancel not in CANCELS:
        raise ConfigError(f"backend {name}: cancel must be one of {CANCELS}")
    resume = bool(raw.get("resume", cancel == CANCEL_STRATA))
    if resume and cancel != CANCEL_STRATA:
        raise ConfigError(f"backend {name}: resume needs cancel: {CANCEL_STRATA}")
    api_key = raw.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise ConfigError(f"backend {name}: api_key must be a string or null")
    host_header = raw.get("host_header")
    if host_header is not None and (not isinstance(host_header, str) or not host_header):
        raise ConfigError(f"backend {name}: host_header must be a non-empty string or null")
    limit = int(raw.get("limit", 1))
    if limit < 1:
        raise ConfigError(f"backend {name}: limit must be >= 1")
    return Backend(
        name=name,
        base_url=base_url,
        api_key=api_key or None,
        host_header=host_header,
        limit=limit,
        cancel=cancel,
        resume=resume,
        completions=bool(raw.get("completions", False)),
        connect_timeout=_number(raw, "connect_timeout", defaults["connect_timeout"], 0.1),
        read_timeout=_number(raw, "read_timeout", defaults["read_timeout"], 1),
        preempt=bool(raw.get("preempt", cancel == CANCEL_STRATA and resume)),
        pause_bg_during_chat=_flag(raw, "pause_bg_during_chat", True),
        heartbeat_seconds=_number(raw, "heartbeat_seconds", defaults["heartbeat_seconds"], 1),
        bg_wait_base_seconds=_number(raw, "bg_wait_base_seconds",
                                     defaults["bg_wait_base_seconds"], 0),
        bg_short_wait_seconds=_number(raw, "bg_short_wait_seconds",
                                      defaults["bg_short_wait_seconds"], 0),
        short_prompt_chars=_positive_int(raw, "short_prompt_chars",
                                         defaults["short_prompt_chars"]),
        short_max_tokens=_positive_int(raw, "short_max_tokens",
                                       defaults["short_max_tokens"]),
        request_usage=_flag(raw, "request_usage", False),
        max_output_tokens=(None if raw.get("max_output_tokens") is None
                           else _positive_int(raw, "max_output_tokens", 1)),
        quiet_seconds=_number(raw, "quiet_seconds", 0),
        fill_slots=_flag(raw, "fill_slots", False),
        prompt_reads_wait=_flag(raw, "prompt_reads_wait", False),
    )


def _alias_caps(name: str, value: dict) -> dict | None:
    """The capability metadata an alias mapping advertises in /v1/models, or
    None when the alias declares none of it. Keys mirror what OMP reads per
    row: reasoning (flag + ladder), reasoning_required, context window,
    input modalities, pricing, max tokens. Everything is emitted only when
    set; an explicit `reasoning: false` emits `reasoning: false` so clients
    see the negative flag, not an undeclared alias.
    """
    declared = {"reasoning", "levels", "default_level", "accepts_none",
                "reasoning_required", "input_modalities", "pricing",
                "max_tokens"} & set(value)
    if not declared:
        return None
    caps: dict = {}
    is_reasoning = value.get("reasoning", False)
    if not isinstance(is_reasoning, bool):
        raise ConfigError(f"alias {name}: reasoning must be true or false, got {is_reasoning!r}")
    levels = value.get("levels")
    if levels is not None and not is_reasoning:
        raise ConfigError(f"alias {name}: levels needs reasoning: true")
    if levels is not None:
        if not isinstance(levels, list) or not levels:
            raise ConfigError(f"alias {name}: levels must be a non-empty list, got {levels!r}")
        for level in levels:
            if level not in REASONING_LEVELS:
                raise ConfigError(
                    f"alias {name}: unknown reasoning level {level!r}; "
                    f"allowed: {', '.join(REASONING_LEVELS)}")
    default_level = value.get("default_level")
    if default_level is not None:
        if levels is None:
            raise ConfigError(f"alias {name}: default_level needs levels")
        if default_level not in levels:
            raise ConfigError(
                f"alias {name}: default_level {default_level!r} is not in levels {levels}")
    accepts_none = value.get("accepts_none", False)
    if not isinstance(accepts_none, bool):
        raise ConfigError(
            f"alias {name}: accepts_none must be true or false, got {accepts_none!r}")
    if accepts_none and levels is None:
        raise ConfigError(f"alias {name}: accepts_none needs levels")
    reasoning_required = value.get("reasoning_required", False)
    if not isinstance(reasoning_required, bool):
        raise ConfigError(
            f"alias {name}: reasoning_required must be true or false, got {reasoning_required!r}")
    if reasoning_required and levels is None:
        raise ConfigError(f"alias {name}: reasoning_required needs levels")
    if "reasoning" in value:
        caps["reasoning"] = is_reasoning
    if levels is not None:
        caps["levels"] = list(levels)
    if default_level is not None:
        caps["default_level"] = default_level
    if accepts_none:
        caps["accepts_none"] = True
    if reasoning_required:
        caps["reasoning_required"] = True
    modalities = value.get("input_modalities")
    if modalities is not None:
        if not isinstance(modalities, list) or not modalities:
            raise ConfigError(
                f"alias {name}: input_modalities must be a non-empty list, got {modalities!r}")
        for modality in modalities:
            if modality not in INPUT_MODALITIES:
                raise ConfigError(
                    f"alias {name}: unknown input modality {modality!r}; "
                    f"allowed: {', '.join(INPUT_MODALITIES)}")
        caps["input_modalities"] = list(modalities)
    pricing = value.get("pricing")
    if pricing is not None:
        if not isinstance(pricing, dict):
            raise ConfigError(f"alias {name}: pricing must be a mapping, got {pricing!r}")
        unknown = set(pricing) - {"input", "output"}
        if unknown:
            raise ConfigError(
                f"alias {name}: pricing unknown keys {sorted(map(str, unknown))}")
        rates: dict[str, float] = {}
        for key in ("input", "output"):
            rate = pricing.get(key)
            if rate is None:
                continue
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
                raise ConfigError(
                    f"alias {name}: pricing.{key} must be a non-negative number, got {rate!r}")
            rates[key] = float(rate)
        if rates:
            caps["pricing"] = rates
    max_tokens = value.get("max_tokens")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ConfigError(
                f"alias {name}: max_tokens must be a positive integer, got {max_tokens!r}")
        caps["max_tokens"] = max_tokens
    return caps or None


def _aliases(raw_value: object,
             backends: dict[str, Backend]) -> tuple[dict[str, str], dict[str, int], dict[str, dict]]:
    """Validate `aliases:` — every target must be `<configured backend>/<model>`.

    The backend part is checkable here and a wrong one cannot be routed at
    all, so it fails at load. Whether the *model* exists on the engine is a
    runtime question and deliberately not checked (see `resolve_model`).

    An alias is either the target string or a mapping `{target, context?,
    reasoning?, levels?, default_level?, accepts_none?, reasoning_required?,
    input_modalities?, pricing?, max_tokens?}`; `context` is the token
    window advertised for that alias in `/v1/models` (raw backend models
    carry the engine's own `max_model_len` instead), and the remaining keys
    are the per-row capability metadata `/v1/models` emits for clients that
    derive an effort ladder, context window, modalities, cost or output cap
    from it. Returns `(aliases, alias_context, alias_reasoning)`; an alias
    declared without any capability key gets no entry in the third dict.
    """
    if raw_value is None:
        return {}, {}, {}
    if not isinstance(raw_value, dict):
        raise ConfigError("aliases must be a mapping of alias -> <backend>/<model>")
    aliases: dict[str, str] = {}
    contexts: dict[str, int] = {}
    reasoning: dict[str, dict] = {}
    for name, value in raw_value.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(f"alias without a name: {name!r}")
        if "/" in name:
            # An exact alias hit wins over raw routing, so a slash alias would
            # shadow a real `<backend>/<model>` id and list it twice.
            raise ConfigError(f"alias {name!r}: an alias name must not contain '/'")
        context = None
        caps = None
        if isinstance(value, dict):
            unknown = set(value) - {"target", "context", "reasoning", "levels",
                                    "default_level", "accepts_none",
                                    "reasoning_required", "input_modalities",
                                    "pricing", "max_tokens"}
            if unknown:
                raise ConfigError(f"alias {name}: unknown keys {sorted(map(str, unknown))}")
            target = value.get("target")
            context = value.get("context")
            if context is not None and (isinstance(context, bool)
                                         or not isinstance(context, int)
                                         or context < 1):
                raise ConfigError(
                    f"alias {name}: context must be a positive integer, got {context!r}")
            caps = _alias_caps(name, value)
        else:
            target = value
        if not isinstance(target, str) or "/" not in target:
            raise ConfigError(f"alias {name}: target must be '<backend>/<model>', got {target!r}")
        prefix, rest = target.split("/", 1)
        if prefix not in backends:
            raise ConfigError(f"alias {name}: target {target!r} references unknown backend {prefix!r}")
        if not rest:
            raise ConfigError(f"alias {name}: target {target!r} has an empty model")
        aliases[name] = target
        if context is not None:
            contexts[name] = context
        if caps is not None:
            reasoning[name] = caps
    return aliases, contexts, reasoning


def _priorities(raw_value: object) -> tuple[int, ...]:
    """Validate `priorities:` — distinct levels in 1..MAX_PRIORITY.

    Exposing fewer levels is allowed (e.g. [1, 5]); an empty or duplicate list cannot
    define an admission order, so it fails at load.
    """
    if raw_value is None:
        return DEFAULT_PRIORITIES
    if not isinstance(raw_value, list) or not raw_value:
        raise ConfigError("priorities must be a non-empty list of levels")
    levels: list[int] = []
    for item in raw_value:
        try:
            level = int(item)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"priority level must be an integer, got {item!r}") from exc
        if not 1 <= level <= MAX_PRIORITY:
            raise ConfigError(f"priority level out of range 1..{MAX_PRIORITY}: {level}")
        if level in levels:
            raise ConfigError(f"duplicate priority level: {level}")
        levels.append(level)
    return tuple(sorted(levels))


def _api_keys(raw_value: object, priorities: tuple[int, ...]) -> tuple[ApiKey, ...]:
    """Validate `api_keys:` — named bearer tokens with a default priority.

    Names and key values must both be unique: the name is the attribution id
    in /stats, and two entries sharing a secret could never be told apart.
    """
    if raw_value is None:
        return ()
    if not isinstance(raw_value, list) or not raw_value:
        raise ConfigError("api_keys must be a non-empty list of {name, key, ...}")
    keys: list[ApiKey] = []
    seen_names: set[str] = set()
    seen_secrets: set[str] = set()
    for item in raw_value:
        if not isinstance(item, dict):
            raise ConfigError(f"api_keys entry must be a mapping, got {item!r}")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"api_keys entry without a name: {item!r}")
        if name in seen_names:
            raise ConfigError(f"duplicate api key name: {name!r}")
        key = item.get("key")
        if not isinstance(key, str) or not key:
            raise ConfigError(f"api key {name!r}: key must be a non-empty string")
        if key in seen_secrets:
            raise ConfigError(f"api key {name!r}: its key value duplicates another entry")
        priority = item.get("priority", 3)
        try:
            priority = int(priority)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"api key {name!r}: priority must be an integer, got {priority!r}") from exc
        if priority not in priorities:
            raise ConfigError(f"api key {name!r}: priority {priority} is not an exposed level {list(priorities)}")
        origins = item.get("origins", "")
        if not isinstance(origins, str):
            raise ConfigError(f"api key {name!r}: origins must be a string label")
        seen_names.add(name)
        seen_secrets.add(key)
        keys.append(ApiKey(name=name, key=key, priority=priority, origins=origins))
    return tuple(keys)


def parse_config(raw: dict) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("configuration must be a mapping")
    chat_api_key = raw.get("chat_api_key")
    if not isinstance(chat_api_key, str) or not chat_api_key:
        raise ConfigError("chat_api_key must be a non-empty string")
    if "bg_api_key" in raw:
        log.warning("config: bg_api_key is no longer used; its token is rejected "
                    "unless it is also the chat_api_key or one of the api_keys")
    priorities = _priorities(raw.get("priorities"))
    api_keys = _api_keys(raw.get("api_keys"), priorities)
    defaults = {
        "connect_timeout": _number(raw, "connect_timeout", 10),
        "read_timeout": _number(raw, "read_timeout", 1800),
        "heartbeat_seconds": _number(raw, "heartbeat_seconds", 10),
        "bg_wait_base_seconds": _number(raw, "bg_wait_base_seconds",
                                        DEFAULT_BG_WAIT_BASE_SECONDS, 0),
        "bg_short_wait_seconds": _number(raw, "bg_short_wait_seconds",
                                         DEFAULT_BG_SHORT_WAIT_SECONDS, 0),
        "short_prompt_chars": _positive_int(raw, "short_prompt_chars",
                                            DEFAULT_SHORT_PROMPT_CHARS),
        "short_max_tokens": _positive_int(raw, "short_max_tokens",
                                          DEFAULT_SHORT_MAX_TOKENS),
    }
    backends = {}
    for item in raw.get("backends") or []:
        backend = _backend(item, defaults)
        if backend.name in backends:
            raise ConfigError(f"duplicate backend {backend.name}")
        backends[backend.name] = backend
    if not backends:
        raise ConfigError("at least one backend is required")
    aliases, alias_context, alias_reasoning = _aliases(raw.get("aliases"), backends)
    default_backend = raw.get("default_backend") or next(iter(backends))
    if default_backend not in backends:
        raise ConfigError(f"default_backend {default_backend!r} is not a configured backend")
    port = int(raw.get("port", 8080))
    if not 0 < port < 65536:
        raise ConfigError(f"port out of range: {port}")
    return Config(
        listen=str(raw.get("listen", "0.0.0.0")),
        port=port,
        default_backend=default_backend,
        chat_api_key=chat_api_key,
        models_cache_seconds=_number(raw, "models_cache_seconds", 60, 0),
        backends=backends,
        aliases=aliases,
        alias_context=alias_context,
        alias_reasoning=alias_reasoning,
        priorities=priorities,
        api_keys=api_keys,
        max_request_body_mb=_positive_int(raw, "max_request_body_mb",
                                           DEFAULT_MAX_REQUEST_BODY_MB),
    )


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as handle:
        return parse_config(yaml.safe_load(handle))
