"""The merged `/v1/models` listing: every backend's models plus the aliases."""

from __future__ import annotations

import asyncio
import logging
import re

from aiohttp import ClientSession, ClientTimeout

from .config import Config
from .upstream import auth_headers

log = logging.getLogger("concierge")


class ModelCache:
    """Merged `/v1/models` plus the configured aliases; one fetch per
    `models_cache_seconds`, stale on failure."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._at = float("-inf")
        self._data: list[dict] | None = None
        self._last: dict[str, list[dict]] = {}

    async def get(self, config: Config, session: ClientSession) -> list[dict]:
        now = asyncio.get_running_loop().time()
        if self._data is not None and now - self._at < config.models_cache_seconds:
            return self._data
        async with self._lock:
            now = asyncio.get_running_loop().time()
            if self._data is not None and now - self._at < config.models_cache_seconds:
                return self._data
            names = list(config.backends)
            fetched = await asyncio.gather(*(self._fetch(config.backends[name], session) for name in names))
            merged: list[dict] = []
            # Discovery metadata is inherited by aliases unless explicitly
            # overridden by the alias configuration below.
            backend_models: dict[str, dict] = {}
            for name, models in zip(names, fetched):
                if models is None:
                    models = self._last.get(name, [])
                else:
                    self._last[name] = models
                for model in models:
                    backend_models[model["id"]] = model
                merged.extend(models)
            for alias in sorted(config.aliases):
                target = config.aliases[alias]
                entry = dict(backend_models.get(target, {}))
                entry.update({"id": alias, "object": "model", "created": 0,
                              "owned_by": "concierge"})
                context = config.alias_context.get(alias)
                if context is not None:
                    entry["max_model_len"] = context
                caps = config.alias_reasoning.get(alias)
                if caps is not None:
                    # Explicit alias metadata takes precedence over discovery.
                    if "reasoning" in caps:
                        entry["reasoning"] = caps["reasoning"]
                        if not caps["reasoning"]:
                            entry.pop("supported_reasoning_levels", None)
                            entry.pop("default_reasoning_level", None)
                            entry.pop("reasoning_required", None)
                    if caps.get("levels"):
                        levels = list(caps["levels"])
                        if caps.get("accepts_none"):
                            levels.insert(0, "none")
                        entry["supported_reasoning_levels"] = levels
                    if caps.get("default_level"):
                        entry["default_reasoning_level"] = caps["default_level"]
                    if caps.get("reasoning_required"):
                        entry["reasoning_required"] = True
                    if caps.get("input_modalities"):
                        entry["input_modalities"] = list(caps["input_modalities"])
                    if caps.get("pricing"):
                        # OpenRouter per-token USD rates: OMP's cost reader
                        # reads the `prompt`/`completion` keys.
                        entry["pricing"] = {"prompt": caps["pricing"].get("input", 0),
                                             "completion": caps["pricing"].get("output", 0)}
                    if caps.get("max_tokens"):
                        entry["max_tokens"] = caps["max_tokens"]
                merged.append(entry)
            self._data = merged
            self._at = asyncio.get_running_loop().time()
            return merged

    async def _fetch(self, backend, session: ClientSession) -> list[dict] | None:
        try:
            async with session.get(backend.url("/models"), headers=auth_headers(backend),
                                   timeout=ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    log.warning("models: %s returned HTTP %s", backend.name, resp.status)
                    return None
                payload = await resp.json(content_type=None)
        except Exception as exc:  # discovery is best-effort; a stale list beats a 500
            log.warning("models: %s failed: %s", backend.name, exc)
            return None
        models = []
        for item in (payload or {}).get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                model = {
                    "id": f"{backend.name}/{item['id']}",
                    "object": "model",
                    "created": item.get("created", 0),
                    "owned_by": backend.name,
                }
                model.update(_discovery_metadata(item))
                models.append(model)
        return models


def _discovery_metadata(item: dict) -> dict:
    """Normalize public discovery fields and retain safe extension metadata.

    Engine-specific configuration is deliberately not copied wholesale. Known
    nested fields are mapped to Concierge's established public shape. Only
    top-level extension fields are retained under ``metadata``; consumed
    containers such as ``architecture``, ``reasoning`` and ``meta`` are not
    recursively exposed.
    """
    model: dict = {}
    for key in ("max_model_len", "supported_reasoning_levels",
                "default_reasoning_level", "reasoning_required",
                "input_modalities", "pricing", "max_tokens"):
        if key not in item:
            continue
        value = item[key]
        if key == "max_model_len" and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            continue
        value = _safe_metadata_value(value)
        if isinstance(value, dict) and not value:
            continue
        model[key] = value
    if isinstance(item.get("reasoning"), bool):
        model["reasoning"] = item["reasoning"]
    architecture = item.get("architecture")
    if isinstance(architecture, dict):
        modalities = architecture.get("input_modalities")
        if isinstance(modalities, list) and modalities:
            model["input_modalities"] = [
                value for value in modalities if isinstance(value, str)
            ]
    reasoning = item.get("reasoning")
    if isinstance(reasoning, dict):
        efforts = reasoning.get("supported_efforts")
        if isinstance(efforts, list) and efforts:
            efforts = [effort for effort in efforts if isinstance(effort, str)]
            model["reasoning"] = any(effort != "none" for effort in efforts)
            supported = [level for level in efforts if level != "none"]
            if "none" in efforts:
                supported.insert(0, "none")
            model["supported_reasoning_levels"] = supported
        default = reasoning.get("default_effort")
        if isinstance(default, str) and default:
            model["default_reasoning_level"] = default
    for key in ("max_model_len", "context_length"):
        context = item.get(key)
        if isinstance(context, int) and not isinstance(context, bool) and context > 0:
            model["max_model_len"] = context
            break
    meta = item.get("meta")
    if model.get("max_model_len") is None and isinstance(meta, dict):
        context = meta.get("n_ctx")
        if isinstance(context, int) and not isinstance(context, bool) and context > 0:
            model["max_model_len"] = context
    consumed = {"id", "object", "created", "owned_by", "max_model_len",
                "architecture", "reasoning", "meta", "context_length",
                "supported_reasoning_levels", "default_reasoning_level",
                "reasoning_required", "input_modalities", "pricing", "max_tokens"}
    extensions = {
        key: _safe_metadata_value(value) for key, value in item.items()
        if key not in consumed and not _is_sensitive_metadata_key(key)
    }
    extensions = {key: value for key, value in extensions.items() if value is not None}
    if extensions:
        model["metadata"] = extensions
    return model


def _is_sensitive_metadata_key(key: object) -> bool:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    normalized = re.sub(r"[^a-z0-9]+", "_", camel_split.lower()).strip("_")
    compact = normalized.replace("_", "")
    parts = {part for part in normalized.split("_") if part}
    sensitive_parts = {"token", "tokens", "key", "keys", "secret", "secrets",
                       "password", "passwd", "pwd", "credential", "credentials",
                       "authorization", "private_key", "config", "configuration"}
    sensitive_words = ("token", "secret", "password", "passwd", "pwd",
                       "credential", "authorization", "privatekey", "config")
    key_compound = re.compile(
        r"^(?:(?:auth|signing|encryption|master|session|shared)?key|keys|"
        r"apikey|accesskey|secretkey|privatekey|clientkey)(?:id|value|name)?$"
    )
    return (bool(parts & sensitive_parts) or bool(key_compound.search(compact))
            or any(word in compact for word in sensitive_words))


def _safe_metadata_value(value: object) -> object:
    """Retain JSON extension data while dropping sensitive nested fields."""
    if isinstance(value, dict):
        return {
            key: _safe_metadata_value(nested)
            for key, nested in value.items()
            if not _is_sensitive_metadata_key(key)
        }
    if isinstance(value, list):
        return [_safe_metadata_value(part) for part in value]
    return value
