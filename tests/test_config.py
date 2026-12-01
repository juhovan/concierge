from __future__ import annotations

import pytest

from conftest import make_backend

from concierge.config import CANCEL_NONE, CANCEL_STRATA, ConfigError, parse_config


def raw(**overrides) -> dict:
    values = {
        "chat_api_key": "chat",
        "backends": [
            {"name": "abyss", "base_url": "http://abyss:8082/v1", "limit": 1,
             "cancel": CANCEL_STRATA, "resume": True},
            {"name": "vllm", "base_url": "https://vllm.example/v1", "limit": 2},
        ],
    }
    values.update(overrides)
    return values


def test_defaults_and_derivations():
    config = parse_config(raw())
    abyss = config.backends["abyss"]
    assert abyss.resume is True
    assert abyss.preempt is True
    assert abyss.can_cancel is True
    assert abyss.completions is False
    assert abyss.connect_timeout == 10
    assert abyss.read_timeout == 1800
    vllm = config.backends["vllm"]
    assert vllm.cancel == CANCEL_NONE
    assert vllm.resume is False
    assert vllm.preempt is False
    assert config.default_backend == "abyss"
    assert config.bg_api_key == "chat"
    assert config.port == 8080
    assert abyss.pause_bg_during_chat is True
    assert vllm.pause_bg_during_chat is True


def test_no_aliases_by_default():
    assert parse_config(raw()).aliases == {}


def test_aliases_parse_and_resolve():
    config = parse_config(raw(aliases={"architect": "vllm/Qwen/Qwen3-32B",
                                       "grunt": "abyss/deepseek-v4.1-flash"}))
    assert config.aliases == {"architect": "vllm/Qwen/Qwen3-32B",
                              "grunt": "abyss/deepseek-v4.1-flash"}
    backend, model = config.resolve_model("architect")
    assert backend.name == "vllm"
    assert model == "Qwen/Qwen3-32B"
    backend, model = config.resolve_model("grunt")
    assert backend.name == "abyss"
    assert model == "deepseek-v4.1-flash"


def test_resolve_without_aliases_matches_backend_for():
    config = parse_config(raw())
    assert config.resolve_model("vllm/Qwen/Qwen3-32B") == config.backend_for("vllm/Qwen/Qwen3-32B")
    assert config.resolve_model("Qwen/Qwen3-32B") == config.backend_for("Qwen/Qwen3-32B")
    assert config.resolve_model("deepseek-v4.1-flash")[0].name == "abyss"


def test_bare_name_is_free_only_while_there_are_no_aliases():
    # No aliases configured: a bare id still falls through to default_backend.
    assert parse_config(raw()).resolve_model("anything")[0].name == "abyss"
    # With aliases, the bare namespace belongs to them: unknown -> None (404).
    config = parse_config(raw(aliases={"architect": "abyss/deepseek-v4.1-flash"}))
    assert config.resolve_model("anything") is None
    # A backend-prefixed or embedded-slash id is untouched by the alias gate.
    assert config.resolve_model("vllm/Qwen/Qwen3-32B")[0].name == "vllm"
    assert config.resolve_model("Qwen/Qwen3-32B")[0].name == "abyss"


@pytest.mark.parametrize("aliases,message", [
    (["a", "b"], "aliases must be a mapping"),
    ({"architect": "no-slash-here"}, "must be '<backend>/<model>'"),
    ({"architect": "nosuch/model"}, "unknown backend"),
    ({"architect": "vllm/"}, "empty model"),
    ({"": "vllm/model"}, "alias without a name"),
    ({"abyss/fake-model": "abyss/fake-model"}, "must not contain '/'"),
])
def test_rejects_bad_aliases(aliases, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw(aliases=aliases))


def test_prefix_routing():
    config = parse_config(raw())
    backend, model = config.backend_for("vllm/Qwen/Qwen3-32B")
    assert backend.name == "vllm"
    assert model == "Qwen/Qwen3-32B"
    backend, model = config.backend_for("abyss/deepseek-v4.1-flash")
    assert backend.name == "abyss"
    assert model == "deepseek-v4.1-flash"
    # A slash whose prefix is not a backend is part of the model id.
    backend, model = config.backend_for("Qwen/Qwen3-32B")
    assert backend.name == "abyss"
    assert model == "Qwen/Qwen3-32B"
    backend, model = config.backend_for("deepseek-v4.1-flash")
    assert backend.name == "abyss"
    assert model == "deepseek-v4.1-flash"


def test_explicit_default_backend():
    config = parse_config(raw(default_backend="vllm"))
    assert config.backend_for("anything")[0].name == "vllm"


@pytest.mark.parametrize("overrides,message", [
    ({"chat_api_key": ""}, "chat_api_key"),
    ({"backends": []}, "at least one backend"),
    ({"default_backend": "nope"}, "not a configured backend"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1"},
                   {"name": "x", "base_url": "http://y/v1"}]}, "duplicate backend"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1", "cancel": "bogus"}]}, "cancel must be"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1", "cancel": CANCEL_NONE,
                    "resume": True}]}, "resume needs cancel"),
    ({"backends": [{"name": "x", "base_url": "ftp://x/v1"}]}, "base_url"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1", "host_header": ""}]},
     "host_header"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "pause_bg_during_chat": "sometimes"}]},
     "pause_bg_during_chat must be true or false"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1", "pause_bg_during_chat": 3}]},
     "pause_bg_during_chat must be true or false"),
    ({"port": 70000}, "port out of range"),
])
def test_rejects(overrides, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw(**overrides))


def test_per_backend_overrides():
    config = parse_config(raw(backends=[{
        "name": "abyss", "base_url": "http://abyss:8082/v1", "limit": 3,
        "cancel": CANCEL_STRATA, "resume": False, "preempt": False,
        "completions": True, "connect_timeout": 2, "read_timeout": 60,
        "heartbeat_seconds": 5, "api_key": "upstream-key",
        "host_header": "vllm.24-7.fi",
        "pause_bg_during_chat": False,
    }]))
    backend = config.backends["abyss"]
    assert backend.limit == 3
    assert backend.host_header == "vllm.24-7.fi"
    assert backend.resume is False
    assert backend.preempt is False
    assert backend.pause_bg_during_chat is False
    assert backend.completions is True
    assert backend.connect_timeout == 2
    assert backend.read_timeout == 60
    assert backend.heartbeat_seconds == 5
    assert backend.api_key == "upstream-key"
    assert backend.url("/models") == "http://abyss:8082/v1/models"


def test_backend_dataclass_roundtrip():
    backend = make_backend("http://x/v1")
    assert backend.can_cancel
