from __future__ import annotations

import pytest

from conftest import make_backend

from concierge.config import (CANCEL_NONE, CANCEL_STRATA, ApiKey, ConfigError,
                              parse_config)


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
    assert config.port == 8080
    assert abyss.pause_bg_during_chat is True
    assert vllm.pause_bg_during_chat is True
    assert abyss.bg_wait_base_seconds == 30
    assert abyss.bg_short_wait_seconds == 0
    assert abyss.short_prompt_chars == 256
    assert abyss.short_max_tokens == 256


def test_max_request_body_mb_defaults_and_parses():
    # The knob exists so long multimodal transcripts do not hit aiohttp's
    # 1 MiB default; it defaults to 16 MiB and accepts an explicit value.
    assert parse_config(raw()).max_request_body_mb == 16
    assert parse_config(raw()).max_request_body_bytes == 16 * 1024 * 1024
    config = parse_config(raw(max_request_body_mb=32))
    assert config.max_request_body_mb == 32
    assert config.max_request_body_bytes == 32 * 1024 * 1024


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


def test_alias_mapping_form_carries_an_optional_context():
    config = parse_config(raw(aliases={"qwen": {"target": "vllm/Qwen3.8-Flash",
                                                  "context": 270336},
                                       "grunt": "abyss/deepseek-v4.1-flash"}))
    assert config.aliases == {"qwen": "vllm/Qwen3.8-Flash",
                              "grunt": "abyss/deepseek-v4.1-flash"}
    assert config.alias_context == {"qwen": 270336}
    assert config.resolve_model("qwen")[1] == "Qwen3.8-Flash"
    # String form stays context-free (backward compatible).
    assert parse_config(raw(aliases={"grunt": "abyss/m"})).alias_context == {}


def test_alias_mapping_form_carries_reasoning_capabilities():
    config = parse_config(raw(aliases={
        "thinker": {"target": "abyss/m", "reasoning": True,
                     "levels": ["low", "high"], "accepts_none": True},
        "grunt": "abyss/m",
    }))
    # The flat routing dict is unchanged.
    assert config.aliases == {"thinker": "abyss/m", "grunt": "abyss/m"}
    assert config.alias_reasoning == {
        "thinker": {"reasoning": True, "levels": ["low", "high"],
                     "accepts_none": True}}
    # The reasoning-only flag carries no ladder.
    config = parse_config(raw(aliases={"thinker": {"target": "abyss/m",
                                                    "reasoning": True}}))
    assert config.alias_reasoning == {"thinker": {"reasoning": True}}
    # default_level and context coexist.
    config = parse_config(raw(aliases={
        "thinker": {"target": "abyss/m", "context": 128000, "reasoning": True,
                    "levels": ["low", "high"], "default_level": "high"}}))
    assert config.alias_context == {"thinker": 128000}
    assert config.alias_reasoning == {
        "thinker": {"reasoning": True, "levels": ["low", "high"],
                     "default_level": "high"}}
    # The extended keys parse into the capability dict.
    config = parse_config(raw(aliases={
        "thinker": {"target": "abyss/m", "reasoning": True,
                     "levels": ["low", "high"], "accepts_none": True,
                     "reasoning_required": True,
                     "input_modalities": ["text", "image"],
                     "pricing": {"input": 0.000003, "output": 0.000015},
                     "max_tokens": 4096},
    }))
    assert config.alias_reasoning == {
        "thinker": {"reasoning": True, "levels": ["low", "high"],
                     "accepts_none": True, "reasoning_required": True,
                     "input_modalities": ["text", "image"],
                     "pricing": {"input": 0.000003, "output": 0.000015},
                     "max_tokens": 4096}}
    # A bare pricing rate parses; zero is a valid rate.
    config = parse_config(raw(aliases={"p": {"target": "abyss/m",
                                              "pricing": {"input": 0}}}))
    assert config.alias_reasoning["p"]["pricing"] == {"input": 0.0}
    # Aliases without the capability keys get no entry; a string alias never
    # does.
    config = parse_config(raw(aliases={"grunt": {"target": "abyss/m"}}))
    assert config.alias_reasoning == {}
    assert parse_config(raw(aliases={"grunt": "abyss/m"})).alias_reasoning == {}
    assert parse_config(raw()).alias_reasoning == {}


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
    ({"architect": {"target": "no-slash-here"}}, "must be '<backend>/<model>'"),
    ({"architect": {"target": "abyss/m", "context": 0}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "context": True}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "context": "270336"}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "reasoning": "yes"}}, "reasoning must be true or false"),
    ({"architect": {"target": "abyss/m", "accepts_none": "yes"}}, "accepts_none must be true or false"),
    ({"architect": {"target": "abyss/m", "levels": ["low"]}}, "levels needs reasoning: true"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "levels": []}}, "non-empty list"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "levels": "low"}}, "non-empty list"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "levels": ["turbo"]}}, "unknown reasoning level"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "levels": ["low"], "default_level": "high"}}, "not in levels"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "default_level": "low"}}, "default_level needs levels"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "levels": ["minimal"]}}, "unknown reasoning level"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "accepts_none": True}}, "accepts_none needs levels"),
    ({"architect": {"target": "abyss/m", "reasoning": True, "reasoning_required": True}}, "reasoning_required needs levels"),
    ({"architect": {"target": "abyss/m", "reasoning_required": "yes"}}, "reasoning_required must be true or false"),
    ({"architect": {"target": "abyss/m", "input_modalities": []}}, "non-empty list"),
    ({"architect": {"target": "abyss/m", "input_modalities": "text"}}, "non-empty list"),
    ({"architect": {"target": "abyss/m", "input_modalities": ["text", "audio"]}}, "unknown input modality"),
    ({"architect": {"target": "abyss/m", "pricing": 3}}, "pricing must be a mapping"),
    ({"architect": {"target": "abyss/m", "pricing": {"in": 1}}}, "pricing unknown keys"),
    ({"architect": {"target": "abyss/m", "pricing": {"input": -1}}}, "non-negative number"),
    ({"architect": {"target": "abyss/m", "pricing": {"output": True}}}, "non-negative number"),
    ({"architect": {"target": "abyss/m", "max_tokens": 0}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "max_tokens": True}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "max_tokens": "4096"}}, "positive integer"),
    ({"architect": {"target": "abyss/m", "extra": 1}}, "unknown keys"),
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
    ({"max_request_body_mb": 0}, "max_request_body_mb must be >= 1"),
    ({"max_request_body_mb": "big"}, "max_request_body_mb must be an integer"),
    ({"max_request_body_mb": 1.5}, "max_request_body_mb must be an integer"),
    ({"max_request_body_mb": True}, "max_request_body_mb must be an integer"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "bg_wait_base_seconds": True}]}, "bg_wait_base_seconds must be a number"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "bg_short_wait_seconds": False}]}, "bg_short_wait_seconds must be a number"),
    ({"bg_wait_base_seconds": True}, "bg_wait_base_seconds must be a number"),
    ({"bg_short_wait_seconds": False}, "bg_short_wait_seconds must be a number"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "bg_wait_base_seconds": -1}]}, "bg_wait_base_seconds must be >= 0"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "bg_short_wait_seconds": -1}]}, "bg_short_wait_seconds must be >= 0"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "short_prompt_chars": 0}]}, "short_prompt_chars must be >= 1"),
    ({"backends": [{"name": "x", "base_url": "http://x/v1",
                    "short_max_tokens": True}]}, "short_max_tokens must be an integer"),
    ({"port": 70000}, "port out of range"),
])


def test_rejects(overrides, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw(**overrides))


def test_priority_levels_parse_validate():
    assert parse_config(raw(priorities=[1, 3, 5])).priorities == (1, 3, 5)
    # Unsorted input is exposed sorted; the scheduler depends on that.
    assert parse_config(raw(priorities=[5, 1])).priorities == (1, 5)


@pytest.mark.parametrize("overrides,message", [
    ({"priorities": []}, "non-empty list"),
    ({"priorities": [0]}, "out of range"),
    ({"priorities": [6]}, "out of range"),
    ({"priorities": [1, 3, 3]}, "duplicate priority level"),
    ({"priorities": ["chat"]}, "must be an integer"),
    ({"priorities": [[1]]}, "must be an integer"),
])
def test_priority_levels_reject_junk(overrides, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw(**overrides))


def test_named_api_keys_parse_with_defaults():
    config = parse_config(raw(api_keys=[
        {"name": "ci", "key": "secret-ci", "priority": 2,
         "origins": "build box + nightly summarizer"},
        {"name": "laptop", "key": "secret-laptop"},
    ]))
    assert config.api_keys == (
        ApiKey(name="ci", key="secret-ci", priority=2,
               origins="build box + nightly summarizer"),
        ApiKey(name="laptop", key="secret-laptop", priority=3, origins=""),
    )
    # The shared token keeps working alongside named keys.
    assert config.chat_api_key == "chat"


@pytest.mark.parametrize("api_keys,message", [
    ("not a list", "non-empty list"),
    ([], "non-empty list"),
    (["name: solo"], "must be a mapping"),
    ([{"name": "solo"}], "key must be a non-empty string"),
    ([{"key": "anon"}], "without a name"),
    ([{"name": "dup", "key": "a"}, {"name": "dup", "key": "b"}], "duplicate api key name"),
    ([{"name": "a", "key": "same"}, {"name": "b", "key": "same"}], "duplicates another entry"),
    ([{"name": "x", "key": "k", "priority": 9}], "not an exposed level"),
    ([{"name": "x", "key": "k", "priority": "chat"}], "must be an integer"),
    ([{"name": "x", "key": "k", "origins": 7}], "origins must be a string"),
])
def test_named_api_keys_reject_junk(api_keys, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw(api_keys=api_keys))


def test_named_key_default_must_be_an_exposed_level():
    # A default outside the exposed levels would silently snap, contradicting
    # the file: rejected at load.
    assert parse_config(raw(priorities=[1, 2],
                            api_keys=[{"name": "ok", "key": "a", "priority": 2}],
                            )).api_keys[0].priority == 2
    with pytest.raises(ConfigError, match="not an exposed level"):
        parse_config(raw(priorities=[1, 2],
                         api_keys=[{"name": "nope", "key": "b", "priority": 4}]))


def test_per_backend_overrides():
    config = parse_config(raw(backends=[{
        "name": "abyss", "base_url": "http://abyss:8082/v1", "limit": 3,
        "cancel": CANCEL_STRATA, "resume": False, "preempt": False,
        "completions": True, "connect_timeout": 2, "read_timeout": 60,
        "heartbeat_seconds": 5, "api_key": "upstream-key",
        "host_header": "vllm.24-7.fi",
        "pause_bg_during_chat": False,
        "bg_wait_base_seconds": 45,
        "bg_short_wait_seconds": 2,
        "short_prompt_chars": 128,
        "short_max_tokens": 64,
    }]))
    backend = config.backends["abyss"]
    assert backend.limit == 3
    assert backend.host_header == "vllm.24-7.fi"
    assert backend.resume is False
    assert backend.preempt is False
    assert backend.pause_bg_during_chat is False
    assert backend.bg_wait_base_seconds == 45
    assert backend.bg_short_wait_seconds == 2
    assert backend.short_prompt_chars == 128
    assert backend.short_max_tokens == 64
    assert backend.completions is True
    assert backend.connect_timeout == 2
    assert backend.read_timeout == 60
    assert backend.heartbeat_seconds == 5
    assert backend.api_key == "upstream-key"
    assert backend.url("/models") == "http://abyss:8082/v1/models"


def test_backend_dataclass_roundtrip():
    backend = make_backend("http://x/v1")
    assert backend.can_cancel


def test_a_leftover_bg_api_key_is_ignored_with_a_warning(caplog):
    config = parse_config(raw(bg_api_key="old"))
    assert not hasattr(config, "bg_api_key")
    assert "bg_api_key is no longer used" in caplog.text
    assert "old" not in caplog.text
