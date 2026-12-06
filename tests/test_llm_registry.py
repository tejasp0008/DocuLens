"""Choosing a provider from config, and refusing to choose a broken one."""

from __future__ import annotations

import dataclasses

import pytest

from doculens.config import ConfigError, load_config
from doculens.llm.anthropic_client import AnthropicClient
from doculens.llm.base import LLMClient, LLMConfigError
from doculens.llm.mock import MockLLM
from doculens.llm.openai_compatible import OpenAICompatibleClient
from doculens.llm.registry import PROVIDERS, build_client

GROQ_URL = "https://api.groq.com/openai/v1"
OLLAMA_URL = "http://localhost:11434/v1"


def _with_llm(config, **changes):
    """Return the config with its llm section modified."""
    return dataclasses.replace(config, llm=dataclasses.replace(config.llm, **changes))


def test_the_shipped_default_is_the_mock(config):
    """A clone with no API key must run everything offline."""
    assert config.llm.provider == "mock"
    client = build_client(config)
    assert isinstance(client, MockLLM)
    assert isinstance(client, LLMClient)


def test_every_provider_name_is_buildable(config):
    assert set(PROVIDERS) == {"mock", "openai_compatible", "anthropic"}


def test_groq_settings_come_entirely_from_config(config):
    local = _with_llm(
        config,
        provider="openai_compatible",
        model="llama-3.1-8b-instant",
        base_url=GROQ_URL,
        api_key_env="DOCULENS_FAKE_KEY_ENV",
    )
    client = build_client(local, api_key="injected")

    assert isinstance(client, OpenAICompatibleClient)
    assert client.model == "llama-3.1-8b-instant"
    assert client.url == f"{GROQ_URL}/chat/completions"


def test_ollama_needs_no_key(config):
    """A local model has no key to give, so require_key is the switch."""
    local = _with_llm(
        config,
        provider="openai_compatible",
        model="llama3.1:8b",
        base_url=OLLAMA_URL,
        api_key_env=None,
        require_key=False,
    )
    client = build_client(local)
    assert client.url == f"{OLLAMA_URL}/chat/completions"


def test_a_missing_key_fails_with_an_actionable_message(config):
    local = _with_llm(
        config,
        provider="openai_compatible",
        base_url=GROQ_URL,
        api_key_env="DOCULENS_DEFINITELY_UNSET_KEY",
        require_key=True,
    )
    with pytest.raises(LLMConfigError) as caught:
        build_client(local)
    message = str(caught.value)
    assert "DOCULENS_DEFINITELY_UNSET_KEY" in message
    assert ".env" in message


def test_anthropic_is_selectable(config):
    local = _with_llm(config, provider="anthropic", model="claude-x", api_key_env="FAKE_ANTHROPIC")
    client = build_client(local, api_key="injected")
    assert isinstance(client, AnthropicClient)
    assert client.model == "claude-x"


def test_an_unknown_provider_is_refused(config):
    local = _with_llm(config, provider="telepathy")
    with pytest.raises(LLMConfigError, match="unknown llm.provider"):
        build_client(local)


def test_openai_compatible_without_a_base_url_is_refused(config):
    local = _with_llm(config, provider="openai_compatible", base_url=None)
    with pytest.raises(LLMConfigError, match="base_url is required"):
        build_client(local)


def test_the_provider_override_is_honoured(config):
    assert isinstance(build_client(config, provider="mock"), MockLLM)


def test_limits_reach_the_client(config, tmp_path):
    client = build_client(config)
    status = client.budget_status()
    assert status.requests_per_day == config.llm.requests_per_day
    assert status.tokens_per_day == config.llm.tokens_per_day


# ------------------------------------------------------- config validation


def _write_config(tmp_path, default_config_path, llm_block: str):
    """Write a config file with the llm section replaced."""
    text = default_config_path.read_text(encoding="utf-8")
    marker = "\nllm:\n"
    start = text.index(marker)
    end = text.index("\n# Groq free tier.")
    patched = text[:start] + "\n" + llm_block + text[end:]
    configs = tmp_path / "configs"
    configs.mkdir()
    path = configs / "default.yaml"
    path.write_text(patched, encoding="utf-8")
    return path


def test_an_invalid_provider_fails_at_config_load(tmp_path, default_config_path):
    path = _write_config(tmp_path, default_config_path, "llm:\n  provider: telepathy\n")
    with pytest.raises(ConfigError, match="llm.provider must be one of"):
        load_config(path)


def test_an_invalid_structured_mode_fails_at_config_load(tmp_path, default_config_path):
    path = _write_config(
        tmp_path, default_config_path, "llm:\n  provider: mock\n  structured_mode: telepathy\n"
    )
    with pytest.raises(ConfigError, match="llm.structured_mode must be one of"):
        load_config(path)


def test_openai_compatible_without_base_url_fails_at_config_load(tmp_path, default_config_path):
    path = _write_config(
        tmp_path, default_config_path, "llm:\n  provider: openai_compatible\n  model: x\n"
    )
    with pytest.raises(ConfigError, match="llm.base_url is required"):
        load_config(path)


def test_an_out_of_range_jitter_fails_at_config_load(tmp_path, default_config_path):
    path = _write_config(
        tmp_path, default_config_path, "llm:\n  provider: mock\n  retry:\n    jitter: 4.0\n"
    )
    with pytest.raises(ConfigError, match="jitter must be in"):
        load_config(path)


def test_the_shipped_config_documents_both_example_providers(default_config_path):
    """The Groq and Ollama blocks are part of the setup instructions."""
    text = default_config_path.read_text(encoding="utf-8")
    assert "https://api.groq.com/openai/v1" in text
    assert "http://localhost:11434/v1" in text
    assert "GROQ_API_KEY" in text
