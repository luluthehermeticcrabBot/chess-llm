"""Test provider resolution: providers.py, models.yaml `providers:` parsing,
and the chess_llm._resolve_provider alias."""

import os
import sys

import pytest

# Add parent directory to path to import chess_llm / providers / model_config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess_llm
import providers
from model_config import ModelConfig
from providers import (
    BUILTIN_PROVIDERS,
    NO_KEY,
    ResolvedModel,
    parse_providers,
    resolve_provider,
)


@pytest.fixture(autouse=True)
def _isolated_model_config(monkeypatch):
    """Never read the real models.yaml: every test starts with no user providers."""
    monkeypatch.setattr(ModelConfig, "_instance", ModelConfig({}))


def _with_user_providers(monkeypatch, section):
    """Install a ModelConfig whose providers: section is `section`.
    monkeypatch restores the previous _instance afterwards."""
    monkeypatch.setattr(ModelConfig, "_instance", ModelConfig({"providers": section}))


# ── Built-in providers ─────────────────────────────────────────────────────────

BUILTIN_CASES = [
    # name, base_url, api_key_env, sample model string, expected litellm model
    ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY",
     "openai/gpt-4o", "openai/gpt-4o"),
    ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
     "openrouter/anthropic/claude-sonnet-4", "openrouter/anthropic/claude-sonnet-4"),
    ("requesty", "https://router.requesty.ai/v1", "REQUESTY_API_KEY",
     "requesty/some-model", "openai/some-model"),
    ("opencode-go", "https://opencode.ai/zen/go/v1", "OPENCODE_GO_API_KEY",
     "opencode-go/deepseek-v4-pro", "openai/deepseek-v4-pro"),
    ("opencode-zen", "https://opencode.ai/zen/v1", "OPENCODE_ZEN_API_KEY",
     "opencode-zen/deepseek-v4-pro", "openai/deepseek-v4-pro"),
    ("llama-cpp", "http://localhost:8080/v1", None,
     "llama-cpp/model", "openai/model"),
    ("ollama", "http://localhost:11434/v1", None,
     "ollama/llama3", "openai/llama3"),
    ("docker", "http://localhost:12434/engines/v1", None,
     "docker/ai/ministral3:3B-Q4_K_M", "openai/ai/ministral3:3B-Q4_K_M"),
    ("bigpickle", "http://localhost:8000/v1", None,
     "bigpickle/big-pickle", "openai/big-pickle"),
]


class TestBuiltinProviders:
    def test_all_builtins_exist(self):
        expected = [case[0] for case in BUILTIN_CASES]
        for name in expected:
            assert name in BUILTIN_PROVIDERS, f"Missing built-in provider: {name}"
        assert set(BUILTIN_PROVIDERS) == set(expected)

    @pytest.mark.parametrize("name,base_url,key_env,_model,_litellm", BUILTIN_CASES)
    def test_builtin_definition(self, name, base_url, key_env, _model, _litellm):
        p = BUILTIN_PROVIDERS[name]
        assert p.base_url == base_url
        assert p.api_key_env == key_env

    @pytest.mark.parametrize("name,base_url,key_env,model_str,litellm_model", BUILTIN_CASES)
    def test_builtin_resolution_maps_model(self, monkeypatch, name, base_url, key_env,
                                           model_str, litellm_model):
        if key_env:
            monkeypatch.delenv(key_env, raising=False)
        resolved = resolve_provider(model_str)
        assert resolved.model == litellm_model
        assert resolved.api_base == base_url

    @pytest.mark.parametrize("name,base_url,key_env,model_str,litellm_model",
                             [c for c in BUILTIN_CASES if c[2] is not None])
    def test_keyed_builtin_key_unset_is_none(self, monkeypatch, name, base_url, key_env,
                                             model_str, litellm_model):
        monkeypatch.delenv(key_env, raising=False)
        assert resolve_provider(model_str).api_key is None

    @pytest.mark.parametrize("name,base_url,key_env,model_str,litellm_model",
                             [c for c in BUILTIN_CASES if c[2] is not None])
    def test_keyed_builtin_key_from_env(self, monkeypatch, name, base_url, key_env,
                                        model_str, litellm_model):
        monkeypatch.setenv(key_env, "test-key-123")
        assert resolve_provider(model_str).api_key == "test-key-123"

    @pytest.mark.parametrize("name,base_url,key_env,model_str,litellm_model",
                             [c for c in BUILTIN_CASES if c[2] is None])
    def test_keyless_builtin_sends_not_needed(self, monkeypatch, name, base_url, key_env,
                                              model_str, litellm_model):
        monkeypatch.setenv("SOME_UNRELATED_KEY", "ignored")
        assert resolve_provider(model_str).api_key == NO_KEY == "not-needed"

    def test_builtin_resolution_has_no_headers(self):
        assert resolve_provider("ollama/llama3").headers == {}

    def test_resolved_model_has_four_fields(self):
        assert ResolvedModel._fields == ("model", "api_base", "api_key", "headers")

    def test_chess_llm_alias(self):
        assert chess_llm._resolve_provider is providers.resolve_provider


# ── Unknown prefixes pass through ──────────────────────────────────────────────

class TestPassthrough:
    @pytest.mark.parametrize("model_str", [
        "anthropic/claude-x",
        "anthropic/claude-sonnet-4",
        "groq/llama-3.3-70b",
        "gpt-4",
    ])
    def test_unknown_prefix_passthrough(self, model_str):
        resolved = resolve_provider(model_str)
        assert resolved == ResolvedModel(model_str, None, None, {})


# ── Protocol mapping for user providers ────────────────────────────────────────

class TestProtocolMapping:
    @pytest.mark.parametrize("protocol,expected", [
        ("openai-chat", "openai/m"),
        ("openai-responses", "openai/responses/m"),
        ("anthropic", "anthropic/m"),
        ("ollama", "ollama_chat/m"),
    ])
    def test_protocol_maps_to_litellm_route(self, monkeypatch, protocol, expected):
        _with_user_providers(monkeypatch, {
            "up": {"base_url": "http://gpu-box:9000/v1", "protocol": protocol},
        })
        resolved = resolve_provider("up/m")
        assert resolved.model == expected
        assert resolved.api_base == "http://gpu-box:9000/v1"

    def test_default_protocol_is_openai_chat(self):
        provs = parse_providers({"p": {"base_url": "http://x/v1"}})
        assert provs["p"].protocol == "openai-chat"

    def test_default_protocol_resolves_to_openai_chat(self, monkeypatch):
        _with_user_providers(monkeypatch, {"p": {"base_url": "http://x/v1"}})
        assert resolve_provider("p/m").model == "openai/m"

    def test_base_url_trailing_slash_stripped(self):
        provs = parse_providers({"p": {"base_url": "http://x:8000/v1/"}})
        assert provs["p"].base_url == "http://x:8000/v1"

    def test_base_url_trailing_slash_stripped_in_resolution(self, monkeypatch):
        _with_user_providers(monkeypatch, {"p": {"base_url": "http://x:8000/v1///"}})
        assert resolve_provider("p/m").api_base == "http://x:8000/v1"


# ── Headers and keys ───────────────────────────────────────────────────────────

class TestHeadersAndKeys:
    def test_header_env_expansion(self, monkeypatch):
        monkeypatch.setenv("CHESS_TEST_TOKEN", "abc123")
        _with_user_providers(monkeypatch, {"p": {
            "base_url": "http://x/v1",
            "headers": {"Authorization": "Bearer ${CHESS_TEST_TOKEN}", "X-Title": "chess-llm"},
        }})
        assert resolve_provider("p/m").headers == {
            "Authorization": "Bearer abc123",
            "X-Title": "chess-llm",
        }

    def test_user_provider_key_from_env(self, monkeypatch):
        monkeypatch.setenv("CHESS_TEST_KEY", "k-1")
        _with_user_providers(monkeypatch, {"p": {
            "base_url": "http://x/v1", "api_key_env": "CHESS_TEST_KEY",
        }})
        assert resolve_provider("p/m").api_key == "k-1"

    def test_user_provider_key_unset_is_none(self, monkeypatch):
        monkeypatch.delenv("CHESS_TEST_KEY", raising=False)
        _with_user_providers(monkeypatch, {"p": {
            "base_url": "http://x/v1", "api_key_env": "CHESS_TEST_KEY",
        }})
        assert resolve_provider("p/m").api_key is None


# ── User providers: override and extend built-ins ──────────────────────────────

class TestUserProviders:
    def test_user_provider_overrides_builtin(self, monkeypatch):
        _with_user_providers(monkeypatch, {"ollama": {"base_url": "http://gpu-box:11434/v1"}})
        resolved = resolve_provider("ollama/llama3")
        assert resolved.api_base == "http://gpu-box:11434/v1"
        assert resolved.model == "openai/llama3"
        assert resolved.api_key == NO_KEY

    def test_new_user_provider(self, monkeypatch):
        monkeypatch.setenv("GPU_BOX_KEY", "gpu-secret")
        _with_user_providers(monkeypatch, {"gpu-box": {
            "base_url": "http://gpu-box:8000/v1",
            "api_key_env": "GPU_BOX_KEY",
            "headers": {"X-Title": "chess-llm"},
        }})
        resolved = resolve_provider("gpu-box/some-model")
        assert resolved == ResolvedModel(
            "openai/some-model", "http://gpu-box:8000/v1", "gpu-secret",
            {"X-Title": "chess-llm"},
        )

    def test_user_provider_overrides_are_restored(self, monkeypatch):
        """After monkeypatch undoes the override, the built-in is back."""
        with monkeypatch.context() as m:
            _with_user_providers(m, {"ollama": {"base_url": "http://elsewhere:1/v1"}})
            assert resolve_provider("ollama/x").api_base == "http://elsewhere:1/v1"
        assert resolve_provider("ollama/x").api_base == "http://localhost:11434/v1"


# ── parse_providers validation ─────────────────────────────────────────────────

class TestParseProviders:
    def test_none_is_empty(self):
        assert parse_providers(None) == {}

    def test_empty_mapping_is_empty(self):
        assert parse_providers({}) == {}

    def test_non_mapping_section_rejected(self):
        with pytest.raises(ValueError, match="must be a mapping"):
            parse_providers(["http://x/v1"])

    def test_string_section_rejected(self):
        with pytest.raises(ValueError, match="must be a mapping"):
            parse_providers("http://x/v1")

    def test_bad_name_with_slash_rejected(self):
        with pytest.raises(ValueError, match="name may only use"):
            parse_providers({"my/prov": {"base_url": "http://x/v1"}})

    def test_missing_base_url_rejected(self):
        with pytest.raises(ValueError, match="'base_url' is required"):
            parse_providers({"p": {"protocol": "openai-chat"}})

    def test_unknown_protocol_rejected(self):
        with pytest.raises(ValueError, match="protocol 'gemini' is not one of"):
            parse_providers({"p": {"base_url": "http://x/v1", "protocol": "gemini"}})

    def test_unknown_key_rejected(self):
        with pytest.raises(ValueError, match="unknown setting\\(s\\) baseurl"):
            parse_providers({"p": {"base_url": "http://x/v1", "baseurl": "http://y"}})

    def test_headers_not_mapping_rejected(self):
        with pytest.raises(ValueError, match="'headers' must be a mapping"):
            parse_providers({"p": {"base_url": "http://x/v1", "headers": ["X-Title: a"]}})

    def test_empty_api_key_env_rejected(self):
        with pytest.raises(ValueError, match="'api_key_env' must be"):
            parse_providers({"p": {"base_url": "http://x/v1", "api_key_env": ""}})

    def test_settings_not_mapping_rejected(self):
        with pytest.raises(ValueError, match="settings must be a mapping"):
            parse_providers({"p": "http://x/v1"})

    def test_valid_provider_parsed(self):
        provs = parse_providers({"gpu-box.1_a": {
            "base_url": " http://gpu-box:8000/v1/ ",
            "protocol": "anthropic",
            "api_key_env": "GPU_BOX_KEY",
            "headers": {"X-N": 1},
        }})
        p = provs["gpu-box.1_a"]
        assert p.base_url == "http://gpu-box:8000/v1"
        assert p.protocol == "anthropic"
        assert p.api_key_env == "GPU_BOX_KEY"
        assert p.headers == {"X-N": "1"}
