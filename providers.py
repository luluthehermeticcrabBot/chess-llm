"""
Provider endpoints: which server a `prefix/model` string is sent to, and how.

Built-in providers are listed in BUILTIN_PROVIDERS. Users add or override
providers in the `providers:` section of models.yaml:

    providers:
      gpu-box:
        base_url: http://gpu-box:8000/v1
        protocol: openai-chat        # openai-chat | openai-responses | anthropic | ollama
        api_key_env: GPU_BOX_KEY     # optional; omitted = no key needed
        headers:                     # optional; ${VAR} is expanded from the environment
          X-Title: chess-llm

and then play `gpu-box/<model-name>`.

Each protocol maps to a litellm route, so the move loop (chat messages,
tool calls, retries) is the same for every provider:

    openai-chat       → openai/<model>            POST {base_url}/chat/completions
    openai-responses  → openai/responses/<model>  POST {base_url}/responses
    anthropic         → anthropic/<model>         POST {base_url}/v1/messages
    ollama            → ollama_chat/<model>       POST {base_url}/api/chat
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

# Protocols users may configure → litellm model prefix.
PROTOCOLS: dict[str, str] = {
    "openai-chat": "openai/",
    "openai-responses": "openai/responses/",
    "anthropic": "anthropic/",
    "ollama": "ollama_chat/",
}
# Built-in only: litellm's native OpenRouter handler (keeps the prefix).
_INTERNAL_PROTOCOLS: dict[str, str] = {"openrouter": "openrouter/"}

# Sent when a provider needs no key: several local servers reject an empty one.
NO_KEY = "not-needed"

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    protocol: str = "openai-chat"
    api_key_env: str | None = None
    headers: dict[str, str] = field(default_factory=dict)

    def litellm_model(self, model_name: str) -> str:
        prefix = PROTOCOLS.get(self.protocol) or _INTERNAL_PROTOCOLS[self.protocol]
        return prefix + model_name

    def api_key(self) -> str | None:
        """The key from api_key_env, or NO_KEY when the provider needs none.
        None means a key is expected but unset (litellm then reports it)."""
        if self.api_key_env is None:
            return NO_KEY
        return os.environ.get(self.api_key_env) or None

    def resolved_headers(self) -> dict[str, str]:
        return {k: os.path.expandvars(str(v)) for k, v in self.headers.items()}


class ResolvedModel(NamedTuple):
    model: str              # what litellm.completion receives
    api_base: str | None    # None = litellm's default for that model
    api_key: str | None
    headers: dict[str, str]


BUILTIN_PROVIDERS: dict[str, Provider] = {p.name: p for p in [
    Provider("openai", "https://api.openai.com/v1", api_key_env="OPENAI_API_KEY"),
    Provider("openrouter", "https://openrouter.ai/api/v1", "openrouter",
             api_key_env="OPENROUTER_API_KEY"),
    Provider("requesty", "https://router.requesty.ai/v1",
             api_key_env="REQUESTY_API_KEY"),
    Provider("opencode-go", "https://opencode.ai/zen/go/v1",
             api_key_env="OPENCODE_GO_API_KEY"),
    Provider("opencode-zen", "https://opencode.ai/zen/v1",
             api_key_env="OPENCODE_ZEN_API_KEY"),
    # llama-server: `llama-server -m model.gguf --port 8080`.
    Provider("llama-cpp", "http://localhost:8080/v1"),
    # Ollama through its OpenAI-compatible /v1 endpoint. litellm's native
    # ollama handler has had tool-calling bugs (BerriAI/litellm#13823); a
    # custom provider with `protocol: ollama` uses /api/chat if wanted.
    Provider("ollama", "http://localhost:11434/v1"),
    Provider("docker", "http://localhost:12434/engines/v1"),  # Docker Model Runner
    # Big Pickle proxy (`cd bigpickle-proxy && python proxy.py --port 8000`).
    # It strips reasoning_effort, so --reasoning has no effect through it.
    Provider("bigpickle", "http://localhost:8000/v1"),
]}


def parse_providers(section: Any) -> dict[str, Provider]:
    """Validate the models.yaml `providers:` section. Raises ValueError."""
    if not section:
        return {}
    if not isinstance(section, dict):
        raise ValueError("models.yaml: 'providers' must be a mapping of name → settings")
    known = {"base_url", "protocol", "api_key_env", "headers"}
    out: dict[str, Provider] = {}
    for name, cfg in section.items():
        where = f"models.yaml: provider '{name}'"
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ValueError(f"{where}: name may only use letters, digits, '.', '_' and '-'")
        if not isinstance(cfg, dict):
            raise ValueError(f"{where}: settings must be a mapping")
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"{where}: unknown setting(s) {', '.join(sorted(unknown))}; "
                             f"allowed: {', '.join(sorted(known))}")
        base_url = cfg.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(f"{where}: 'base_url' is required")
        protocol = cfg.get("protocol", "openai-chat")
        if protocol not in PROTOCOLS:
            raise ValueError(f"{where}: protocol '{protocol}' is not one of "
                             f"{', '.join(PROTOCOLS)}")
        key_env = cfg.get("api_key_env")
        if key_env is not None and (not isinstance(key_env, str) or not key_env):
            raise ValueError(f"{where}: 'api_key_env' must be an environment variable name")
        headers = cfg.get("headers") or {}
        if not isinstance(headers, dict):
            raise ValueError(f"{where}: 'headers' must be a mapping")
        out[name] = Provider(name, base_url.strip().rstrip("/"), protocol, key_env,
                             {str(k): str(v) for k, v in headers.items()})
    return out


def all_providers() -> dict[str, Provider]:
    """Built-in providers, overridden or extended by models.yaml."""
    from model_config import ModelConfig
    return {**BUILTIN_PROVIDERS, **ModelConfig.load().get_providers()}


def resolve_provider(model: str) -> ResolvedModel:
    """Map 'prefix/model-name' to the litellm call for its provider.
    Unknown prefixes (anthropic/, groq/, …) go to litellm unchanged."""
    prefix, sep, model_name = model.partition("/")
    provider = all_providers().get(prefix) if sep else None
    if provider is None:
        return ResolvedModel(model, None, None, {})
    return ResolvedModel(provider.litellm_model(model_name), provider.base_url,
                         provider.api_key(), provider.resolved_headers())
