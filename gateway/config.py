"""Settings from the environment (secrets, URLs) and gateway.yaml (models, policy)."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    admin_key: str
    database_url: str
    redis_url: str
    # Comma-separated nodes for the exact cache. Keys are spread by consistent hashing.
    redis_cache_urls: str = ""
    qdrant_url: str = ":memory:"
    config_path: str = "gateway.yaml"
    alert_webhook_url: str | None = None
    otel_exporter_otlp_endpoint: str | None = None

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None

    def secret(self, env_name: str) -> str | None:
        return getattr(self, env_name.lower(), None) or os.environ.get(env_name)


class ProviderConfig(BaseModel):
    type: Literal["openai", "anthropic", "demo"]
    base_url: str = ""
    api_key_env: str | None = None
    enabled: bool = True
    max_tokens_field: str = "max_tokens"


class ModelConfig(BaseModel):
    name: str = ""
    provider: str
    tier: Literal["cheap", "strong"]
    input: float
    output: float
    drop_params: list[str] = []

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input + completion_tokens * self.output) / 1_000_000


class RoutingConfig(BaseModel):
    strong_threshold: float = 0.5
    request_timeout_s: float = 120
    first_token_timeout_s: float = 30
    max_attempts: int = 3
    hedge_after_ms: int = 1500


class BreakerConfig(BaseModel):
    failures: int = 5
    window_s: float = 30
    cooldown_s: float = 20


class CacheConfig(BaseModel):
    exact_ttl_s: int = 86400
    semantic_ttl_s: int = 3600
    semantic_threshold: float = 0.88
    embedding_model: str = "BAAI/bge-small-en-v1.5"


class GatewayConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    routing: RoutingConfig = RoutingConfig()
    circuit_breaker: BreakerConfig = BreakerConfig()
    cache: CacheConfig = CacheConfig()


def load_config(settings: Settings) -> GatewayConfig:
    """Read gateway.yaml and keep only providers that can be used right now."""
    config = GatewayConfig.model_validate(yaml.safe_load(Path(settings.config_path).read_text()))

    def usable(p: ProviderConfig) -> bool:
        return p.enabled and (p.api_key_env is None or bool(settings.secret(p.api_key_env)))

    usable_providers = {n: p for n, p in config.providers.items() if usable(p)}
    real = {n: p for n, p in usable_providers.items() if p.type != "demo"}
    config.providers = real or usable_providers
    config.models = {n: m for n, m in config.models.items() if m.provider in config.providers}
    for name, model in config.models.items():
        model.name = name
    if not config.models:
        raise RuntimeError("No usable models: check provider keys and gateway.yaml")
    return config
