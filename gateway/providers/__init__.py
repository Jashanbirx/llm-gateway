from ..config import GatewayConfig, Settings
from .anthropic import AnthropicProvider
from .base import Provider
from .demo import DemoProvider
from .openai import OpenAIProvider


def build_providers(config: GatewayConfig, settings: Settings, redis) -> dict[str, Provider]:
    out: dict[str, Provider] = {}
    for name, p in config.providers.items():
        key = settings.secret(p.api_key_env) if p.api_key_env else None
        if p.type == "demo":
            out[name] = DemoProvider(name, redis)
        elif p.type == "anthropic":
            out[name] = AnthropicProvider(name, p, key, config.routing.request_timeout_s)
        else:
            out[name] = OpenAIProvider(name, p, key, config.routing.request_timeout_s)
    return out
