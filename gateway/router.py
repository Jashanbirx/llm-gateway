"""Chooses which models may answer a request, in the order to try them."""

import re

from .config import GatewayConfig, ModelConfig
from .errors import GatewayError
from .messages import text_of

AUTO = "auto"

_HARD = re.compile(
    r"\b(prove|derive|analy[sz]e|debug|refactor|optimi[sz]e|architect\w*|design|implement|compare|evaluate|"
    r"trade-?offs?|step[- ]by[- ]step|algorithm|complexity|strategy|root cause|legal|diagnos\w+|why does)\b", re.I)
_EASY = re.compile(
    r"^\s*(hi|hello|hey|thanks|translate|summari[sz]e|classify|extract|rewrite|fix (the )?(grammar|spelling)|"
    r"what is|what's|who is|when (is|was|did)|where is|define|list)\b", re.I)
_CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bSELECT\b.+\bFROM\b|Traceback|\w+\(\) ?\{|=>", re.S)
_MATH = re.compile(r"[∫∑√≤≥]|\\frac|\b(integral|derivative|theorem|equation|probability)\b", re.I)


def difficulty(messages: list[dict], has_tools: bool) -> float:
    """0 = trivial, 1 = hard. Rules rather than an LLM call, so routing is free and takes
    microseconds. The cost is accuracy: measure it on your own traffic before trusting it."""
    prompt = next((text_of(m) for m in reversed(messages) if m.get("role") == "user"), "")
    score = min(len(prompt) / 4000, 0.5)
    score += min(0.3 * len(set(m.lower() for m in _HARD.findall(prompt))), 0.6)
    score += 0.35 if _CODE.search(prompt) else 0
    score += 0.3 if _MATH.search(prompt) else 0
    score += 0.15 if has_tools else 0
    score += 0.1 if prompt.count("?") > 2 else 0
    score -= 0.25 if _EASY.search(prompt) else 0
    return max(0.0, min(1.0, score))


class Router:
    def __init__(self, config: GatewayConfig):
        self.config = config
        self.by_cost = sorted(config.models.values(), key=lambda m: m.input + m.output)

    @property
    def baseline(self) -> ModelConfig:
        """What you would pay without a gateway: the cheapest strong model for everything."""
        return next((m for m in self.by_cost if m.tier == "strong"), self.by_cost[-1])

    def candidates(self, requested: str, messages: list[dict], has_tools: bool) -> list[ModelConfig]:
        """First choice, then fallbacks, preferring a provider that has not been tried yet."""
        if requested == AUTO:
            strong = difficulty(messages, has_tools) >= self.config.routing.strong_threshold
            tier = "strong" if strong else "cheap"
            pool = [m for m in self.by_cost if m.tier == tier]
            # A cheap-tier outage may spill to strong models; hard prompts never drop to cheap ones.
            if tier == "cheap" or not pool:
                pool += [m for m in self.by_cost if m not in pool]
            first = pool[0]
        else:
            first = self.config.models.get(requested)
            if first is None:
                names = ", ".join([AUTO, *self.config.models])
                raise GatewayError(404, "model_not_found", f"Unknown model '{requested}'. Available: {names}")
            pool = [m for m in self.by_cost if m.tier == first.tier]
        rest = [m for m in pool if m is not first]
        seen, other, same = {first.provider}, [], []
        for m in rest:
            (same if m.provider in seen else other).append(m)
            seen.add(m.provider)
        return [first, *other, *same]
