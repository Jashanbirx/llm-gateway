"""Reads gateway configuration from Postgres with a short in-process cache.

A change (a revoked key, a new budget) reaches every pod within CACHE_SECONDS.
"""

import hashlib
import json
import random
import time
from dataclasses import dataclass

CACHE_SECONDS = 5


@dataclass(frozen=True)
class Caller:
    key_id: int
    key_name: str
    rpm: int
    team_id: int
    team_name: str
    monthly_budget: float
    mask_pii: bool
    injection: str
    output_guard: bool
    blocked_terms: list[str]


@dataclass(frozen=True)
class PromptVersion:
    version: int
    template: str
    model: str | None
    weight: int


def hash_key(key: str) -> str:
    # Keys are 256 random bits, so a fast hash is enough; slow password hashes are for
    # low-entropy secrets.
    return hashlib.sha256(key.encode()).hexdigest()


class Store:
    def __init__(self, db):
        self.db = db
        self._cache: dict[tuple, tuple[float, object]] = {}

    async def _cached(self, key: tuple, load):
        hit = self._cache.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        value = await load()
        if value:  # misses are not cached, so bad keys cannot fill memory
            self._cache[key] = (time.monotonic() + CACHE_SECONDS, value)
        return value

    async def caller(self, api_key: str) -> Caller | None:
        digest = hash_key(api_key)

        async def load():
            r = await self.db.fetchrow(
                "SELECT k.id key_id, k.name key_name, k.rpm, t.id team_id, t.name team_name, "
                "t.monthly_budget::float8 monthly_budget, t.mask_pii, t.injection, t.output_guard, t.blocked_terms "
                "FROM api_keys k JOIN teams t ON t.id = k.team_id WHERE k.key_hash = $1 AND k.revoked_at IS NULL", digest)
            return Caller(**dict(r)) if r else None

        return await self._cached(("key", digest), load)

    async def prompt(self, name: str, sticky: str | None) -> PromptVersion | None:
        """Pick a version by weight. The same `user` always gets the same version."""
        async def load():
            rows = await self.db.fetch(
                "SELECT version, template, model, weight FROM prompts WHERE name = $1 AND weight > 0 ORDER BY version", name)
            return [PromptVersion(**dict(r)) for r in rows]

        versions = await self._cached(("prompt", name), load)
        if not versions:
            return None
        if sticky:
            point = int(hashlib.sha256(f"{name}:{sticky}".encode()).hexdigest()[:8], 16) / 2**32
        else:
            point = random.random()
        point *= sum(v.weight for v in versions)
        for v in versions:
            point -= v.weight
            if point < 0:
                return v
        return versions[-1]

    def clear(self) -> None:
        self._cache.clear()

    async def audit(self, actor: str, action: str, detail: dict) -> None:
        await self.db.execute("INSERT INTO audit_log (actor, action, detail) VALUES ($1, $2, $3)",
                              actor, action, json.dumps(detail))
