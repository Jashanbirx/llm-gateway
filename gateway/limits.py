"""Rate limits and budgets. State lives in Redis so every gateway pod shares it."""

import time
from datetime import datetime, timezone

from redis.asyncio import Redis

# Token bucket. Runs atomically inside Redis and uses Redis's clock, so pods cannot race
# each other or disagree about the time.
TOKEN_BUCKET = """
local capacity, rate = tonumber(ARGV[1]), tonumber(ARGV[2])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1e6
local b = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(b[1]) or capacity
local ts = tonumber(b[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = tokens >= 1
if allowed then tokens = tokens - 1 end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 1)
local wait = 0
if not allowed then wait = (1 - tokens) / rate end
return {allowed and 1 or 0, math.floor(tokens), tostring(wait)}
"""

# Hold the estimated cost before calling a provider, so parallel requests cannot all pass the
# same check and overspend together. Holds expire, so a crashed pod does not leak budget.
# Returns 1 = held, 0 = over budget, -1 = spend counter missing (caller must seed it).
RESERVE = """
local spent = redis.call('GET', KEYS[1])
if not spent then return -1 end
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', ARGV[1])
local held = 0
for _, m in ipairs(redis.call('ZRANGE', KEYS[2], 0, -1)) do
  held = held + tonumber(string.match(m, '|(.+)$'))
end
if tonumber(spent) + held + tonumber(ARGV[4]) > tonumber(ARGV[5]) then return 0 end
redis.call('ZADD', KEYS[2], ARGV[2], ARGV[3] .. '|' .. ARGV[4])
redis.call('EXPIRE', KEYS[2], 3600)
return 1
"""

HOLD_SECONDS = 600
ALERT_THRESHOLDS = (80, 100)


def current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class Limits:
    def __init__(self, redis: Redis, db):
        self.redis, self.db = redis, db
        self._bucket = redis.register_script(TOKEN_BUCKET)
        self._reserve = redis.register_script(RESERVE)

    async def take(self, key_id: int, rpm: int) -> tuple[bool, int, float]:
        """Returns (allowed, remaining, seconds until the next token)."""
        allowed, remaining, wait = await self._bucket(keys=[f"rl:{key_id}"], args=[rpm, rpm / 60])
        return bool(allowed), int(remaining), float(wait)

    async def reserve(self, team_id: int, request_id: str, estimate: float, budget: float) -> bool:
        month = current_month()
        keys = [f"spend:{{{team_id}}}:{month}", f"holds:{{{team_id}}}"]
        now = time.time()
        args = [now, now + HOLD_SECONDS, request_id, f"{estimate:.10f}", budget]
        result = await self._reserve(keys=keys, args=args)
        if result == -1:
            await self._seed(team_id, month)
            result = await self._reserve(keys=keys, args=args)
        return result == 1

    async def settle(self, team_id: int, request_id: str, estimate: float, actual: float) -> float:
        """Swap the hold for the real cost. Returns the team's spend this month."""
        async with self.redis.pipeline(transaction=True) as p:
            p.zrem(f"holds:{{{team_id}}}", f"{request_id}|{estimate:.10f}")
            p.incrbyfloat(f"spend:{{{team_id}}}:{current_month()}", actual)
            _, spent = await p.execute()
        return float(spent)

    async def _seed(self, team_id: int, month: str) -> None:
        """Rebuild the counter from Postgres, e.g. after Redis lost its data."""
        spent = await self.db.fetchval(
            "SELECT coalesce(sum(cost_usd), 0) FROM usage_logs "
            "WHERE team_id = $1 AND to_char(ts AT TIME ZONE 'UTC', 'YYYY-MM') = $2",
            team_id, month,
        )
        await self.redis.set(f"spend:{{{team_id}}}:{month}", spent, nx=True, ex=40 * 86400)
