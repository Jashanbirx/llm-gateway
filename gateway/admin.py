"""Admin API behind the dashboard: teams, keys, budgets, prompts, stats and the audit log."""

import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal

import asyncpg
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from .config import GatewayConfig
from .errors import GatewayError
from .limits import current_month
from .router import AUTO
from .store import hash_key


async def require_admin(request: Request) -> None:
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(given.encode(), request.app.state.settings.admin_key.encode()):
        raise GatewayError(401, "invalid_admin_key", "Admin key required")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class TeamIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    monthly_budget: float = Field(gt=0, lt=10_000_000)


class TeamPatch(BaseModel):
    monthly_budget: float | None = Field(None, gt=0, lt=10_000_000)
    mask_pii: bool | None = None
    injection: Literal["block", "flag", "off"] | None = None
    output_guard: bool | None = None
    blocked_terms: list[str] | None = None


class KeyIn(BaseModel):
    team_id: int
    name: str = Field(min_length=1, max_length=80)
    rpm: int = Field(60, gt=0, le=1_000_000)


class PromptIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    template: str = Field(min_length=1)
    model: str | None = None
    weight: int = Field(100, ge=0, le=1000)


class Weight(BaseModel):
    weight: int = Field(ge=0, le=1000)


class Outage(BaseModel):
    down: bool


def rows(records) -> list[dict]:
    return [dict(r) for r in records]


async def changed(request: Request, action: str, detail: dict) -> None:
    request.app.state.store.clear()
    await request.app.state.store.audit("admin", action, detail)


@router.get("/teams")
async def list_teams(request: Request):
    return rows(await request.app.state.db.fetch(
        "SELECT t.id, t.name, t.monthly_budget::float8 monthly_budget, t.mask_pii, t.injection, t.output_guard, t.blocked_terms, "
        "coalesce(sum(u.cost_usd), 0) spent FROM teams t LEFT JOIN usage_logs u ON u.team_id = t.id "
        "AND to_char(u.ts AT TIME ZONE 'UTC', 'YYYY-MM') = $1 GROUP BY t.id ORDER BY t.name", current_month()))


@router.post("/teams", status_code=201)
async def create_team(body: TeamIn, request: Request):
    try:
        team_id = await request.app.state.db.fetchval(
            "INSERT INTO teams (name, monthly_budget) VALUES ($1, $2::float8::numeric) RETURNING id", body.name, body.monthly_budget)
    except asyncpg.UniqueViolationError:
        raise GatewayError(409, "team_exists", f"A team named '{body.name}' already exists") from None
    await changed(request, "team.create", {"id": team_id, **body.model_dump()})
    return {"id": team_id}


@router.patch("/teams/{team_id}")
async def update_team(team_id: int, body: TeamPatch, request: Request):
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise GatewayError(400, "no_changes", "Nothing to update")
    casts = {"monthly_budget": "::float8::numeric"}
    # Column names come from TeamPatch's own fields, never from the request.
    sets = ", ".join(f"{column} = ${i}{casts.get(column, '')}" for i, column in enumerate(changes, 2))
    if await request.app.state.db.execute(f"UPDATE teams SET {sets} WHERE id = $1", team_id, *changes.values()) == "UPDATE 0":
        raise GatewayError(404, "not_found", "No such team")
    await changed(request, "team.update", {"id": team_id, **changes})
    return {"ok": True}


@router.get("/keys")
async def list_keys(request: Request):
    return rows(await request.app.state.db.fetch(
        "SELECT k.id, k.name, k.key_prefix, k.rpm, k.revoked_at, k.created_at, t.name team FROM api_keys k "
        "JOIN teams t ON t.id = k.team_id ORDER BY k.revoked_at IS NOT NULL, k.id"))


@router.post("/keys", status_code=201)
async def create_key(body: KeyIn, request: Request):
    key = "gw-" + secrets.token_urlsafe(32)
    try:
        key_id = await request.app.state.db.fetchval(
            "INSERT INTO api_keys (team_id, name, key_hash, key_prefix, rpm) VALUES ($1, $2, $3, $4, $5) RETURNING id",
            body.team_id, body.name, hash_key(key), key[:9], body.rpm)
    except asyncpg.ForeignKeyViolationError:
        raise GatewayError(404, "not_found", "No such team") from None
    await changed(request, "key.create", {"id": key_id, **body.model_dump()})
    return {"id": key_id, "key": key}


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: int, request: Request):
    result = await request.app.state.db.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL", key_id)
    if result == "UPDATE 0":
        raise GatewayError(404, "not_found", "No such active key")
    await changed(request, "key.revoke", {"id": key_id})
    return {"ok": True}


@router.get("/prompts")
async def list_prompts(request: Request):
    return rows(await request.app.state.db.fetch(
        "SELECT p.name, p.version, p.template, p.model, p.weight, count(u.request_id) requests, "
        "coalesce(avg(u.cost_usd), 0) avg_cost, coalesce(avg(u.latency_ms), 0) avg_latency_ms, "
        "coalesce(avg((u.status >= 400)::int), 0)::float8 error_rate "
        "FROM prompts p LEFT JOIN usage_logs u ON u.prompt_name = p.name AND u.prompt_version = p.version "
        "GROUP BY p.name, p.version ORDER BY p.name, p.version DESC"))


@router.post("/prompts", status_code=201)
async def create_prompt(body: PromptIn, request: Request):
    config: GatewayConfig = request.app.state.gateway.config
    if body.model and body.model != AUTO and body.model not in config.models:
        raise GatewayError(400, "model_not_found", f"Unknown model '{body.model}'")
    try:
        version = await request.app.state.db.fetchval(
            "INSERT INTO prompts (name, version, template, model, weight) "
            "SELECT $1, coalesce(max(version), 0) + 1, $2, $3, $4 FROM prompts WHERE name = $1 RETURNING version",
            body.name, body.template, body.model, body.weight)
    except asyncpg.UniqueViolationError:
        raise GatewayError(409, "conflict", "Another version was saved at the same time. Try again.") from None
    await changed(request, "prompt.create", {"name": body.name, "version": version, "weight": body.weight})
    return {"name": body.name, "version": version}


@router.patch("/prompts/{name}/{version}")
async def set_weight(name: str, version: int, body: Weight, request: Request):
    result = await request.app.state.db.execute(
        "UPDATE prompts SET weight = $3 WHERE name = $1 AND version = $2", name, version, body.weight)
    if result == "UPDATE 0":
        raise GatewayError(404, "not_found", "No such prompt version")
    await changed(request, "prompt.weight", {"name": name, "version": version, "weight": body.weight})
    return {"ok": True}


@router.get("/providers")
async def providers(request: Request):
    gateway, redis = request.app.state.gateway, request.app.state.redis
    return [{
        "name": name, "circuit": gateway.breakers[name].state, "demo": config.type == "demo",
        "down": config.type == "demo" and bool(await redis.exists(f"outage:{name}")),
        "models": [m.name for m in gateway.config.models.values() if m.provider == name],
    } for name, config in gateway.config.providers.items()]


@router.post("/providers/{name}/outage")
async def simulate_outage(name: str, body: Outage, request: Request):
    config = request.app.state.gateway.config.providers.get(name)
    if config is None or config.type != "demo":
        raise GatewayError(400, "not_a_demo_provider", "Outages can only be simulated on demo providers")
    redis = request.app.state.redis
    await (redis.set(f"outage:{name}", 1, ex=3600) if body.down else redis.delete(f"outage:{name}"))
    await changed(request, "provider.outage", {"name": name, "down": body.down})
    return {"ok": True}


@router.get("/stats")
async def stats(request: Request, hours: int = Query(24, ge=1, le=24 * 90)):
    db = request.app.state.db
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    bucket = 300 if hours <= 6 else 3600 if hours <= 48 else 86400
    totals = await db.fetchrow(
        "SELECT count(*) requests, coalesce(sum(cost_usd), 0) cost, coalesce(sum(baseline_usd), 0) baseline, "
        "coalesce(sum(prompt_tokens + completion_tokens) FILTER (WHERE cache NOT IN ('exact','semantic')), 0)::bigint tokens, "
        "count(*) FILTER (WHERE cache = 'exact') exact_hits, count(*) FILTER (WHERE cache = 'semantic') semantic_hits, "
        "count(*) FILTER (WHERE cache <> 'off') cache_lookups, count(*) FILTER (WHERE status >= 500) errors, "
        "count(*) FILTER (WHERE status = 429) limited, count(*) FILTER (WHERE injection) injections, "
        "coalesce(sum(pii_masked), 0)::bigint pii_masked, count(*) FILTER (WHERE attempts > 1 AND NOT hedged AND status < 400) fallbacks, "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE status < 400) p50, "
        "percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE status < 400) p95, "
        "percentile_cont(0.99) WITHIN GROUP (ORDER BY overhead_ms) FILTER (WHERE status < 400) overhead_p99 "
        "FROM usage_logs WHERE ts >= $1", since)
    series = await db.fetch(
        "SELECT to_timestamp(floor(extract(epoch FROM ts) / $2::int) * $2::int) t, count(*) requests, sum(cost_usd) cost, "
        "sum(baseline_usd) baseline FROM usage_logs WHERE ts >= $1 GROUP BY 1 ORDER BY 1", since, bucket)
    by_key = await db.fetch(
        "SELECT k.name key, t.name team, count(*) requests, sum(u.cost_usd) cost, sum(u.baseline_usd) baseline, "
        "avg((u.cache IN ('exact','semantic'))::int)::float8 hit_rate FROM usage_logs u JOIN api_keys k ON k.id = u.key_id "
        "JOIN teams t ON t.id = u.team_id WHERE u.ts >= $1 GROUP BY k.id, t.id ORDER BY cost DESC, requests DESC LIMIT 20", since)
    by_model = await db.fetch(
        "SELECT model, provider, count(*) requests, sum(cost_usd) cost, avg(latency_ms) latency_ms FROM usage_logs "
        "WHERE ts >= $1 AND provider IS NOT NULL GROUP BY 1, 2 ORDER BY cost DESC", since)
    return {"bucket_s": bucket, "since": since, "totals": dict(totals), "series": rows(series),
            "by_key": rows(by_key), "by_model": rows(by_model), "baseline_model": request.app.state.gateway.router.baseline.name,
            "dropped_logs": request.app.state.usage.dropped}


@router.get("/logs")
async def logs(request: Request, limit: int = Query(100, ge=1, le=500)):
    return rows(await request.app.state.db.fetch(
        "SELECT u.*, k.name key, t.name team FROM usage_logs u JOIN api_keys k ON k.id = u.key_id "
        "JOIN teams t ON t.id = u.team_id ORDER BY u.ts DESC LIMIT $1", limit))


@router.get("/audit")
async def audit(request: Request, limit: int = Query(100, ge=1, le=500)):
    records = await request.app.state.db.fetch("SELECT ts, actor, action, detail FROM audit_log ORDER BY id DESC LIMIT $1", limit)
    return [{**dict(r), "detail": json.loads(r["detail"])} for r in records]


@router.get("/alerts")
async def alerts(request: Request):
    return rows(await request.app.state.db.fetch(
        "SELECT a.ts, a.month, a.threshold, a.spent, t.name team, t.monthly_budget::float8 monthly_budget "
        "FROM alerts a JOIN teams t ON t.id = a.team_id ORDER BY a.id DESC LIMIT 50"))
