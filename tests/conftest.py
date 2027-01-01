import httpx
import pytest

from gateway.app import create_app
from gateway.config import Settings
from scripts.local_services import LocalServices

ADMIN = {"Authorization": "Bearer test-admin"}


@pytest.fixture(scope="session")
def services(tmp_path_factory):
    s = LocalServices(tmp_path_factory.mktemp("services"))
    yield s.start()
    s.stop()


@pytest.fixture(scope="session")
async def app(services):
    settings = Settings(_env_file=None, admin_key="test-admin", database_url=services[0], redis_url=services[1],
                        openai_api_key=None, anthropic_api_key=None, gemini_api_key=None)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture(scope="session")
async def client(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test", timeout=20) as c:
        yield c


@pytest.fixture
async def make_key(client):
    """Creates a team with one key. Returns (headers, team_id)."""
    count = 0

    async def make(budget=100.0, rpm=1000, **policy):
        nonlocal count
        count += 1
        import uuid
        team = (await client.post("/admin/teams", headers=ADMIN, json={"name": f"t-{uuid.uuid4().hex[:8]}", "monthly_budget": budget})).json()["id"]
        if policy:
            assert (await client.patch(f"/admin/teams/{team}", headers=ADMIN, json=policy)).status_code == 200
        r = await client.post("/admin/keys", headers=ADMIN, json={"team_id": team, "name": f"k{count}", "rpm": rpm})
        return {"Authorization": "Bearer " + r.json()["key"]}, team

    return make


class ScriptedProvider:
    """Replaces a real provider. `script` is a function of (model, body) -> text, or raises."""

    def __init__(self, name, script, delay=0.0):
        self.name, self.script, self.delay, self.calls = name, script, delay, []

    async def complete(self, model, body):
        import asyncio
        from gateway.providers.base import completion, usage_dict
        self.calls.append(body)
        await asyncio.sleep(self.delay)
        return completion(model.name, {"role": "assistant", "content": self.script(model, body)}, "stop", usage_dict(1000, 1000))

    async def stream(self, model, body):
        from gateway.providers.base import chunk, usage_dict
        self.calls.append(body)
        text = self.script(model, body)
        yield chunk("id", model.name, {"role": "assistant", "content": ""})
        for i in range(0, len(text), 4):
            yield chunk("id", model.name, {"content": text[i : i + 4]})
        yield chunk("id", model.name, {}, "stop", usage_dict(1000, 1000))

    async def close(self):
        pass


@pytest.fixture
def scripted(app):
    """scripted(a=fn, b=fn) swaps the demo providers for the length of one test."""
    from gateway.breaker import CircuitBreaker
    gateway = app.state.gateway
    saved = dict(gateway.providers)

    def reset_breakers():
        for n in saved:
            gateway.breakers[n] = CircuitBreaker(gateway.config.circuit_breaker)

    def swap(a=None, b=None, delay_a=0.0):
        ok = lambda m, body: "ok from " + m.name
        pa, pb = ScriptedProvider("demo-a", a or ok, delay_a), ScriptedProvider("demo-b", b or ok)
        gateway.providers.update({"demo-a": pa, "demo-b": pb})
        reset_breakers()
        return pa, pb

    yield swap
    gateway.providers.update(saved)
    reset_breakers()
