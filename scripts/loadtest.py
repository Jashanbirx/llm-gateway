"""A small load test that needs nothing installed (loadtest/k6.js is the k6 version).

    uv run python -m scripts.loadtest --admin-key KEY --seconds 15 --users 50
"""

import argparse
import asyncio
import random
import time
from collections import Counter

import httpx


def percentile(values: list[float], p: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * p))]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--admin-key", required=True)
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--users", type=int, default=50)
    p.add_argument("--repeat", type=float, default=0.5, help="share of requests that repeat an earlier question")
    args = p.parse_args()
    admin = {"Authorization": f"Bearer {args.admin_key}"}
    async with httpx.AsyncClient(base_url=args.url, timeout=60, limits=httpx.Limits(max_connections=args.users)) as client:
        name = f"load-{int(time.time())}"
        r = await client.post("/admin/teams", headers=admin, json={"name": name, "monthly_budget": 1000})
        r.raise_for_status()
        r = await client.post("/admin/keys", headers=admin, json={"team_id": r.json()["id"], "name": name, "rpm": 1_000_000})
        key = {"Authorization": f"Bearer {r.json()['key']}"}
        latencies, codes = {"miss": [], "exact": [], "semantic": []}, Counter()
        end = time.perf_counter() + args.seconds

        async def user() -> None:
            while time.perf_counter() < end:
                topic = random.randrange(20) if random.random() < args.repeat else random.randrange(10**9)
                start = time.perf_counter()
                r = await client.post("/v1/chat/completions", headers=key, json={
                    "model": "auto", "messages": [{"role": "user", "content": f"What is the status of ticket {topic}?"}]})
                codes[r.status_code] += 1
                if r.status_code == 200:
                    latencies[r.headers["x-gateway-cache"]].append((time.perf_counter() - start) * 1000)

        started = time.perf_counter()
        await asyncio.gather(*(user() for _ in range(args.users)))
        took = time.perf_counter() - started
        await asyncio.sleep(1.5)
        stats = (await client.get("/admin/stats?hours=1", headers=admin)).json()
    print(f"{sum(codes.values()) / took:.0f} requests/s with {args.users} users. Status codes: {dict(codes)}")
    for kind, values in latencies.items():
        if values:
            print(f"  {kind:8} n={len(values):6}  p50 {percentile(values, .5):7.1f} ms   p99 {percentile(values, .99):7.1f} ms")
    print(f"Added by the gateway itself, p99 over the last hour: {stats['totals']['overhead_p99']:.1f} ms")


asyncio.run(main())
