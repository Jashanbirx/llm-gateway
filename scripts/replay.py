"""Replay a query log through the gateway and measure what caching and routing save.

    uv run python -m scripts.replay --admin-key KEY

The log is a JSONL file with one {"text": ...} per line. The bundled log is synthetic.
"""

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--admin-key", required=True)
    p.add_argument("--log", type=Path, default=Path(__file__).parent / "query_log.jsonl")
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    questions = [json.loads(line)["text"] for line in args.log.read_text().splitlines() if line.strip()]
    admin = {"Authorization": f"Bearer {args.admin_key}"}

    async with httpx.AsyncClient(base_url=args.url, timeout=120) as client:
        # A new team, so that answers cached by earlier runs cannot flatter the result.
        name = f"replay-{int(time.time())}"
        r = await client.post("/admin/teams", headers=admin, json={"name": name, "monthly_budget": 100})
        r.raise_for_status()
        team = r.json()["id"]
        r = await client.post("/admin/keys", headers=admin, json={"team_id": team, "name": name, "rpm": 100_000})
        key = {"Authorization": f"Bearer {r.json()['key']}"}
        caches, models, gate = Counter(), Counter(), asyncio.Semaphore(args.concurrency)

        async def ask(text: str) -> None:
            async with gate:
                r = await client.post("/v1/chat/completions", headers=key, json={"model": "auto", "messages": [{"role": "user", "content": text}]})
                r.raise_for_status()
                caches[r.headers["x-gateway-cache"]] += 1
                if r.headers["x-gateway-cache"] == "miss":
                    models[r.headers["x-gateway-model"]] += 1

        await asyncio.gather(*(ask(q) for q in questions))
        await asyncio.sleep(1.5)  # let the write-behind log flush
        stats = (await client.get("/admin/stats?hours=1", headers=admin)).json()
        row = next(k for k in stats["by_key"] if k["key"] == name)

    print(f"{len(questions)} requests: " + ", ".join(f"{n} {k}" for k, n in caches.most_common()))
    print("Model calls: " + ", ".join(f"{m} x{n}" for m, n in models.most_common()))
    print(f"Cost with the gateway:    ${row['cost']:.6f}")
    print(f"All on {stats['baseline_model']}: ${row['baseline']:.6f}")
    print(f"Saved: {100 * (1 - row['cost'] / row['baseline']):.1f}%")


asyncio.run(main())
