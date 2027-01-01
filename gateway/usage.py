"""Write-behind usage log: requests only append to a queue; a background task batches the writes."""

import asyncio
import logging
from dataclasses import astuple, dataclass, field, fields
from datetime import datetime, timezone

log = logging.getLogger("gateway")


@dataclass
class UsageRow:
    request_id: str
    team_id: int
    key_id: int
    requested_model: str
    stream: bool
    ts: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    provider: str | None = None
    model: str | None = None
    tier: str | None = None
    status: int = 200
    error_code: str | None = None
    cache: str = "off"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    baseline_usd: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    overhead_ms: float = 0.0
    attempts: int = 0
    hedged: bool = False
    pii_masked: int = 0
    injection: bool = False
    prompt_name: str | None = None
    prompt_version: int | None = None


COLUMNS = [f.name for f in fields(UsageRow)]


class UsageLog:
    def __init__(self, db, max_queue: int = 50_000, batch: int = 500, interval_s: float = 0.5):
        self.db, self.batch, self.interval_s = db, batch, interval_s
        self.queue: asyncio.Queue[UsageRow] = asyncio.Queue(max_queue)
        self.dropped = 0
        self.task: asyncio.Task | None = None

    def add(self, row: UsageRow) -> None:
        try:
            self.queue.put_nowait(row)
        except asyncio.QueueFull:  # the database has been down for a long time: keep serving
            self.dropped += 1

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self.flush()
            except Exception:
                log.exception("usage log write failed; will retry")

    async def flush(self) -> None:
        while not self.queue.empty():
            rows = [self.queue.get_nowait() for _ in range(min(self.batch, self.queue.qsize()))]
            try:
                await self.db.copy_records_to_table("usage_logs", records=[astuple(r) for r in rows], columns=COLUMNS)
            except BaseException:
                for r in rows:
                    self.add(r)
                raise

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        try:
            await self.flush()
        except Exception:
            log.exception("lost %d usage rows at shutdown", self.queue.qsize())
