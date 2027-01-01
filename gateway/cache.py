"""Exact cache (Redis) and semantic cache (Qdrant). Both are scoped to one team.

Prompts reach this module after PII masking, so caches hold placeholders, not personal data.
"""

import asyncio
import bisect
import hashlib
import json
import re
import time
import uuid

from fastembed import TextEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q
from redis.asyncio import Redis

from .config import CacheConfig
from .messages import is_text_only, text_of

COLLECTION = "semantic_cache"
LOCAL_MAX_POINTS = 400
_NOT_PART_OF_ANSWER = ("stream", "stream_options", "user", "metadata")


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class HashRing:
    """Consistent hashing: adding or losing a cache node remaps only that node's share of keys."""

    def __init__(self, nodes: list[str], points: int = 100):
        self.ring = sorted((self._hash(f"{n}#{i}"), n) for n in nodes for i in range(points))
        self.hashes = [h for h, _ in self.ring]

    @staticmethod
    def _hash(key: str) -> int:
        return int.from_bytes(hashlib.md5(key.encode(), usedforsecurity=False).digest()[:8], "big")

    def node(self, key: str) -> str:
        return self.ring[bisect.bisect(self.hashes, self._hash(key)) % len(self.ring)][1]


class ExactCache:
    def __init__(self, urls: list[str], ttl: int):
        self.ring, self.ttl = HashRing(urls), ttl
        self.clients = {u: Redis.from_url(u, socket_timeout=0.5, socket_connect_timeout=0.5) for u in urls}

    @staticmethod
    def key(team_id: int, body: dict) -> str:
        return "cache:" + _sha([team_id, {k: v for k, v in body.items() if k not in _NOT_PART_OF_ANSWER}])

    async def get(self, key: str) -> dict | None:
        raw = await self.clients[self.ring.node(key)].get(key)
        return json.loads(raw) if raw else None

    async def put(self, key: str, response: dict) -> None:
        await self.clients[self.ring.node(key)].set(key, json.dumps(response), ex=self.ttl)

    async def close(self) -> None:
        for c in self.clients.values():
            await c.aclose()


_NEGATION = re.compile(
    r"\b(not|no|never|without|except|cannot|neither|nor|un(?:safe|able|like)|\w+n['’]t|dont|cant|wont|isnt|doesnt)\b", re.I)
_NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")
_NAME = re.compile(r"(?<=[a-z,] )[A-Z]\w+|\b[A-Z]{2,}\b")
# Answers to these go stale faster than any sensible TTL.
_TIME_SENSITIVE = re.compile(r"\b(today|tonight|tomorrow|yesterday|now|current(ly)?|latest|right now|this (week|month|year)|news)\b", re.I)


_OPPOSITES = [tuple(pair.split("/")) for pair in (
    "enable/disable on/off open/close start/stop create/delete add/remove install/uninstall increase/decrease raise/lower "
    "buy/sell import/export login/logout before/after above/below more/less max/min maximum/minimum highest/lowest "
    "best/worst good/bad pros/cons advantages/disadvantages won/lost win/lose first/last hot/cold accept/reject "
    "allow/block lock/unlock encrypt/decrypt upload/download upgrade/downgrade send/receive legal/illegal male/female "
    "hypothermia/hyperthermia hypotension/hypertension"
).split()]
_STOPWORDS = set("a an the i you we me my your our it is are was do does did can could how what when where which who to "
                 "of in on for with and or please tell about want need have has be by this that there from".split())


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def same_question(a: str, b: str) -> bool:
    """Checks details that change the answer but barely move an embedding. "Is it safe?" and
    "Is it not safe?" score 0.98 cosine similarity, so a close vector alone is not a hit.

    These rules lean towards a miss: a needless miss costs one model call, while a wrong hit
    gives someone a wrong answer. They cannot catch every trap, so raise `semantic_threshold`,
    or turn the cache off per request, where a wrong answer would be serious."""
    if sorted(_NUMBER.findall(a)) != sorted(_NUMBER.findall(b)):
        return False
    if len(_NEGATION.findall(a)) % 2 != len(_NEGATION.findall(b)) % 2:
        return False
    if {n.lower() for n in _NAME.findall(a)} != {n.lower() for n in _NAME.findall(b)}:
        return False
    wa, wb = _words(a), _words(b)
    sa, sb = set(wa), set(wb)
    if any((x in sa) != (x in sb) and (y in sa) != (y in sb) for x, y in _OPPOSITES):
        return False
    # Shared words must come in the same order: "Delhi to Mumbai" is not "Mumbai to Delhi".
    shared = (sa & sb) - _STOPWORDS
    return list(dict.fromkeys(w for w in wa if w in shared)) == list(dict.fromkeys(w for w in wb if w in shared))


class Embedder:
    """A small model that runs on the CPU inside the gateway, so lookups cost nothing."""

    def __init__(self, model_name: str):
        self.model = TextEmbedding(model_name, threads=2)
        self.size = len(next(iter(self.model.embed(["size"]))))

    async def embed(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self.model.embed([text]))).tolist())


class SemanticCache:
    def __init__(self, url: str, config: CacheConfig, embedder: Embedder):
        self.client = AsyncQdrantClient(location=":memory:") if url == ":memory:" else AsyncQdrantClient(url=url, timeout=2)
        self.local = url == ":memory:"
        self.config, self.embedder = config, embedder
        self.local_count = 0

    async def setup(self) -> None:
        if not await self.client.collection_exists(COLLECTION):
            try:
                await self.client.create_collection(
                    COLLECTION, vectors_config=q.VectorParams(size=self.embedder.size, distance=q.Distance.COSINE))
            except Exception:  # another pod may have created it first
                if not await self.client.collection_exists(COLLECTION):
                    raise
        if not self.local:
            await self.client.create_payload_index(COLLECTION, "scope", q.PayloadSchemaType.KEYWORD)
            await self.client.create_payload_index(COLLECTION, "expires", q.PayloadSchemaType.FLOAT)

    @staticmethod
    def eligible(body: dict) -> bool:
        messages = body["messages"]
        return (
            not body.get("tools") and messages[-1].get("role") == "user" and is_text_only(messages)
            and 0 < len(text_of(messages[-1])) <= 2000  # longer texts do not fit the embedding model
            and not _TIME_SENSITIVE.search(text_of(messages[-1]))
        )

    @staticmethod
    def scope(team_id: int, body: dict) -> str:
        """Everything except the last question must match exactly: team, model, settings, history."""
        rest = {k: v for k, v in body.items() if k not in _NOT_PART_OF_ANSWER and k != "messages"}
        return _sha([team_id, rest, body["messages"][:-1]])

    async def get(self, scope: str, question: str) -> tuple[dict | None, list[float]]:
        vector = await self.embedder.embed(question)
        result = await self.client.query_points(
            COLLECTION, query=vector, limit=5, score_threshold=self.config.semantic_threshold,
            query_filter=q.Filter(must=[
                q.FieldCondition(key="scope", match=q.MatchValue(value=scope)),
                q.FieldCondition(key="expires", range=q.Range(gt=time.time())),
            ]))
        for point in result.points:
            if same_question(question, point.payload["question"]):
                return json.loads(point.payload["response"]), vector
        return None, vector

    async def put(self, scope: str, question: str, vector: list[float], response: dict) -> None:
        id = str(uuid.uuid5(uuid.NAMESPACE_OID, scope + question))
        if self.local:
            # The in-memory version scans every point and never reclaims deleted ones: start over when full.
            self.local_count += 1
            if self.local_count > LOCAL_MAX_POINTS:
                self.local_count = 1
                await self.client.delete_collection(COLLECTION)
                await self.setup()
        await self.client.upsert(COLLECTION, points=[q.PointStruct(
            id=id, vector=vector,
            payload={"scope": scope, "question": question,
                     "expires": time.time() + self.config.semantic_ttl_s, "response": json.dumps(response)})])

    async def delete_expired(self) -> None:
        await self.client.delete(COLLECTION, points_selector=q.FilterSelector(filter=q.Filter(must=[
            q.FieldCondition(key="expires", range=q.Range(lt=time.time()))])))
