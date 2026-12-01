"""Tests for v1.22.0 observability hooks: RagLlmUsageEvent/on_usage and on_wire_bytes forwarding."""
from __future__ import annotations

import dataclasses
import json
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, List

import asyncpg
import pytest
from conftest import TEST_DSN, VOCAB_DIM, _db_reachable, fake_embed, make_config
from openai import AsyncOpenAI
from post_graph import WireBytesEvent
from pydantic import BaseModel

try:
    import httpx2 as httpx
except ImportError:
    import httpx  # type: ignore[no-redef]

import post_graph_rag
from post_graph_rag import (
    DocumentMetadata,
    GraphRAG,
    LLMService,
    QueryParam,
    RAGConfig,
    RAGGraphStore,
    RagLlmUsageCallback,
    RagLlmUsageEvent,
)


class _StructuredAnswer(BaseModel):
    answer: str


def _make_mock_service(
    handler,
    *,
    on_usage=None,
    **config_overrides,
) -> LLMService:
    cfg = make_config(**config_overrides)
    svc = LLMService(cfg, on_usage=on_usage)
    svc.client = AsyncOpenAI(
        api_key="test",
        base_url="http://mock-llm/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return svc


def test_exports_and_frozen_slots_dataclass():
    assert "RagLlmUsageEvent" in post_graph_rag.__all__
    assert "RagLlmUsageCallback" in post_graph_rag.__all__
    assert RagLlmUsageCallback is not None

    ev = RagLlmUsageEvent(
        op="chat",
        model_requested="gpt-4o",
        model_served="openai/gpt-4o",
        prompt_tokens=100,
        cached_tokens=20,
        completion_tokens=40,
        reasoning_tokens=10,
        provider_cost_usd=Decimal("0.0012"),
        header_cost_usd=Decimal("0.00125"),
        attempt=1,
    )
    assert hasattr(ev, "__slots__")
    assert not hasattr(ev, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.prompt_tokens = 999  # type: ignore[misc]


@pytest.mark.asyncio
async def test_chat_completion_captures_headers_details_and_costs():
    events: List[RagLlmUsageEvent] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "X-LiteLLM-Response-Cost": "0.002345",
                "X-LiteLLM-Model-Name": "openai/gpt-4o-2024-11-20",
            },
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello world"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 12},
                    "cost": 0.0023,
                },
            },
        )

    svc = _make_mock_service(handler, on_usage=events.append, model="gpt-4o-alias")
    result = await svc.chat_completion([{"role": "user", "content": "hi"}])

    assert result == "Hello world"
    assert len(events) == 1
    ev = events[0]
    assert ev.op == "chat"
    assert ev.model_requested == "gpt-4o-alias"
    assert ev.model_served == "openai/gpt-4o-2024-11-20"
    assert ev.prompt_tokens == 120
    assert ev.cached_tokens == 64
    assert ev.completion_tokens == 30
    assert ev.reasoning_tokens == 12
    assert ev.provider_cost_usd == Decimal("0.0023")
    assert ev.header_cost_usd == Decimal("0.002345")
    assert ev.attempt == 1


@pytest.mark.asyncio
async def test_model_served_fallback_and_malformed_cost_headers():
    events: List[RagLlmUsageEvent] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"x-litellm-response-cost": "NaN"},
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "served-from-body",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost": "not-a-number",
                },
            },
        )

    svc = _make_mock_service(handler, on_usage=events.append, model="requested-model")
    await svc.chat_completion([{"role": "user", "content": "hi"}])

    assert len(events) == 1
    ev = events[0]
    assert ev.model_served == "served-from-body"
    assert ev.cached_tokens == 0
    assert ev.reasoning_tokens == 0
    assert ev.provider_cost_usd is None
    assert ev.header_cost_usd is None


@pytest.mark.asyncio
async def test_structured_parse_emits_structured_op():
    events: List[RagLlmUsageEvent] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "x-litellm-response-cost": "0.00081",
                "x-litellm-model-name": "vertex/gemini-2.5-flash",
            },
            json={
                "id": "chatcmpl-3",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gemini-2.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"answer": "42"}),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 15,
                    "total_tokens": 95,
                    "prompt_tokens_details": {"cached_tokens": 16},
                    "completion_tokens_details": {"reasoning_tokens": 4},
                    "cost": 0.0008,
                },
            },
        )

    svc = _make_mock_service(handler, on_usage=events.append, model="flash-alias")
    parsed = await svc.chat_completion(
        [{"role": "user", "content": "answer?"}],
        response_format=_StructuredAnswer,
    )

    assert isinstance(parsed, _StructuredAnswer)
    assert parsed.answer == "42"
    assert len(events) == 1
    ev = events[0]
    assert ev.op == "structured"
    assert ev.model_requested == "flash-alias"
    assert ev.model_served == "vertex/gemini-2.5-flash"
    assert ev.prompt_tokens == 80
    assert ev.cached_tokens == 16
    assert ev.completion_tokens == 15
    assert ev.reasoning_tokens == 4
    assert ev.provider_cost_usd == Decimal("0.0008")
    assert ev.header_cost_usd == Decimal("0.00081")
    assert ev.attempt == 1


@pytest.mark.asyncio
async def test_embeddings_single_and_batched_emit_usage():
    events: List[RagLlmUsageEvent] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        inp = body["input"]
        items = [inp] if isinstance(inp, str) else inp
        data = [
            {"object": "embedding", "index": idx, "embedding": fake_embed(text)}
            for idx, text in enumerate(items)
        ]
        return httpx.Response(
            200,
            headers={
                "x-litellm-response-cost": "0.00005",
                "x-litellm-model-name": "openai/text-embedding-3-small",
            },
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": data,
                "usage": {"prompt_tokens": 7 * len(items), "total_tokens": 7 * len(items)},
            },
        )

    svc = _make_mock_service(
        handler,
        on_usage=events.append,
        embedding_model="embed-alias",
        embedding_batch_size=2,
    )
    vec = await svc.get_embedding("zeus")
    vecs = await svc.get_embeddings(["zeus", "hera", "poseidon"])

    assert len(vec) == VOCAB_DIM
    assert len(vecs) == 3
    # 1 single call + 2 batch calls (size 2 + size 1)
    assert len(events) == 3
    assert [e.op for e in events] == ["embedding", "embedding", "embedding"]
    assert [e.prompt_tokens for e in events] == [7, 14, 7]
    assert all(e.completion_tokens == 0 for e in events)
    assert all(e.model_requested == "embed-alias" for e in events)
    assert all(e.model_served == "openai/text-embedding-3-small" for e in events)
    assert all(e.header_cost_usd == Decimal("0.00005") for e in events)
    assert all(e.attempt == 1 for e in events)


@pytest.mark.asyncio
async def test_streaming_sends_include_usage_and_emits_stream_event():
    events: List[RagLlmUsageEvent] = []
    seen_bodies: List[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        sse = (
            "data: " + json.dumps({
                "id": "s1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-4o-mini-2024",
                "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
            }) + "\n\n"
            "data: " + json.dumps({
                "id": "s1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-4o-mini-2024",
                "choices": [{"index": 0, "delta": {"content": "stream"}, "finish_reason": "stop"}],
            }) + "\n\n"
            "data: " + json.dumps({
                "id": "s1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-4o-mini-2024",
                "choices": [],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 9,
                    "total_tokens": 59,
                    "prompt_tokens_details": {"cached_tokens": 10},
                    "completion_tokens_details": {"reasoning_tokens": 2},
                    "cost": 0.00031,
                },
            }) + "\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-litellm-response-cost": "0.00032",
                "x-litellm-model-name": "litellm/gpt-4o-mini",
            },
            content=sse.encode(),
        )

    svc = _make_mock_service(handler, on_usage=events.append, model="stream-model")
    chunks = [tok async for tok in svc.chat_completion_stream([{"role": "user", "content": "hi"}])]

    assert "".join(chunks) == "Hello stream"
    assert seen_bodies[0].get("stream_options") == {"include_usage": True}
    assert len(events) == 1
    ev = events[0]
    assert ev.op == "stream"
    assert ev.model_requested == "stream-model"
    assert ev.model_served == "litellm/gpt-4o-mini"
    assert ev.prompt_tokens == 50
    assert ev.cached_tokens == 10
    assert ev.completion_tokens == 9
    assert ev.reasoning_tokens == 2
    assert ev.provider_cost_usd == Decimal("0.00031")
    assert ev.header_cost_usd == Decimal("0.00032")
    assert ev.attempt == 1


@pytest.mark.asyncio
async def test_streaming_falls_back_when_provider_rejects_stream_options():
    events: List[RagLlmUsageEvent] = []
    seen_bodies: List[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if "stream_options" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "UnsupportedParamsError: stream_options is not supported"}},
            )
        sse = (
            "data: " + json.dumps({
                "id": "s2",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "legacy-model",
                "choices": [{"index": 0, "delta": {"content": "fallback ok"}, "finish_reason": "stop"}],
            }) + "\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode(),
        )

    svc = _make_mock_service(handler, on_usage=events.append, model="legacy-model")
    chunks = [tok async for tok in svc.chat_completion_stream([{"role": "user", "content": "hi"}])]

    assert "".join(chunks) == "fallback ok"
    assert len(seen_bodies) == 2
    assert "stream_options" in seen_bodies[0]
    assert "stream_options" not in seen_bodies[1]
    assert len(events) == 1
    assert events[0].op == "stream"
    assert events[0].model_served == "legacy-model"
    assert events[0].prompt_tokens == 0
    assert events[0].completion_tokens == 0


@pytest.mark.asyncio
async def test_retries_and_failover_report_accurate_attempt_numbers():
    events: List[RagLlmUsageEvent] = []
    chat_calls = {"n": 0}
    embed_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            embed_calls["n"] += 1
            if embed_calls["n"] == 1:
                return httpx.Response(429, json={"error": {"message": "rate limit"}})
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "embed-m",
                    "data": [{"object": "embedding", "index": 0, "embedding": fake_embed("zeus")}],
                    "usage": {"prompt_tokens": 4, "total_tokens": 4},
                },
            )
        body = json.loads(request.content)
        chat_calls["n"] += 1
        # Fail both retries of primary, succeed on first try of backup (attempt 3).
        if body["model"] == "primary":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(
            200,
            json={
                "id": "c-fb",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "backup-served",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "from backup"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
        )

    svc = _make_mock_service(
        handler,
        on_usage=events.append,
        model="primary",
        fallback_models=["backup"],
        max_retries=2,
        retry_backoff_secs=0.0,
    )
    ans = await svc.chat_completion([{"role": "user", "content": "hi"}])
    vec = await svc.get_embedding("zeus")

    assert ans == "from backup"
    assert len(vec) == VOCAB_DIM
    assert len(events) == 2

    chat_ev, embed_ev = events
    assert chat_ev.op == "chat"
    assert chat_ev.model_requested == "backup"
    assert chat_ev.model_served == "backup-served"
    assert chat_ev.attempt == 3

    assert embed_ev.op == "embedding"
    assert embed_ev.attempt == 2


@pytest.mark.asyncio
async def test_on_usage_exception_is_swallowed_and_never_fails_calls():
    seen = {"n": 0}

    def exploding_cb(_ev: RagLlmUsageEvent) -> None:
        seen["n"] += 1
        raise RuntimeError("observer failed")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "e",
                    "data": [{"object": "embedding", "index": 0, "embedding": fake_embed("zeus")}],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                },
            )
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                "data: " + json.dumps({
                    "id": "s",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                }) + "\n\n"
                "data: " + json.dumps({
                    "id": "s",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "m",
                    "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }) + "\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps({"answer": "ok"})},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    svc = _make_mock_service(handler, on_usage=exploding_cb)
    assert await svc.chat_completion([{"role": "user", "content": "hi"}]) == '{"answer": "ok"}'
    parsed = await svc.chat_completion(
        [{"role": "user", "content": "hi"}], response_format=_StructuredAnswer
    )
    assert parsed.answer == "ok"
    assert "".join([t async for t in svc.chat_completion_stream([{"role": "user", "content": "hi"}])]) == "ok"
    assert len(await svc.get_embedding("zeus")) == VOCAB_DIM
    assert seen["n"] == 4


@pytest.mark.asyncio
async def test_on_usage_none_preserves_minimal_client_compatibility():
    """When on_usage=None, clients without .with_raw_response work unchanged and no stream_options is sent."""
    stream_kwargs_seen: List[dict] = []

    class MinimalCompletions:
        async def create(self, **kwargs):
            if kwargs.get("stream"):
                stream_kwargs_seen.append(dict(kwargs))

                async def gen():
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))]
                    )

                return gen()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="plain"))]
            )

    svc = LLMService(make_config())
    svc.client = SimpleNamespace(chat=SimpleNamespace(completions=MinimalCompletions()))

    assert await svc.chat_completion([{"role": "user", "content": "a"}]) == "plain"
    chunks = [c async for c in svc.chat_completion_stream([{"role": "user", "content": "a"}])]
    assert chunks == ["hi"]
    assert "stream_options" not in stream_kwargs_seen[0]


def test_config_and_constructor_precedence():
    cb1 = lambda ev: None  # noqa: E731
    cb2 = lambda ev: None  # noqa: E731
    wb1 = lambda ev: None  # noqa: E731
    wb2 = lambda ev: None  # noqa: E731

    cfg = make_config(on_usage=cb1, on_wire_bytes=wb1, track_wire_bytes=False)
    rag_from_cfg = GraphRAG(cfg)
    assert rag_from_cfg.llm.on_usage is cb1
    assert rag_from_cfg.store.client._on_wire_bytes is wb1
    assert rag_from_cfg.store.client._track_wire_bytes is True

    rag_override = GraphRAG(cfg, on_usage=cb2, on_wire_bytes=wb2)
    assert rag_override.llm.on_usage is cb2
    assert rag_override.store.client._on_wire_bytes is wb2

    # Direct RAGGraphStore forwarding with track_wire_bytes only (no callback)
    store = RAGGraphStore(make_config(), track_wire_bytes=True)
    assert store.client._on_wire_bytes is None
    assert store.client._track_wire_bytes is True

    # Default zero-overhead configuration
    rag_default = GraphRAG(make_config())
    assert rag_default.llm.on_usage is None
    assert rag_default.store.client._on_wire_bytes is None
    assert rag_default.store.client._track_wire_bytes is False


@pytest.mark.asyncio
async def test_graphrag_end_to_end_live_postgres_wire_bytes_and_usage():
    """End-to-end test against live PostgreSQL verifying both on_wire_bytes and on_usage."""
    if not await _db_reachable(make_config()):
        pytest.skip("PostgreSQL with pgvector not reachable")
    pg_dsn = TEST_DSN
    usage_events: List[RagLlmUsageEvent] = []
    wire_events: List[WireBytesEvent] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            body = json.loads(request.content)
            inp = body["input"]
            items = [inp] if isinstance(inp, str) else inp
            return httpx.Response(
                200,
                headers={"x-litellm-response-cost": "0.00001", "x-litellm-model-name": "embed-live"},
                json={
                    "object": "list",
                    "model": "embed-live",
                    "data": [
                        {"object": "embedding", "index": i, "embedding": fake_embed(t)}
                        for i, t in enumerate(items)
                    ],
                    "usage": {"prompt_tokens": 5 * len(items), "total_tokens": 5 * len(items)},
                },
            )
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                "data: " + json.dumps({
                    "id": "st-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "chat-live",
                    "choices": [{"index": 0, "delta": {"content": "Zeus rules Olympus."}, "finish_reason": "stop"}],
                }) + "\n\n"
                "data: " + json.dumps({
                    "id": "st-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "chat-live",
                    "choices": [],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36},
                }) + "\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-litellm-response-cost": "0.0002"},
                content=sse.encode(),
            )
        # Distinguish extraction vs keyword vs plain chat via response_format
        rf = body.get("response_format")
        if rf and isinstance(rf, dict) and rf.get("type") == "json_schema":
            schema_name = rf.get("json_schema", {}).get("name", "")
            if "Keyword" in schema_name:
                content = json.dumps({"high_level": ["Olympian gods"], "low_level": ["Zeus"]})
            else:
                content = json.dumps({
                    "entities": [
                        {"name": "Zeus", "type": "Person", "description": "King of the gods"},
                        {"name": "Olympus", "type": "Location", "description": "Home of the gods"},
                    ],
                    "triples": [
                        {
                            "subject": "Zeus",
                            "predicate": "rules",
                            "object": "Olympus",
                            "description": "Zeus rules Olympus",
                        }
                    ],
                })
        else:
            content = "Zeus is king of the Olympian gods."
        return httpx.Response(
            200,
            headers={"x-litellm-response-cost": "0.0005", "x-litellm-model-name": "chat-live"},
            json={
                "id": "c-live",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "chat-live",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 12,
                    "total_tokens": 52,
                    "prompt_tokens_details": {"cached_tokens": 8},
                },
            },
        )

    realm = f"obs_test_{uuid.uuid4().hex[:10]}"
    cfg = RAGConfig(
        api_base="http://mock-llm/v1",
        api_key="test",
        model="chat-req",
        embedding_model="embed-req",
        embedding_dim=VOCAB_DIM,
        db_uri=pg_dsn,
        realm=realm,
        schema_per_realm=True,
        gleaning_passes=0,
        contradiction_detection=False,
    )

    rag = GraphRAG(cfg, on_usage=usage_events.append, on_wire_bytes=wire_events.append)
    rag.llm.client = AsyncOpenAI(
        api_key="test",
        base_url="http://mock-llm/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(llm_handler)),
    )

    try:
        await rag.initialize()
        res = await rag.index_document(
            "Zeus rules Olympus as king of the Olympian gods.",
            metadata=DocumentMetadata(document="olympus.txt"),
        )
        assert res["document_id"]

        ans = await rag.query("Who rules Olympus?", param=QueryParam(mode="mix"))
        assert "Zeus" in ans["answer"]

        streamed = "".join([
            tok async for tok in await rag.query("Who rules Olympus?", param=QueryParam(mode="mix", stream=True))
        ])
        assert "Zeus" in streamed

        # Verify on_usage captured all 4 op categories
        ops_seen = {ev.op for ev in usage_events}
        assert {"embedding", "structured", "chat", "stream"}.issubset(ops_seen)
        assert all(ev.attempt >= 1 for ev in usage_events)
        assert any(ev.cached_tokens == 8 for ev in usage_events)
        assert any(ev.header_cost_usd == Decimal("0.0005") for ev in usage_events)

        # Verify on_wire_bytes captured real PGv3 traffic across writes and reads
        assert len(wire_events) > 0
        assert sum(ev.tx_bytes for ev in wire_events) > 0
        assert sum(ev.rx_bytes for ev in wire_events) > 0
        assert any(ev.realm == realm for ev in wire_events)
    finally:
        await rag.close()
        conn = await asyncpg.connect(pg_dsn)
        try:
            await conn.execute(f'DROP SCHEMA IF EXISTS "{realm}" CASCADE')
        finally:
            await conn.close()


@pytest.mark.asyncio
async def test_graphrag_supplied_pool_forwards_on_wire_bytes():
    """Caller-supplied asyncpg.Pool also receives wire-byte instrumentation via GraphRAG."""
    if not await _db_reachable(make_config()):
        pytest.skip("PostgreSQL with pgvector not reachable")
    pg_dsn = TEST_DSN
    wire_events: List[WireBytesEvent] = []
    realm = f"obs_pool_{uuid.uuid4().hex[:10]}"
    pool = await asyncpg.create_pool(pg_dsn, min_size=1, max_size=2)
    cfg = RAGConfig(
        api_base="http://localhost:9/v1",
        api_key="test",
        model="m",
        embedding_model="e",
        embedding_dim=VOCAB_DIM,
        db_uri=TEST_DSN,
        realm=realm,
        schema_per_realm=True,
    )
    rag = GraphRAG(cfg, connection=pool, on_wire_bytes=wire_events.append)
    try:
        await rag.initialize()
        await rag.store.latest_graph_write()
        assert len(wire_events) > 0
        assert sum(ev.tx_bytes for ev in wire_events) > 0
        assert sum(ev.rx_bytes for ev in wire_events) > 0
    finally:
        await rag.close()
        async with pool.acquire() as conn:
            await conn.execute(f'DROP SCHEMA IF EXISTS "{realm}" CASCADE')
        await pool.close()


def test_non_blocking_callback_registration_rejects_async_and_non_callable():
    import functools

    async def _async_cb(_ev: Any) -> None:
        return None

    class _AsyncCallableObj:
        async def __call__(self, _ev: Any) -> None:
            return None

    base_cfg = make_config()
    for bad in (
        _async_cb,
        functools.partial(_async_cb),
        _AsyncCallableObj(),
        "not-a-callable",
        42,
    ):
        with pytest.raises(TypeError, match="synchronous"):
            make_config(on_usage=bad)
        with pytest.raises(TypeError, match="synchronous"):
            make_config(on_wire_bytes=bad)
        with pytest.raises(TypeError, match="synchronous"):
            LLMService(base_cfg, on_usage=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="synchronous"):
            GraphRAG(base_cfg, on_usage=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="synchronous"):
            GraphRAG(base_cfg, on_wire_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="synchronous"):
            RAGGraphStore(base_cfg, on_wire_bytes=bad)  # type: ignore[arg-type]


def test_on_usage_runtime_awaitable_closed_and_slow_callback_warns(caplog):
    import logging
    import time
    import warnings

    ev = RagLlmUsageEvent(
        op="chat",
        model_requested="m",
        model_served="m",
        prompt_tokens=10,
        cached_tokens=0,
        completion_tokens=5,
        reasoning_tokens=0,
        provider_cost_usd=None,
        header_cost_usd=None,
        attempt=1,
    )

    async def _coro_fn(_event: RagLlmUsageEvent) -> None:
        return None

    # 1. Sync wrapper returning a coroutine must be closed cleanly and logged as ERROR.
    svc_awaitable = LLMService(make_config(), on_usage=lambda e: _coro_fn(e))  # type: ignore[arg-type,return-value]
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        with caplog.at_level(logging.WARNING, logger="post_graph_rag.llm"):
            svc_awaitable._emit_usage(ev)
    assert any(
        rec.levelno == logging.ERROR and "returned an awaitable" in rec.message
        for rec in caplog.records
    )
    assert not any("was never awaited" in str(w.message) for w in caught_warnings)

    # 2. Fast sync callback logs no warning.
    caplog.clear()
    seen: List[RagLlmUsageEvent] = []
    svc_fast = LLMService(make_config(), on_usage=seen.append)
    with caplog.at_level(logging.WARNING, logger="post_graph_rag.llm"):
        svc_fast._emit_usage(ev)
    assert seen == [ev]
    assert not caplog.records

    # 3. Blocking sync callback (>10ms) logs WARNING naming callback & duration.
    def _slow_usage_cb(_event: RagLlmUsageEvent) -> None:
        time.sleep(0.020)

    caplog.clear()
    svc_slow = LLMService(make_config(), on_usage=_slow_usage_cb)
    with caplog.at_level(logging.WARNING, logger="post_graph_rag.llm"):
        svc_slow._emit_usage(ev)
    assert any(
        rec.levelno == logging.WARNING
        and "_slow_usage_cb" in rec.message
        and "blocked the event loop" in rec.message
        for rec in caplog.records
    )
