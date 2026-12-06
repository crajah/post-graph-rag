"""Tests for post-graph-rag issues #16, #17, #18, and #19."""

from __future__ import annotations

import uuid
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from conftest import FakeLLM, fake_embed, make_config
from pydantic import BaseModel

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag.errors import EmbeddingError, LLMError
from post_graph_rag.extractor import Entity, ExtractionResult, Triple
from post_graph_rag.llm import (
    LLMService,
    _is_fatal_auth_or_billing,
    _is_retryable,
    _should_fallback_to_plain,
)


class _SampleSchema(BaseModel):
    answer: str


def _http_error(status: int, message: str = "error") -> Exception:
    exc = RuntimeError(message)
    exc.status_code = status  # type: ignore[attr-defined]
    return exc


async def _drop_schema(rag: GraphRAG, realm: str) -> None:
    try:
        await rag.store.client.drop_realm(realm, cascade=True)
    finally:
        await rag.close()


# ===========================================================================
# Issue #18: HTTP 401/402/403 fail-fast and structured() -> plain() guard
# ===========================================================================


class TestIssue18AuthAndBillingFailFast:
    def test_401_402_403_are_fatal_and_not_retryable(self):
        for code in (401, 402, 403):
            err = _http_error(code, f"HTTP {code}")
            assert _is_fatal_auth_or_billing(err) is True
            assert _is_retryable(err) is False
            assert _should_fallback_to_plain(err) is False

        credit_err = RuntimeError("Budget error: run out of credits on key")
        assert _is_fatal_auth_or_billing(credit_err) is True
        assert _is_retryable(credit_err) is False
        assert _should_fallback_to_plain(credit_err) is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            _http_error(401, "Unauthorized"),
            _http_error(402, "Payment Required"),
            _http_error(403, "Forbidden"),
            RuntimeError("Account has run out of credits"),
        ],
    )
    async def test_embeddings_fail_fast_without_retries(self, exc: Exception):
        svc = LLMService(
            RAGConfig(
                api_base="http://localhost:9/v1",
                api_key="k",
                embedding_dim=8,
                max_retries=4,
                retry_backoff_secs=0.0,
            )
        )
        create_mock = AsyncMock(side_effect=exc)
        svc.client = MagicMock()
        svc.client.embeddings.create = create_mock

        with pytest.raises(EmbeddingError):
            await svc.get_embedding("hello")
        assert create_mock.await_count == 1

        create_mock.reset_mock()
        with pytest.raises(EmbeddingError):
            await svc.get_embeddings(["a", "b"])
        assert create_mock.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            _http_error(401, "Invalid API key"),
            _http_error(402, "Budget exceeded"),
            _http_error(403, "Access denied"),
            RuntimeError("Virtual key run out of credits"),
        ],
    )
    async def test_structured_fatal_error_never_falls_back_to_plain(self, exc: Exception):
        svc = LLMService(
            RAGConfig(
                api_base="http://localhost:9/v1",
                api_key="k",
                model="primary-model",
                fallback_models=["fallback-model"],
                max_retries=3,
                retry_backoff_secs=0.0,
            )
        )
        parse_mock = AsyncMock(side_effect=exc)
        plain_mock = AsyncMock(return_value=MagicMock())
        svc.client = MagicMock()
        svc.client.beta.chat.completions.parse = parse_mock
        svc.client.chat.completions.create = plain_mock

        with pytest.raises(LLMError):
            await svc.chat_completion(
                [{"role": "user", "content": "hi"}],
                response_format=_SampleSchema,
            )
        assert parse_mock.await_count == 1
        assert plain_mock.await_count == 0

    @pytest.mark.asyncio
    async def test_structured_429_exhaustion_never_falls_back_to_plain(self):
        svc = LLMService(
            RAGConfig(
                api_base="http://localhost:9/v1",
                api_key="k",
                model="primary-model",
                max_retries=2,
                retry_backoff_secs=0.0,
            )
        )
        parse_mock = AsyncMock(side_effect=_http_error(429, "rate limit exceeded"))
        plain_mock = AsyncMock(return_value=MagicMock())
        svc.client = MagicMock()
        svc.client.beta.chat.completions.parse = parse_mock
        svc.client.chat.completions.create = plain_mock

        with pytest.raises(LLMError):
            await svc.chat_completion(
                [{"role": "user", "content": "hi"}],
                response_format=_SampleSchema,
            )
        assert parse_mock.await_count == 2
        assert plain_mock.await_count == 0

    @pytest.mark.asyncio
    async def test_optional_failover_on_payment_required(self):
        svc = LLMService(
            RAGConfig(
                api_base="http://localhost:9/v1",
                api_key="k",
                model="primary-model",
                fallback_models=["backup-model"],
                max_retries=3,
                retry_backoff_secs=0.0,
                failover_on_payment_required=True,
            )
        )
        calls: List[str] = []

        async def _fake_create(*, model: str, **_kw: Any):
            calls.append(model)
            if model == "primary-model":
                raise _http_error(402, "Payment Required")
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content="ok from backup"))]
            return resp

        svc.client = MagicMock()
        svc.client.chat.completions.create = AsyncMock(side_effect=_fake_create)

        out = await svc.chat_completion([{"role": "user", "content": "hi"}])
        assert out == "ok from backup"
        # Primary fails once (no retries on 402), immediately fails over to backup
        assert calls == ["primary-model", "backup-model"]

    @pytest.mark.asyncio
    async def test_structured_400_unsupported_still_falls_back_to_plain(self):
        svc = LLMService(
            RAGConfig(
                api_base="http://localhost:9/v1",
                api_key="k",
                model="local-model",
                max_retries=2,
                retry_backoff_secs=0.0,
            )
        )
        parse_mock = AsyncMock(side_effect=_http_error(400, "response_format json_schema unsupported"))
        plain_resp = MagicMock()
        plain_resp.choices = [MagicMock(message=MagicMock(content='{"answer": "ok"}'))]
        plain_mock = AsyncMock(return_value=plain_resp)

        svc.client = MagicMock()
        svc.client.beta.chat.completions.parse = parse_mock
        svc.client.chat.completions.create = plain_mock

        out = await svc.chat_completion(
            [{"role": "user", "content": "hi"}],
            response_format=_SampleSchema,
        )
        assert out == '{"answer": "ok"}'
        assert parse_mock.await_count == 1
        assert plain_mock.await_count == 1


# ===========================================================================
# Issue #17: skip_unchanged_documents with explicit metadata['doc_key']
# ===========================================================================


@pytest.mark.asyncio
async def test_issue17_skip_unchanged_and_replace_with_explicit_doc_key():
    realm = f"rag_iss17_{uuid.uuid4().hex[:8]}"
    cfg = make_config(realm=realm, skip_unchanged_documents=True)
    rag = GraphRAG(cfg)

    llm_calls = 0
    embed_calls = 0
    fake_llm = FakeLLM(cfg)

    orig_chat = fake_llm.chat_completion
    orig_embed = fake_llm.get_embedding
    orig_embeds = fake_llm.get_embeddings

    async def _counted_chat(*args, **kwargs):
        nonlocal llm_calls
        llm_calls += 1
        return await orig_chat(*args, **kwargs)

    async def _counted_embed(*args, **kwargs):
        nonlocal embed_calls
        embed_calls += 1
        return await orig_embed(*args, **kwargs)

    async def _counted_embeds(*args, **kwargs):
        nonlocal embed_calls
        embed_calls += 1
        return await orig_embeds(*args, **kwargs)

    fake_llm.chat_completion = _counted_chat
    fake_llm.get_embedding = _counted_embed
    fake_llm.get_embeddings = _counted_embeds
    rag.llm = fake_llm
    rag.extractor.llm_service = fake_llm

    await rag.initialize()
    try:
        meta = {
            "source": realm,
            "document": "exh_1:1",
            "doc_key": "cf:exh_1:doc_1",
        }
        text_v1 = "Northwind Systems signed Exhibit 1 with Apex Holdings in 2024."
        res1 = await rag.index_text(text_v1, metadata=meta, space="case_a")
        assert len(res1) == 1
        chunks_v1 = await rag.store.find_document_chunks("cf:exh_1:doc_1", space="case_a")
        assert len(chunks_v1) == 1

        # Second identical index_text must skip with 0 LLM/embedding calls and 0 duplicates
        llm_before = llm_calls
        emb_before = embed_calls
        res2 = await rag.index_text(text_v1, metadata=meta, space="case_a")
        assert res2 == []
        assert llm_calls == llm_before
        assert embed_calls == emb_before
        chunks_after_skip = await rag.store.find_document_chunks("cf:exh_1:doc_1", space="case_a")
        assert len(chunks_after_skip) == 1

        # Modified text with the same explicit doc_key must cleanly replace (not duplicate)
        text_v2 = "Northwind Systems amended Exhibit 1 with Apex Holdings in 2025."
        res3 = await rag.index_text(text_v2, metadata=meta, space="case_a")
        assert len(res3) == 1
        chunks_v2 = await rag.store.find_document_chunks("cf:exh_1:doc_1", space="case_a")
        assert len(chunks_v2) == 1
        assert chunks_v2[0]["id"] != chunks_v1[0]["id"]
        assert "2025" in chunks_v2[0]["payload"]["text"]
    finally:
        await _drop_schema(rag, realm)


# ===========================================================================
# Issue #19: distance and similarity on formatted_chunks and formatted_entities
# ===========================================================================


@pytest.mark.asyncio
async def test_issue19_distance_and_similarity_in_query_data():
    realm = f"rag_iss19_{uuid.uuid4().hex[:8]}"
    cfg = make_config(realm=realm)
    rag = GraphRAG(cfg)
    rag.llm = FakeLLM(cfg)
    rag.extractor.llm_service = rag.llm
    await rag.initialize()
    try:
        emb_a = fake_embed("patent litigation damages")
        emb_b = fake_embed("maritime shipping cargo")
        await rag.store.add_document(
            "Patent litigation damages totaled $42M.",
            emb_a,
            metadata=DocumentMetadata(source="s1", document="d1", doc_key="dk:patent"),
        )
        await rag.store.add_document(
            "Maritime shipping cargo rates rose.",
            emb_b,
            metadata=DocumentMetadata(source="s2", document="d2", doc_key="dk:shipping"),
        )
        await rag.store.upsert_entity(
            "Patent Damages", "Topic", "Patent litigation damages", emb_a
        )
        await rag.store.upsert_entity(
            "Shipping Rates", "Topic", "Maritime shipping cargo", emb_b
        )

        res = await rag.query_data(
            "patent litigation damages",
            QueryParam(mode="mix", top_k=5, hl_keywords=["patent"], ll_keywords=["damages"]),
        )
        chunks = res["data"]["chunks"]
        entities = res["data"]["entities"]
        assert len(chunks) >= 1
        assert len(entities) >= 1

        for ch in chunks:
            assert isinstance(ch["distance"], float)
            assert isinstance(ch["similarity"], float)
            assert ch["similarity"] == pytest.approx(1.0 - ch["distance"], abs=1e-9)

        for ent in entities:
            assert isinstance(ent["distance"], float)
            assert isinstance(ent["similarity"], float)
            assert ent["similarity"] == pytest.approx(1.0 - ent["distance"], abs=1e-9)

        # Verify None distance is handled safely without TypeError
        orig_search = rag.store.search_similar_documents

        async def _none_dist_search(query_vec, top_k=5, space=None):
            rows = await orig_search(query_vec, top_k=top_k, space=space)
            return [(v, None) for v, _ in rows]

        rag.store.search_similar_documents = _none_dist_search  # type: ignore[method-assign]
        res_none = await rag.query_data(
            "patent litigation damages",
            QueryParam(mode="naive", top_k=2),
        )
        assert len(res_none["data"]["chunks"]) >= 1
        assert res_none["data"]["chunks"][0]["distance"] is None
        assert res_none["data"]["chunks"][0]["similarity"] is None
    finally:
        await _drop_schema(rag, realm)


# ===========================================================================
# Issue #16: batched source_doc_keys provenance + UPDATE-only tombstone_document
# ===========================================================================


@pytest.mark.asyncio
async def test_issue16_provenance_and_update_only_tombstone():
    realm = f"rag_iss16_{uuid.uuid4().hex[:8]}"
    cfg = make_config(realm=realm)
    rag = GraphRAG(cfg)

    def _extract_by_text(text: str) -> ExtractionResult:
        if "privileged" in text.lower():
            return ExtractionResult(
                entities=[
                    Entity(name="SharedCorp", type="Organization", description="Main defendant"),
                    Entity(name="PrivilegedMemo", type="Document", description="Clawed-back counsel memo"),
                ],
                triples=[
                    Triple(
                        subject="SharedCorp",
                        object="PrivilegedMemo",
                        predicate="authored",
                        description="SharedCorp authored PrivilegedMemo.",
                    )
                ],
            )
        return ExtractionResult(
            entities=[
                Entity(name="SharedCorp", type="Organization", description="Main defendant"),
                Entity(name="PublicFiling", type="Document", description="Public SEC filing"),
            ],
            triples=[
                Triple(
                    subject="SharedCorp",
                    object="PublicFiling",
                    predicate="filed",
                    description="SharedCorp filed PublicFiling.",
                )
            ],
        )

    fake_llm = FakeLLM(cfg)
    rag.llm = fake_llm
    rag.extractor.llm_service = fake_llm

    async def _fake_extract(text: str, **_kwargs: Any) -> ExtractionResult:
        return _extract_by_text(text)

    rag.extractor.extract_from_text = _fake_extract  # type: ignore[method-assign]

    await rag.initialize()
    role_name = f"pgr_nodel_{uuid.uuid4().hex[:8]}"
    try:
        await rag.index_text(
            "SharedCorp filed PublicFiling with the SEC.",
            metadata={"source": "discovery", "document": "pub.txt", "doc_key": "dk:public"},
            space="discovery",
        )
        await rag.index_text(
            "SharedCorp authored PrivilegedMemo marked privileged.",
            metadata={"source": "discovery", "document": "priv.txt", "doc_key": "dk:privileged"},
            space="discovery",
        )

        # 1a. Default query_data (include_provenance=False) omits source_doc_keys
        default_res = await rag.query_data(
            "SharedCorp PrivilegedMemo PublicFiling",
            QueryParam(
                mode="mix",
                top_k=10,
                space="discovery",
                hl_keywords=["SharedCorp"],
                ll_keywords=["PrivilegedMemo", "PublicFiling"],
            ),
        )
        assert all("source_doc_keys" not in e for e in default_res["data"]["entities"])
        assert all("source_doc_keys" not in r for r in default_res["data"]["relationships"])

        # 1b. Verify batched provenance attachment in query_data() when enabled
        before = await rag.query_data(
            "SharedCorp PrivilegedMemo PublicFiling",
            QueryParam(
                mode="mix",
                top_k=10,
                space="discovery",
                hl_keywords=["SharedCorp"],
                ll_keywords=["PrivilegedMemo", "PublicFiling"],
                include_provenance=True,
            ),
        )
        ent_prov = {e["entity_name"]: e["source_doc_keys"] for e in before["data"]["entities"]}
        assert ent_prov["SharedCorp"] == ["dk:privileged", "dk:public"]
        assert ent_prov["PrivilegedMemo"] == ["dk:privileged"]
        assert ent_prov["PublicFiling"] == ["dk:public"]

        rel_prov = {
            (r["src_id"], r["relation_type"], r["tgt_id"]): r["source_doc_keys"]
            for r in before["data"]["relationships"]
        }
        assert rel_prov[("SharedCorp", "authored", "PrivilegedMemo")] == ["dk:privileged"]
        assert rel_prov[("SharedCorp", "filed", "PublicFiling")] == ["dk:public"]

        # 2. Prove tombstone_document works under a real least-privilege PostgreSQL role
        #    with SELECT, INSERT, UPDATE only (explicitly NO DELETE privilege!).
        admin_conn = await asyncpg.connect(cfg.db_uri)
        try:
            await admin_conn.execute(f"CREATE ROLE {role_name} LOGIN PASSWORD 'testpass'")
            await admin_conn.execute(f"GRANT USAGE ON SCHEMA {realm} TO {role_name}")
            await admin_conn.execute(
                f"GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA {realm} TO {role_name}"
            )
            await admin_conn.execute(
                f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {realm} TO {role_name}"
            )
        finally:
            await admin_conn.close()

        restricted_uri = f"postgresql://{role_name}:testpass@localhost:5432/postgres"
        restricted_cfg = make_config(realm=realm, db_uri=restricted_uri)
        rag_restricted = GraphRAG(restricted_cfg)
        rag_restricted.llm = fake_llm
        rag_restricted.extractor.llm = fake_llm
        # Connect directly without DDL (schema already exists)
        await rag_restricted.store.client.connect()
        try:
            # Confirm DELETE really fails under this role
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await rag_restricted.store.delete_document_chunks("dk:privileged", space="discovery")

            # Now execute UPDATE-only tombstone_document cleanly under the same restricted role!
            receipt = await rag_restricted.tombstone_document(
                "dk:privileged", space="discovery", reason="privilege_clawback"
            )
            assert receipt["chunks"] == 1
            assert receipt["dormant"] >= 1
            assert receipt["relations_withdrawn"] == 1

            # Calling tombstone_document a second time is idempotent
            receipt2 = await rag_restricted.tombstone_document(
                "dk:privileged", space="discovery", reason="privilege_clawback"
            )
            assert receipt2["chunks"] == 0
            assert receipt2["dormant"] == 0
            assert receipt2["relations_withdrawn"] == 0
        finally:
            await rag_restricted.close()

        # 3. Verify tombstoned chunks, sole-source entities, and sole-source relations
        #    no longer appear in active retrieval, while SharedCorp remains live with
        #    only ["dk:public"] provenance.
        after = await rag.query_data(
            "SharedCorp PrivilegedMemo PublicFiling",
            QueryParam(
                mode="mix",
                top_k=10,
                space="discovery",
                hl_keywords=["SharedCorp"],
                ll_keywords=["PrivilegedMemo", "PublicFiling"],
                include_provenance=True,
            ),
        )
        after_chunk_dks = {c["metadata"].get("doc_key") for c in after["data"]["chunks"]}
        assert "dk:privileged" not in after_chunk_dks
        assert "dk:public" in after_chunk_dks

        after_ent_prov = {e["entity_name"]: e["source_doc_keys"] for e in after["data"]["entities"]}
        assert "PrivilegedMemo" not in after_ent_prov
        assert after_ent_prov["SharedCorp"] == ["dk:public"]
        assert after_ent_prov["PublicFiling"] == ["dk:public"]

        after_rels = {
            (r["src_id"], r["relation_type"], r["tgt_id"])
            for r in after["data"]["relationships"]
        }
        assert ("SharedCorp", "authored", "PrivilegedMemo") not in after_rels
        assert ("SharedCorp", "filed", "PublicFiling") in after_rels
    finally:
        await _drop_schema(rag, realm)
        admin_conn = await asyncpg.connect(cfg.db_uri)
        try:
            await admin_conn.execute(f"DROP ROLE IF EXISTS {role_name}")
        finally:
            await admin_conn.close()
