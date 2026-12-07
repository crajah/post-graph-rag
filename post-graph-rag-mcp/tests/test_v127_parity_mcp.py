"""Live-PostgreSQL MCP tests for post-graph-rag v1.27.0 parity features.

Covers:
- tombstone_document (UPDATE-only zero-DELETE retirement)
- include_provenance=True on recall and recall_as_of (source_doc_keys)
- RAG_INCLUDE_PROVENANCE environment variable passthrough and per-call override
- distance and similarity passthrough on returned entities and chunks
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

import pytest


@pytest.mark.asyncio
async def test_tombstone_document_retires_chunks_and_relations_without_delete(
    mcp_harness: Any,
) -> None:
    doc_a = await mcp_harness.call(
        "remember",
        {
            "text": "LegacyService uses MongoDB for ephemeral session state.",
            "source": "docs/adr/0001-legacy.md",
            "document": "0001-legacy",
            "entities": [
                {"name": "LegacyService", "type": "Service", "description": "Old service"},
                {"name": "MongoDB", "type": "Technology", "description": "Document store"},
            ],
            "triples": [
                {
                    "subject": "LegacyService",
                    "predicate": "uses_database",
                    "object": "MongoDB",
                    "description": "Ephemeral session storage",
                }
            ],
        },
    )
    doc_b = await mcp_harness.call(
        "remember",
        {
            "text": "BillingService uses PostgreSQL for ledger accounting.",
            "source": "docs/adr/0002-billing.md",
            "document": "0002-billing",
            "entities": [
                {"name": "BillingService", "type": "Service", "description": "Billing service"},
                {"name": "PostgreSQL", "type": "Technology", "description": "Relational DB"},
            ],
            "triples": [
                {
                    "subject": "BillingService",
                    "predicate": "uses_database",
                    "object": "PostgreSQL",
                    "description": "Ledger storage",
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="doc_key"):
        await mcp_harness.call("tombstone_document", {"doc_key": "   "})

    receipt = await mcp_harness.call(
        "tombstone_document",
        {
            "doc_key": doc_a["doc_key"],
            "reason": "superseded_retention_policy",
        },
    )
    assert receipt["doc_key"] == doc_a["doc_key"]
    assert receipt["reason"] == "superseded_retention_policy"
    assert receipt["watermark"]
    assert receipt["chunks"] == 1
    assert receipt["mentions"] >= 1
    assert receipt["relations_withdrawn"] >= 1
    assert receipt["dormant"] >= 1

    # Re-tombstoning the same doc_key is an idempotent no-op.
    second = await mcp_harness.call(
        "tombstone_document",
        {"doc_key": doc_a["doc_key"]},
    )
    assert second["chunks"] == 0
    assert second["relations_withdrawn"] == 0

    # Tombstoned document and its sole-source relation must be excluded from recall.
    legacy_recall = await mcp_harness.call(
        "recall",
        {
            "question": "Which database does LegacyService use?",
            "entity_keywords": ["LegacyService"],
            "include_provenance": True,
        },
    )
    assert not any(
        mcp_harness.subject(r) == "LegacyService" and mcp_harness.object(r) == "MongoDB"
        for r in legacy_recall["relationships"]
    )
    assert not any(
        "LegacyService" in mcp_harness.chunk_text(c) for c in legacy_recall["chunks"]
    )

    # Unrelated live document remains intact and retrievable with provenance.
    billing_recall = await mcp_harness.call(
        "recall",
        {
            "question": "Which database does BillingService use?",
            "entity_keywords": ["BillingService"],
            "include_provenance": True,
        },
    )
    billing_rels = [
        r
        for r in billing_recall["relationships"]
        if mcp_harness.subject(r) == "BillingService" and mcp_harness.object(r) == "PostgreSQL"
    ]
    assert len(billing_rels) == 1
    assert doc_b["doc_key"] in billing_rels[0]["source_doc_keys"]


@pytest.mark.asyncio
async def test_recall_and_recall_as_of_provenance_and_distance_similarity(
    mcp_harness_factory: Callable[..., Any],
) -> None:
    harness = mcp_harness_factory(preset="engineering")

    doc_v1 = await harness.call(
        "remember",
        {
            "text": "AuthService used Clerk for authentication starting 2025-01-01.",
            "source": "docs/adr/0001-auth.md",
            "document": "0001-auth",
            "entities": [
                {"name": "AuthService", "type": "Service", "description": "Auth backend"},
                {"name": "Clerk", "type": "Technology", "description": "Hosted auth"},
            ],
            "triples": [
                {
                    "subject": "AuthService",
                    "predicate": "uses_auth",
                    "object": "Clerk",
                    "valid_from": "2025-01-01",
                    "valid_to": "2025-05-31",
                }
            ],
        },
    )
    wm_before_migration = doc_v1["recorded_at_watermark"]

    await asyncio.sleep(0.03)

    doc_v2 = await harness.call(
        "remember",
        {
            "text": "AuthService migrated to BetterAuth on 2025-06-01.",
            "source": "docs/adr/0002-betterauth.md",
            "document": "0002-betterauth",
            "entities": [
                {"name": "AuthService", "type": "Service", "description": "Auth backend"},
                {"name": "BetterAuth", "type": "Technology", "description": "TS auth lib"},
            ],
            "triples": [
                {
                    "subject": "AuthService",
                    "predicate": "uses_auth",
                    "object": "BetterAuth",
                    "valid_from": "2025-06-01",
                }
            ],
        },
    )

    # 1. Default recall (include_provenance omitted, env unset): no source_doc_keys,
    #    but distance and similarity are surfaced on returned chunks and entities.
    default_rec = await harness.call(
        "recall",
        {
            "question": "Which auth provider does AuthService use?",
            "entity_keywords": ["AuthService"],
        },
    )
    assert default_rec["relationships"]
    assert default_rec["entities"]
    assert default_rec["chunks"]
    assert all("source_doc_keys" not in r for r in default_rec["relationships"])
    assert all("source_doc_keys" not in e for e in default_rec["entities"])

    for chunk in default_rec["chunks"]:
        assert "distance" in chunk and "similarity" in chunk
        assert isinstance(chunk["distance"], float)
        assert isinstance(chunk["similarity"], float)
        assert chunk["similarity"] == pytest.approx(1.0 - chunk["distance"], abs=1e-6)

    for ent in default_rec["entities"]:
        assert "distance" in ent and "similarity" in ent
        assert isinstance(ent["distance"], float)
        assert isinstance(ent["similarity"], float)
        assert ent["similarity"] == pytest.approx(1.0 - ent["distance"], abs=1e-6)

    # 2. recall(..., include_provenance=True) attaches source_doc_keys on entities & relations.
    prov_rec = await harness.call(
        "recall",
        {
            "question": "Which auth provider does AuthService use?",
            "entity_keywords": ["AuthService"],
            "include_provenance": True,
        },
    )
    betterauth_rels = [
        r
        for r in prov_rec["relationships"]
        if harness.subject(r) == "AuthService" and harness.object(r) == "BetterAuth"
    ]
    assert len(betterauth_rels) == 1
    assert doc_v2["doc_key"] in betterauth_rels[0]["source_doc_keys"]

    auth_ents = [e for e in prov_rec["entities"] if e["name"] == "AuthService"]
    assert auth_ents
    assert doc_v1["doc_key"] in auth_ents[0]["source_doc_keys"]
    assert doc_v2["doc_key"] in auth_ents[0]["source_doc_keys"]

    # 3. recall_as_of(..., include_provenance=True) attaches source_doc_keys and distance/similarity.
    as_of_rec = await harness.call(
        "recall_as_of",
        {
            "question": "Which auth provider did AuthService use in March 2025?",
            "as_of": "2025-03-15",
            "entity_keywords": ["AuthService"],
            "include_provenance": True,
        },
    )
    clerk_rels = [
        r
        for r in as_of_rec["relationships"]
        if harness.subject(r) == "AuthService" and harness.object(r) == "Clerk"
    ]
    assert len(clerk_rels) == 1
    assert doc_v1["doc_key"] in clerk_rels[0]["source_doc_keys"]
    assert any(
        "source_doc_keys" in e and doc_v1["doc_key"] in e["source_doc_keys"]
        for e in as_of_rec["entities"]
    )
    assert all(
        "distance" in c
        and "similarity" in c
        and c["similarity"] == pytest.approx(1.0 - c["distance"], abs=1e-6)
        for c in as_of_rec["chunks"]
    )

    believed_rec = await harness.call(
        "recall_as_of",
        {
            "question": "What did we believe AuthService used before the migration?",
            "as_believed_at": wm_before_migration,
            "entity_keywords": ["AuthService"],
            "include_provenance": True,
        },
    )
    believed_clerk = [
        r
        for r in believed_rec["relationships"]
        if harness.subject(r) == "AuthService" and harness.object(r) == "Clerk"
    ]
    assert len(believed_clerk) == 1
    assert doc_v1["doc_key"] in believed_clerk[0]["source_doc_keys"]


@pytest.mark.asyncio
async def test_rag_include_provenance_env_passthrough_and_override(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness_factory: Callable[..., Any],
) -> None:
    monkeypatch.setenv("RAG_INCLUDE_PROVENANCE", "1")
    harness = mcp_harness_factory(preset="engineering")

    stored = await harness.call(
        "remember",
        {
            "text": "QueueWorker uses Redis for background job coordination.",
            "source": "docs/adr/0010-queue.md",
            "document": "0010-queue",
            "entities": [
                {"name": "QueueWorker", "type": "Service", "description": "Background worker"},
                {"name": "Redis", "type": "Technology", "description": "In-memory broker"},
            ],
            "triples": [
                {
                    "subject": "QueueWorker",
                    "predicate": "uses_queue",
                    "object": "Redis",
                    "description": "Job broker",
                }
            ],
        },
    )

    # Omitting include_provenance inherits RAG_INCLUDE_PROVENANCE=1 from RAGConfig.
    rec_default = await harness.call(
        "recall",
        {
            "question": "What queue broker does QueueWorker use?",
            "entity_keywords": ["QueueWorker"],
        },
    )
    matched_rels = [
        r
        for r in rec_default["relationships"]
        if harness.subject(r) == "QueueWorker" and harness.object(r) == "Redis"
    ]
    assert len(matched_rels) == 1
    assert stored["doc_key"] in matched_rels[0]["source_doc_keys"]
    assert any(
        "source_doc_keys" in e and stored["doc_key"] in e["source_doc_keys"]
        for e in rec_default["entities"]
    )

    # Explicit include_provenance=False still disables provenance per query.
    rec_disabled = await harness.call(
        "recall",
        {
            "question": "What queue broker does QueueWorker use?",
            "entity_keywords": ["QueueWorker"],
            "include_provenance": False,
        },
    )
    assert all("source_doc_keys" not in r for r in rec_disabled["relationships"])
    assert all("source_doc_keys" not in e for e in rec_disabled["entities"])
