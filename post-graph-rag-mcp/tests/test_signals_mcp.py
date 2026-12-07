"""Live-PostgreSQL MCP tests for Signals tools and memory://signals resource."""
from __future__ import annotations

import json
from typing import Any

import pytest


@pytest.mark.asyncio
async def test_mcp_signals_tools_and_resource(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    # Enable signals on the MCP realm before first engine initialization.
    monkeypatch.setenv("RAG_ENABLE_SIGNALS", "1")

    await mcp_harness.call(
        "remember",
        {
            "text": "Alice collaborates closely with Bob on Python systems.",
            "entities": [
                {"name": "Alice", "type": "Person", "description": "Senior engineer"},
                {"name": "Bob", "type": "Person", "description": "Staff engineer"},
            ],
            "triples": [
                {
                    "subject": "Alice",
                    "predicate": "collaborates_with",
                    "object": "Bob",
                    "description": "Close collaborators",
                }
            ],
        },
    )

    # 1. Emit property signal "green" on Alice -> ripples to Bob.
    receipt = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "green",
            "delta": 1.0,
        },
    )
    assert receipt["origin_kind"] == "vertex"
    assert receipt["nodes_updated"] >= 1
    assert receipt["origin_reading"]["value"] > 0.7

    # 2. Rank top entities by "green".
    top = await mcp_harness.call(
        "get_top_by_signal",
        {
            "target_kind": "entity",
            "signal_name": "green",
            "limit": 5,
        },
    )
    names = [item["name"] for item in top["items"]]
    assert names[:2] == ["Alice", "Bob"]
    assert top["items"][0]["score"] > top["items"][1]["score"] > 0.0

    # 3. Infer signals on Bob (both single and all-channel modes).
    inf_single = await mcp_harness.call(
        "infer_signals",
        {"entity_id_or_name": "Bob", "signal_name": "green"},
    )
    assert inf_single["mode"] == "entity_single"
    assert inf_single["inferred_z"] > 0.0

    inf_all = await mcp_harness.call(
        "infer_signals",
        {"entity_id_or_name": "Bob"},
    )
    assert inf_all["mode"] == "entity_all"
    assert "green" in inf_all["signals"]

    # 4. Read memory://signals resource.
    raw_res = await mcp_harness.server.read_resource("memory://signals")
    content_item = raw_res[0] if isinstance(raw_res, (list, tuple)) else raw_res
    raw_text = (
        getattr(content_item, "content", None)
        or getattr(content_item, "text", None)
        or str(content_item)
    )
    res_data = json.loads(raw_text)
    assert res_data["enable_signals"] is True
    assert res_data["signal_scope"] == "space"
    spec_names = {s["name"] for s in res_data["registered_specs"]}
    assert {"trust", "salience", "relevance"} <= spec_names

    # 5. Clear signal on Alice retracts both Alice and Bob.
    cleared = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "green",
        },
    )
    assert cleared["origin_reading"]["direct_z"] == pytest.approx(0.0, abs=1e-6)

    # 6. Document-level signal emit + get_top_by_signal(target_kind="document").
    rag = await mcp_harness.manager.get_rag()
    docs = await rag.store.client.get_vertices("documents", rag.store.realm, space=mcp_harness.config.default_space)
    assert docs
    doc_id = str(docs[0].id)
    doc_receipt = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "document",
            "target_id": doc_id,
            "signal_name": "freshness",
            "delta": 0.9,
            "propagate": True,
        },
    )
    assert doc_receipt["origin_kind"] == "vertex"
    assert doc_receipt["origin_reading"]["value"] > 0.6

    top_docs = await mcp_harness.call(
        "get_top_by_signal",
        {
            "target_kind": "document",
            "signal_name": "freshness",
            "limit": 5,
        },
    )
    assert top_docs["target_kind"] == "document"
    assert len(top_docs["items"]) >= 1
    assert str(top_docs["items"][0]["id"]) == doc_id

    # 7. Clear signal on document, relation, and concept targets.
    cleared_doc = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "document",
            "target_id": doc_id,
            "signal_name": "freshness",
            "propagate": True,
        },
    )
    assert cleared_doc["origin_reading"]["direct_z"] == pytest.approx(0.0, abs=1e-6)

    # Relation signal emit + clear.
    recalled = await mcp_harness.call(
        "recall",
        {
            "question": "Who does Alice collaborate with?",
            "entity_keywords": ["Alice"],
        },
    )
    assert recalled["relationships"]
    edge_id = mcp_harness.edge_id(recalled["relationships"][0])
    rel_receipt = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "relation",
            "target_id": edge_id,
            "signal_name": "trust",
            "delta": 0.8,
            "propagate": True,
        },
    )
    assert rel_receipt["origin_reading"]["value"] > 0.5
    cleared_rel = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "relation",
            "target_id": edge_id,
            "signal_name": "trust",
            "propagate": True,
        },
    )
    assert cleared_rel["origin_reading"]["direct_z"] == pytest.approx(0.0, abs=1e-6)

    # Concept signal emit + clear.
    await mcp_harness.call(
        "seed_concepts",
        {
            "concepts": [
                {
                    "name": "EngineeringTeam",
                    "kind": "taxonomic",
                    "definition": "Software engineering staff.",
                }
            ]
        },
    )
    con_receipt = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "concept",
            "target_id": "EngineeringTeam",
            "signal_name": "relevance",
            "delta": 0.75,
            "propagate": True,
        },
    )
    assert con_receipt["origin_reading"]["value"] > 0.5
    cleared_con = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "concept",
            "target_id": "EngineeringTeam",
            "signal_name": "relevance",
            "propagate": True,
        },
    )
    assert cleared_con["origin_reading"]["direct_z"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.asyncio
async def test_mcp_source_signal_emit_and_clear(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    """Verify emit_signal and clear_signal with target_kind='source' across multiple chunks."""
    monkeypatch.setenv("RAG_ENABLE_SIGNALS", "1")

    shared_source = "docs/security-runbook.md"
    doc1 = await mcp_harness.call(
        "remember",
        {
            "text": "GatewayService validates JWT signatures via KeyManager.",
            "source": shared_source,
            "document": "part-1",
            "entities": [
                {"name": "GatewayService", "type": "Service", "description": "API gateway"},
                {"name": "KeyManager", "type": "Service", "description": "Signing keys"},
            ],
            "triples": [
                {
                    "subject": "GatewayService",
                    "predicate": "depends_on",
                    "object": "KeyManager",
                    "description": "Validates JWT signatures",
                }
            ],
        },
    )
    doc2 = await mcp_harness.call(
        "remember",
        {
            "text": "AuditService archives token verification logs in ColdStore.",
            "source": shared_source,
            "document": "part-2",
            "entities": [
                {"name": "AuditService", "type": "Service", "description": "Audit logger"},
                {"name": "ColdStore", "type": "Service", "description": "Archive store"},
            ],
            "triples": [
                {
                    "subject": "AuditService",
                    "predicate": "uses_database",
                    "object": "ColdStore",
                    "description": "Archives token verification logs",
                }
            ],
        },
    )
    assert doc1["doc_key"] != doc2["doc_key"]

    # Emit signal across every chunk sharing the same source, propagating to mentioned entities.
    emitted = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": shared_source,
            "signal_name": "trust",
            "delta": 1.0,
            "propagate": True,
        },
    )
    assert emitted["target_kind"] == "source"
    assert emitted["target_id"] == shared_source
    assert emitted["signal_name"] == "trust"
    assert emitted["chunks_updated"] == 2
    assert emitted["nodes_updated"] >= 2
    assert len(emitted["receipts"]) == 2
    assert all(r["origin_reading"]["value"] > 0.7 for r in emitted["receipts"])

    # Both source chunks should appear at the top of document signal rankings.
    top_docs = await mcp_harness.call(
        "get_top_by_signal",
        {
            "target_kind": "document",
            "signal_name": "trust",
            "limit": 5,
        },
    )
    assert len(top_docs["items"]) >= 2
    assert all(item["source"] == shared_source for item in top_docs["items"][:2])

    # Mentioned entities should have received propagated trust signal.
    top_ents = await mcp_harness.call(
        "get_top_by_signal",
        {
            "target_kind": "entity",
            "signal_name": "trust",
            "limit": 10,
        },
    )
    ent_names = {item["name"] for item in top_ents["items"]}
    assert "GatewayService" in ent_names
    assert "AuditService" in ent_names

    # Clear signal by source retracts direct signal on both chunks and cancels ripples.
    cleared = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "source",
            "target_id": shared_source,
            "signal_name": "trust",
            "propagate": True,
        },
    )
    assert cleared["target_kind"] == "source"
    assert cleared["target_id"] == shared_source
    assert cleared["chunks_updated"] == 2
    assert len(cleared["receipts"]) == 2
    assert all(
        r["origin_reading"]["direct_z"] == pytest.approx(0.0, abs=1e-6)
        for r in cleared["receipts"]
    )

    # Emit and clear by single doc_key should target exactly 1 chunk.
    single_emit = await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": doc1["doc_key"],
            "signal_name": "salience",
            "delta": 0.9,
            "propagate": False,
        },
    )
    assert single_emit["chunks_updated"] == 1
    single_clear = await mcp_harness.call(
        "clear_signal",
        {
            "target_kind": "source",
            "target_id": doc1["doc_key"],
            "signal_name": "salience",
            "propagate": False,
        },
    )
    assert single_clear["chunks_updated"] == 1
    assert single_clear["receipts"][0]["origin_reading"]["direct_z"] == pytest.approx(
        0.0, abs=1e-6
    )
