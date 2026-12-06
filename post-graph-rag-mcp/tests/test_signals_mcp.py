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
