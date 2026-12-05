"""Live-PostgreSQL MCP tests for Phase 2 Concept Overlay tools, resources, and recall integration."""
from __future__ import annotations

import json
from typing import Any

import pytest


async def test_mcp_seed_ground_inspect_hierarchy_resource_and_recall(mcp_harness: Any) -> None:
    # 1. Remember concrete facts with a temporal validity window
    rem = await mcp_harness.call(
        "remember",
        {
            "text": "AuthService used Clerk from 2023 to 2024 and migrated to BetterAuth in 2025.",
            "entities": [
                {"name": "AuthService", "type": "Service", "description": "Authentication service"},
                {"name": "Clerk", "type": "Technology", "description": "Managed auth provider"},
                {"name": "BetterAuth", "type": "Technology", "description": "Self-hosted auth library"},
            ],
            "triples": [
                {
                    "subject": "AuthService",
                    "predicate": "uses_auth",
                    "object": "Clerk",
                    "valid_from": "2023-01-01",
                    "valid_to": "2024-12-31",
                    "functional": True,
                },
                {
                    "subject": "AuthService",
                    "predicate": "uses_auth",
                    "object": "BetterAuth",
                    "valid_from": "2025-01-01",
                    "functional": True,
                },
            ],
        },
    )
    assert rem["entities_written"] >= 3

    # 2. Seed a rich concept hierarchy + lateral contrasts_with link (zero-key mode!)
    seeded = await mcp_harness.call(
        "seed_concepts",
        {
            "concepts": [
                {
                    "name": "Security Architecture",
                    "kind": "thematic",
                    "definition": "Security controls and authentication design.",
                    "locked": True,
                },
                {
                    "name": "Authentication Provider",
                    "aliases": ["Auth Provider"],
                    "kind": "taxonomic",
                    "definition": "Libraries and services managing login and sessions.",
                    "scope_in": "Clerk, BetterAuth, Auth0.",
                    "locked": True,
                },
                {
                    "name": "Custom JWT Auth",
                    "kind": "mechanism",
                    "definition": "Hand-rolled JWT token authentication.",
                },
            ],
            "hierarchy": [
                {
                    "source": "Authentication Provider",
                    "target": "Security Architecture",
                    "relation_type": "part_of",
                    "rationale": "Authentication belongs under security architecture.",
                }
            ],
            "associations": [
                {
                    "source": "Authentication Provider",
                    "target": "Custom JWT Auth",
                    "relation_type": "contrasts_with",
                    "rationale": "Adopted auth frameworks vs custom JWT signing.",
                }
            ],
        },
    )
    assert seeded["concepts_seeded"] == 3
    assert seeded["hierarchy_links"] == 1
    assert seeded["association_links"] == 1

    # 3. Ground concrete entities to Authentication Provider
    g1 = await mcp_harness.call(
        "ground_to_concept",
        {
            "target_kind": "entity",
            "target_id_or_name": "BetterAuth",
            "concept": "Authentication Provider",
            "relation_type": "instance_of",
            "rationale": "BetterAuth handles auth and sessions.",
        },
    )
    assert g1["relation_type"] == "instance_of"

    # 4. List, inspect, hierarchy, and memory://concepts resource
    listed = await mcp_harness.call("list_concepts", {})
    assert listed["count"] == 3

    inspected = await mcp_harness.call("inspect_concept", {"name_or_id": "Auth Provider"})
    assert inspected["found"] is True
    assert inspected["concept"]["name"] == "Authentication Provider"
    assert any(e["name"] == "BetterAuth" for e in inspected["concept"]["grounding"]["entities"])

    hier = await mcp_harness.call("get_concept_hierarchy", {})
    assert len(hier["nodes"]) == 3
    assert len(hier["hierarchy"]) == 1
    assert len(hier["associations"]) == 1

    raw_res = await mcp_harness.server.read_resource("memory://concepts")
    content_item = raw_res[0] if isinstance(raw_res, (list, tuple)) else raw_res
    raw_text = getattr(content_item, "content", None) or getattr(content_item, "text", None) or str(content_item)
    parsed_res = json.loads(raw_text)
    assert len(parsed_res["nodes"]) == 3

    # 5. recall(..., use_concepts=True) returns bridged concepts
    rec = await mcp_harness.call(
        "recall",
        {
            "question": "Security Architecture",
            "theme_keywords": ["Security Architecture"],
            "use_concepts": True,
        },
    )
    assert len(rec["concepts"]) >= 1
    assert any(c["name"] == "Security Architecture" for c in rec["concepts"])

    # 6. recall_as_of(..., use_concepts=True) suppresses dossiers while bridging temporally
    rec_hist = await mcp_harness.call(
        "recall_as_of",
        {
            "question": "Security Architecture",
            "as_of": "2024-06-01",
            "theme_keywords": ["Security Architecture"],
            "use_concepts": True,
        },
    )
    assert all(c["dossier"] is None for c in rec_hist["concepts"])

    # 7. build_concepts requires OPENAI_API_KEY in zero-key mode
    with pytest.raises(Exception, match="OPENAI_API_KEY"):
        await mcp_harness.call("build_concepts", {})
