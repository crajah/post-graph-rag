"""Live-PostgreSQL MCP tests for Phase 2 Ontology Discovery, Governance & Auditing tools/resource."""
from __future__ import annotations

import json
from typing import Any

import pytest


async def test_mcp_ontology_apply_get_resource_and_zero_key_audit(mcp_harness: Any) -> None:
    await mcp_harness.call(
        "remember",
        {
            "text": "BillingService connects to PostgreSQL via uses_auth mistakenly.",
            "entities": [
                {"name": "BillingService", "type": "Service", "description": "Billing microservice"},
                {"name": "PostgreSQL", "type": "Technology", "description": "Relational database"},
            ],
            "triples": [
                {
                    "subject": "BillingService",
                    "predicate": "uses_auth",
                    "object": "PostgreSQL",
                    "description": "Erroneous range test",
                }
            ],
        },
    )

    await mcp_harness.call(
        "seed_concepts",
        {
            "concepts": [
                {
                    "name": "Service",
                    "kind": "taxonomic",
                    "locked": True,
                    "slots": [
                        {
                            "name": "auth_provider",
                            "predicates": ["uses_auth"],
                            "expected_range_concept": "Authentication Provider",
                            "required": True,
                        }
                    ],
                },
                {"name": "Authentication Provider", "kind": "taxonomic", "locked": True},
                {"name": "Database Engine", "kind": "taxonomic", "locked": True},
            ],
            "associations": [
                {
                    "source": "Service",
                    "target": "Database Engine",
                    "relation_type": "disjoint_with",
                    "rationale": "Disjoint categories.",
                }
            ],
        },
    )
    await mcp_harness.call(
        "ground_to_concept",
        {"target_kind": "entity", "target_id_or_name": "BillingService", "concept": "Service"},
    )
    await mcp_harness.call(
        "ground_to_concept",
        {"target_kind": "entity", "target_id_or_name": "PostgreSQL", "concept": "Database Engine"},
    )

    # Apply a proposal directly (works in zero-key mode!)
    applied = await mcp_harness.call(
        "apply_ontology",
        {
            "proposal": {
                "space": "default",
                "functional_predicates": [
                    {"predicate": "uses_auth", "confidence": 0.95}
                ],
                "predicate_signatures": [
                    {
                        "signature": {
                            "predicate": "uses_auth",
                            "domain_concept": "Service",
                            "range_concept": "Authentication Provider",
                            "cardinality": "single",
                        },
                        "confidence": 0.95,
                    }
                ],
            }
        },
    )
    assert applied["ontology_version"] == 1
    assert "uses_auth" in applied["functional_predicates_added"]

    # Inspect via get_ontology tool and memory://ontology resource
    spec = await mcp_harness.call("get_ontology", {})
    assert spec["version"] == 1
    assert "uses_auth" in spec["functional_predicates"]
    assert "uses_auth" in spec["predicate_signatures"]

    raw_res = await mcp_harness.server.read_resource("memory://ontology")
    content_item = raw_res[0] if isinstance(raw_res, (list, tuple)) else raw_res
    raw_text = getattr(content_item, "content", None) or getattr(content_item, "text", None) or str(content_item)
    res_spec = json.loads(raw_text)
    assert res_spec["version"] == 1

    # Zero-key audit_ontology defaults include_llm_analysis=False and finds both slot gap & signature violation
    audit = await mcp_harness.call("audit_ontology", {})
    assert audit["llm_analyzed"] is False
    assert any(g["entity_name"] == "BillingService" and g["slot_name"] == "auth_provider" for g in audit["slot_gaps"])
    assert any(v["subject_name"] == "BillingService" and v["object_name"] == "PostgreSQL" for v in audit["signature_violations"])

    # discover_ontology requires OPENAI_API_KEY in zero-key mode
    with pytest.raises(Exception, match="OPENAI_API_KEY"):
        await mcp_harness.call("discover_ontology", {})
