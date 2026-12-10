"""Live-PostgreSQL MCP tests for Bayesian Decision Layer tools (evaluate_decision, plan_verifications)."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.mark.asyncio
async def test_mcp_evaluate_decision_and_plan_verifications(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    """Exercise evaluate_decision, plan_verifications (explicit + PGM auto), and empirical-Bayes predict_value."""
    monkeypatch.setenv("RAG_ENABLE_SIGNALS", "1")
    monkeypatch.setenv("RAG_ENABLE_VALUE_LEARNING", "1")
    monkeypatch.setenv("RAG_ENABLE_PGM", "1")
    monkeypatch.setenv("RAG_ENABLE_DOMAIN_TRANSFER", "1")

    # 1. Seed Concept DAG with disjoint Lifestyle vs Healthcare domains.
    await mcp_harness.call(
        "seed_concepts",
        {
            "concepts": [
                {"name": "Lifestyle", "kind": "category", "definition": "Leisure"},
                {"name": "Healthcare", "kind": "category", "definition": "Medicine"},
                {"name": "Restaurant", "kind": "domain", "definition": "Dining venues"},
                {"name": "Doctor", "kind": "domain", "definition": "Physicians"},
            ],
            "hierarchy": [
                {"source": "Restaurant", "target": "Lifestyle", "relation_type": "is_a"},
                {"source": "Doctor", "target": "Healthcare", "relation_type": "is_a"},
            ],
            "associations": [
                {
                    "source": "Lifestyle",
                    "target": "Healthcare",
                    "relation_type": "disjoint_with",
                    "rationale": "Disjoint expertise domains",
                }
            ],
        },
    )

    # 2. Seed entities, recommendations, and two conflicting factual claims for PGM.
    await mcp_harness.call(
        "remember",
        {
            "text": "Alice recommended Osteria and DrSmith. Witness A states CacheSvc uses_cache Redis.",
            "source": "witness",
            "document": "w_a.md",
            "entities": [
                {"name": "Alice", "type": "Person", "description": "Trusted friend"},
                {"name": "Osteria", "type": "Restaurant", "description": "Italian restaurant"},
                {"name": "DrSmith", "type": "Doctor", "description": "Cardiologist"},
                {"name": "BadDiner", "type": "Restaurant", "description": "Unpleasant diner"},
                {"name": "CacheSvc", "type": "Service", "description": "Caching service"},
                {"name": "Redis", "type": "Technology", "description": "In-memory cache"},
            ],
            "triples": [
                {"subject": "Alice", "predicate": "recommended", "object": "Osteria"},
                {"subject": "Alice", "predicate": "recommended", "object": "DrSmith"},
                {"subject": "CacheSvc", "predicate": "uses_cache", "object": "Redis"},
            ],
        },
    )
    await mcp_harness.call(
        "remember",
        {
            "text": "Witness B states CacheSvc uses_cache Memcached.",
            "source": "witness",
            "document": "w_b.md",
            "entities": [
                {"name": "CacheSvc", "type": "Service", "description": "Caching service"},
                {"name": "Memcached", "type": "Technology", "description": "Distributed cache"},
            ],
            "triples": [
                {"subject": "CacheSvc", "predicate": "uses_cache", "object": "Memcached"},
            ],
        },
    )

    # 3. Emit signals and record outcomes for Value Learning + PGM.
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "trust",
            "delta": 1.5,
            "propagate": False,
        },
    )
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "value_credit:restaurant",
            "delta": 1.4,
            "propagate": False,
        },
    )
    for _ in range(3):
        await mcp_harness.call(
            "record_outcome",
            {
                "target": "Osteria",
                "actual_value": 0.90,
                "context": "restaurant",
                "backpropagate": False,
            },
        )
        await mcp_harness.call(
            "record_outcome",
            {
                "target": "BadDiner",
                "actual_value": -0.85,
                "context": "restaurant",
                "backpropagate": False,
            },
        )

    # Boost trust on both conflicting witnesses, declare functional predicate, and solve beliefs.
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": "witness::w_a.md",
            "signal_name": "trust",
            "delta": 1.6,
            "propagate": False,
        },
    )
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": "witness::w_b.md",
            "signal_name": "trust",
            "delta": 1.6,
            "propagate": False,
        },
    )
    await mcp_harness.call(
        "configure_memory_rules",
        {"add_functional_predicates": ["uses_cache"], "include_diagnostics": False},
    )
    await mcp_harness.call("solve_beliefs", {})

    # 4. Call evaluate_decision across ACT, VERIFY, and ABSTAIN.
    act_res = await mcp_harness.call(
        "evaluate_decision",
        {
            "target": "Osteria",
            "kind": "entity",
            "domain": "restaurant",
            "stakes": "low",
            "use_pgm": False,
        },
    )
    assert act_res["action"] == "ACT"
    assert act_res["expected_utility_act"] > 0.5
    assert act_res["tag"].startswith("[decision: ACT")

    verify_res = await mcp_harness.call(
        "evaluate_decision",
        {
            "target": "DrSmith",
            "kind": "entity",
            "domain": "doctor",
            "stakes": "high",
            "use_pgm": False,
        },
    )
    assert verify_res["action"] == "VERIFY"
    assert verify_res["dominant_risk_factor"] == "high_stakes_unverified"
    assert verify_res["net_voi"] > 0.0
    assert verify_res["tag"].startswith("[decision: VERIFY")

    abstain_res = await mcp_harness.call(
        "evaluate_decision",
        {
            "target": "BadDiner",
            "kind": "entity",
            "domain": "restaurant",
            "stakes": "low",
            "use_pgm": False,
        },
    )
    assert abstain_res["action"] == "ABSTAIN"
    assert abstain_res["dominant_risk_factor"] == "negative_utility"
    assert abstain_res["expected_utility_act"] < -0.5

    # 5. Call plan_verifications with explicit candidates.
    explicit_plan = await mcp_harness.call(
        "plan_verifications",
        {
            "candidates": ["Osteria", "DrSmith", "BadDiner"],
            "kind": "entity",
            "domain": "doctor",
            "stakes": "high",
            "budget": 3,
            "use_pgm": False,
        },
    )
    assert explicit_plan["count"] >= 1
    assert any(v["label"] == "DrSmith" for v in explicit_plan["verdicts"])
    assert all(v["net_voi"] > 0.0 for v in explicit_plan["verdicts"])

    # 6. Call plan_verifications with candidates=None (automatic PGM uncertainty queue).
    auto_plan = await mcp_harness.call(
        "plan_verifications",
        {
            "stakes": "medium",
            "budget": 2,
            "use_value_learning": False,
        },
    )
    assert 1 <= auto_plan["count"] <= 2
    assert all(v["action"] == "VERIFY" and v["net_voi"] > 0.0 for v in auto_plan["verdicts"])
    assert any("uses_cache" in v["label"] for v in auto_plan["verdicts"])
