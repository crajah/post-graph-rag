"""Live-PostgreSQL MCP tests for Domain-Scoped Transferable Trust tools and options."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.mark.asyncio
async def test_mcp_infer_domain_trust_and_value_domain_transfer(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    """Exercise infer_domain_trust and opt-in use_domain_transfer on predict_value / record_outcome."""
    monkeypatch.setenv("RAG_ENABLE_VALUE_LEARNING", "1")
    monkeypatch.setenv("RAG_ENABLE_SIGNALS", "1")

    # 1. Seed Concept DAG with Lifestyle/Healthcare hierarchy, overlap, and hard disjoint_with barrier.
    await mcp_harness.call(
        "seed_concepts",
        {
            "concepts": [
                {"name": "Lifestyle", "kind": "category", "definition": "Leisure and taste"},
                {"name": "Healthcare", "kind": "category", "definition": "Clinical medicine"},
                {"name": "Restaurant", "kind": "domain", "definition": "Dining venues"},
                {"name": "Movie", "kind": "domain", "definition": "Cinema and films"},
                {"name": "Doctor", "kind": "domain", "definition": "Physicians"},
            ],
            "hierarchy": [
                {"source": "Restaurant", "target": "Lifestyle", "relation_type": "is_a"},
                {"source": "Movie", "target": "Lifestyle", "relation_type": "is_a"},
                {"source": "Doctor", "target": "Healthcare", "relation_type": "is_a"},
            ],
            "associations": [
                {
                    "source": "Restaurant",
                    "target": "Movie",
                    "relation_type": "overlaps_with",
                    "rationale": "Overlapping leisure taste",
                },
                {
                    "source": "Lifestyle",
                    "target": "Healthcare",
                    "relation_type": "disjoint_with",
                    "rationale": "Disjoint expertise domains",
                },
            ],
        },
    )

    # 2. Seed Alice recommending Osteria (restaurant), IndieFilm (movie), and DrSmith (doctor).
    await mcp_harness.call(
        "remember",
        {
            "text": "Alice recommended Osteria, IndieFilm, and DrSmith.",
            "source": "notes",
            "document": "alice_recs",
            "entities": [
                {"name": "Alice", "type": "Person", "description": "Trusted friend"},
                {"name": "Osteria", "type": "Restaurant", "description": "Italian restaurant"},
                {"name": "IndieFilm", "type": "Movie", "description": "Independent film"},
                {"name": "DrSmith", "type": "Doctor", "description": "Cardiologist"},
            ],
            "triples": [
                {"subject": "Alice", "predicate": "recommended", "object": "Osteria"},
                {"subject": "Alice", "predicate": "recommended", "object": "IndieFilm"},
                {"subject": "Alice", "predicate": "recommended", "object": "DrSmith"},
            ],
        },
    )

    # 3. Emit Alice's baseline integrity trust (~0.90) and direct restaurant competence (~0.85).
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "trust",
            "delta": 1.472219,
            "propagate": False,
        },
    )
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "entity",
            "target_id": "Alice",
            "signal_name": "value_credit:restaurant",
            "delta": 1.256153,
            "propagate": False,
        },
    )

    # 4. Call infer_domain_trust on restaurant (direct), movie (transferred), and doctor (disjoint + high stakes).
    r_rest = await mcp_harness.call(
        "infer_domain_trust",
        {"target": "Alice", "domain": "restaurant"},
    )
    r_movie = await mcp_harness.call(
        "infer_domain_trust",
        {"target": "Alice", "domain": "movie"},
    )
    r_doc = await mcp_harness.call(
        "infer_domain_trust",
        {
            "target": "Alice",
            "domain": "doctor",
            "domain_stakes": {"healthcare": "high"},
        },
    )

    assert r_rest["competence_trust"] == pytest.approx(0.85, abs=1e-2)
    assert r_rest["integrity_trust"] == pytest.approx(0.90, abs=1e-2)
    assert 0.45 < r_movie["competence_trust"] < r_rest["competence_trust"]
    assert r_movie["transferred_competence"] is not None
    assert r_doc["competence_trust"] == 0.0
    assert r_doc["effective_trust"] == 0.0
    assert r_doc["integrity_trust"] == pytest.approx(0.90, abs=1e-2)
    assert r_doc["high_stakes_unverified"] is True

    # 5. predict_value with use_domain_transfer=True transfers restaurant -> movie cleanly,
    # and record_outcome with use_domain_transfer=True updates only value_credit:movie!
    pred_rest = await mcp_harness.call(
        "predict_value",
        {
            "target": "Osteria",
            "kind": "entity",
            "context": "restaurant",
            "use_domain_transfer": True,
        },
    )
    pred_movie = await mcp_harness.call(
        "predict_value",
        {
            "target": "IndieFilm",
            "kind": "entity",
            "context": "movie",
            "use_domain_transfer": True,
        },
    )
    assert pred_rest["predicted_value"] > pred_movie["predicted_value"] > 0.10
    assert pred_movie["domain_trust"] is not None
    assert "restaurant" in pred_movie["domain_trust"]["transferred_from_domains"]

    rec_movie = await mcp_harness.call(
        "record_outcome",
        {
            "target": "IndieFilm",
            "actual_value": -0.80,
            "kind": "entity",
            "context": "movie",
            "use_domain_transfer": True,
        },
    )
    updated_channels = {u["channel"] for u in rec_movie["credit_updates"]}
    assert "value_credit:movie" in updated_channels
    assert "value_credit" not in updated_channels
    assert "value_credit:restaurant" not in updated_channels
