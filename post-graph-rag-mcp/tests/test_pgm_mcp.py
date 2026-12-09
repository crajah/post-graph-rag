"""Live-PostgreSQL MCP tests for Probabilistic Graph Model tools and recall/recall_as_of parity."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import pytest


@pytest.mark.asyncio
async def test_mcp_pgm_recall_and_batch_tools(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    """Verify recall(use_pgm=...), recall_as_of(use_pgm=...), solve_beliefs,
    most_uncertain_facts, and source_reliability end-to-end via MCP."""
    monkeypatch.setenv("RAG_ENABLE_PGM", "1")
    monkeypatch.setenv("RAG_ENABLE_SIGNALS", "1")

    # 1. Remember two conflicting claims on a non-functional-yet predicate so both coexist,
    # plus one isolated unverified claim.
    r1 = await mcp_harness.call(
        "remember",
        {
            "text": "Witness A states AlphaService uses_cache Redis.",
            "source": "witness",
            "document": "witness_a.md",
            "entities": [
                {"name": "AlphaService", "type": "Service", "description": "Core service"},
                {"name": "Redis", "type": "Technology", "description": "In-memory cache"},
            ],
            "triples": [
                {
                    "subject": "AlphaService",
                    "predicate": "uses_cache",
                    "object": "Redis",
                    "description": "Witness A claim",
                }
            ],
        },
    )
    assert r1["relations_written"] == 1

    await asyncio.sleep(0.05)
    wm_after_first = datetime.now(timezone.utc).isoformat()
    await asyncio.sleep(0.05)

    await mcp_harness.call(
        "remember",
        {
            "text": "Witness B states AlphaService uses_cache Memcached.",
            "source": "witness",
            "document": "witness_b.md",
            "entities": [
                {"name": "AlphaService", "type": "Service", "description": "Core service"},
                {"name": "Memcached", "type": "Technology", "description": "Distributed cache"},
            ],
            "triples": [
                {
                    "subject": "AlphaService",
                    "predicate": "uses_cache",
                    "object": "Memcached",
                    "description": "Witness B claim",
                }
            ],
        },
    )
    await mcp_harness.call(
        "remember",
        {
            "text": "Unknown draft notes AlphaService logs_to Stdout.",
            "source": "drafts",
            "document": "unknown_note.md",
            "entities": [
                {"name": "AlphaService", "type": "Service", "description": "Core service"},
                {"name": "Stdout", "type": "Technology", "description": "Standard output"},
            ],
            "triples": [
                {
                    "subject": "AlphaService",
                    "predicate": "logs_to",
                    "object": "Stdout",
                    "description": "Unverified note",
                }
            ],
        },
    )

    # Boost trust on both witnesses via Signals MCP tool
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": "witness::witness_a.md",
            "signal_name": "trust",
            "delta": 1.5,
            "propagate": False,
        },
    )
    await mcp_harness.call(
        "emit_signal",
        {
            "target_kind": "source",
            "target_id": "witness::witness_b.md",
            "signal_name": "trust",
            "delta": 1.5,
            "propagate": False,
        },
    )

    # Mark uses_cache as functional for probabilistic mutex resolution
    await mcp_harness.call(
        "configure_memory_rules",
        {"add_functional_predicates": ["uses_cache"], "include_diagnostics": False},
    )

    # 2. recall with use_pgm=False (default) produces ZERO PGM fields
    baseline = await mcp_harness.call(
        "recall",
        {
            "question": "What cache does AlphaService use?",
            "entity_keywords": ["AlphaService"],
        },
    )
    assert "pgm" not in baseline["metadata"]
    assert baseline["relationships"]
    for rel in baseline["relationships"]:
        assert "posterior_prob" not in rel
        assert "conflict_score" not in rel

    # 3. recall with use_pgm=True attaches calibrated posterior_prob, entropy_bits,
    # conflict_score, and source_reliabilities
    with_pgm = await mcp_harness.call(
        "recall",
        {
            "question": "What cache does AlphaService use?",
            "entity_keywords": ["AlphaService"],
            "use_pgm": True,
            "include_beliefs_in_context": True,
        },
    )
    assert "pgm" in with_pgm["metadata"]
    assert with_pgm["metadata"]["pgm"]["converged"] is True
    by_obj = {r["object"]: r for r in with_pgm["relationships"]}
    assert "Redis" in by_obj and "Memcached" in by_obj and "Stdout" in by_obj
    assert by_obj["Redis"]["conflict_score"] > 0.35
    assert by_obj["Memcached"]["conflict_score"] > 0.35
    assert by_obj["Stdout"]["conflict_score"] < 0.05
    assert abs(by_obj["Stdout"]["posterior_prob"] - 0.50) < 1e-4

    # 4. recall_as_of(use_pgm=True) respects as_believed_at watermark (no future witness_b!)
    hist = await mcp_harness.call(
        "recall_as_of",
        {
            "question": "What cache did AlphaService use?",
            "as_believed_at": wm_after_first,
            "entity_keywords": ["AlphaService"],
            "use_pgm": True,
        },
    )
    assert len(hist["relationships"]) == 1
    assert hist["relationships"][0]["object"] == "Redis"
    # No future Memcached competitor at wm_after_first -> low conflict, high posterior!
    assert hist["relationships"][0]["conflict_score"] < 0.05
    assert hist["relationships"][0]["posterior_prob"] > 0.70

    # 5. Batch MCP tools: solve_beliefs, most_uncertain_facts, source_reliability
    solved = await mcp_harness.call("solve_beliefs", {})
    assert solved["converged"] is True
    assert solved["num_variables"] >= 6

    uncertain = await mcp_harness.call("most_uncertain_facts", {"limit": 10, "min_conflict": 0.35})
    assert uncertain["count"] == 2
    assert {f["object"] for f in uncertain["facts"]} == {"Redis", "Memcached"}

    all_sources = await mcp_harness.call("source_reliability", {})
    assert all_sources["count"] == 3
    one_source = await mcp_harness.call("source_reliability", {"doc_key": "witness::witness_a.md"})
    assert one_source["source"] is not None
    assert one_source["source"]["expected_reliability"] > 0.65
