"""Unit tests for GraphRAG.agentic_query() multi-step agentic search loop."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from post_graph_rag import GraphRAG, QueryParam, RAGConfig


@pytest.mark.asyncio
async def test_agentic_query_multi_step_merge_and_chronological_sort() -> None:
    rag = GraphRAG(RAGConfig(model="fake-model", embedding_dim=8))

    # Mock query_data across 3 distinct queries returning overlapping + distinct sessions
    async def fake_query_data(q: str, param: QueryParam):
        ql = q.lower()
        if "pottery" in ql:
            return {
                "data": {
                    "chunks": [
                        {
                            "chunk_id": "c12",
                            "content": "[Conversation on Saturday, 15 July 2023] Melanie: We made pottery.",
                            "metadata": {"document": "session_12_2023-07-15"},
                        }
                    ],
                    "entities": [{"entity_name": "Melanie", "entity_type": "Person", "description": "Artist"}],
                    "relationships": [
                        {
                            "src_id": "Melanie",
                            "tgt_id": "Pottery",
                            "relation_type": "did_activity",
                            "description": "Made clay cup",
                            "valid_from": "2023-07-14",
                            "valid_to": None,
                        }
                    ],
                    "communities": [],
                    "concepts": [],
                    "references": [{"id": "c12"}],
                },
                "metadata": {"keywords": {}},
            }
        return {
            "data": {
                "chunks": [
                    {
                        "chunk_id": "c3",
                        "content": "[Conversation on Friday, 9 June 2023] Melanie: We went camping.",
                        "metadata": {"document": "session_3_2023-06-09"},
                    }
                ],
                "entities": [{"entity_name": "Melanie", "entity_type": "Person", "description": "Artist"}],
                "relationships": [
                    {
                        "src_id": "Melanie",
                        "tgt_id": "Camping",
                        "relation_type": "did_activity",
                        "description": "Went camping",
                        "valid_from": "2023-06-09",
                        "valid_to": None,
                    }
                ],
                "communities": [],
                "concepts": [],
                "references": [{"id": "c3"}],
            },
            "metadata": {"keywords": {}},
        }

    rag.query_data = AsyncMock(side_effect=fake_query_data)  # type: ignore[method-assign]
    rag.store.find_entity_by_name = AsyncMock(return_value=None)  # type: ignore[method-assign]

    call_idx = {"n": 0}

    async def fake_chat(messages, response_format=None, role=None):
        call_idx["n"] += 1
        if response_format is not None and "subqueries" in response_format.model_fields:
            return response_format(subqueries=["Melanie outdoor activities"], target_entities=[])
        if response_format is not None and "sufficient" in response_format.model_fields:
            if call_idx["n"] == 2:
                return response_format(
                    sufficient=False,
                    missing_facets="Missing pottery activities",
                    follow_up_queries=["Melanie pottery clay workshop"],
                    inspect_entities=[],
                )
            return response_format(sufficient=True, missing_facets="", follow_up_queries=[], inspect_entities=[])
        # Final synthesis
        return "Melanie enjoys camping [1] and pottery [2]."

    rag.llm.chat_completion = AsyncMock(side_effect=fake_chat)  # type: ignore[method-assign]

    out = await rag.agentic_query(
        "What activities does Melanie partake in?",
        QueryParam(mode="mix", top_k=10),
        max_steps=3,
    )
    assert out["answer"] == "Melanie enjoys camping [1] and pottery [2]."
    assert out["agentic_trace"]["steps"] == 2
    assert out["agentic_trace"]["total_chunks"] == 2
    assert out["agentic_trace"]["total_relationships"] == 2
    # Chronological order: session_3 before session_12
    assert out["retrieved_documents"][0]["chunk_id"] == "c3"
    assert out["retrieved_documents"][1]["chunk_id"] == "c12"


@pytest.mark.asyncio
async def test_agentic_query_expands_inspected_entities_and_early_stops() -> None:
    rag = GraphRAG(RAGConfig(model="fake-model", embedding_dim=8))
    rag.query_data = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "data": {
                "chunks": [{"chunk_id": "1", "content": "Caroline went to a support group.", "metadata": {"document": "session_1"}}],
                "entities": [],
                "relationships": [],
                "communities": [],
                "concepts": [],
                "references": [],
            },
            "metadata": {"keywords": {}},
        }
    )
    fake_v = SimpleNamespace(id="42", payload={"name": "Caroline", "type": "Person", "description": "Advocate"})
    fake_doc = SimpleNamespace(id="99", payload={"text": "Caroline gave a school speech.", "metadata": {"document": "session_2"}})
    rag.store.find_entity_by_name = AsyncMock(return_value=fake_v)  # type: ignore[method-assign]
    rag.store.get_neighborhood = AsyncMock(return_value=[])  # type: ignore[method-assign]
    rag.store.find_chunks_mentioning = AsyncMock(return_value=[fake_doc])  # type: ignore[method-assign]

    async def fake_chat(messages, response_format=None, role=None):
        if response_format is not None and "subqueries" in response_format.model_fields:
            return response_format(subqueries=[], target_entities=["Caroline"])
        if response_format is not None and "sufficient" in response_format.model_fields:
            return response_format(sufficient=True, follow_up_queries=[], inspect_entities=[])
        return "Caroline attended a support group and gave a school speech."

    rag.llm.chat_completion = AsyncMock(side_effect=fake_chat)  # type: ignore[method-assign]

    out = await rag.agentic_query("What events did Caroline attend?", max_steps=3)
    assert out["agentic_trace"]["steps"] == 1
    assert out["agentic_trace"]["entities_inspected"] == ["Caroline"]
    assert out["agentic_trace"]["total_chunks"] == 2
    assert out["retrieved_documents"][1]["chunk_id"] == "99"
