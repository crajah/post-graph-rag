"""Live-PostgreSQL MCP tests for Predicted vs. Actual Value tools and recall value params."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.mark.asyncio
async def test_mcp_value_tools_and_recall_integration(
    monkeypatch: pytest.MonkeyPatch,
    mcp_harness: Any,
) -> None:
    """Exercise predict_value, record_outcome, value_calibration_stats, and recall value flags."""
    monkeypatch.setenv("RAG_ENABLE_VALUE_LEARNING", "1")

    # Seed two restaurants from two different recommenders plus a shared concept.
    await mcp_harness.call(
        "remember",
        {
            "text": "Friend_A recommended Ramen_X for dinner in Downtown.",
            "source": "Friend_A",
            "document": "rec_ramen_x",
            "entities": [
                {"name": "Ramen_X", "type": "Restaurant", "description": "Noisy ramen counter"},
                {"name": "Downtown", "type": "Location", "description": "City center"},
            ],
            "triples": [
                {
                    "subject": "Ramen_X",
                    "predicate": "located_in",
                    "object": "Downtown",
                    "description": "Ramen_X is located in Downtown",
                }
            ],
        },
    )
    await mcp_harness.call(
        "remember",
        {
            "text": "Friend_A also recommended Ramen_Y.",
            "source": "Friend_A",
            "document": "rec_ramen_y",
            "entities": [
                {"name": "Ramen_Y", "type": "Restaurant", "description": "Second ramen shop"},
            ],
            "triples": [],
        },
    )
    await mcp_harness.call(
        "remember",
        {
            "text": "Friend_B recommended Bistro_B in Downtown.",
            "source": "Friend_B",
            "document": "rec_bistro_b",
            "entities": [
                {"name": "Bistro_B", "type": "Restaurant", "description": "Quiet candlelit bistro"},
                {"name": "Downtown", "type": "Location", "description": "City center"},
            ],
            "triples": [
                {
                    "subject": "Bistro_B",
                    "predicate": "located_in",
                    "object": "Downtown",
                    "description": "Bistro_B is located in Downtown",
                }
            ],
        },
    )

    # 1. Cold-start predict_value returns V_hat=0.0, unseen realized_value=None, high uncertainty, and attribution.
    pred0 = await mcp_harness.call(
        "predict_value",
        {"target": "Ramen_X", "kind": "entity", "context": "date_night"},
    )
    assert pred0["predicted_value"] == pytest.approx(0.0, abs=1e-6)
    assert pred0["realized_value"] is None
    assert pred0["observation_count"] == 0
    assert pred0["uncertainty"] >= 0.5
    assert len(pred0["attribution"]) >= 1
    assert sum(c["share"] for c in pred0["attribution"]) == pytest.approx(1.0, abs=1e-5)
    assert "[value: predicted=" in pred0["tag"]

    # 2. Record disappointing 2-star date_night outcome on Ramen_X (V_actual=-0.50).
    rec1 = await mcp_harness.call(
        "record_outcome",
        {
            "target": "Ramen_X",
            "actual_value": 2,
            "scale": "stars5",
            "kind": "entity",
            "context": "date_night",
            "outcome_kind": "explicit",
            "backpropagate": True,
        },
    )
    assert rec1["actual_value"] == pytest.approx(-0.5)
    assert rec1["prediction_error"] == pytest.approx(-0.5)
    assert rec1["updated_realized_value"]["value"] == pytest.approx(-0.5)
    assert len(rec1["credit_updates"]) >= 1
    # Downtown is a shared hub across Friend_A and Friend_B, so it must be protected!
    assert len(rec1["skipped_contributor_ids"]) >= 1

    # 3. Record great 5-star date_night outcome on Bistro_B (+1.0) and great quick_solo_lunch on Ramen_X (+1.0).
    rec2 = await mcp_harness.call(
        "record_outcome",
        {
            "target": "Bistro_B",
            "actual_value": 5,
            "scale": "stars5",
            "kind": "entity",
            "context": "date_night",
        },
    )
    assert rec2["actual_value"] == pytest.approx(1.0)

    await mcp_harness.call(
        "record_outcome",
        {
            "target": "Ramen_X",
            "actual_value": 1.0,
            "scale": "unit",
            "kind": "entity",
            "context": "quick_solo_lunch",
        },
    )

    # 4. Predict unseen Ramen_Y (same source Friend_A) for date_night -> negative V_hat!
    pred_y_dn = await mcp_harness.call(
        "predict_value",
        {"target": "Ramen_Y", "kind": "entity", "context": "date_night"},
    )
    assert pred_y_dn["realized_value"] is None
    assert pred_y_dn["predicted_value"] < 0.0

    # Context separation: Ramen_X for quick_solo_lunch stays positive!
    pred_x_lunch = await mcp_harness.call(
        "predict_value",
        {"target": "Ramen_X", "kind": "entity", "context": "quick_solo_lunch"},
    )
    assert pred_x_lunch["realized_value"] == pytest.approx(1.0)
    assert pred_x_lunch["effective_value"] > 0.3

    # 5. Calibration stats across recorded outcomes.
    stats_all = await mcp_harness.call("value_calibration_stats", {})
    assert stats_all["count"] == 3
    assert stats_all["mae"] is not None and stats_all["rmse"] is not None

    stats_dn = await mcp_harness.call("value_calibration_stats", {"context": "date_night"})
    assert stats_dn["count"] == 2
    assert stats_dn["context"] == "date_night"

    # 6. Recall with value ranking, min_value filter, and include_value_in_context=True.
    recalled_val = await mcp_harness.call(
        "recall",
        {
            "question": "Where should I go for dinner in Downtown?",
            "entity_keywords": ["Ramen_X", "Bistro_B", "Downtown"],
            "value_context": "date_night",
            "use_value_ranking": True,
            "min_value": 0.0,
            "include_value_in_context": True,
        },
    )
    ent_names = [e["entity_name"] for e in recalled_val["entities"]]
    assert "Bistro_B" in ent_names
    assert "Ramen_X" not in ent_names
    bistro = next(e for e in recalled_val["entities"] if e["entity_name"] == "Bistro_B")
    assert "value" in bistro
    assert bistro["value"]["realized_value"] == pytest.approx(1.0)

    # Default recall without value flags omits "value" metadata (100% backward compatible).
    recalled_plain = await mcp_harness.call(
        "recall",
        {
            "question": "Where should I go for dinner in Downtown?",
            "entity_keywords": ["Ramen_X", "Bistro_B", "Downtown"],
        },
    )
    assert all("value" not in e for e in recalled_plain["entities"])
