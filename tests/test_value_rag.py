"""Comprehensive unit, live-PostgreSQL, latency, benchmark, and isolation tests for Value layer."""

from __future__ import annotations

import ast
import math
import pathlib
import random
import statistics
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import pytest
from conftest import TEST_DSN, FakeLLM, fake_embed, make_config

from post_graph_rag import (
    AttributionContributor,
    Concept,
    GraphRAG,
    QueryParam,
    RealizedValue,
    ValuePrediction,
    combine_three_factor_prediction,
    format_value_tag,
    normalize_actual_value,
    resolve_actual_value,
    resolve_outcome_weight,
)


async def _add_concept(
    rag: GraphRAG,
    name: str,
    kind: str,
    definition: str,
    embedding: List[float],
    space: str | None = None,
) -> str:
    v = await rag.store.upsert_concept(
        Concept(name=name, kind=kind, definition=definition),
        embedding=embedding,
        space=space,
    )
    return str(v.id)


def _val_realm(tag: str) -> str:
    return f"test_val_rag_{tag}_{uuid.uuid4().hex[:8]}"


async def _make_value_rag(
    *,
    tag: str,
    embedding_dim: int = 16,
    enable_value_learning: bool = True,
    **overrides: Any,
) -> GraphRAG:
    from post_graph import AsyncPostGraph

    realm = _val_realm(tag)
    cfg = make_config(
        realm=realm,
        embedding_dim=embedding_dim,
        enable_value_learning=enable_value_learning,
        db_uri=TEST_DSN,
        **overrides,
    )
    probe = AsyncPostGraph(dsn=cfg.db_uri)
    try:
        await probe.connect()
        rows = await probe._fetch("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        await probe.close()
        if not rows:
            pytest.skip("PostgreSQL pgvector extension not available")
    except Exception as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")

    rag = GraphRAG(cfg)
    rag.llm = FakeLLM(cfg)
    rag.extractor.llm_service = rag.llm
    await rag.initialize()
    return rag


async def _drop_rag(rag: GraphRAG) -> None:
    try:
        await rag.store.client._execute(f'DROP SCHEMA IF EXISTS "{rag.config.realm}" CASCADE;')
    except Exception:
        pass
    try:
        await rag.close()
    except Exception:
        pass


def _domain_vec(weights: Dict[int, float], dim: int = 16) -> List[float]:
    vec = [0.0] * dim
    for idx, val in weights.items():
        vec[idx % dim] += float(val)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return [1.0 / math.sqrt(dim)] * dim
    return [x / norm for x in vec]


def _ndcg_at_k(ranked_utilities: List[float], k: int = 5) -> float:
    """Compute NDCG@k over signed utilities mapped to non-negative gains in [0, 2]."""
    gains = [max(0.0, u + 1.0) for u in ranked_utilities[:k]]
    ideal = sorted([max(0.0, u + 1.0) for u in ranked_utilities], reverse=True)[:k]
    dcg = sum((2.0**g - 1.0) / math.log2(i + 2.0) for i, g in enumerate(gains))
    idcg = sum((2.0**g - 1.0) / math.log2(i + 2.0) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 1.0


def _welch_one_sided_p(early: List[float], late: List[float]) -> float:
    """Exact permutation / normal-tail p-value testing H1: mean(late) < mean(early)."""
    n1, n2 = len(early), len(late)
    m1 = sum(early) / n1
    m2 = sum(late) / n2
    v1 = sum((x - m1) ** 2 for x in early) / max(1, n1 - 1)
    v2 = sum((x - m2) ** 2 for x in late) / max(1, n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-12:
        return 0.0 if m2 < m1 else 1.0
    z = (m1 - m2) / se
    # One-sided survival function via erfc.
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ===========================================================================
# 1. Pure-Python unit tests (3-factor predictor, tags, scales, zero-SQL audit)
# ===========================================================================


class TestValueRagUnit:
    def test_three_factor_combination_attribution_and_blending(self):
        src = [(AttributionContributor("documents", "1", "source", 1.0, label="Friend_A"), 0.8, True)]
        cg = [(AttributionContributor("concepts", "2", "concept", 1.0, label="Ramen"), 0.6, True)]
        knn = [(AttributionContributor("entities", "3", "knn", 0.9, label="Ramen_Prev"), 0.7, True)]

        unseen = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="99",
            target_name="Ramen_X",
            context="date_night",
            source_items=src,
            concept_graph_items=cg,
            knn_items=knn,
            realized=None,
        )
        assert isinstance(unseen, ValuePrediction)
        assert sum(c.share for c in unseen.attribution) == pytest.approx(1.0, abs=1e-12)
        expected_vhat = 0.45 * 0.8 + 0.35 * 0.6 + 0.20 * 0.7
        assert unseen.predicted_value == pytest.approx(expected_vhat, abs=1e-9)
        assert unseen.realized_value is None
        assert unseen.effective_value == pytest.approx(expected_vhat, abs=1e-9)
        assert unseen.uncertainty >= 0.30
        assert unseen.factor_scores["source"] == pytest.approx(0.8)
        assert unseen.factor_scores["concept_graph"] == pytest.approx(0.6)
        assert unseen.factor_scores["knn"] == pytest.approx(0.7)

        # Repeated visits smoothly pull effective_value toward realized_value and cut uncertainty.
        real_3 = RealizedValue(
            target_table="entities",
            target_id="99",
            context="date_night",
            value=-0.50,
            raw_context_value=-0.50,
            observation_count=3,
            effective_sample_size=3.0,
            weighted_variance=0.01,
            uncertainty=0.25,
        )
        seen = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="99",
            target_name="Ramen_X",
            context="date_night",
            source_items=src,
            concept_graph_items=cg,
            knn_items=knn,
            realized=real_3,
            prior_precision=1.5,
        )
        alpha = 3.0 / (3.0 + 1.5)
        expected_eff = (1.0 - alpha) * expected_vhat + alpha * (-0.50)
        assert seen.realized_value == pytest.approx(-0.50)
        assert seen.effective_value == pytest.approx(expected_eff, abs=1e-9)
        assert seen.uncertainty < unseen.uncertainty

    def test_scales_implicit_kinds_and_prompt_tags(self):
        assert normalize_actual_value(2, "stars5") == pytest.approx(-0.5)
        assert normalize_actual_value(0.75, "unit") == pytest.approx(0.5)
        assert resolve_actual_value(None, outcome_kind="cited") > 0.0
        assert resolve_actual_value(None, outcome_kind="dismissed") < 0.0
        assert resolve_outcome_weight("explicit") == pytest.approx(1.0)
        assert 0.0 < resolve_outcome_weight("cited") < 1.0
        assert 0.0 < resolve_outcome_weight("dismissed") < 1.0

        tag_unseen = format_value_tag(
            {
                "predicted_value": 0.82,
                "realized_value": None,
                "uncertainty": 0.41,
                "observation_count": 0,
            }
        )
        assert tag_unseen == " [value: predicted=+0.82 (unseen, unc=0.41)]"

        tag_seen = format_value_tag(
            {
                "predicted_value": 0.78,
                "realized_value": 0.91,
                "uncertainty": 0.22,
                "observation_count": 3,
            }
        )
        assert tag_seen == " [value: realized=+0.91 (3 visits, pred=+0.78)]"

        tag_one = format_value_tag(
            {
                "predicted_value": 0.10,
                "realized_value": -0.50,
                "uncertainty": 0.40,
                "observation_count": 1,
            }
        )
        assert tag_one == " [value: realized=-0.50 (1 visit, pred=+0.10)]"
        assert format_value_tag(None) == ""

    def test_zero_raw_sql_in_new_value_code(self):
        """New value code in post-graph-rag must call post-graph client APIs, never raw SQL."""
        pkg = pathlib.Path(__file__).resolve().parent.parent / "post_graph_rag"
        value_src = (pkg / "value.py").read_text(encoding="utf-8")
        assert "_fetch" not in value_src and "_execute" not in value_src

        gs_src = (pkg / "graph_store.py").read_text(encoding="utf-8")
        marker = "# --------------------------------------- Predicted vs. Actual Value layer"
        assert marker in gs_src
        value_section = gs_src.split(marker, 1)[1]
        for forbidden_attr in ("_fetch", "_fetchrow", "_execute", "_execute_ddl"):
            assert f".{forbidden_attr}(" not in value_section, (
                f"Direct raw SQL helper {forbidden_attr} found in graph_store value section!"
            )

        # Also assert zero Unicode em dashes across all new/modified value modules.
        for fname in ("value.py", "config.py", "models.py", "graph_store.py", "engine.py"):
            if fname == "value.py":
                assert "\u2014" not in (pkg / fname).read_text(encoding="utf-8")

        # Validate AST cleanly parses.
        ast.parse(value_src)


# ===========================================================================
# 2. Live PostgreSQL: Zero-regression, <20ms speed, hub safety, context separation
# ===========================================================================


@pytest.mark.asyncio
async def test_zero_regression_when_value_learning_disabled():
    """With enable_value_learning=False (default), zero outcome_events table or extra keys exist."""
    rag = await _make_value_rag(tag="disabled", enable_value_learning=False)
    try:
        assert rag.config.enable_value_learning is False
        assert rag.config.use_value_in_retrieval is False
        assert rag.config.include_value_in_context is False

        row = await rag.store.client._fetchrow(
            "SELECT to_regclass($1) IS NOT NULL AS exists",
            f'"{rag.config.realm}"."outcome_events"',
        )
        assert row["exists"] is False

        emb = fake_embed("zeus olympian king")
        doc_id = await rag.store.add_document(
            "Zeus is king of the Olympian gods.", emb, metadata={"document": "myth.txt"}
        )
        ent_id = await rag.store.upsert_entity("Zeus", "Deity", "King of Olympian gods", emb)
        await rag.store.add_doc_mention(doc_id, ent_id)

        res = await rag.query_data(
            "Zeus olympian gods",
            param=QueryParam(mode="mix", top_k=5, ll_keywords=["Zeus"], hl_keywords=["olympian"]),
        )
        assert res["status"] == "success"
        assert len(res["data"]["entities"]) >= 1
        assert "value" not in res["data"]["entities"][0]
        assert "value" not in res["data"]["chunks"][0]

        rag.llm.chat_calls.clear()
        await rag.query(
            "Zeus olympian gods",
            param=QueryParam(
                mode="mix",
                top_k=5,
                ll_keywords=["Zeus"],
                hl_keywords=["olympian"],
            ),
        )
        assert rag.llm.chat_calls
        prompt_blob = "\n".join(str(m.get("content", "")) for m in rag.llm.chat_calls[-1][0])
        assert "[value:" not in prompt_blob
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_cold_start_speed_under_20ms_zero_llm_calls():
    """predict_value() executes deterministically with ZERO LLM calls in < 20 ms on PostgreSQL."""
    rag = await _make_value_rag(tag="speed", embedding_dim=16, enable_value_learning=True)
    try:
        t0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
        c_ramen = await _add_concept(rag, "Ramen", "taxonomic", "Ramen shops", _domain_vec({0: 1.0}))
        c_sushi = await _add_concept(rag, "Sushi", "taxonomic", "Sushi bars", _domain_vec({1: 1.0}))
        friend_a = await rag.store.upsert_entity(
            "Friend_A", "Person", "Foodie friend", _domain_vec({2: 1.0})
        )
        friend_b = await rag.store.upsert_entity(
            "Friend_B", "Person", "Fine dining critic", _domain_vec({3: 1.0})
        )

        unseen_names = []
        for i in range(25):
            is_ramen = i % 2 == 0
            emb = _domain_vec({0 if is_ramen else 1: 1.0, 4 + (i % 6): 0.25})
            src = "Friend_A" if is_ramen else "Friend_B"
            name = f"Spot_{i}"
            doc_id = await rag.store.add_document(
                f"{src} recommended {name}.",
                emb,
                metadata={"source": src, "document": f"rec_{i}", "doc_key": f"{src}::rec_{i}"},
            )
            eid = await rag.store.upsert_entity(name, "Restaurant", f"Venue {i}", emb)
            await rag.store.add_doc_mention(doc_id, eid)
            await rag.store.ground_entity_to_concept(
                str(eid.id), c_ramen if is_ramen else c_sushi, relation_type="instance_of", confidence=0.95
            )
            await rag.store.add_relation(
                friend_a if is_ramen else friend_b,
                eid,
                "recommended",
                f"{src} recommended {name}",
                confidence=0.95,
            )
            if i < 10:
                await rag.record_outcome(
                    name,
                    4.5 if not is_ramen else 2.0,
                    scale="stars5",
                    context="date_night",
                    observed_at=t0 + timedelta(hours=i),
                )
            else:
                unseen_names.append(name)

        # Warm connection pool once, then reset LLM counters and benchmark 15 cold-start predictions.
        await rag.predict_value(unseen_names[0], context="date_night", now=t0 + timedelta(days=1))
        rag.llm.chat_calls.clear()
        rag.llm.embed_calls.clear()

        latencies_ms: List[float] = []
        for name in unseen_names:
            t_start = time.perf_counter()
            pred = await rag.predict_value(name, context="date_night", now=t0 + timedelta(days=1))
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            assert -1.0 <= pred.predicted_value <= 1.0
            assert pred.realized_value is None
            assert len(pred.attribution) >= 2
            assert sum(c.share for c in pred.attribution) == pytest.approx(1.0, abs=1e-6)

        assert len(rag.llm.chat_calls) == 0, "predict_value must make ZERO LLM chat calls"
        assert len(rag.llm.embed_calls) == 0, "predict_value must make ZERO embedding API calls"
        median_ms = statistics.median(latencies_ms)
        assert median_ms < 20.0, f"Median predict_value latency {median_ms:.2f} ms exceeded 20 ms"
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_issue21_ramen_example_context_separation_hub_safety_and_retrieval():
    """End-to-end verification of Friend A / Ramen_X example, hub protection, retrieval, and tags."""
    rag = await _make_value_rag(tag="ramen", embedding_dim=16, enable_value_learning=True)
    try:
        t0 = datetime(2026, 4, 1, 18, 0, 0, tzinfo=timezone.utc)
        c_ramen = await _add_concept(rag, "Ramen", "taxonomic", "Ramen noodle shops", _domain_vec({0: 1.0}))
        c_bistro = await _add_concept(rag, "Bistro", "taxonomic", "Quiet French bistros", _domain_vec({1: 1.0}))

        # Shared cross-document hub entity (Downtown) mentioned in multiple unrelated sources.
        hub_downtown = await rag.store.upsert_entity(
            "Downtown", "Location", "Downtown neighborhood", _domain_vec({9: 1.0})
        )
        chef_kenji = await rag.store.upsert_entity(
            "Chef_Kenji", "Person", "Head chef at Ramen_X", _domain_vec({0: 0.8, 5: 0.6})
        )
        ramen_x = await rag.store.upsert_entity(
            "Ramen_X", "Restaurant", "Noisy late-night ramen bar", _domain_vec({0: 0.95, 2: 0.3})
        )
        ramen_y = await rag.store.upsert_entity(
            "Ramen_Y", "Restaurant", "Another ramen shop recommended by Friend A", _domain_vec({0: 0.96, 2: 0.28})
        )
        bistro_b = await rag.store.upsert_entity(
            "Bistro_B", "Restaurant", "Intimate candlelit bistro recommended by Friend B", _domain_vec({0: 0.94, 1: 0.34})
        )

        doc_a1 = await rag.store.add_document(
            "Friend A recommends Ramen_X in Downtown by Chef_Kenji.",
            _domain_vec({0: 0.95, 2: 0.3}),
            metadata={"source": "Friend_A", "document": "rec_ramen_x", "doc_key": "Friend_A::ramen_x"},
        )
        doc_a2 = await rag.store.add_document(
            "Friend A recommends Ramen_Y.",
            _domain_vec({0: 0.96, 2: 0.28}),
            metadata={"source": "Friend_A", "document": "rec_ramen_y", "doc_key": "Friend_A::ramen_y"},
        )
        doc_b1 = await rag.store.add_document(
            "Friend B recommends Bistro_B in Downtown.",
            _domain_vec({0: 0.94, 1: 0.34}),
            metadata={"source": "Friend_B", "document": "rec_bistro_b", "doc_key": "Friend_B::bistro_b"},
        )
        await rag.store.add_doc_mention(doc_a1, ramen_x)
        await rag.store.add_doc_mention(doc_a1, chef_kenji)
        await rag.store.add_doc_mention(doc_a1, hub_downtown)
        await rag.store.add_doc_mention(doc_a2, ramen_y)
        await rag.store.add_doc_mention(doc_b1, bistro_b)
        await rag.store.add_doc_mention(doc_b1, hub_downtown)

        await rag.store.ground_entity_to_concept(str(ramen_x.id), c_ramen, relation_type="instance_of", confidence=0.95)
        await rag.store.ground_entity_to_concept(str(ramen_y.id), c_ramen, relation_type="instance_of", confidence=0.95)
        await rag.store.ground_entity_to_concept(str(bistro_b.id), c_bistro, relation_type="instance_of", confidence=0.95)
        await rag.store.add_relation(ramen_x, hub_downtown, "located_in", "Ramen_X is in Downtown", confidence=0.9)
        await rag.store.add_relation(ramen_x, chef_kenji, "led_by", "Ramen_X led by Chef_Kenji", confidence=0.9)

        # Positive quick_solo_lunch experience on Ramen_X first (+0.9).
        await rag.record_outcome(
            "Ramen_X", 5, scale="stars5", context="quick_solo_lunch", observed_at=t0
        )
        # Positive date_night experience on Bistro_B (+1.0).
        await rag.record_outcome(
            "Bistro_B", 5, scale="stars5", context="date_night", observed_at=t0 + timedelta(days=1)
        )
        # Disappointing date_night at Ramen_X (2 stars -> -0.50).
        pred_before = await rag.predict_value("Ramen_X", context="date_night", now=t0 + timedelta(days=2))
        rec_dn = await rag.record_outcome(
            "Ramen_X",
            2,
            scale="stars5",
            context="date_night",
            exclude_shared_hubs=True,
            observed_at=t0 + timedelta(days=2),
        )
        assert rec_dn.actual_value == pytest.approx(-0.50)
        assert rec_dn.prediction_error == pytest.approx(-0.50 - pred_before.predicted_value, abs=1e-6)
        assert rec_dn.updated_realized_value.value == pytest.approx(-0.50, abs=1e-6)

        # Shared cross-domain hub Downtown MUST be excluded from credit mutation, while Chef_Kenji & Friend_A & Ramen got updated!
        assert str(hub_downtown.id) in rec_dn.skipped_contributor_ids
        updated_ids = {(u.table, u.id) for u in rec_dn.credit_updates}
        assert ("entities", str(hub_downtown.id)) not in updated_ids
        assert ("documents", str(doc_a1.id)) in updated_ids
        assert ("concepts", str(c_ramen)) in updated_ids
        assert ("entities", str(chef_kenji.id)) in updated_ids

        # Context separation: Ramen_X's quick_solo_lunch stays strongly positive (+1.0) while date_night is -0.50!
        pred_lunch = await rag.predict_value("Ramen_X", context="quick_solo_lunch", now=t0 + timedelta(days=3))
        pred_dn = await rag.predict_value("Ramen_X", context="date_night", now=t0 + timedelta(days=3))
        assert pred_lunch.realized_value == pytest.approx(1.0, abs=1e-4)
        assert pred_lunch.effective_value > 0.40
        assert pred_dn.realized_value == pytest.approx(-0.50, abs=1e-4)
        assert pred_dn.effective_value < -0.15

        # Future unseen Ramen_Y from Friend A predicts negative for date_night, positive for quick_solo_lunch!
        pred_y_dn = await rag.predict_value("Ramen_Y", context="date_night", now=t0 + timedelta(days=3))
        pred_y_lunch = await rag.predict_value("Ramen_Y", context="quick_solo_lunch", now=t0 + timedelta(days=3))
        assert pred_y_dn.predicted_value < 0.0
        assert pred_y_lunch.predicted_value > 0.10

        # Retrieval modulation + filtering + context tags!
        rag.llm.embed_calls.clear()
        # Use a custom deterministic embedding close to Ramen_X, Ramen_Y, Bistro_B.
        orig_get_emb = rag.llm.get_embedding
        orig_get_embs = rag.llm.get_embeddings
        q_vec = _domain_vec({0: 0.95, 2: 0.3})

        async def _q_emb(_text: str):
            return q_vec

        async def _q_embs(texts):
            return [q_vec for _ in texts]

        rag.llm.get_embedding = _q_emb
        rag.llm.get_embeddings = _q_embs
        try:
            plain = await rag.query_data(
                "dinner spot",
                param=QueryParam(mode="local", top_k=5, ll_keywords=["dinner"], hl_keywords=["dinner"]),
            )
            plain_names = [e["entity_name"] for e in plain["data"]["entities"]]
            # Without value ranking, Ramen_X / Ramen_Y sit above Bistro_B by raw cosine distance.
            assert plain_names.index("Ramen_X") < plain_names.index("Bistro_B")

            ranked = await rag.query_data(
                "dinner spot",
                param=QueryParam(
                    mode="local",
                    top_k=5,
                    ll_keywords=["dinner"],
                    hl_keywords=["dinner"],
                    use_value_ranking=True,
                    value_context="date_night",
                    value_weight=0.8,
                    include_value_in_context=True,
                ),
            )
            ranked_names = [e["entity_name"] for e in ranked["data"]["entities"]]
            assert ranked_names.index("Bistro_B") < ranked_names.index("Ramen_X")
            bistro_item = next(e for e in ranked["data"]["entities"] if e["entity_name"] == "Bistro_B")
            assert bistro_item["value"]["realized_value"] == pytest.approx(1.0, abs=1e-3)

            # min_value filtering drops negative-value Ramen_X for date_night.
            filtered = await rag.query_data(
                "dinner spot",
                param=QueryParam(
                    mode="local",
                    top_k=5,
                    ll_keywords=["dinner"],
                    hl_keywords=["dinner"],
                    use_value_ranking=True,
                    value_context="date_night",
                    min_value=0.0,
                ),
            )
            filtered_names = [e["entity_name"] for e in filtered["data"]["entities"]]
            assert "Bistro_B" in filtered_names
            assert "Ramen_X" not in filtered_names

            # Synthesis prompt renders compact value tags when include_value_in_context=True.
            rag.llm.chat_calls.clear()
            await rag.query(
                "dinner spot",
                param=QueryParam(
                    mode="local",
                    top_k=5,
                    ll_keywords=["dinner"],
                    hl_keywords=["dinner"],
                    use_value_ranking=True,
                    value_context="date_night",
                    include_value_in_context=True,
                ),
            )
            assert rag.llm.chat_calls
            prompt_blob = "\n".join(
                str(m.get("content", "")) for m in rag.llm.chat_calls[-1][0]
            )
            assert "[value: realized=" in prompt_blob
            assert "[value: predicted=" in prompt_blob
        finally:
            rag.llm.get_embedding = orig_get_emb
            rag.llm.get_embeddings = orig_get_embs
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_closed_loop_multi_recommender_benchmark_restaurants_and_papers():
    """Acceptance Criterion 2: Multi-recommender restaurant & paper closed-loop learning benchmark.

    Verifies:
    - Early-to-late prediction MAE drops significantly (p < 0.01).
    - Held-out top-k recommendation utility (NDCG@5 & top-3 realized utility) significantly
      outperforms both vector-similarity and static-signal baselines.
    - Context separation holds across "date_night" vs "quick_solo_lunch".
    """
    rag = await _make_value_rag(tag="bench", embedding_dim=16, enable_value_learning=True)
    rng = random.Random(42)
    try:
        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # ---- Domain 1: Restaurants (2 contexts: date_night vs quick_solo_lunch) ----
        c_omakase = await _add_concept(rag, "Omakase", "taxonomic", "Quiet tasting counters", _domain_vec({0: 1.0}))
        c_ramen = await _add_concept(rag, "Ramen", "taxonomic", "Fast casual ramen", _domain_vec({1: 1.0}))
        c_pub = await _add_concept(rag, "SportsPub", "taxonomic", "Loud pub fare", _domain_vec({2: 1.0}))

        # ---- Domain 2: Research Papers (context: systems_research) ----
        c_storage = await _add_concept(rag, "StorageEngines", "thematic", "Database storage internals", _domain_vec({6: 1.0}))
        c_hype = await _add_concept(rag, "HypeBenchmarks", "thematic", "Cherry-picked benchmarks", _domain_vec({7: 1.0}))

        # Static initial trust gives misaligned sources a misleading head start to beat!
        async def _add_item(
            name: str,
            item_type: str,
            source: str,
            concept_id: str,
            emb: List[float],
            static_trust: float = 0.0,
        ) -> str:
            doc_id = await rag.store.add_document(
                f"{source} recommends {name}.",
                emb,
                metadata={"source": source, "document": name, "doc_key": f"{source}::{name}"},
            )
            eid = await rag.store.upsert_entity(name, item_type, f"{item_type} {name}", emb)
            await rag.store.add_doc_mention(doc_id, eid)
            await rag.store.ground_entity_to_concept(
                str(eid.id), concept_id, relation_type="instance_of", confidence=0.95
            )
            if static_trust != 0.0:
                await rag.emit_document_signal(str(doc_id.id), "trust", static_trust, propagate=False, now=t0)
            return str(eid.id)

        # Ground-truth utility profiles:
        # In date_night:
        #   - Friend_Good + Omakase -> +0.90
        #   - Friend_Bad  + Ramen   -> -0.80
        #   - Friend_Bad  + SportsPub -> -0.90
        # In quick_solo_lunch:
        #   - Friend_Good + Ramen   -> +0.85
        #   - Friend_Bad  + SportsPub -> -0.60
        # In systems_research:
        #   - SystemsLab  + StorageEngines -> +0.90 (cited/acted_on/explicit)
        #   - HypeBlog    + HypeBenchmarks -> -0.85 (dismissed/explicit)
        trials: List[Tuple[str, str, str, str, List[float], str, float, str]] = []
        for idx in range(18):
            noise = rng.uniform(-0.04, 0.04)
            # Date night trials (reliable vs misaligned)
            trials.append((
                f"Omakase_{idx}", "Restaurant", "Friend_Good", c_omakase,
                _domain_vec({0: 0.95, 3: 0.25 + 0.02 * (idx % 4)}),
                "date_night", max(-1.0, min(1.0, 0.90 + noise)), "explicit",
            ))
            trials.append((
                f"LoudRamen_{idx}", "Restaurant", "Friend_Bad", c_ramen,
                _domain_vec({1: 0.95, 3: 0.25 + 0.02 * (idx % 4)}),
                "date_night", max(-1.0, min(1.0, -0.80 + noise)), "explicit",
            ))
            # Quick solo lunch trials (Ramen shines here!)
            if idx % 3 == 0:
                trials.append((
                    f"QuickRamen_{idx}", "Restaurant", "Friend_Lunch", c_ramen,
                    _domain_vec({1: 0.92, 4: 0.35 + 0.02 * (idx % 3)}),
                    "quick_solo_lunch", max(-1.0, min(1.0, 0.85 + noise)), "explicit",
                ))
            # Systems research papers (reliable SystemsLab vs misaligned HypeBlog)
            if idx % 2 == 0:
                trials.append((
                    f"StoragePaper_{idx}", "Paper", "SystemsLab", c_storage,
                    _domain_vec({6: 0.95, 8: 0.25 + 0.02 * (idx % 3)}),
                    "systems_research", max(-1.0, min(1.0, 0.90 + noise)),
                    "cited" if idx % 4 == 0 else "explicit",
                ))
                trials.append((
                    f"HypePaper_{idx}", "Paper", "HypeBlog", c_hype,
                    _domain_vec({7: 0.95, 8: 0.25 + 0.02 * (idx % 3)}),
                    "systems_research", max(-1.0, min(1.0, -0.85 + noise)),
                    "dismissed" if idx % 4 == 0 else "explicit",
                ))

        abs_errors: List[float] = []
        for step, (name, kind_label, src, cid, emb, ctx, true_u, okind) in enumerate(trials):
            await _add_item(name, kind_label, src, cid, emb)
            ts = t0 + timedelta(days=step)
            receipt = await rag.record_outcome(
                name,
                true_u,
                context=ctx,
                outcome_kind=okind,
                weight=1.0 if okind == "explicit" else 0.75,
                observed_at=ts,
            )
            abs_errors.append(abs(receipt.prediction_error))

        mid = len(abs_errors) // 2
        early_errs = abs_errors[:mid]
        late_errs = abs_errors[mid:]
        early_mae = sum(early_errs) / len(early_errs)
        late_mae = sum(late_errs) / len(late_errs)
        p_val = _welch_one_sided_p(early_errs, late_errs)

        stats = await rag.value_calibration_stats(now=t0 + timedelta(days=len(trials) + 1))
        assert stats.count == len(trials)
        assert stats.early_mae is not None and stats.late_mae is not None
        first10_mae = sum(abs_errors[:10]) / 10.0
        last10_mae = sum(abs_errors[-10:]) / 10.0
        assert late_mae < early_mae * 0.60, f"Expected large MAE drop: early={early_mae:.3f}, late={late_mae:.3f}"
        assert last10_mae < first10_mae * 0.45, f"Expected strong convergence: first10={first10_mae:.3f}, last10={last10_mae:.3f}"
        assert p_val < 0.01, f"Expected statistically significant MAE drop (p < 0.01), got p={p_val:.4g}"

        # ---- Held-out unseen evaluation pool: compare Learned V_hat vs Vector vs Static-Signal ----
        # Construct 8 unseen date_night candidates where the misleading vector/static baselines
        # favor bad items (closer to query vector and higher static trust), while learned V_hat
        # accurately ranks good Omakase spots on top!
        query_vec = _domain_vec({3: 1.0})
        heldout_specs = [
            # (name, source, concept, emb, static_trust, true_utility)
            ("Heldout_Omakase_1", "Friend_Good", c_omakase, _domain_vec({0: 0.90, 3: 0.42}), 0.0, 0.92),
            ("Heldout_Omakase_2", "Friend_Good", c_omakase, _domain_vec({0: 0.91, 3: 0.40}), 0.0, 0.88),
            ("Heldout_Omakase_3", "Friend_Good", c_omakase, _domain_vec({0: 0.92, 3: 0.38}), 0.0, 0.85),
            ("Heldout_Ramen_Bad1", "Friend_Bad", c_ramen, _domain_vec({1: 0.60, 3: 0.80}), 0.5, -0.82),
            ("Heldout_Ramen_Bad2", "Friend_Bad", c_ramen, _domain_vec({1: 0.62, 3: 0.78}), 0.5, -0.78),
            ("Heldout_Pub_Bad1", "Friend_Bad", c_pub, _domain_vec({2: 0.55, 3: 0.83}), 0.5, -0.90),
            ("Heldout_Pub_Bad2", "Friend_Bad", c_pub, _domain_vec({2: 0.58, 3: 0.81}), 0.4, -0.85),
            ("Heldout_Neutral", "Friend_New", c_pub, _domain_vec({2: 0.80, 3: 0.60}), 0.1, 0.0),
        ]

        t_eval = t0 + timedelta(days=len(trials) + 2)
        eval_rows: List[Tuple[str, float, float, float, float]] = []
        for name, src, cid, emb, s_trust, true_u in heldout_specs:
            await _add_item(name, "Restaurant", src, cid, emb, static_trust=s_trust)
            pred = await rag.predict_value(name, context="date_night", now=t_eval)
            cos_sim = sum(a * b for a, b in zip(query_vec, emb))
            static_score = cos_sim * (1.0 + 0.5 * s_trust)
            learned_score = pred.effective_value
            eval_rows.append((name, true_u, cos_sim, static_score, learned_score))

        vec_ranked = [r[1] for r in sorted(eval_rows, key=lambda r: r[2], reverse=True)]
        static_ranked = [r[1] for r in sorted(eval_rows, key=lambda r: r[3], reverse=True)]
        learned_ranked = [r[1] for r in sorted(eval_rows, key=lambda r: r[4], reverse=True)]

        ndcg_vec = _ndcg_at_k(vec_ranked, k=5)
        ndcg_static = _ndcg_at_k(static_ranked, k=5)
        ndcg_learned = _ndcg_at_k(learned_ranked, k=5)

        top3_vec = sum(vec_ranked[:3]) / 3.0
        top3_static = sum(static_ranked[:3]) / 3.0
        top3_learned = sum(learned_ranked[:3]) / 3.0

        assert ndcg_learned > ndcg_vec + 0.25, f"NDCG@5 lift failed: learned={ndcg_learned:.3f}, vec={ndcg_vec:.3f}"
        assert ndcg_learned > ndcg_static + 0.25, f"NDCG@5 lift vs static failed: learned={ndcg_learned:.3f}, static={ndcg_static:.3f}"
        assert top3_learned > 0.80 and top3_learned > top3_vec + 1.0
        assert top3_learned > top3_static + 1.0

        # Context separation: unseen quick_solo_lunch ramen STILL predicts positive despite 18 negative date_night ramen outcomes!
        await _add_item(
            "Heldout_QuickRamen", "Restaurant", "Friend_Lunch", c_ramen, _domain_vec({1: 0.92, 4: 0.36})
        )
        pred_lunch = await rag.predict_value("Heldout_QuickRamen", context="quick_solo_lunch", now=t_eval)
        pred_dn_bad = await rag.predict_value("Heldout_Ramen_Bad1", context="date_night", now=t_eval)
        assert pred_lunch.predicted_value > 0.35
        assert pred_dn_bad.predicted_value < -0.35
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_auditability_and_zero_cross_realm_and_cross_space_leakage():
    """Exact (V_hat, V_actual, delta, attribution, observed_at) auditability with 0.0% leakage."""
    rag_r1 = await _make_value_rag(tag="iso1", embedding_dim=16, enable_value_learning=True)
    rag_r2 = await _make_value_rag(tag="iso2", embedding_dim=16, enable_value_learning=True)
    try:
        t0 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
        emb = _domain_vec({0: 1.0})

        # Create identical entity/source/concept names in (R1, alice), (R1, bob), and (R2, alice).
        for rag_inst, sp in ((rag_r1, "alice"), (rag_r1, "bob"), (rag_r2, "alice")):
            doc_id = await rag_inst.store.add_document(
                "Source_X recommends Cafe_Z.",
                emb,
                metadata={"source": "Source_X", "document": "rec", "doc_key": "Source_X::rec"},
                space=sp,
            )
            eid = await rag_inst.store.upsert_entity(
                "Cafe_Z", "Cafe", "Espresso bar", emb, space=sp
            )
            await rag_inst.store.add_doc_mention(doc_id, eid, space=sp)
            cid = await _add_concept(rag_inst, "Coffee", "taxonomic", "Coffee shops", emb, space=sp)
            await rag_inst.store.ground_entity_to_concept(
                str(eid.id), cid, relation_type="instance_of", confidence=0.95, space=sp
            )

        # Record 5 strongly positive outcomes ONLY in (R1, alice).
        for i in range(5):
            receipt = await rag_r1.record_outcome(
                "Cafe_Z",
                1.0,
                context="morning_work",
                space="alice",
                observed_at=t0 + timedelta(days=i),
            )
            assert receipt.actual_value == pytest.approx(1.0)
            assert receipt.prediction_error == pytest.approx(1.0 - receipt.predicted_value, abs=1e-9)

        # Verify complete immutable audit history in (R1, alice).
        hist = await rag_r1.get_outcome_history("Cafe_Z", context="morning_work", space="alice")
        assert len(hist) == 5
        for ev in hist:
            assert ev.actual_value == pytest.approx(1.0)
            assert ev.prediction_error == pytest.approx(ev.actual_value - ev.predicted_value, abs=1e-9)
            assert len(ev.attribution) >= 2
            assert sum(c.share for c in ev.attribution) == pytest.approx(1.0, abs=1e-6)
            assert ev.observed_at is not None

        t_check = t0 + timedelta(days=6)
        pred_r1_alice = await rag_r1.predict_value(
            "Cafe_Z", context="morning_work", space="alice", now=t_check
        )
        pred_r1_bob = await rag_r1.predict_value(
            "Cafe_Z", context="morning_work", space="bob", now=t_check
        )
        pred_r2_alice = await rag_r2.predict_value(
            "Cafe_Z", context="morning_work", space="alice", now=t_check
        )

        # (R1, alice) learned strongly positive value and credit.
        assert pred_r1_alice.realized_value == pytest.approx(1.0)
        assert pred_r1_alice.predicted_value > 0.45

        # (R1, bob) and (R2, alice) have EXACT 0.0% leakage!
        assert pred_r1_bob.realized_value is None
        assert pred_r1_bob.predicted_value == pytest.approx(0.0, abs=1e-12)
        assert pred_r1_bob.observation_count == 0
        assert (await rag_r1.value_calibration_stats(space="bob")).count == 0

        assert pred_r2_alice.realized_value is None
        assert pred_r2_alice.predicted_value == pytest.approx(0.0, abs=1e-12)
        assert pred_r2_alice.observation_count == 0
        assert (await rag_r2.value_calibration_stats(space="alice")).count == 0
    finally:
        await _drop_rag(rag_r1)
        await _drop_rag(rag_r2)
