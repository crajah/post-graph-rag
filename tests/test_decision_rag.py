"""Comprehensive unit and live-PostgreSQL tests for the post-graph-rag Decision Layer."""

from __future__ import annotations

import ast
import inspect
import pathlib
import uuid
from typing import Any, List
from unittest.mock import AsyncMock

import pytest
from conftest import TEST_DSN, FakeLLM, fake_embed, make_config

from post_graph_rag import (
    DEFAULT_STAKES_LOSS_MATRICES,
    VALID_DECISION_ACTIONS,
    AttributionContributor,
    Concept,
    DecisionInput,
    DecisionVerdict,
    DocumentMetadata,
    DomainTransferGraph,
    Entity,
    ExtractionResult,
    GraphRAG,
    QueryParam,
    RAGConfig,
    RealizedValue,
    StakesLossMatrix,
    Triple,
    combine_three_factor_prediction,
    evaluate_decision,
    format_decision_tag,
)


def _dec_realm(tag: str) -> str:
    return f"test_dec_rag_{tag}_{uuid.uuid4().hex[:8]}"


async def _make_decision_rag(
    *,
    tag: str,
    embedding_dim: int = 16,
    enable_signals: bool = True,
    enable_value_learning: bool = True,
    enable_pgm: bool = True,
    enable_domain_transfer: bool = False,
    **overrides: Any,
) -> GraphRAG:
    from post_graph import AsyncPostGraph

    realm = _dec_realm(tag)
    cfg = make_config(
        realm=realm,
        embedding_dim=embedding_dim,
        enable_signals=enable_signals,
        enable_value_learning=enable_value_learning,
        enable_pgm=enable_pgm,
        enable_domain_transfer=enable_domain_transfer,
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


# ===========================================================================
# 1. Pure-Python unit tests: tags, config, empirical-Bayes math, zero-SQL audit
# ===========================================================================


class TestDecisionRagUnit:
    def test_format_decision_tag(self):
        v = DecisionVerdict(
            item_id="relation:1",
            label="A --[uses_auth]--> B",
            action="VERIFY",
            expected_utility_act=-0.22,
            expected_utility_abstain=0.0,
            evpi=0.49,
            net_voi=0.41,
            dominant_risk_factor="active_conflict",
            stakes="medium",
            domain="security",
            rationale="test",
            inputs={},
        )
        tag = format_decision_tag(v)
        assert tag == " [decision: VERIFY | EU=-0.22 | VoI=+0.41 | risk=active_conflict]"
        assert format_decision_tag(v.to_dict()) == tag
        assert format_decision_tag(None) == ""
        assert format_decision_tag({}) == ""

    def test_config_defaults_and_env_overrides(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("RAG_VALUE_EMPIRICAL_BAYES_PRIOR", raising=False)
        monkeypatch.delenv("RAG_USE_DECISION_POLICY", raising=False)
        cfg = RAGConfig()
        assert cfg.use_empirical_bayes_prior is False
        assert cfg.use_decision_policy is False

        monkeypatch.setenv("RAG_VALUE_EMPIRICAL_BAYES_PRIOR", "1")
        monkeypatch.setenv("RAG_USE_DECISION_POLICY", "true")
        cfg_on = RAGConfig()
        assert cfg_on.use_empirical_bayes_prior is True
        assert cfg_on.use_decision_policy is True

        qp = QueryParam()
        assert qp.use_decision_policy is None
        assert qp.decision_domain is None
        assert qp.decision_stakes is None

    def test_combine_three_factor_prediction_empirical_bayes_prior(self):
        # Cold-start with zero contributors and default prior_mean=0.0 -> 0.0.
        base = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="1",
            target_name="NewItem",
            context="dining",
            source_items=[],
            concept_graph_items=[],
            knn_items=[],
            realized=None,
        )
        assert base.predicted_value == pytest.approx(0.0, abs=1e-12)
        assert base.effective_value == pytest.approx(0.0, abs=1e-12)

        # Cold-start with empirical-Bayes prior_mean=+0.75 -> predicts +0.75 instead of 0.0.
        eb_cold = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="1",
            target_name="NewItem",
            context="dining",
            source_items=[],
            concept_graph_items=[],
            knn_items=[],
            realized=None,
            prior_mean=0.75,
        )
        assert eb_cold.predicted_value == pytest.approx(0.75, abs=1e-12)
        assert eb_cold.effective_value == pytest.approx(0.75, abs=1e-12)

        # Uninformed contributors also inherit prior_mean rather than dragging toward 0.0.
        uninformed_src = [
            (AttributionContributor("documents", "10", "source", 1.0, label="FreshDoc"), 0.0, False)
        ]
        eb_uninf = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="1",
            target_name="NewItem",
            context="dining",
            source_items=uninformed_src,
            concept_graph_items=[],
            knn_items=[],
            realized=None,
            prior_mean=0.75,
        )
        assert eb_uninf.predicted_value == pytest.approx(0.75, abs=1e-12)

        # Realized blending uses exact precision pooling: (prior_precision * prior_mean + n * r) / (prior_precision + n).
        real_1 = RealizedValue(
            target_table="entities",
            target_id="1",
            context="dining",
            value=0.15,
            raw_context_value=0.15,
            observation_count=1,
            effective_sample_size=1.0,
            weighted_variance=0.0,
            uncertainty=0.5,
        )
        eb_blend = combine_three_factor_prediction(
            target_kind="entity",
            target_table="entities",
            target_id="1",
            target_name="NewItem",
            context="dining",
            source_items=[],
            concept_graph_items=[],
            knn_items=[],
            realized=real_1,
            prior_precision=0.75,
            prior_mean=0.75,
        )
        expected_eff = (0.75 * 0.75 + 1.0 * 0.15) / (0.75 + 1.0)
        assert eb_blend.effective_value == pytest.approx(expected_eff, abs=1e-12)

        # Validation rejects out-of-range or invalid prior_mean.
        with pytest.raises(ValueError):
            combine_three_factor_prediction(
                target_kind="entity",
                target_table="entities",
                target_id="1",
                target_name="X",
                context=None,
                source_items=[],
                concept_graph_items=[],
                knn_items=[],
                prior_mean=1.5,
            )

    def test_zero_raw_sql_and_zero_em_dashes_in_decision_layer(self):
        """Decision module and new methods must use post-graph abstractions with zero raw SQL."""
        dec_path = pathlib.Path(__file__).resolve().parent.parent / "post_graph_rag" / "decision.py"
        src = dec_path.read_text(encoding="utf-8")
        assert "\u2014" not in src
        tree = ast.parse(src)
        forbidden = {"asyncpg", "sqlalchemy", "psycopg", "psycopg2"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden

        # Inspect RAGGraphStore.decide and plan_verifications source for zero raw SQL helpers.
        from post_graph_rag.graph_store import RAGGraphStore

        for method in (RAGGraphStore.decide, RAGGraphStore.plan_verifications):
            msrc = inspect.getsource(method)
            assert "\u2014" not in msrc
            for raw_sql_call in ("_fetch(", "_fetchrow(", "_execute(", "SELECT ", "INSERT ", "UPDATE "):
                assert raw_sql_call not in msrc, (
                    f"Direct raw SQL '{raw_sql_call}' found in {method.__qualname__}"
                )

        assert set(VALID_DECISION_ACTIONS) == {"ACT", "VERIFY", "ABSTAIN"}
        assert set(DEFAULT_STAKES_LOSS_MATRICES.keys()) == {"low", "medium", "high"}
        assert isinstance(
            evaluate_decision(DecisionInput(item_id="u", predicted_value=0.8, posterior_prob=0.99)),
            DecisionVerdict,
        )
        assert isinstance(DEFAULT_STAKES_LOSS_MATRICES["high"], StakesLossMatrix)


# ===========================================================================
# 2. Live PostgreSQL integration tests
# ===========================================================================


@pytest.mark.asyncio
async def test_empirical_bayes_prior_improves_skewed_cold_start_and_zero_overhead_when_off():
    """Skewed positive outcomes dramatically reduce cold-start MAE when EB prior is enabled,
    while default use_empirical_bayes_prior=False makes zero extra DB queries."""
    rag = await _make_decision_rag(
        tag="eb_skew",
        enable_signals=True,
        enable_value_learning=True,
        enable_pgm=False,
        use_empirical_bayes_prior=False,
    )
    try:
        # Index 6 experienced venues in a skewed-positive space (all ~+0.85) + 1 cold-start venue.
        for i in range(6):
            name = f"GoodCafe_{i}"
            await rag.store.upsert_entity(
                name,
                "Restaurant",
                f"Popular cafe #{i}",
                fake_embed(f"cafe_{i}_unique"),
            )
            await rag.record_outcome(name, 0.85, context="dining", backpropagate=False)

        await rag.store.upsert_entity(
            "BrandNewBistro",
            "Restaurant",
            "Brand new unseen restaurant",
            fake_embed("completely_unrelated_xyz_9999"),
        )

        # 1. Verify zero overhead when disabled: get_outcome_prior_mean is NEVER called!
        spy = AsyncMock(side_effect=rag.store.client.get_outcome_prior_mean)
        original = rag.store.client.get_outcome_prior_mean
        rag.store.client.get_outcome_prior_mean = spy  # type: ignore[method-assign]
        try:
            pred_off = await rag.predict_value("BrandNewBistro", context="dining", knn_k=0)
            assert spy.call_count == 0
            assert pred_off.predicted_value == pytest.approx(0.0, abs=1e-9)

            # 2. With use_empirical_bayes_prior=True, cold-start jumps to ~+0.85!
            pred_on = await rag.predict_value(
                "BrandNewBistro",
                context="dining",
                knn_k=0,
                use_empirical_bayes_prior=True,
            )
            assert spy.call_count == 1
            assert pred_on.predicted_value == pytest.approx(0.85, abs=0.05)

            # Cold-start MAE against true +0.85 drops dramatically.
            mae_off = abs(0.85 - pred_off.predicted_value)
            mae_on = abs(0.85 - pred_on.predicted_value)
            assert mae_on < 0.05
            assert mae_off > 0.80
        finally:
            rag.store.client.get_outcome_prior_mean = original  # type: ignore[method-assign]
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_rag_decide_act_verify_abstain_and_plan_verifications_live():
    """Verify rag.decide() across ACT/VERIFY/ABSTAIN and rag.plan_verifications() VoI ordering."""
    rag = await _make_decision_rag(
        tag="decide_e2e",
        enable_signals=True,
        enable_value_learning=True,
        enable_pgm=True,
        enable_domain_transfer=True,
    )
    try:
        # 1. Seed Domain Concept DAG with hard disjoint_with barrier (Lifestyle vs Healthcare).
        dtg = DomainTransferGraph()
        dtg.add_parent("restaurant", "lifestyle", relation_type="is_a")
        dtg.add_parent("doctor", "healthcare", relation_type="is_a")
        dtg.add_disjoint("lifestyle", "healthcare")
        dtg.set_stakes("restaurant", "low")
        dtg.set_stakes("healthcare", "high")

        await rag.store.upsert_concept(
            Concept(name="Lifestyle", kind="category", definition="Leisure"),
            embedding=fake_embed("lifestyle"),
        )
        await rag.store.upsert_concept(
            Concept(name="Healthcare", kind="category", definition="Medicine"),
            embedding=fake_embed("healthcare"),
        )

        # 2. Index entities, recommendations, negative item, and two conflicting claims.
        await rag.index_document(
            "Alice recommended Osteria and DrSmith. BadDiner had awful reviews. "
            "Witness 1 says AuthService uses_auth BetterAuth.",
            metadata=DocumentMetadata(source="notes", document="doc1.md"),
            extraction=ExtractionResult(
                entities=[
                    Entity(name="Alice", type="Person", description="Trusted friend"),
                    Entity(name="Osteria", type="Restaurant", description="Italian restaurant"),
                    Entity(name="DrSmith", type="Doctor", description="Cardiologist"),
                    Entity(name="BadDiner", type="Restaurant", description="Poorly reviewed diner"),
                    Entity(name="AuthService", type="Service", description="Auth microservice"),
                    Entity(name="BetterAuth", type="Technology", description="Auth library"),
                ],
                triples=[
                    Triple(subject="Alice", predicate="recommended", object="Osteria"),
                    Triple(subject="Alice", predicate="recommended", object="DrSmith"),
                    Triple(
                        subject="AuthService",
                        predicate="uses_auth",
                        object="BetterAuth",
                        description="Witness 1 claim",
                    ),
                ],
            ),
        )
        await rag.index_document(
            "Witness 2 says AuthService uses_auth Keycloak.",
            metadata=DocumentMetadata(source="notes", document="doc2.md"),
            extraction=ExtractionResult(
                entities=[
                    Entity(name="AuthService", type="Service", description="Auth microservice"),
                    Entity(name="Keycloak", type="Technology", description="Identity provider"),
                ],
                triples=[
                    Triple(
                        subject="AuthService",
                        predicate="uses_auth",
                        object="Keycloak",
                        description="Witness 2 claim",
                    )
                ],
            ),
        )
        await rag.index_document(
            "BillingService uses_database PostgreSQL.",
            metadata=DocumentMetadata(source="adr", document="db_adr.md"),
            extraction=ExtractionResult(
                entities=[
                    Entity(name="BillingService", type="Service", description="Billing"),
                    Entity(name="PostgreSQL", type="Technology", description="Relational DB"),
                ],
                triples=[
                    Triple(
                        subject="BillingService",
                        predicate="uses_database",
                        object="PostgreSQL",
                        description="Confirmed production database",
                    )
                ],
            ),
        )

        # Activate functional mutex on uses_auth after ingestion so both competing claims coexist for BP.
        rag.set_functional_predicates({"uses_auth"})

        # 3. Emit Alice's integrity trust + direct restaurant competence (no doctor competence).
        await rag.emit_entity_signal("Alice", "trust", 1.5, propagate=False)
        await rag.emit_entity_signal("Alice", "value_credit:restaurant", 1.4, propagate=False)

        # Record repeated positive outcomes on Osteria (low uncertainty ACT) and negative on BadDiner (ABSTAIN).
        for _ in range(3):
            await rag.record_outcome("Osteria", 0.90, context="restaurant", backpropagate=False)
            await rag.record_outcome("BadDiner", -0.85, context="restaurant", backpropagate=False)

        # Boost trust on both conflicting witnesses and on db_adr.md, then solve PGM beliefs!
        await rag.emit_source_signal("notes::doc1.md", "trust", 1.6, propagate=False)
        await rag.emit_source_signal("notes::doc2.md", "trust", 1.6, propagate=False)
        await rag.emit_source_signal("adr::db_adr.md", "trust", 1.8, propagate=False)
        solve_report = await rag.solve_beliefs()
        assert solve_report.num_variables > 0

        # 4. Evaluate rag.decide() across ACT, VERIFY, and ABSTAIN!
        v_act = await rag.decide(
            "Osteria",
            kind="entity",
            domain="restaurant",
            stakes="low",
            transfer_graph=dtg,
            use_pgm=False,
        )
        assert v_act.action == "ACT"
        assert v_act.expected_utility_act > 0.5
        assert v_act.net_voi <= 0.0

        v_verify_hs = await rag.decide(
            "DrSmith",
            kind="entity",
            domain="doctor",
            stakes="high",
            transfer_graph=dtg,
            use_pgm=False,
        )
        assert v_verify_hs.action == "VERIFY"
        assert v_verify_hs.dominant_risk_factor == "high_stakes_unverified"
        assert v_verify_hs.net_voi > 0.0

        v_abstain = await rag.decide(
            "BadDiner",
            kind="entity",
            domain="restaurant",
            stakes="low",
            transfer_graph=dtg,
            use_pgm=False,
        )
        assert v_abstain.action == "ABSTAIN"
        assert v_abstain.expected_utility_act < -0.5
        assert v_abstain.dominant_risk_factor == "negative_utility"

        # 5. plan_verifications(candidates=...) ranks highest VoI first and filters non-positive VoI.
        plan_explicit = await rag.plan_verifications(
            candidates=[
                ("Osteria", "entity"),
                ("DrSmith", "entity"),
                ("BadDiner", "entity"),
            ],
            domain="doctor",
            stakes="high",
            budget=5,
            transfer_graph=dtg,
            use_pgm=False,
        )
        assert len(plan_explicit) >= 1
        assert all(v.net_voi > 0.0 for v in plan_explicit)
        assert any("DrSmith" in v.label for v in plan_explicit)
        for i in range(len(plan_explicit) - 1):
            assert plan_explicit[i].net_voi >= plan_explicit[i + 1].net_voi

        # 6. plan_verifications(candidates=None) pulls top uncertain persisted PGM facts!
        plan_auto = await rag.plan_verifications(
            candidates=None,
            stakes="medium",
            budget=2,
            use_value_learning=False,
        )
        assert 1 <= len(plan_auto) <= 2
        assert all(v.action == "VERIFY" and v.net_voi > 0.0 for v in plan_auto)
        assert any("uses_auth" in v.label for v in plan_auto)
        for i in range(len(plan_auto) - 1):
            assert plan_auto[i].net_voi >= plan_auto[i + 1].net_voi
    finally:
        await _drop_rag(rag)


@pytest.mark.asyncio
async def test_query_param_decision_policy_annotations_and_zero_overhead_when_off():
    """QueryParam(use_decision_policy=True) injects concise decision tags without altering default queries."""
    rag = await _make_decision_rag(
        tag="q_policy",
        enable_signals=True,
        enable_value_learning=True,
        enable_pgm=True,
        use_decision_policy=False,
    )
    try:
        await rag.index_document(
            "OrderService uses_database PostgreSQL.",
            metadata=DocumentMetadata(source="adr", document="orders.md"),
            extraction=ExtractionResult(
                entities=[
                    Entity(name="OrderService", type="Service", description="Handles orders"),
                    Entity(name="PostgreSQL", type="Technology", description="Primary database"),
                ],
                triples=[
                    Triple(
                        subject="OrderService",
                        predicate="uses_database",
                        object="PostgreSQL",
                        description="Primary transactional store",
                    )
                ],
            ),
        )
        await rag.record_outcome("OrderService", 0.90, context="infra", backpropagate=False)

        # 1. Default query (use_decision_policy disabled): ZERO decision keys, ZERO decision metadata.
        base_res = await rag.query_data(
            "What database does OrderService use?",
            QueryParam(
                mode="local",
                ll_keywords=["OrderService"],
                hl_keywords=["OrderService"],
            ),
        )
        assert "decision_policy" not in base_res["metadata"]
        for ent in base_res["data"]["entities"]:
            assert "decision" not in ent
        for rel in base_res["data"]["relationships"]:
            assert "decision" not in rel

        # 2. Opt-in QueryParam(use_decision_policy=True): attaches decision verdicts & injects prompt tags.
        captured_prompts: List[str] = []
        orig_chat = rag.llm.chat_completion

        async def _capture_chat(messages: Any, **kwargs: Any) -> str:
            captured_prompts.append("\n".join(m.get("content", "") for m in messages))
            return await orig_chat(messages, **kwargs)

        rag.llm.chat_completion = _capture_chat  # type: ignore[method-assign]
        res_on = await rag.query(
            "What database does OrderService use?",
            QueryParam(
                mode="local",
                ll_keywords=["OrderService"],
                hl_keywords=["OrderService"],
                use_decision_policy=True,
                decision_domain="infra",
                decision_stakes="medium",
            ),
        )
        assert res_on["answer"]
        assert captured_prompts
        assert "[decision:" in captured_prompts[0]

        data_on = await rag.query_data(
            "What database does OrderService use?",
            QueryParam(
                mode="local",
                ll_keywords=["OrderService"],
                hl_keywords=["OrderService"],
                use_decision_policy=True,
                decision_domain="infra",
                decision_stakes="medium",
            ),
        )
        assert data_on["metadata"]["decision_policy"]["enabled"] is True
        assert data_on["metadata"]["decision_policy"]["stakes"] == "medium"
        assert data_on["data"]["entities"]
        assert "decision" in data_on["data"]["entities"][0]
        assert data_on["data"]["entities"][0]["decision"]["action"] in VALID_DECISION_ACTIONS
        assert data_on["data"]["relationships"]
        assert "decision" in data_on["data"]["relationships"][0]
    finally:
        await _drop_rag(rag)
