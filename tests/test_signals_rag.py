"""Unit and live-PostgreSQL tests for the post-graph-rag Signals layer."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from conftest import FakeLLM, fake_embed, make_config
from post_graph import Edge, PostGraphError

from post_graph_rag import (
    Concept,
    GraphRAG,
    QueryParam,
    RAGConfig,
    RipplePolicy,
    SignalSpec,
    build_default_rag_signal_specs,
    build_rag_ripple_policy,
    evaluate_signal_map,
    format_signal_tag,
    modulate_score,
)
from post_graph_rag.signals import is_edge_active_for_ripple, normalize_rag_edge_weight

# ===========================================================================
# 1. Pure unit tests (no database required)
# ===========================================================================


class TestRAGSignalsUnit:
    def test_config_defaults_are_100_percent_backward_compatible(self):
        cfg = RAGConfig()
        assert cfg.enable_signals is False
        assert cfg.signal_scope == "space"
        assert cfg.use_signals_in_retrieval is False
        assert cfg.retrieval_signal_channel == "trust"
        assert cfg.retrieval_signal_weight == pytest.approx(0.25)
        assert cfg.retrieval_min_signal is None
        assert cfg.include_signals_in_context is False
        assert cfg.auto_reinforce_salience is False
        assert cfg.auto_reinforce_salience_delta == pytest.approx(0.15)

        p = QueryParam()
        assert p.signal_channel is None
        assert p.signal_weight is None
        assert p.min_signal is None
        assert p.include_signals_in_context is None

    def test_weight_normalization_and_active_edge_checks(self):
        assert normalize_rag_edge_weight({}) == pytest.approx(1.0)
        assert normalize_rag_edge_weight({"confidence": 0.75}) == pytest.approx(0.75)
        assert normalize_rag_edge_weight({"weight": 0.6}) == pytest.approx(0.6)
        assert normalize_rag_edge_weight({"weight": 8}) == pytest.approx(0.8)
        assert normalize_rag_edge_weight({"weight": 25}) == pytest.approx(1.0)
        assert normalize_rag_edge_weight({"weight": 0}) == pytest.approx(0.0)

        live_edge = Edge(realm="r", id="1", from_id="1", to_id="2", relation_type="r", payload={"weight": 5})
        expired_edge = Edge(realm="r", id="2", from_id="1", to_id="2", relation_type="r", payload={"t_expired": "2025-01-01T00:00:00Z"})
        superseded_edge = Edge(realm="r", id="3", from_id="1", to_id="2", relation_type="r", payload={"superseded_by": "9"})
        dormant_edge = Edge(realm="r", id="4", from_id="1", to_id="2", relation_type="r", payload={"dormant_since": "2025-01-01T00:00:00Z"})

        assert is_edge_active_for_ripple(live_edge) is True
        assert is_edge_active_for_ripple(expired_edge) is False
        assert is_edge_active_for_ripple(superseded_edge) is False
        assert is_edge_active_for_ripple(dormant_edge) is False

    def test_score_modulation_and_context_formatting(self):
        # Strictly neutral when signal == 0 or weight == 0.
        assert modulate_score(0.8, 0.0, 0.25) == pytest.approx(0.8)
        assert modulate_score(0.8, 0.9, 0.0) == pytest.approx(0.8)
        assert modulate_score(0.8, 1.0, 0.25) == pytest.approx(1.0)
        assert modulate_score(0.8, -1.0, 0.25) == pytest.approx(0.6)

        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        raw = {
            "trust": {
                "direct_z": 1.0,
                "propagated_z": 0.0,
                "updated_at": t0.isoformat(),
                "half_life_seconds": None,
                "squash": "tanh",
            }
        }
        sm = evaluate_signal_map(raw, now=t0)
        assert "trust" in sm
        tag = format_signal_tag(sm)
        assert tag.startswith(" [signals: trust=+")
        assert format_signal_tag({}) == ""
        assert format_signal_tag(None) == ""

        specs = build_default_rag_signal_specs(scope="space")
        assert set(specs.keys()) == {"trust", "salience", "relevance"}
        assert specs["trust"].policy.scope == "space"


# ===========================================================================
# 2. Live PostgreSQL integration tests
# ===========================================================================


async def _make_rag(
    *,
    realm: str,
    enable_signals: bool = True,
    signal_scope: str = "space",
    use_signals_in_retrieval: bool = False,
    include_signals_in_context: bool = False,
    auto_reinforce_salience: bool = False,
) -> GraphRAG:
    cfg = make_config(
        realm=realm,
        enable_signals=enable_signals,
        signal_scope=signal_scope,
        use_signals_in_retrieval=use_signals_in_retrieval,
        include_signals_in_context=include_signals_in_context,
        auto_reinforce_salience=auto_reinforce_salience,
        use_concepts=False,
    )
    rag = GraphRAG(cfg)
    rag.llm = FakeLLM(cfg)
    rag.extractor.llm_service = rag.llm
    await rag.initialize()
    return rag


async def _drop_schema(rag: GraphRAG, realm: str) -> None:
    try:
        await rag.store.client._execute(f'DROP SCHEMA IF EXISTS "{realm}" CASCADE')
    except Exception:
        pass
    await rag.close()


@pytest.mark.asyncio
async def test_backward_compatibility_and_idempotent_upgrade():
    realm = f"rag_sig_bc_{uuid.uuid4().hex[:8]}"
    rag_off = await _make_rag(realm=realm, enable_signals=False)
    try:
        v = await rag_off.store.upsert_entity(
            "Zeus", "God", "King of the Olympian gods", fake_embed("zeus olympian gods")
        )
        loaded = await rag_off.store.client.get_vertex("entities", realm, v.id)
        assert loaded is not None
        assert loaded.signals is None

        # Retrieval has zero signal fields when disabled.
        qd = await rag_off.query_data("zeus", param=QueryParam(mode="local", top_k=3))
        assert qd["data"]["entities"]
        assert "signals" not in qd["data"]["entities"][0]

        with pytest.raises(PostGraphError, match="signals"):
            await rag_off.emit_entity_signal("Zeus", "trust", 1.0)
    finally:
        await rag_off.close()

    # Re-open same realm with enable_signals=True -> idempotent in-place upgrade.
    rag_on = await _make_rag(realm=realm, enable_signals=True)
    try:
        receipt = await rag_on.emit_entity_signal("Zeus", "trust", 1.0)
        assert receipt.origin_reading.value > 0.7
        assert set(s.name for s in rag_on.list_registered_signal_specs()) >= {
            "trust",
            "salience",
            "relevance",
        }
    finally:
        await _drop_schema(rag_on, realm)


@pytest.mark.asyncio
async def test_property_diffusion_bitemporal_filtering_and_concept_flow():
    realm = f"rag_sig_diff_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(realm=realm, enable_signals=True)
    try:
        alice = await rag.store.upsert_entity("Alice", "Person", "Engineer", fake_embed("python"))
        bob = await rag.store.upsert_entity("Bob", "Person", "Collaborator", fake_embed("python"))
        charlie = await rag.store.upsert_entity("Charlie", "Person", "Former colleague", fake_embed("python"))

        # Active relation Alice -> Bob (confidence=0.8)
        await rag.store.add_relation(
            alice, bob, "collaborates_with", "Works together", confidence=0.8, embedding=fake_embed("python")
        )
        # Expired relation Alice -> Charlie: ripples MUST NOT cross expired relations!
        expired_edge = await rag.store.add_relation(
            alice, charlie, "worked_with", "Old link", confidence=1.0, embedding=fake_embed("python")
        )
        await rag.store.client.upsert_edge(
            "relations",
            realm=realm,
            edge_id=expired_edge.id,
            from_id=alice.id,
            to_id=charlie.id,
            relation_type=expired_edge.relation_type,
            payload={**(expired_edge.payload or {}), "t_expired": "2024-01-01T00:00:00+00:00"},
        )

        # Seed a concept and ground Alice & Bob to it.
        db_concept = await rag.store.upsert_concept(
            Concept(name="Core Engineering", kind="taxonomic", definition="Core team", locked=True),
            fake_embed("python"),
        )
        await rag.store.ground_entity_to_concept(alice.id, db_concept.id, "instance_of", confidence=0.9)
        await rag.store.ground_entity_to_concept(bob.id, db_concept.id, "instance_of", confidence=0.9)

        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        receipt = await rag.emit_entity_signal("Alice", "green", 1.0, now=t0)
        assert receipt.nodes_updated >= 2

        v_bob = await rag.store.client.get_vertex("entities", realm, bob.id)
        v_charlie = await rag.store.client.get_vertex("entities", realm, charlie.id)
        v_concept = await rag.store.client.get_vertex("concepts", realm, db_concept.id)

        assert v_bob.signal_breakdown("green", now=t0).propagated_z > 0.0
        assert v_concept.signal_breakdown("green", now=t0).propagated_z > 0.0
        assert v_charlie.signal_breakdown("green", now=t0).propagated_z == pytest.approx(0.0)

        # Query-time inference sees Alice's greenness on Bob too.
        inf_bob = await rag.infer_entity_signal("Bob", "green", now=t0)
        assert inf_bob.inferred_z > 0.0
        all_inf = await rag.infer_entity_signals("Bob", now=t0)
        assert "green" in all_inf

        # Concept signal ripples down to grounded entities.
        await rag.emit_concept_signal("Core Engineering", "priority", 1.0, now=t0)
        v_bob_prio = await rag.store.client.get_vertex("entities", realm, bob.id)
        assert v_bob_prio.signal_breakdown("priority", now=t0).propagated_z > 0.0

        # Retract Alice's green signal cleanly cancels Bob's propagated greenness.
        await rag.clear_entity_signal("Alice", "green", now=t0)
        v_bob_cleared = await rag.store.client.get_vertex("entities", realm, bob.id)
        assert v_bob_cleared.signal_breakdown("green", now=t0).propagated_z == pytest.approx(0.0, abs=1e-6)
    finally:
        await _drop_schema(rag, realm)


@pytest.mark.asyncio
async def test_retrieval_reranking_filtering_context_tags_and_salience():
    realm = f"rag_sig_ret_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(
        realm=realm,
        enable_signals=True,
        auto_reinforce_salience=True,
    )
    try:
        # Both entities have identical embeddings so vector distance ties cleanly.
        vec = fake_embed("zeus olympian gods")
        e_low = await rag.store.upsert_entity("ZeusLowTrust", "God", "Unverified myth", vec)
        e_high = await rag.store.upsert_entity("ZeusHighTrust", "God", "Verified canon", vec)

        await rag.emit_entity_signal(e_low.id, "trust", -2.0, propagate=False)
        await rag.emit_entity_signal(e_high.id, "trust", 2.0, propagate=False)

        # 1. With signal reranking + context tags enabled per query:
        qd = await rag.query_data(
            "zeus olympian gods",
            param=QueryParam(
                mode="local",
                top_k=5,
                signal_channel="trust",
                signal_weight=0.5,
                include_signals_in_context=True,
            ),
        )
        names = [e["entity_name"] for e in qd["data"]["entities"]]
        assert names[0] == "ZeusHighTrust"
        assert "signals" in qd["data"]["entities"][0]
        assert qd["data"]["entities"][0]["signals"]["trust"] > 0.9

        # 2. min_signal floor filters out strongly negative entity.
        qd_filtered = await rag.query_data(
            "zeus olympian gods",
            param=QueryParam(
                mode="local",
                top_k=5,
                signal_channel="trust",
                min_signal=0.0,
            ),
        )
        filtered_names = [e["entity_name"] for e in qd_filtered["data"]["entities"]]
        assert "ZeusHighTrust" in filtered_names
        assert "ZeusLowTrust" not in filtered_names

        # 3. Full query() renders compact signal tags in LLM prompt.
        await rag.query(
            "zeus olympian gods",
            param=QueryParam(
                mode="local",
                top_k=5,
                signal_channel="trust",
                include_signals_in_context=True,
            ),
        )
        last_prompt = rag.llm.chat_calls[-1][0][-1]["content"]
        assert "[signals:" in last_prompt
        assert "trust=+" in last_prompt

        # 4. auto_reinforce_salience emitted salience pulses on retrieved entities!
        v_high = await rag.store.client.get_vertex("entities", realm, e_high.id)
        assert v_high.signal_value("salience") > 0.0

        # 5. Top entities ranking + persisted SignalSpec round-trip.
        top_trust = await rag.get_top_entities_by_signal("trust", limit=5)
        assert top_trust[0][0].id == e_high.id

        custom_spec = SignalSpec(
            name="risk",
            half_life_seconds=3600.0,
            squash="softsign",
            policy=RipplePolicy(max_hops=1, hop_decay=0.4),
        )
        await rag.save_signal_spec(custom_spec)
        assert await rag.get_signal_spec("risk") == custom_spec
        assert any(s.name == "risk" for s in await rag.list_signal_specs())
        assert await rag.delete_signal_spec("risk") is True
    finally:
        await _drop_schema(rag, realm)


@pytest.mark.asyncio
async def test_space_isolation_and_relation_inference():
    realm = f"rag_sig_sp_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(realm=realm, enable_signals=True, signal_scope="space")
    try:
        u1 = await rag.store.upsert_entity("User1", "User", "U1", fake_embed("python"), space="sp_a")
        u2 = await rag.store.upsert_entity("User2", "User", "U2", fake_embed("python"), space="sp_a")
        m1 = await rag.store.upsert_entity("Movie1", "Movie", "M1", fake_embed("python"), space="sp_a")
        u_other = await rag.store.upsert_entity("UserOther", "User", "Other", fake_embed("python"), space="sp_b")

        # User1 <-> User2 in sp_a, plus cross-space edge to sp_b.
        await rag.store.add_relation(u1, u2, "similar", "Similar taste", confidence=0.8, space="sp_a")
        await rag.store.add_relation(u1, u_other, "similar", "Cross space", confidence=0.8, space="sp_a")
        r_u1_m1 = await rag.store.add_relation(u1, m1, "liked", "Liked movie", confidence=1.0, space="sp_a")

        # Default scope="space" isolates sp_a from sp_b.
        await rag.emit_entity_signal(u1.id, "green", 1.0, space="sp_a")
        v_u2 = await rag.store.client.get_vertex("entities", realm, u2.id)
        v_other = await rag.store.client.get_vertex("entities", realm, u_other.id)
        assert v_u2.signal_breakdown("green").propagated_z > 0.0
        assert v_other.signal_breakdown("green").propagated_z == pytest.approx(0.0)

        # Relation signal + query-time relation inference for non-existent User2 -> Movie1.
        await rag.emit_relation_signal(r_u1_m1.id, "like", 1.0)
        inf_rel = await rag.infer_relation_signal(u2.id, m1.id, "like", space="sp_a")
        assert inf_rel.edge_exists is False
        assert inf_rel.inferred_z > 0.0

        recs = await rag.infer_relations_for_entity(u2.id, "like", space="sp_a")
        assert len(recs) >= 1
        assert recs[0].to_id == m1.id
    finally:
        await _drop_schema(rag, realm)


@pytest.mark.asyncio
async def test_document_chunk_signal_reranking_filtering_and_source_helpers():
    realm = f"rag_sig_doc_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(realm=realm, enable_signals=True, use_signals_in_retrieval=False)
    try:
        # Insert 3 chunks across 2 sources (2 chunks share source "filing_old.txt", 1 is "filing_new.txt").
        emb = fake_embed("boeing aircraft safety")
        c_old_1 = await rag.store.add_document(
            "Old 2006 filing chunk 1 about Boeing commercial aircraft.",
            emb,
            metadata={
                "source": "sec/filing_old.txt",
                "document": "filing_old.txt",
                "doc_key": "sec/filing_old.txt::filing_old.txt",
            },
        )
        c_old_2 = await rag.store.add_document(
            "Old 2006 filing chunk 2 about Boeing backlog.",
            emb,
            metadata={
                "source": "sec/filing_old.txt",
                "document": "filing_old.txt",
                "doc_key": "sec/filing_old.txt::filing_old.txt",
            },
        )
        c_new = await rag.store.add_document(
            "New 2024 filing chunk about Boeing 737-9 safety and FAA oversight.",
            emb,
            metadata={
                "source": "sec/filing_new.txt",
                "document": "filing_new.txt",
                "doc_key": "sec/filing_new.txt::filing_new.txt",
            },
        )

        # Link c_old_1 -> entity via doc_mentions to test document-to-entity propagation.
        ent_old = await rag.store.upsert_entity(
            "Legacy Program", "Project", "2006 legacy program", emb
        )
        await rag.store.add_doc_mention(c_old_1, ent_old)

        # 1. Zero-signal neutrality on document chunks.
        base_res = await rag.query_data(
            "boeing aircraft safety",
            QueryParam(mode="naive", top_k=5),
        )
        neut_res = await rag.query_data(
            "boeing aircraft safety",
            QueryParam(mode="naive", top_k=5, signal_channel="freshness", signal_weight=0.7),
        )
        assert [c["chunk_id"] for c in base_res["data"]["chunks"]] == [
            c["chunk_id"] for c in neut_res["data"]["chunks"]
        ]

        # 2. Emit source-level negative signal across both chunks of filing_old.txt
        #    with propagate=True -> ripples onto Legacy Program via doc_mentions!
        old_receipts = await rag.emit_source_signal(
            "filing_old.txt", "freshness", -1.0, propagate=True
        )
        assert len(old_receipts) == 2
        v_ent_old = await rag.store.client.get_vertex("entities", realm, ent_old.id)
        assert v_ent_old.signal_value("freshness") < 0.0

        # Emit positive signal on filing_new.txt.
        new_receipts = await rag.emit_source_signal("filing_new.txt", "freshness", 1.0)
        assert len(new_receipts) == 1

        # 3. Verify get_top_documents_by_signal ranks c_new highest and old chunks lowest.
        top_docs = await rag.get_top_documents_by_signal("freshness", limit=5)
        assert top_docs[0][0].id == c_new.id
        assert top_docs[0][1] > 0.7

        # 4. Retrieval modulation promotes c_new to rank 1 and attaches signals tag.
        mod_res = await rag.query_data(
            "boeing aircraft safety",
            QueryParam(
                mode="naive",
                top_k=5,
                signal_channel="freshness",
                signal_weight=0.7,
                include_signals_in_context=True,
            ),
        )
        mod_chunks = mod_res["data"]["chunks"]
        assert mod_chunks[0]["chunk_id"] == c_new.id
        assert mod_chunks[0]["signals"]["freshness"] > 0.7

        # 5. min_signal=-0.2 filters out BOTH stale chunks of filing_old.txt completely!
        filt_res = await rag.query_data(
            "boeing aircraft safety",
            QueryParam(
                mode="naive",
                top_k=5,
                signal_channel="freshness",
                signal_weight=0.7,
                min_signal=-0.2,
                include_signals_in_context=True,
            ),
        )
        filt_ids = {c["chunk_id"] for c in filt_res["data"]["chunks"]}
        assert c_new.id in filt_ids
        assert c_old_1.id not in filt_ids
        assert c_old_2.id not in filt_ids

        # 6. clear_source_signal retracts both chunks and the rippled entity back to 0.
        clr_receipts = await rag.clear_source_signal(
            "filing_old.txt", "freshness", propagate=True
        )
        assert len(clr_receipts) == 2
        v_ent_after = await rag.store.client.get_vertex("entities", realm, ent_old.id)
        assert v_ent_after.signal_value("freshness") == pytest.approx(0.0, abs=1e-6)
    finally:
        await _drop_schema(rag, realm)


@pytest.mark.asyncio
async def test_ripple_policy_hub_exclusion_and_relation_filters():
    realm = f"rag_sig_hub_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(realm=realm, enable_signals=True)
    try:
        emb = fake_embed("computing history")
        e_ae = await rag.store.upsert_entity("Analytical Engine", "System", "AE", emb)
        e_hub = await rag.store.upsert_entity("Charles Babbage", "Person", "Shared Hub", emb)
        e_de = await rag.store.upsert_entity("Difference Engine", "System", "DE", emb)
        e_ada = await rag.store.upsert_entity("Ada Lovelace", "Person", "Ada", emb)

        await rag.store.add_relation(e_ae, e_hub, "DESIGNED_BY", "AE -> Hub", confidence=0.9)
        await rag.store.add_relation(e_hub, e_de, "DESIGNED", "Hub -> DE", confidence=0.9)
        await rag.store.add_relation(e_ae, e_ada, "DOCUMENTED_BY", "AE -> Ada", confidence=0.9)
        # Weak edge to test min_edge_weight
        e_weak = await rag.store.upsert_entity("Weak Note", "Note", "Weak", emb)
        await rag.store.add_relation(e_ae, e_weak, "MENTIONED_IN", "Weak link", confidence=0.2)

        # Policy blocking the shared bridge hub + weak edges + MENTIONED_IN
        isolated_policy = build_rag_ripple_policy(
            kind="entity",
            scope="space",
            max_hops=2,
            hop_decay=0.6,
            exclude_entity_ids=[str(e_hub.id)],
            exclude_relation_types=["MENTIONED_IN"],
            min_edge_weight=0.5,
        )
        await rag.emit_entity_signal(
            e_ae.id, "cluster_focus", 1.0, policy=isolated_policy, propagate=True
        )

        v_ada = await rag.store.client.get_vertex("entities", realm, e_ada.id)
        v_hub = await rag.store.client.get_vertex("entities", realm, e_hub.id)
        v_de = await rag.store.client.get_vertex("entities", realm, e_de.id)
        v_weak = await rag.store.client.get_vertex("entities", realm, e_weak.id)

        assert v_ada.signal_value("cluster_focus") > 0.0
        assert v_hub.signal_value("cluster_focus") == pytest.approx(0.0, abs=1e-6)
        assert v_de.signal_value("cluster_focus") == pytest.approx(0.0, abs=1e-6)
        assert v_weak.signal_value("cluster_focus") == pytest.approx(0.0, abs=1e-6)

        # Also test relation_types allowlist: only DOCUMENTED_BY allowed.
        allow_policy = build_rag_ripple_policy(
            kind="entity",
            scope="space",
            max_hops=2,
            hop_decay=0.6,
            relation_types=["documented_by"],
        )
        await rag.emit_entity_signal(
            e_ae.id, "doc_only", 1.0, policy=allow_policy, propagate=True
        )
        v_ada2 = await rag.store.client.get_vertex("entities", realm, e_ada.id)
        v_hub2 = await rag.store.client.get_vertex("entities", realm, e_hub.id)
        assert v_ada2.signal_value("doc_only") > 0.0
        assert v_hub2.signal_value("doc_only") == pytest.approx(0.0, abs=1e-6)
    finally:
        await _drop_schema(rag, realm)
