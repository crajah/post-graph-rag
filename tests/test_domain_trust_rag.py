"""End-to-end PostgreSQL tests for Domain-Scoped Transferable Trust in post-graph-rag.

Covers:
- Zero-raw-SQL static audit across post_graph_rag/domain_trust.py, value.py, and pgm.py.
- Automatic Concept-DAG DomainTransferGraph builder (concepts, is_a/part_of,
  overlaps_with/relates_to/disjoint_with, OntologySpec.disjoint_with, embeddings).
- (a) restaurant -> movie attenuated competence transfer.
- (b) restaurant -/-> doctor hard disjoint_with block + high_stakes_unverified while
  preserving orthogonal baseline integrity trust.
- (c) 2-hop Me -> Alice -> Bob -> Restaurant ripples cleanly while Me -> Alice -> Bob -> Doctor
  stays strictly blocked.
- (d) Asymmetric negative trust (Alice=-0.8, Bob=-0.8) NEVER double-negates into positive trust.
- (e) Target-only backpropagation: failed movie outcome (actual=-0.8) drops value_credit:movie
  and damps empirical transfer affinity while leaving value_credit:restaurant, global value_credit,
  and baseline trust bit-for-bit untouched.
- (f) PGM R_{p,d} Loopy BP gives high reliability/low entropy on restaurant, moderate on movie,
  and uninformed high entropy on doctor with zero factor edge across disjoint domains.
- (g) Exact non-regression when domain_transfer_graph=None / use_domain_transfer=False.
"""

from __future__ import annotations

import pathlib
import uuid
from typing import Any, Dict

import pytest
from conftest import TEST_DSN, FakeLLM, fake_embed, make_config
from post_graph.signals import evaluate_signal_channel

from post_graph_rag import (
    Concept,
    GraphRAG,
    OntologySpec,
    compile_rag_factor_graph,
    domain_source_var_id,
    solve_factor_graph,
)


def _dt_realm(tag: str) -> str:
    return f"test_dt_rag_{tag}_{uuid.uuid4().hex[:8]}"


async def _make_dt_rag(
    *,
    tag: str,
    enable_signals: bool = True,
    enable_value_learning: bool = True,
    enable_pgm: bool = True,
    use_concepts: bool = True,
    **overrides: Any,
) -> GraphRAG:
    from post_graph import AsyncPostGraph

    realm = _dt_realm(tag)
    cfg = make_config(
        realm=realm,
        embedding_dim=16,
        enable_signals=enable_signals,
        enable_value_learning=enable_value_learning,
        enable_pgm=enable_pgm,
        use_concepts=use_concepts,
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
    await rag.close()


async def _add_entity(rag: GraphRAG, name: str, entity_type: str = "Entity", desc: str = "") -> str:
    v = await rag.store.client.add_vertex(
        "entities",
        realm=rag.config.realm,
        space=rag.config.space,
        payload={"name": name, "entity_type": entity_type, "description": desc or name},
        embedding=fake_embed(name),
    )
    return str(v.id)


async def _add_relation(
    rag: GraphRAG,
    from_id: str,
    to_id: str,
    relation_type: str,
    *,
    payload: Dict[str, Any] | None = None,
) -> str:
    p = {"description": f"{from_id} {relation_type} {to_id}", "weight": 1.0, "confidence": 1.0}
    if payload:
        p.update(payload)
    e = await rag.store.client.add_edge(
        "relations",
        realm=rag.config.realm,
        space=rag.config.space,
        from_id=from_id,
        to_id=to_id,
        relation_type=relation_type,
        payload=p,
    )
    return str(e.id)


async def _seed_concept_dag(rag: GraphRAG) -> Dict[str, str]:
    """Seed Lifestyle/Healthcare Concept DAG with is_a, overlaps_with, disjoint_with, and stakes."""
    concepts_spec = [
        ("Lifestyle", "category", "Leisure and entertainment domains", [1.0, 0.0, 0.0] + [0.0] * 13),
        ("Healthcare", "category", "Clinical medical domains", [0.0, 1.0, 0.0] + [0.0] * 13),
        ("Restaurant", "domain", "Dining and restaurants", [0.95, 0.0, 0.31] + [0.0] * 13),
        ("Movie", "domain", "Cinema and films", [0.90, 0.0, 0.43] + [0.0] * 13),
        ("Doctor", "domain", "Physicians and medical care", [0.0, 0.99, 0.14] + [0.0] * 13),
        ("Podcast", "domain", "Audio shows", [0.85, 0.0, 0.52] + [0.0] * 13),
        ("Book", "domain", "Books and reading", [0.0, 0.0, 1.0] + [0.0] * 13),
        ("Theater", "domain", "Stage plays and drama", [0.0, 0.0, 0.90, 0.4359] + [0.0] * 12),
    ]
    cids: Dict[str, str] = {}
    for name, kind, defn, emb in concepts_spec:
        v = await rag.store.upsert_concept(
            Concept(name=name, kind=kind, definition=defn),
            embedding=emb,
        )
        cids[name] = str(v.id)

    await rag.store.link_concept_hierarchy(cids["Restaurant"], cids["Lifestyle"], "is_a")
    await rag.store.link_concept_hierarchy(cids["Movie"], cids["Lifestyle"], "is_a")
    await rag.store.link_concept_hierarchy(cids["Podcast"], cids["Lifestyle"], "is_a")
    await rag.store.link_concept_hierarchy(cids["Doctor"], cids["Healthcare"], "is_a")
    await rag.store.link_concept_association(
        cids["Restaurant"],
        cids["Movie"],
        "overlaps_with",
        confidence=1.0,
        rationale="Shared leisure taste preferences",
    )
    await rag.store.link_concept_association(
        cids["Lifestyle"],
        cids["Healthcare"],
        "disjoint_with",
        confidence=1.0,
        rationale="Entertainment taste is disjoint from medical expertise",
    )
    # Also persist declarative OntologySpec.disjoint_with to verify both sources load cleanly.
    await rag.store.save_ontology_spec(
        OntologySpec(version=1, disjoint_with=[["Lifestyle", "Healthcare"]]),
        space=rag.config.space,
    )
    return cids


# ===========================================================================
# 1. Static zero-raw-SQL architectural audit
# ===========================================================================


def test_no_raw_sql_in_domain_trust_layer():
    """post_graph_rag/domain_trust.py must use strictly post-graph abstractions (zero raw SQL)."""
    root = pathlib.Path(__file__).resolve().parents[1] / "post_graph_rag"
    for fname in ("domain_trust.py", "value.py", "pgm.py"):
        src = (root / fname).read_text(encoding="utf-8")
        for forbidden in ("_fetch", "_execute", "SELECT ", "INSERT ", "DELETE ", "CREATE TABLE"):
            assert forbidden not in src, f"Forbidden raw SQL token {forbidden!r} found in {fname}"


# ===========================================================================
# 2. Concept-DAG builder + (a) transfer, (b) disjoint/high-stakes, (e) target-only backprop
# ===========================================================================


@pytest.mark.asyncio
async def test_concept_dag_transfer_disjoint_block_and_target_only_backprop():
    """End-to-end Postgres test for Concept-DAG builder, (a) restaurant->movie, (b) restaurant-/->doctor, and (e) target-only backprop."""
    rag = await _make_dt_rag(tag="core", domain_stakes={"healthcare": "high", "lifestyle": "low"})
    try:
        await _seed_concept_dag(rag)

        # Verify automatic Concept-DAG builder populates hierarchy, overlaps, disjoints, embeddings, stakes
        dtg = await rag.build_domain_transfer_graph()
        assert dtg.affinity("restaurant", "movie").affinity == pytest.approx(0.70, abs=1e-4)
        assert dtg.affinity("restaurant", "movie").mechanism == "explicit_overlap"
        assert dtg.affinity("restaurant", "podcast").mechanism == "hierarchy_ancestor"
        assert dtg.affinity("restaurant", "podcast").affinity == pytest.approx(0.36, abs=1e-4)
        assert dtg.affinity("restaurant", "doctor").affinity == 0.0
        assert dtg.affinity("restaurant", "doctor").mechanism == "disjoint_barrier"
        assert dtg.get_stakes("doctor") == "high"
        # Non-disjoint embedding fallback works for Book <-> Theater (cos=0.90 > 0.65)
        assert dtg.affinity("book", "theater").mechanism == "embedding_fallback"
        assert dtg.affinity("book", "theater").affinity > 0.50

        alice_id = await _add_entity(rag, "Alice", "Person")
        osteria_id = await _add_entity(rag, "Osteria", "Restaurant")
        indie_movie_id = await _add_entity(rag, "IndieFilm", "Movie")
        dr_smith_id = await _add_entity(rag, "DrSmith", "Doctor")

        await _add_relation(rag, alice_id, osteria_id, "recommended")
        await _add_relation(rag, alice_id, indie_movie_id, "recommended")
        await _add_relation(rag, alice_id, dr_smith_id, "recommended")

        # Give Alice strong orthogonal integrity trust (+0.90) and direct restaurant competence (+0.85)
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, alice_id, "trust", 0.90, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, alice_id, "value_credit:restaurant", 0.85, propagate=False
        )

        # (a) restaurant -> movie transfers attenuated competence
        alice_rest = await rag.infer_domain_trust("Alice", "restaurant", transfer_graph=dtg)
        alice_movie = await rag.infer_domain_trust("Alice", "movie", transfer_graph=dtg)
        assert alice_rest.competence_trust == pytest.approx(0.85, abs=1e-3)
        assert alice_rest.integrity_trust == pytest.approx(0.90, abs=1e-3)
        assert 0.50 < alice_movie.competence_trust < alice_rest.competence_trust
        assert alice_movie.direct_competence is None
        assert alice_movie.transferred_competence == pytest.approx(0.70 * 0.85, abs=1e-3)

        pred_rest = await rag.predict_value("Osteria", context="restaurant", domain_transfer_graph=dtg)
        pred_movie = await rag.predict_value("IndieFilm", context="movie", domain_transfer_graph=dtg)
        assert pred_rest.factor_scores["source"] is not None
        assert pred_movie.factor_scores["source"] is not None
        assert pred_rest.factor_scores["source"] > pred_movie.factor_scores["source"] > 0.55
        assert pred_rest.predicted_value > pred_movie.predicted_value > 0.30
        assert pred_movie.high_stakes_unverified is False
        assert pred_movie.domain_trust is not None
        assert "restaurant" in pred_movie.domain_trust["transferred_from_domains"]

        # (b) restaurant -/-> doctor (disjoint_with) transfers 0.000 competence, flags high_stakes_unverified,
        # and keeps Alice's orthogonal baseline integrity trust (+0.90) intact!
        alice_doc = await rag.infer_domain_trust("Alice", "doctor", transfer_graph=dtg)
        assert alice_doc.competence_trust == 0.0
        assert alice_doc.effective_trust == 0.0
        assert alice_doc.integrity_trust == pytest.approx(0.90, abs=1e-3)
        assert alice_doc.uncertainty == pytest.approx(1.0)
        assert alice_doc.high_stakes_unverified is True

        pred_doc = await rag.predict_value("DrSmith", context="doctor", domain_transfer_graph=dtg)
        assert pred_doc.predicted_value == pytest.approx(0.0, abs=1e-6)
        assert pred_doc.uncertainty == pytest.approx(1.0, abs=1e-4)
        assert pred_doc.high_stakes_unverified is True
        assert pred_doc.domain_trust is not None
        assert pred_doc.domain_trust["sources"][0]["integrity_trust"] == pytest.approx(0.90, abs=1e-3)
        assert pred_doc.domain_trust["sources"][0]["competence_trust"] == 0.0

        # (e) Target-only backpropagation: failed movie outcome (actual=-0.8) drops value_credit:movie
        # and damps empirical restaurant->movie affinity while leaving value_credit:restaurant,
        # global value_credit, and baseline trust bit-for-bit unchanged!
        alice_before = await rag.store.client.get_vertex(
            "entities", rag.config.realm, alice_id, include_signals=True
        )
        rest_sig_before = dict(alice_before.signals["value_credit:restaurant"])
        trust_sig_before = dict(alice_before.signals["trust"])
        assert "value_credit" not in alice_before.signals

        receipt = await rag.record_outcome(
            "IndieFilm",
            -0.80,
            context="movie",
            domain_transfer_graph=dtg,
            empirical_damping=0.5,
        )
        assert {u.channel for u in receipt.credit_updates} == {"value_credit:movie"}
        alice_updates = [u for u in receipt.credit_updates if u.id == alice_id]
        assert len(alice_updates) == 1
        assert alice_updates[0].channel == "value_credit:movie"
        assert alice_updates[0].new_value < 0.0

        alice_after = await rag.store.client.get_vertex(
            "entities", rag.config.realm, alice_id, include_signals=True
        )
        assert alice_after.signals["value_credit:restaurant"] == rest_sig_before
        assert alice_after.signals["trust"] == trust_sig_before
        assert "value_credit" not in alice_after.signals
        assert evaluate_signal_channel(alice_after.signals, "value_credit:movie").value < 0.0
        # Empirical transfer affinity restaurant -> movie damped cleanly by 0.5
        assert dtg.affinity("restaurant", "movie").affinity == pytest.approx(0.35, abs=1e-4)
    finally:
        await _drop_rag(rag)


# ===========================================================================
# 3. (c) 2-hop endorsement chain & (d) Asymmetric negative non-inversion
# ===========================================================================


@pytest.mark.asyncio
async def test_multihop_endorsement_ripple_and_asymmetric_negative_rule():
    """Verify (c) Me -> Alice -> Bob -> Restaurant vs Doctor and (d) (-0.8)*(-0.8) never flips positive."""
    rag = await _make_dt_rag(tag="multihop", domain_stakes={"healthcare": "high"})
    try:
        await _seed_concept_dag(rag)
        dtg = await rag.build_domain_transfer_graph()

        me_id = await _add_entity(rag, "Me", "Person")
        alice_id = await _add_entity(rag, "Alice", "Person")
        bob_id = await _add_entity(rag, "Bob", "Person")
        bistro_id = await _add_entity(rag, "BistroLuna", "Restaurant")
        clinic_id = await _add_entity(rag, "DrJones", "Doctor")

        # Me has proven restaurant competence; Me -> Alice -> Bob -> BistroLuna & DrJones
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, me_id, "trust", 0.95, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, me_id, "value_credit:restaurant", 0.90, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, alice_id, "trust", 0.85, propagate=False
        )
        await _add_relation(rag, me_id, alice_id, "trusts", payload={"domain": "restaurant"})
        await _add_relation(rag, alice_id, bob_id, "vouched_for", payload={"domain": "restaurant"})
        await _add_relation(rag, bob_id, bistro_id, "recommended")
        await _add_relation(rag, bob_id, clinic_id, "recommended")

        # (c) 2-hop Me -> Alice -> Bob -> Restaurant ripples cleanly
        pred_bistro = await rag.predict_value("BistroLuna", context="restaurant", domain_transfer_graph=dtg)
        assert pred_bistro.factor_scores["source"] is not None and pred_bistro.factor_scores["source"] > 0.15
        assert pred_bistro.predicted_value > 0.08
        assert pred_bistro.domain_trust is not None
        bob_src = pred_bistro.domain_trust["sources"][0]
        assert bob_src["has_multihop_evidence"] is True
        assert bob_src["competence_trust"] > 0.15

        # (c) Me -> Alice -> Bob -> Doctor stays strictly blocked
        pred_clinic = await rag.predict_value("DrJones", context="doctor", domain_transfer_graph=dtg)
        assert pred_clinic.predicted_value == pytest.approx(0.0, abs=1e-6)
        assert pred_clinic.uncertainty == pytest.approx(1.0, abs=1e-4)
        assert pred_clinic.high_stakes_unverified is True

        # (d) Asymmetric negative trust: Alice_bad (-0.8) -> Bob_bad (-0.8) -> Item NEVER flips positive
        bad_alice = await _add_entity(rag, "BadAlice", "Person")
        bad_bob = await _add_entity(rag, "BadBob", "Person")
        shady_spot = await _add_entity(rag, "ShadySpot", "Restaurant")
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, bad_alice, "trust", -0.80, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, bad_alice, "value_credit:restaurant", -0.80, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, bad_bob, "trust", -0.80, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, bad_bob, "value_credit:restaurant", -0.80, propagate=False
        )
        e_bad_ab = await _add_relation(rag, bad_alice, bad_bob, "trusts")
        await rag.store.client.set_edge_signal(
            "relations", rag.config.realm, e_bad_ab, "trust", -0.80, propagate=False
        )
        await _add_relation(rag, bad_bob, shady_spot, "recommended")

        bad_bob_read = await rag.infer_domain_trust("BadBob", "restaurant", transfer_graph=dtg)
        assert bad_bob_read.competence_trust < 0.0
        assert bad_bob_read.effective_trust < 0.0

        # Also test unscored target endorsed via two negative edges (-0.8 * -0.8 MUST NOT flip positive)
        bad_charlie = await _add_entity(rag, "BadCharlie", "Person")
        e_bad_bc = await _add_relation(rag, bad_bob, bad_charlie, "trusts")
        await rag.store.client.set_edge_signal(
            "relations", rag.config.realm, e_bad_bc, "trust", -0.80, propagate=False
        )
        bad_ch_read = await rag.infer_domain_trust("BadCharlie", "restaurant", transfer_graph=dtg)
        assert bad_ch_read.competence_trust <= 0.0
        assert bad_ch_read.effective_trust <= 0.0
    finally:
        await _drop_rag(rag)


# ===========================================================================
# 4. (f) PGM R_{p,d} domain-conditioned reliability & Loopy BP calibration
# ===========================================================================


@pytest.mark.asyncio
async def test_pgm_domain_conditioned_reliability_and_entropy():
    """Verify PGM R_{p,d} Loopy BP gives high confidence on restaurant, moderate on movie, high entropy on doctor."""
    rag = await _make_dt_rag(tag="pgm_dt", domain_stakes={"healthcare": "high"})
    try:
        await _seed_concept_dag(rag)
        dtg = await rag.build_domain_transfer_graph()

        # Ingest three single-source claims from Alice across restaurant, movie, and doctor,
        # plus independent corroboration on two restaurant claims so R_{alice, restaurant} becomes high.
        doc_alice = await rag.store.client.add_vertex(
            "documents",
            realm=rag.config.realm,
            space=rag.config.space,
            payload={"doc_key": "alice_notes", "source": "Alice", "document": "alice_notes", "content": "Alice recs"},
            embedding=fake_embed("alice"),
        )
        doc_corrob1 = await rag.store.client.add_vertex(
            "documents",
            realm=rag.config.realm,
            space=rag.config.space,
            payload={"doc_key": "critic_1", "source": "Critic1", "document": "critic_1", "content": "Critic1"},
            embedding=fake_embed("critic1"),
        )
        doc_corrob2 = await rag.store.client.add_vertex(
            "documents",
            realm=rag.config.realm,
            space=rag.config.space,
            payload={"doc_key": "critic_2", "source": "Critic2", "document": "critic_2", "content": "Critic2"},
            embedding=fake_embed("critic2"),
        )
        # Seed Alice's direct restaurant track record on her document vertex (no movie/doctor credit!)
        await rag.store.client.set_vertex_signal(
            "documents", rag.config.realm, doc_alice.id, "trust", 0.90, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "documents", rag.config.realm, doc_alice.id, "value_credit:restaurant", 0.85, propagate=False
        )

        alice_ent = await _add_entity(rag, "Alice", "Person")
        rest_1 = await _add_entity(rag, "Trattoria", "Restaurant")
        rest_2 = await _add_entity(rag, "RamenBar", "Restaurant")
        movie_1 = await _add_entity(rag, "SunsetFilm", "Movie")
        doctor_1 = await _add_entity(rag, "DrCardio", "Doctor")

        e_r1 = await _add_relation(
            rag,
            alice_ent,
            rest_1,
            "recommended",
            payload={"sources": [str(doc_alice.id), str(doc_corrob1.id), str(doc_corrob2.id)], "domain": "restaurant"},
        )
        e_r2 = await _add_relation(
            rag,
            alice_ent,
            rest_2,
            "recommended",
            payload={"sources": [str(doc_alice.id)], "domain": "restaurant"},
        )
        e_m1 = await _add_relation(
            rag,
            alice_ent,
            movie_1,
            "recommended",
            payload={"sources": [str(doc_alice.id)], "domain": "movie"},
        )
        e_d1 = await _add_relation(
            rag,
            alice_ent,
            doctor_1,
            "recommended",
            payload={"sources": [str(doc_alice.id)], "domain": "doctor"},
        )

        compiled = await rag.compile_space_factor_graph(
            domain_transfer_graph=dtg,
            edge_domains={e_r1: "restaurant", e_r2: "restaurant", e_m1: "movie", e_d1: "doctor"},
        )

        v_rest = domain_source_var_id("alice_notes", "restaurant")
        v_movie = domain_source_var_id("alice_notes", "movie")
        v_doc = domain_source_var_id("alice_notes", "doctor")
        assert v_rest in compiled.graph.variables
        assert v_movie in compiled.graph.variables
        assert v_doc in compiled.graph.variables

        # Verify PairwiseFactor couples restaurant <-> movie, and ZERO factor touches doctor!
        coupling_factors = [
            f
            for f in compiled.graph.factors
            if getattr(f, "metadata", {}).get("kind") == "domain_reliability_transfer"
        ]
        assert len(coupling_factors) == 1
        assert set(coupling_factors[0].var_ids) == {v_rest, v_movie}
        assert all(v_doc not in f.var_ids for f in coupling_factors)

        report = solve_factor_graph(compiled.graph, damping=0.5, max_iter=30)
        assert report.converged is True

        b_rest = report.beliefs[v_rest]
        b_movie = report.beliefs[v_movie]
        b_doc = report.beliefs[v_doc]

        # Expected reliability strictly ordered: restaurant > movie > doctor (~0.50 neutral)
        assert b_rest.expected_value is not None and b_rest.expected_value > 0.72
        assert b_movie.expected_value is not None and 0.54 < b_movie.expected_value < b_rest.expected_value
        assert b_doc.expected_value is not None and abs(b_doc.expected_value - 0.50) < 0.05

        # Entropy strictly ordered: restaurant < movie < doctor (unseen disjoint stays highest entropy)
        assert b_rest.entropy_bits < b_movie.entropy_bits < b_doc.entropy_bits

        # Fact posteriors reflect domain-conditioned reliability too
        p_rest_fact = report.beliefs[compiled.edge_var_ids[e_r2]].p_true
        p_movie_fact = report.beliefs[compiled.edge_var_ids[e_m1]].p_true
        p_doc_fact = report.beliefs[compiled.edge_var_ids[e_d1]].p_true
        assert p_rest_fact is not None and p_movie_fact is not None and p_doc_fact is not None
        assert p_rest_fact > p_movie_fact > p_doc_fact
        assert abs(p_doc_fact - 0.50) < 0.05

        # Also verify solve_beliefs persists domain-conditioned beliefs without error
        persisted = await rag.solve_beliefs(
            domain_transfer_graph=dtg,
            edge_domains={e_r1: "restaurant", e_r2: "restaurant", e_m1: "movie", e_d1: "doctor"},
        )
        assert persisted.converged is True
    finally:
        await _drop_rag(rag)


# ===========================================================================
# 5. (g) Exact non-regression when domain transfer is disabled (default)
# ===========================================================================


@pytest.mark.asyncio
async def test_exact_non_regression_when_domain_transfer_disabled():
    """When domain_transfer_graph=None and enable_domain_transfer=False, Value & PGM match baseline bit-for-bit."""
    rag = await _make_dt_rag(tag="nonreg")
    try:
        alice_id = await _add_entity(rag, "Alice", "Person")
        spot_id = await _add_entity(rag, "CornerCafe", "Restaurant")
        e_id = await _add_relation(rag, alice_id, spot_id, "recommended")

        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, alice_id, "trust", 0.80, propagate=False
        )
        await rag.store.client.set_vertex_signal(
            "entities", rag.config.realm, alice_id, "value_credit", 0.60, propagate=False
        )

        # Default predict_value (domain transfer OFF): no domain_trust keys, uses classic baseline fallback
        pred = await rag.predict_value("CornerCafe", context="coffee")
        assert pred.domain_trust is None
        assert pred.high_stakes_unverified is False
        d_out = pred.to_dict()
        assert "domain_trust" not in d_out
        assert "high_stakes_unverified" not in d_out
        # Classic evaluate_contributor_credit: 0.8 * 0.60 + 0.2 * 0.80 = 0.64
        assert pred.predicted_value == pytest.approx(0.64, abs=1e-3)

        # Default record_outcome (domain transfer OFF): still applies configured baseline_spillover (0.25)
        rec = await rag.record_outcome("CornerCafe", 0.90, context="coffee")
        channels = {u.channel for u in rec.credit_updates}
        assert "value_credit:coffee" in channels
        assert "value_credit" in channels

        # Default PGM compilation (domain_transfer_graph=None): compiles classic single R_d, no domain vars
        compiled = await rag.compile_space_factor_graph()
        assert compiled.domain_source_var_ids == {}
        assert e_id in compiled.edge_var_ids

        # Direct compile_rag_factor_graph check: identical variable/factor sets when domain_transfer_graph=None
        edges = await rag.store.get_all_relations_for_pgm(space=rag.config.space)
        c1 = compile_rag_factor_graph(edges, {str(edges[0].id): ["doc_a"]})
        c2 = compile_rag_factor_graph(
            edges, {str(edges[0].id): ["doc_a"]}, domain_transfer_graph=None, edge_domains=None
        )
        assert list(c1.graph.variables.keys()) == list(c2.graph.variables.keys())
        assert len(c1.graph.factors) == len(c2.graph.factors)
    finally:
        await _drop_rag(rag)
