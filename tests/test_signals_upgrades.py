"""Unit and live-PostgreSQL tests for the 3 Signals & temporal extraction upgrades.

Covers:
1. Built-in shared-hub protection on ``emit_source_signal(..., exclude_shared_hubs=True)``.
2. Opt-in auto-signal bridge on temporal supersession (functional predicates,
   exclusive predicate groups, polarity flips, and contradiction detection).
3. Relative-date resolution guidance in temporal and conversational extraction prompts.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from conftest import FakeLLM, fake_embed, make_config
from post_graph import Edge, Vertex

from post_graph_rag import (
    CONVERSATIONAL_PROMPT,
    DocumentMetadata,
    GraphExtractor,
    GraphRAG,
    RAGConfig,
    RipplePolicy,
    SignalSpec,
    build_rag_ripple_policy,
    with_excluded_entity_ids,
)
from post_graph_rag.extractor import (
    ContradictionResultSchema,
    Entity,
    ExtractionResult,
    Triple,
)


async def _drop_realm_and_close(rag: GraphRAG, realm: str) -> None:
    try:
        await rag.store.client.drop_realm(realm, cascade=True)
    finally:
        await rag.close()


async def _make_rag(
    *,
    realm: str,
    extraction=None,
    **cfg_overrides,
) -> GraphRAG:
    from conftest import _db_reachable

    cfg = make_config(realm=realm, use_concepts=False, **cfg_overrides)
    if not await _db_reachable(cfg):
        pytest.skip("PostgreSQL with pgvector not reachable")
    rag = GraphRAG(cfg)
    rag.llm = FakeLLM(cfg, extraction=extraction)
    rag.extractor.llm_service = rag.llm
    await rag.initialize()
    return rag


# ===========================================================================
# 1. Pure unit tests (no database required)
# ===========================================================================


class TestSignalsUpgradesUnit:
    def test_auto_demote_config_defaults_and_env_overrides(self, monkeypatch):
        cfg = RAGConfig()
        assert cfg.auto_demote_superseded_signals is False
        assert cfg.auto_demote_superseded_channel == "trust"
        assert cfg.auto_demote_superseded_delta == pytest.approx(-0.75)

        monkeypatch.setenv("RAG_AUTO_DEMOTE_SUPERSEDED_SIGNALS", "true")
        monkeypatch.setenv("RAG_AUTO_DEMOTE_SUPERSEDED_CHANNEL", "reliability")
        monkeypatch.setenv("RAG_AUTO_DEMOTE_SUPERSEDED_DELTA", "-1.25")
        cfg_env = RAGConfig()
        assert cfg_env.auto_demote_superseded_signals is True
        assert cfg_env.auto_demote_superseded_channel == "reliability"
        assert cfg_env.auto_demote_superseded_delta == pytest.approx(-1.25)

    def test_with_excluded_entity_ids_does_not_mutate_and_composes_filters(self):
        base_policy = build_rag_ripple_policy(
            kind="document",
            scope="space",
            max_hops=2,
            hop_decay=0.5,
            exclude_entity_ids=["10"],
        )
        orig_metric = base_policy.metric_fn
        derived = with_excluded_entity_ids(base_policy, ["20"])

        # Original policy is untouched.
        assert base_policy is not derived
        assert base_policy.metric_fn is orig_metric
        assert derived.metric_fn is not orig_metric

        doc_src = Vertex(table_name="documents", realm="r", id="20", payload={})
        ent_10 = Vertex(table_name="entities", realm="r", id="10", payload={})
        ent_20 = Vertex(table_name="entities", realm="r", id="20", payload={})
        ent_30 = Vertex(table_name="entities", realm="r", id="30", payload={})
        edge = Edge(realm="r", id="1", from_id="20", to_id="30", relation_type="mentions", payload={})

        # Prior exclusion (10) still blocked on both base and derived.
        assert base_policy.metric_fn(doc_src, edge, ent_10, 1) == pytest.approx(0.0)
        assert derived.metric_fn(doc_src, edge, ent_10, 1) == pytest.approx(0.0)

        # Newly excluded hub (20) allowed on base, blocked on derived.
        assert base_policy.metric_fn(doc_src, edge, ent_20, 1) > 0.0
        assert derived.metric_fn(doc_src, edge, ent_20, 1) == pytest.approx(0.0)

        # Document vertex with numeric ID "20" does NOT collide with entity exclusion "20"
        # when propagating to a non-excluded entity (30).
        assert derived.metric_fn(doc_src, edge, ent_30, 1) > 0.0
        assert derived.metric_fn(doc_src, edge, ent_30, 2) > 0.0

        # Entity "20" on hop > 1 is blocked as a bridge source as well.
        assert derived.metric_fn(ent_20, edge, ent_30, 2) == pytest.approx(0.0)

    def test_with_excluded_entity_ids_wraps_declarative_policy_without_metric_fn(self):
        bare = RipplePolicy(max_hops=2, hop_decay=0.6, edge_tables=("doc_mentions",))
        assert bare.metric_fn is None
        derived = with_excluded_entity_ids(bare, ["42"])
        assert bare.metric_fn is None
        assert derived.metric_fn is not None

        doc_v = Vertex(table_name="documents", realm="r", id="1", payload={})
        hub_v = Vertex(table_name="entities", realm="r", id="42", payload={})
        leaf_v = Vertex(table_name="entities", realm="r", id="43", payload={})
        edge = Edge(realm="r", id="1", from_id="1", to_id="42", relation_type="mentions", payload={})

        assert derived.metric_fn(doc_v, edge, hub_v, 1) == pytest.approx(0.0)
        assert derived.metric_fn(doc_v, edge, leaf_v, 1) == pytest.approx(0.6)

    def test_derive_source_ripple_args_never_mutates_caller_spec(self):
        cfg = make_config(enable_signals=True)
        rag = GraphRAG(cfg)
        caller_policy = build_rag_ripple_policy(
            kind="document",
            scope="space",
            max_hops=2,
            edge_tables=("doc_mentions", "relations"),
            exclude_entity_ids=["100"],
        )
        caller_spec = SignalSpec(
            name="trust",
            half_life_seconds=86400.0,
            squash="tanh",
            policy=caller_policy,
            description="caller spec",
        )
        orig_metric = caller_spec.policy.metric_fn

        derived_spec, derived_pol = rag.store._derive_source_ripple_args(
            shared_hub_ids={"200"},
            spec=caller_spec,
            policy=None,
            eff_scope="space",
            now=datetime(2026, 6, 1, tzinfo=timezone.utc),
        )
        assert caller_spec.policy is caller_policy
        assert caller_spec.policy.metric_fn is orig_metric
        assert derived_spec is not None and derived_spec is not caller_spec
        assert derived_pol is not None and derived_pol is not caller_policy
        assert derived_spec.policy is derived_pol
        assert derived_spec.half_life_seconds == pytest.approx(86400.0)
        assert derived_pol.max_hops == 2

    @pytest.mark.asyncio
    async def test_auto_demote_helper_noop_when_disabled_and_best_effort_on_error(self):
        cfg_off = make_config(enable_signals=True, auto_demote_superseded_signals=False)
        rag_off = GraphRAG(cfg_off)
        rag_off.store.emit_relation_signal = AsyncMock()  # type: ignore[method-assign]
        await rag_off.store._maybe_demote_superseded_relations(["1", "2"])
        assert rag_off.store.emit_relation_signal.await_count == 0

        cfg_on = make_config(enable_signals=True, auto_demote_superseded_signals=True)
        rag_on = GraphRAG(cfg_on)
        rag_on.store.emit_relation_signal = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("simulated signal outage")
        )
        # Must not raise even if emit_relation_signal fails.
        await rag_on.store._maybe_demote_superseded_relations(["10", "11"])
        assert rag_on.store.emit_relation_signal.await_count == 2

    def test_temporal_and_conversational_prompts_resolve_relative_dates(self):
        cfg = make_config()
        ext = GraphExtractor(FakeLLM(cfg), extract_validity=True)
        prompt = ext.system_prompt

        for phrase in ("yesterday", "last Saturday", "last week", "the week before", "last year"):
            assert phrase in prompt
            assert phrase in CONVERSATIONAL_PROMPT

        assert "verbatim" in prompt.lower()
        assert "verbatim" in CONVERSATIONAL_PROMPT.lower()
        assert "valid_from" in prompt
        assert "valid_from" in CONVERSATIONAL_PROMPT
        # Confirm no em dashes in the new conversational prompt or validity guidance.
        assert "\u2014" not in CONVERSATIONAL_PROMPT

        # Disabling validity extraction still preserves existing contract.
        ext_off = GraphExtractor(FakeLLM(cfg), extract_validity=False)
        assert "Do not populate valid_from" in ext_off.system_prompt

        # Structured field description also reinforces relative-date resolution.
        vf_desc = Triple.model_fields["valid_from"].description or ""
        assert "relative" in vf_desc.lower()
        assert "verbatim" in vf_desc.lower()


# ===========================================================================
# 2. Live PostgreSQL integration tests: Upgrade 1 (shared-hub protection)
# ===========================================================================


@pytest.mark.asyncio
async def test_emit_source_signal_exclude_shared_hubs_protects_cross_doc_entities():
    realm = f"rag_sig_hubp_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(realm=realm, enable_signals=True)
    try:
        emb = fake_embed("boeing aircraft safety")

        # Two chunks for old 2006 filing, one chunk for new 2024 filing, one tombstoned filing.
        c_old_1 = await rag.store.add_document(
            "2006 filing chunk 1: Boeing Legacy 2006 Program and Legacy Multi-Chunk.",
            emb,
            metadata={"source": "sec/2006.txt", "document": "2006.txt", "doc_key": "filing:2006"},
        )
        c_old_2 = await rag.store.add_document(
            "2006 filing chunk 2: Legacy Multi-Chunk details and Clawed Entity.",
            emb,
            metadata={"source": "sec/2006.txt", "document": "2006.txt", "doc_key": "filing:2006"},
        )
        c_new = await rag.store.add_document(
            "2024 filing: Boeing 2024 Safety Review.",
            emb,
            metadata={"source": "sec/2024.txt", "document": "2024.txt", "doc_key": "filing:2024"},
        )
        c_tomb = await rag.store.add_document(
            "Tombstoned filing mentioning Clawed Entity.",
            emb,
            metadata={"source": "sec/tomb.txt", "document": "tomb.txt", "doc_key": "filing:tomb"},
        )

        ent_boeing = await rag.store.upsert_entity("Boeing", "Organization", "Shared cross-era hub", emb)
        ent_legacy = await rag.store.upsert_entity("Legacy 2006 Program", "Project", "Only in 2006", emb)
        ent_multi = await rag.store.upsert_entity("Legacy Multi-Chunk", "Project", "In 2 chunks of 2006", emb)
        ent_safety = await rag.store.upsert_entity("2024 Safety Review", "Program", "Only in 2024", emb)
        ent_clawed = await rag.store.upsert_entity("Clawed Entity", "Topic", "In 2006 + tombstoned doc", emb)

        await rag.store.add_doc_mention(c_old_1, ent_boeing)
        await rag.store.add_doc_mention(c_old_1, ent_legacy)
        await rag.store.add_doc_mention(c_old_1, ent_multi)
        await rag.store.add_doc_mention(c_old_2, ent_multi)
        await rag.store.add_doc_mention(c_old_2, ent_clawed)
        await rag.store.add_doc_mention(c_new, ent_boeing)
        await rag.store.add_doc_mention(c_new, ent_safety)
        await rag.store.add_doc_mention(c_tomb, ent_clawed)

        # Tombstone filing:tomb so it is no longer an active document chunk.
        tomb_receipt = await rag.tombstone_document("filing:tomb", reason="clawback")
        assert tomb_receipt["chunks"] == 1

        # Add a relation Boeing -> 2024 Safety Review so a 2-hop policy would poison
        # 2024 Safety Review if Boeing were not excluded.
        await rag.store.add_relation(
            ent_boeing, ent_safety, "conducted", "Boeing conducted 2024 Safety Review", confidence=0.9
        )

        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        # 1. Default 1-hop propagation with exclude_shared_hubs=True:
        receipts = await rag.emit_source_signal(
            "filing:2006",
            "trust",
            -1.0,
            propagate=True,
            exclude_shared_hubs=True,
            now=t0,
        )
        assert len(receipts) == 2

        v_boeing = await rag.store.client.get_vertex("entities", realm, ent_boeing.id)
        v_legacy = await rag.store.client.get_vertex("entities", realm, ent_legacy.id)
        v_multi = await rag.store.client.get_vertex("entities", realm, ent_multi.id)
        v_safety = await rag.store.client.get_vertex("entities", realm, ent_safety.id)
        v_clawed = await rag.store.client.get_vertex("entities", realm, ent_clawed.id)

        # Shared cross-era hub "Boeing" is completely protected!
        assert v_boeing.signal_value("trust", now=t0) == pytest.approx(0.0, abs=1e-6)
        assert v_safety.signal_value("trust", now=t0) == pytest.approx(0.0, abs=1e-6)
        # Entities exclusive to filing:2006 (including multi-chunk same-doc and
        # entities only shared with a tombstoned doc) ARE demoted.
        assert v_legacy.signal_value("trust", now=t0) < -0.1
        assert v_multi.signal_value("trust", now=t0) < -0.1
        assert v_clawed.signal_value("trust", now=t0) < -0.1

        # Retract cleanly with exclude_shared_hubs=True.
        clr = await rag.clear_source_signal(
            "filing:2006",
            "trust",
            propagate=True,
            exclude_shared_hubs=True,
            now=t0,
        )
        assert len(clr) == 2
        v_legacy_clr = await rag.store.client.get_vertex("entities", realm, ent_legacy.id)
        assert v_legacy_clr.signal_value("trust", now=t0) == pytest.approx(0.0, abs=1e-6)

        # 2. Caller-supplied SignalSpec with pre-existing exclude_entity_ids + 2-hop policy:
        #    Must merge shared hub (Boeing) with caller's exclusion (Legacy 2006 Program)
        #    without mutating caller_spec, and must prevent 2-hop bleed to 2024 Safety Review.
        caller_policy = build_rag_ripple_policy(
            kind="document",
            scope="space",
            max_hops=2,
            hop_decay=0.6,
            edge_tables=("doc_mentions", "relations"),
            exclude_entity_ids=[str(ent_legacy.id)],
        )
        caller_spec = SignalSpec(
            name="freshness",
            half_life_seconds=None,
            squash="tanh",
            policy=caller_policy,
        )
        orig_metric = caller_spec.policy.metric_fn

        await rag.emit_source_signal(
            "filing:2006",
            "freshness",
            -1.0,
            spec=caller_spec,
            propagate=True,
            exclude_shared_hubs=True,
            now=t0,
        )
        # Caller spec untouched!
        assert caller_spec.policy is caller_policy
        assert caller_spec.policy.metric_fn is orig_metric

        v_boeing_f = await rag.store.client.get_vertex("entities", realm, ent_boeing.id)
        v_legacy_f = await rag.store.client.get_vertex("entities", realm, ent_legacy.id)
        v_safety_f = await rag.store.client.get_vertex("entities", realm, ent_safety.id)
        v_multi_f = await rag.store.client.get_vertex("entities", realm, ent_multi.id)

        assert v_boeing_f.signal_value("freshness", now=t0) == pytest.approx(0.0, abs=1e-6)
        assert v_legacy_f.signal_value("freshness", now=t0) == pytest.approx(0.0, abs=1e-6)
        assert v_safety_f.signal_value("freshness", now=t0) == pytest.approx(0.0, abs=1e-6)
        assert v_multi_f.signal_value("freshness", now=t0) < -0.1

        # 3. Backward-compatible default (exclude_shared_hubs=False): Boeing DOES receive signal.
        await rag.emit_source_signal(
            "filing:2006",
            "relevance",
            -1.0,
            propagate=True,
            exclude_shared_hubs=False,
            now=t0,
        )
        v_boeing_r = await rag.store.client.get_vertex("entities", realm, ent_boeing.id)
        assert v_boeing_r.signal_value("relevance", now=t0) < -0.1
    finally:
        await _drop_realm_and_close(rag, realm)


# ===========================================================================
# 3. Live PostgreSQL integration tests: Upgrade 2 (auto-demote on supersession)
# ===========================================================================


@pytest.mark.asyncio
async def test_auto_demote_superseded_signals_off_by_default():
    realm = f"rag_sig_sup_off_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(
        realm=realm,
        enable_signals=True,
        auto_demote_superseded_signals=False,
        functional_predicates={"uses_auth"},
    )
    try:
        emb = fake_embed("python")
        svc = await rag.store.upsert_entity("AuthService", "System", "Auth service", emb)
        old_v = await rag.store.upsert_entity("OAuth1", "Protocol", "Old auth", emb)
        new_v = await rag.store.upsert_entity("OAuth2", "Protocol", "New auth", emb)

        e_old = await rag.store.add_relation(svc, old_v, "uses_auth", "Used OAuth1", embedding=emb)
        e_new = await rag.store.add_relation(svc, new_v, "uses_auth", "Uses OAuth2", embedding=emb)

        closed = await rag.store.supersede_functional(
            svc.id, new_v.id, "uses_auth", e_new.id, {"uses_auth"}
        )
        assert len(closed) == 1 and closed[0]["id"] == str(e_old.id)

        old_reloaded = await rag.store.client.get_edge("relations", realm, e_old.id)
        assert old_reloaded is not None
        assert old_reloaded.signal_value("trust") == pytest.approx(0.0, abs=1e-6)
    finally:
        await _drop_realm_and_close(rag, realm)


@pytest.mark.asyncio
async def test_auto_demote_superseded_signals_across_all_four_supersession_paths():
    realm = f"rag_sig_sup_on_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(
        realm=realm,
        enable_signals=True,
        auto_demote_superseded_signals=True,
        auto_demote_superseded_channel="trust",
        auto_demote_superseded_delta=-0.75,
        functional_predicates={"uses_auth"},
        exclusive_predicate_groups=[{"friend_of", "enemy_of"}],
    )
    try:
        emb = fake_embed("python")
        expected_val = math.tanh(-0.75)

        # Path 1: Functional predicate supersession (uses_auth).
        svc = await rag.store.upsert_entity("AuthService", "System", "Auth service", emb)
        oauth1 = await rag.store.upsert_entity("OAuth1", "Protocol", "Old auth", emb)
        oauth2 = await rag.store.upsert_entity("OAuth2", "Protocol", "New auth", emb)

        e_func_old = await rag.store.add_relation(svc, oauth1, "uses_auth", "Old auth", embedding=emb)
        e_func_new = await rag.store.add_relation(svc, oauth2, "uses_auth", "New auth", embedding=emb)
        closed_func = await rag.store.supersede_functional(
            svc.id, oauth2.id, "uses_auth", e_func_new.id, {"uses_auth"}
        )
        assert [c["id"] for c in closed_func] == [str(e_func_old.id)]

        r_func_old = await rag.store.client.get_edge("relations", realm, e_func_old.id)
        r_func_new = await rag.store.client.get_edge("relations", realm, e_func_new.id)
        assert r_func_old.signal_value("trust") == pytest.approx(expected_val, abs=1e-3)
        assert r_func_new.signal_value("trust") == pytest.approx(0.0, abs=1e-6)
        # Verify propagate=False: endpoint entities were NOT affected.
        v_svc = await rag.store.client.get_vertex("entities", realm, svc.id)
        v_oauth1 = await rag.store.client.get_vertex("entities", realm, oauth1.id)
        assert v_svc.signal_value("trust") == pytest.approx(0.0, abs=1e-6)
        assert v_oauth1.signal_value("trust") == pytest.approx(0.0, abs=1e-6)

        # Path 2: Exclusive predicate group supersession (friend_of -> enemy_of).
        alice = await rag.store.upsert_entity("Alice", "Person", "Alice", emb)
        bob = await rag.store.upsert_entity("Bob", "Person", "Bob", emb)

        e_excl_old = await rag.store.add_relation(alice, bob, "friend_of", "Friends", embedding=emb)
        e_excl_new = await rag.store.add_relation(alice, bob, "enemy_of", "Fell out", embedding=emb)
        closed_excl = await rag.store.supersede_conflicting(
            alice.id, bob.id, "enemy_of", e_excl_new.id, [{"friend_of", "enemy_of"}]
        )
        assert closed_excl == [str(e_excl_old.id)]

        r_excl_old = await rag.store.client.get_edge("relations", realm, e_excl_old.id)
        r_excl_new = await rag.store.client.get_edge("relations", realm, e_excl_new.id)
        assert r_excl_old.signal_value("trust") == pytest.approx(expected_val, abs=1e-3)
        assert r_excl_new.signal_value("trust") == pytest.approx(0.0, abs=1e-6)

        # Path 3: Polarity flip supersession (works_at positive -> negated).
        acme = await rag.store.upsert_entity("Acme", "Organization", "Acme Corp", emb)
        e_pol_old = await rag.store.add_relation(
            alice, acme, "works_at", "Worked at Acme", negated=False, embedding=emb
        )
        e_pol_new = await rag.store.add_relation(
            alice, acme, "works_at", "No longer works at Acme", negated=True, embedding=emb
        )
        closed_pol = await rag.store.supersede_opposite_polarity(
            alice.id, acme.id, "works_at", True, e_pol_new.id
        )
        assert [c["id"] for c in closed_pol] == [str(e_pol_old.id)]

        r_pol_old = await rag.store.client.get_edge("relations", realm, e_pol_old.id)
        r_pol_new = await rag.store.client.get_edge("relations", realm, e_pol_new.id)
        assert r_pol_old.signal_value("trust") == pytest.approx(expected_val, abs=1e-3)
        assert r_pol_new.signal_value("trust") == pytest.approx(0.0, abs=1e-6)

        # Path 4: Contradiction detection via full index_document() pipeline.
        rag.config.contradiction_detection = True
        ext_paris = ExtractionResult(
            entities=[
                Entity(name="Charlie", type="Person", description="Traveler"),
                Entity(name="Paris", type="Location", description="City in France"),
            ],
            triples=[
                Triple(
                    subject="Charlie",
                    predicate="lives_in",
                    object="Paris",
                    description="Charlie lives in Paris",
                )
            ],
        )
        res1 = await rag.index_document(
            "Charlie lives in Paris.",
            metadata=DocumentMetadata(source="chat", document="d1"),
            extraction=ext_paris,
        )
        assert len(res1["added_edge_ids"]) == 1
        old_city_edge_id = str(res1["added_edge_ids"][0])

        # Configure FakeLLM so contradiction detection returns old_city_edge_id.
        rag.llm._extraction = ContradictionResultSchema(contradicted_ids=[old_city_edge_id])
        ext_berlin = ExtractionResult(
            entities=[
                Entity(name="Charlie", type="Person", description="Traveler"),
                Entity(name="Berlin", type="Location", description="City in Germany"),
            ],
            triples=[
                Triple(
                    subject="Charlie",
                    predicate="lives_in",
                    object="Berlin",
                    description="Charlie moved to Berlin",
                )
            ],
        )
        res2 = await rag.index_document(
            "Charlie moved to Berlin.",
            metadata=DocumentMetadata(source="chat", document="d2"),
            extraction=ext_berlin,
        )
        assert old_city_edge_id in res2["superseded_ids"]
        r_city_old = await rag.store.client.get_edge("relations", realm, old_city_edge_id)
        r_city_new = await rag.store.client.get_edge(
            "relations", realm, str(res2["added_edge_ids"][0])
        )
        assert r_city_old.signal_value("trust") == pytest.approx(expected_val, abs=1e-3)
        assert r_city_new.signal_value("trust") == pytest.approx(0.0, abs=1e-6)
    finally:
        await _drop_realm_and_close(rag, realm)


@pytest.mark.asyncio
async def test_auto_demote_custom_channel_delta_and_non_fatal_guard():
    realm = f"rag_sig_sup_cust_{uuid.uuid4().hex[:8]}"
    rag = await _make_rag(
        realm=realm,
        enable_signals=True,
        auto_demote_superseded_signals=True,
        auto_demote_superseded_channel="freshness",
        auto_demote_superseded_delta=-1.2,
        functional_predicates={"current_ceo"},
    )
    try:
        emb = fake_embed("python")
        corp = await rag.store.upsert_entity("Northwind", "Organization", "Corp", emb)
        ceo1 = await rag.store.upsert_entity("Jane Doe", "Person", "Former CEO", emb)
        ceo2 = await rag.store.upsert_entity("John Roe", "Person", "New CEO", emb)
        ceo3 = await rag.store.upsert_entity("Pat Lee", "Person", "Latest CEO", emb)

        e1 = await rag.store.add_relation(corp, ceo1, "current_ceo", "CEO 1", embedding=emb)
        e2 = await rag.store.add_relation(corp, ceo2, "current_ceo", "CEO 2", embedding=emb)
        await rag.store.supersede_functional(corp.id, ceo2.id, "current_ceo", e2.id, {"current_ceo"})

        r1 = await rag.store.client.get_edge("relations", realm, e1.id)
        assert r1.signal_value("freshness") == pytest.approx(math.tanh(-1.2), abs=1e-3)
        assert r1.signal_value("trust") == pytest.approx(0.0, abs=1e-6)

        # Even if emit_relation_signal fails, supersession still completes cleanly.
        rag.store.emit_relation_signal = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("transient signal write error")
        )
        e3 = await rag.store.add_relation(corp, ceo3, "current_ceo", "CEO 3", embedding=emb)
        closed = await rag.store.supersede_functional(
            corp.id, ceo3.id, "current_ceo", e3.id, {"current_ceo"}
        )
        assert [c["id"] for c in closed] == [str(e2.id)]
        r2 = await rag.store.client.get_edge("relations", realm, e2.id)
        assert (r2.payload or {}).get("superseded_by") == str(e3.id)
    finally:
        await _drop_realm_and_close(rag, realm)
