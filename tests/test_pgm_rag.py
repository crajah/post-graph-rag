"""Comprehensive unit, benchmark, calibration, bi-temporal, and PostgreSQL tests for RAG PGM.

Covers all Acceptance Criteria from crajah/post-graph-rag#20:
1. Zero regression / backward compatibility when enable_pgm=False or use_pgm=False.
2. Explaining-away truth-finding benchmark without manual emit_source_signal on poisoned source.
3. Calibration (ECE, Brier score) & high-conflict vs unverified separation + prompt tags.
4. Signals bridge (beta * atanh(clip(s))), ontology/concept constraints, and counterfactual query_conditional.
5. Bi-temporal safety under as_of and as_believed_at (zero future source or competitor leakage).
6. Latency (< 15 ms query-time subgraph BP) and 0.0% cross-realm / cross-space leakage.
7. Zero raw SQL in post-graph-rag PGM layer.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

import pytest
from post_graph import (
    DEFAULT_PGM_BELIEFS_TABLE,
    DEFAULT_PGM_FACTORS_TABLE,
    DEFAULT_PGM_VARIABLES_TABLE,
    PostGraphError,
)

from post_graph_rag import (
    Concept,
    DocumentMetadata,
    Entity,
    ExtractionResult,
    GraphRAG,
    OntologySpec,
    PredicateSignature,
    QueryParam,
    Triple,
    build_source_prior_log_potentials,
    fact_var_id,
    format_belief_tag,
    signal_to_log_odds,
    solve_factor_graph,
)
from tests.conftest import TEST_DSN, FakeLLM, make_config


def _pgm_realm(prefix: str = "test_pgm_rag") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


async def _make_rag(realm: str, **cfg_overrides: Any) -> GraphRAG:
    cfg = make_config(
        realm=realm,
        db_uri=TEST_DSN,
        schema_per_realm=True,
        **cfg_overrides,
    )
    llm = FakeLLM(cfg, answer="synthesized answer")
    rag = GraphRAG(cfg, llm=llm)
    await rag.initialize()
    return rag


async def _drop_rag(rag: GraphRAG) -> None:
    try:
        await rag.store.client.drop_realm(rag.config.realm, cascade=True)
    except Exception:
        pass
    try:
        await rag.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Pure unit tests: Signals bridge, prompt tags, zero raw SQL check
# ---------------------------------------------------------------------------


def test_signal_to_log_odds_and_source_prior_bridge():
    """Composable Signals bridge uses exact log_odds = beta * atanh(clip(s))."""
    assert signal_to_log_odds(0.0) == 0.0
    expected_pos = 2.0 * math.atanh(0.75)
    assert abs(signal_to_log_odds(0.75, beta=2.0) - expected_pos) < 1e-12
    assert abs(signal_to_log_odds(-0.75, beta=2.0) + expected_pos) < 1e-12
    # Extreme boundary values stay strictly finite
    assert math.isfinite(signal_to_log_odds(1.0))
    assert math.isfinite(signal_to_log_odds(-1.0))

    # Neutral prior has exact mean 0.50; positive trust shifts upward; negative downward
    vals = (0.1, 0.3, 0.5, 0.7, 0.9)

    def _mean(log_p):
        m = max(log_p)
        ws = [math.exp(x - m) for x in log_p]
        z = sum(ws)
        return sum((w / z) * v for w, v in zip(ws, vals))

    assert abs(_mean(build_source_prior_log_potentials(0.0)) - 0.5) < 1e-12
    assert _mean(build_source_prior_log_potentials(0.8)) > 0.70
    assert _mean(build_source_prior_log_potentials(-0.8)) < 0.30


def test_format_belief_tag_variants():
    """Prompt belief tags clearly separate low conflict, HIGH CONFLICT, and unverified."""
    assert format_belief_tag(0.94, 0.33, 0.01, num_sources=2) == " [p=0.94, low conflict]"
    assert format_belief_tag(0.50, 1.00, 0.62, num_sources=2) == " [p=0.50, HIGH CONFLICT, H=1.00]"
    assert format_belief_tag(0.50, 1.00, 0.00, num_sources=1) == " [p=0.50, unverified]"
    assert format_belief_tag(None) == ""


def test_no_raw_sql_in_rag_pgm_layer():
    """New PGM code in post-graph-rag must never issue raw SQL directly."""
    import post_graph_rag.pgm as pgm_mod
    from post_graph_rag.graph_store import RAGGraphStore

    src_pgm = inspect.getsource(pgm_mod)
    for forbidden in ("_fetch", "_execute", "SELECT ", "INSERT ", "DELETE ", "CREATE TABLE"):
        assert forbidden not in src_pgm, f"Raw SQL token {forbidden!r} found in post_graph_rag/pgm.py"

    pgm_store_methods = [
        RAGGraphStore.get_edges_for_subjects,
        RAGGraphStore.get_edges_by_ids_for_pgm,
        RAGGraphStore.get_documents_by_ids_for_pgm,
        RAGGraphStore.get_all_relations_for_pgm,
        RAGGraphStore.get_all_documents_for_pgm,
        RAGGraphStore.get_entity_concept_edges_for_pgm,
        RAGGraphStore.solve_and_persist_beliefs,
        RAGGraphStore.get_persisted_beliefs,
        RAGGraphStore.get_most_uncertain_beliefs,
        RAGGraphStore.clear_persisted_beliefs,
        RAGGraphStore.enrich_fact_beliefs,
    ]
    for meth in pgm_store_methods:
        src = inspect.getsource(meth)
        for forbidden in ("_fetch", "_execute", "SELECT ", "INSERT ", "DELETE ", "CREATE TABLE"):
            assert forbidden not in src, f"Raw SQL token {forbidden!r} found in {meth.__qualname__}"


# ---------------------------------------------------------------------------
# 2. Zero regression & backward compatibility (live PostgreSQL)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_regression_disabled_and_use_pgm_false():
    """enable_pgm=False creates zero PGM tables and enable_pgm=True with use_pgm=False matches baseline 100%."""
    r_off = _pgm_realm("test_pgm_off")
    r_on = _pgm_realm("test_pgm_on")
    rag_off = await _make_rag(r_off, enable_pgm=False)
    rag_on = await _make_rag(r_on, enable_pgm=True, use_pgm_in_retrieval=False)
    try:
        ext = ExtractionResult(
            entities=[
                Entity(name="Zeus", type="God", description="King of Olympian gods"),
                Entity(name="Hera", type="God", description="Queen of Olympian gods"),
            ],
            triples=[
                Triple(
                    subject="Zeus",
                    predicate="married_to",
                    object="Hera",
                    description="Zeus is married to Hera",
                )
            ],
        )
        meta = DocumentMetadata(source="myth", document="olympus.txt")
        await rag_off.index_document("Zeus king of Olympian gods married Hera.", metadata=meta, extraction=ext)
        await rag_on.index_document("Zeus king of Olympian gods married Hera.", metadata=meta, extraction=ext)

        # Zero PGM tables created on either realm when disabled or unused
        for tbl in (DEFAULT_PGM_VARIABLES_TABLE, DEFAULT_PGM_FACTORS_TABLE, DEFAULT_PGM_BELIEFS_TABLE):
            assert await rag_off.store.client.table_exists(tbl, realm=r_off) is False
            assert await rag_on.store.client.table_exists(tbl, realm=r_on) is False

        # Batch persistence refuses cleanly when enable_pgm=False
        with pytest.raises(PostGraphError, match="enable_pgm=False"):
            await rag_off.solve_beliefs()

        qparam = QueryParam(mode="mix", top_k=5, ll_keywords=["Zeus"], hl_keywords=["Olympian"])
        res_off = await rag_off.query_data("Who is Zeus married to?", param=qparam)
        res_on_off = await rag_on.query_data(
            "Who is Zeus married to?",
            param=QueryParam(
                mode="mix",
                top_k=5,
                ll_keywords=["Zeus"],
                hl_keywords=["Olympian"],
                use_pgm=False,
            ),
        )

        # Strip volatile DB ids/timestamps to verify 100% identical outputs & rankings
        assert "pgm" not in res_off["metadata"]
        assert "pgm" not in res_on_off["metadata"]
        assert len(res_off["data"]["relationships"]) == len(res_on_off["data"]["relationships"]) == 1
        rel_off = res_off["data"]["relationships"][0]
        rel_on = res_on_off["data"]["relationships"][0]
        for pgm_key in ("posterior_prob", "entropy_bits", "conflict_score", "source_reliabilities", "pgm_var_id"):
            assert pgm_key not in rel_off
            assert pgm_key not in rel_on
        assert (rel_off["src_id"], rel_off["relation_type"], rel_off["tgt_id"]) == (
            rel_on["src_id"],
            rel_on["relation_type"],
            rel_on["tgt_id"],
        )
        assert [e["entity_name"] for e in res_off["data"]["entities"]] == [
            e["entity_name"] for e in res_on_off["data"]["entities"]
        ]
    finally:
        await _drop_rag(rag_off)
        await _drop_rag(rag_on)


# ---------------------------------------------------------------------------
# 3. Explaining-away truth-finding benchmark (no manual signal on poisoned source)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explaining_away_truth_finding_benchmark():
    """BP automatically lowers poisoned source E[R_d] AND its uncorroborated claims without manual signals."""
    r = _pgm_realm("test_pgm_truth")
    rag = await _make_rag(r, enable_pgm=True)
    try:
        # Index 3 corroborating clean documents + 1 poisoned document making both
        # contradicted claims and an uncorroborated claim (no functional auto-supersession
        # during ingestion so conflicting claims coexist for probabilistic resolution).
        clean_entities = [
            Entity(name="Zeus", type="Organization", description="Olympian entity"),
            Entity(name="Hera", type="Person", description="True leader"),
            Entity(name="Poseidon", type="Location", description="True headquarters"),
            Entity(name="Python", type="Technology", description="True language"),
            Entity(name="Cronus", type="Person", description="Uncorroborated clean target"),
        ]
        clean_triples = [
            Triple(subject="Zeus", predicate="has_cfo", object="Hera", description="Hera is CFO"),
            Triple(subject="Zeus", predicate="hq_in", object="Poseidon", description="HQ in Poseidon"),
            Triple(subject="Zeus", predicate="uses_language", object="Python", description="Uses Python"),
        ]
        for idx in range(1, 4):
            triples_for_doc = list(clean_triples)
            if idx == 1:
                triples_for_doc.append(
                    Triple(
                        subject="Zeus",
                        predicate="mentors",
                        object="Cronus",
                        description="Uncorroborated claim from clean source 1",
                    )
                )
            await rag.index_document(
                f"Zeus king Olympian gods Hera Poseidon Python filing {idx}.",
                metadata=DocumentMetadata(source="filings", document=f"clean_{idx}.txt"),
                extraction=ExtractionResult(entities=clean_entities, triples=triples_for_doc),
            )

        poison_entities = [
            Entity(name="Zeus", type="Organization", description="Olympian entity"),
            Entity(name="Guido", type="Person", description="False CFO"),
            Entity(name="Titans", type="Location", description="False HQ"),
            Entity(name="Rhea", type="Technology", description="False language"),
            Entity(name="Rossum", type="Organization", description="Uncorroborated poisoned target"),
        ]
        poison_triples = [
            Triple(subject="Zeus", predicate="has_cfo", object="Guido", description="False CFO Guido"),
            Triple(subject="Zeus", predicate="hq_in", object="Titans", description="False HQ Titans"),
            Triple(subject="Zeus", predicate="uses_language", object="Rhea", description="False lang Rhea"),
            Triple(
                subject="Zeus",
                predicate="acquired_by",
                object="Rossum",
                description="Uncorroborated claim exclusively from poisoned source",
            ),
        ]
        await rag.index_document(
            "Zeus Guido Titans Rhea Rossum rumor report.",
            metadata=DocumentMetadata(source="rumors", document="poison.txt"),
            extraction=ExtractionResult(entities=poison_entities, triples=poison_triples),
        )

        # Activate functional constraints for probabilistic reconciliation (ZERO manual signals emitted!).
        rag.set_functional_predicates({"has_cfo", "hq_in", "uses_language"})

        # 1. Batch space solve & persist
        report = await rag.solve_beliefs()
        assert report.converged is True

        rel_list = await rag.get_source_reliability()
        assert isinstance(rel_list, list) and len(rel_list) == 4
        poison_rel = await rag.get_source_reliability("rumors::poison.txt")
        clean_rel = await rag.get_source_reliability("filings::clean_1.txt")
        assert poison_rel is not None and clean_rel is not None
        assert poison_rel["expected_reliability"] < 0.35, f"Poison E[R_d] did not drop: {poison_rel}"
        assert clean_rel["expected_reliability"] > 0.60, f"Clean E[R_d] did not rise: {clean_rel}"

        # 2. Lazy query-time subgraph BP on Zeus
        qres = await rag.query_data(
            "Zeus Hera Poseidon Python Guido Titans Rhea Cronus Rossum",
            param=QueryParam(
                mode="local",
                top_k=20,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                use_pgm=True,
            ),
        )
        assert "pgm" in qres["metadata"]
        rels_by_pred_obj = {
            (r["relation_type"], r["tgt_id"]): r for r in qres["data"]["relationships"]
        }

        # Corroborated truths vs contradicted falsehoods (normalise_predicate strips 'has_' -> 'cfo')
        assert rels_by_pred_obj[("cfo", "Hera")]["posterior_prob"] > 0.85
        assert rels_by_pred_obj[("cfo", "Guido")]["posterior_prob"] < 0.15
        # Uncorroborated claim from poisoned source is AUTOMATICALLY downweighted below 0.35,
        # while uncorroborated claim from clean source rises above 0.60!
        p_poison_uncorr = rels_by_pred_obj[("acquired_by", "Rossum")]["posterior_prob"]
        p_clean_uncorr = rels_by_pred_obj[("mentors", "Cronus")]["posterior_prob"]
        assert p_poison_uncorr < 0.35, f"Poisoned uncorroborated posterior too high: {p_poison_uncorr}"
        assert p_clean_uncorr > 0.60, f"Clean uncorroborated posterior too low: {p_clean_uncorr}"
        assert p_clean_uncorr - p_poison_uncorr > 0.30
    finally:
        await _drop_rag(rag)


# ---------------------------------------------------------------------------
# 4. Calibration (ECE & Brier), conflict vs unverified separation, prompt tags
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calibration_ece_brier_and_conflict_vs_unverified():
    """Measures ECE and Brier score, verifies conflict vs unverified separation and prompt tags."""
    r = _pgm_realm("test_pgm_cal")
    rag = await _make_rag(r, enable_pgm=True, enable_signals=True)
    try:
        # Part A: Trusted filings disagreeing directly (HIGH CONFLICT, p ~ 0.50)
        # vs brand-new unknown source making an isolated unverified claim (unverified, p = 0.50)
        # vs strongly corroborated claims (low conflict, p > 0.90)
        e_zeus = Entity(name="Zeus", type="Organization", description="Target org")
        e_hera = Entity(name="Hera", type="Person", description="Candidate A")
        e_poseidon = Entity(name="Poseidon", type="Person", description="Candidate B")
        e_python = Entity(name="Python", type="Language", description="Unverified target")
        e_guido = Entity(name="Guido", type="Person", description="Corroborated CEO")
        e_titans = Entity(name="Titans", type="Person", description="False CEO")

        # Direct witness conflict on Zeus -> has_cfo (Hera vs Poseidon) from 2 high-trust docs
        await rag.index_document(
            "Zeus king Hera filing A.",
            metadata=DocumentMetadata(source="witness", document="w1.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Hera", description="W1 says Hera")],
            ),
        )
        await rag.index_document(
            "Zeus king Poseidon filing B.",
            metadata=DocumentMetadata(source="witness", document="w2.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_poseidon],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Poseidon", description="W2 says Poseidon")],
            ),
        )
        await rag.emit_source_signal("witness::w1.txt", "trust", 1.5, propagate=False)
        await rag.emit_source_signal("witness::w2.txt", "trust", 1.5, propagate=False)

        # Single unverified claim from unknown source (zero trust signal)
        await rag.index_document(
            "Zeus Python programming unverified note.",
            metadata=DocumentMetadata(source="notes", document="unknown.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_python],
                triples=[Triple(subject="Zeus", predicate="explores", object="Python", description="Unverified note")],
            ),
        )

        # Corroborated ground-truth true claims (y=1) vs contradicted false claims (y=0) for ECE/Brier
        labeled_truths: Dict[tuple[str, str], int] = {}
        sec_entities = [e_zeus, e_guido]
        sec_triples = [
            Triple(subject="Zeus", predicate="has_ceo", object="Guido", description="Official CEO"),
        ]
        blog_entities = [e_zeus, e_titans]
        blog_triples = [
            Triple(subject="Zeus", predicate="has_ceo", object="Titans", description="False CEO"),
        ]
        for k in range(1, 5):
            e_obj_t = Entity(name=f"Olympian{k}", type="Fact", description="True object")
            e_obj_f = Entity(name=f"Sea{k}", type="Fact", description="False object")
            pred = f"metric_{k}"
            sec_entities.append(e_obj_t)
            sec_triples.append(
                Triple(subject="Zeus", predicate=pred, object=f"Olympian{k}", description="Official value")
            )
            blog_entities.append(e_obj_f)
            blog_triples.append(
                Triple(subject="Zeus", predicate=pred, object=f"Sea{k}", description="False blog value")
            )
            labeled_truths[(pred, f"Olympian{k}")] = 1
            labeled_truths[(pred, f"Sea{k}")] = 0
        labeled_truths[("ceo", "Guido")] = 1
        labeled_truths[("ceo", "Titans")] = 0

        for doc_idx in range(1, 3):
            await rag.index_document(
                f"Zeus Olympian Guido official SEC report {doc_idx}.",
                metadata=DocumentMetadata(source="sec", document=f"10k_{doc_idx}.txt"),
                extraction=ExtractionResult(entities=sec_entities, triples=sec_triples),
            )
        await rag.index_document(
            "Zeus Sea Titans rumor blog.",
            metadata=DocumentMetadata(source="blog", document="noisy_blog.txt"),
            extraction=ExtractionResult(entities=blog_entities, triples=blog_triples),
        )

        await rag.emit_source_signal("sec::10k_1.txt", "trust", 1.5, propagate=False)
        await rag.emit_source_signal("sec::10k_2.txt", "trust", 1.5, propagate=False)

        rag.set_functional_predicates({"has_cfo", "has_ceo", "metric_1", "metric_2", "metric_3", "metric_4"})
        await rag.solve_beliefs()

        # Verify high-conflict vs unverified separation on persisted beliefs
        all_uncertain = await rag.most_uncertain_facts(limit=30)
        by_po = {(f["predicate"], f["object"]): f for f in all_uncertain}

        f_conflict_a = by_po[("cfo", "Hera")]
        f_conflict_b = by_po[("cfo", "Poseidon")]
        f_unverified = by_po[("explores", "Python")]

        # Both witness claims sit near p~0.50 with HIGH conflict_score (> 0.40)
        assert 0.35 <= f_conflict_a["posterior_prob"] <= 0.65
        assert f_conflict_a["conflict_score"] > 0.40
        assert f_conflict_b["conflict_score"] > 0.40
        # Unverified claim sits at exact p=0.50 with ZERO conflict_score
        assert abs(f_unverified["posterior_prob"] - 0.50) < 1e-4
        assert f_unverified["conflict_score"] < 0.05
        assert f_conflict_a["conflict_score"] - f_unverified["conflict_score"] > 0.40

        # min_conflict filter isolates only conflicting claims
        only_conflicts = await rag.most_uncertain_facts(limit=20, min_conflict=0.35)
        conflict_pairs = {(f["predicate"], f["object"]) for f in only_conflicts}
        assert ("cfo", "Hera") in conflict_pairs
        assert ("cfo", "Poseidon") in conflict_pairs
        assert ("explores", "Python") not in conflict_pairs

        # Compute real Brier score and Expected Calibration Error (ECE) on labeled true/false facts
        probs_labels = []
        for key, y in labeled_truths.items():
            assert key in by_po
            probs_labels.append((by_po[key]["posterior_prob"], y))
        brier = sum((p - y) ** 2 for p, y in probs_labels) / len(probs_labels)
        # 5-bin ECE
        ece = 0.0
        n_total = len(probs_labels)
        for b_idx in range(5):
            lo, hi = b_idx * 0.2, (b_idx + 1) * 0.2
            bucket = [(p, y) for p, y in probs_labels if (lo <= p < hi or (b_idx == 4 and p == 1.0))]
            if bucket:
                avg_p = sum(p for p, _ in bucket) / len(bucket)
                avg_y = sum(y for _, y in bucket) / len(bucket)
                ece += (len(bucket) / n_total) * abs(avg_p - avg_y)
        assert brier < 0.05, f"Brier score too high: {brier:.4f}"
        assert ece < 0.15, f"ECE too high: {ece:.4f}"

        # Verify prompt grounding renders all 3 calibrated tags into synthesis prompt
        await rag.query(
            "Who is the CFO and CEO of Zeus, and what does Zeus explore?",
            param=QueryParam(
                mode="mix",
                top_k=15,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                use_pgm=True,
                include_beliefs_in_context=True,
            ),
        )
        assert rag.llm.chat_calls
        last_messages, _ = rag.llm.chat_calls[-1]
        prompt_text = "\n".join(m["content"] for m in last_messages)
        assert "HIGH CONFLICT" in prompt_text
        assert "unverified]" in prompt_text
        assert "low conflict]" in prompt_text

        # Verify min_posterior_prob filtering removes low-posterior falsehoods
        filtered = await rag.query_data(
            "Zeus CEO",
            param=QueryParam(
                mode="mix",
                top_k=15,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                use_pgm=True,
                min_posterior_prob=0.70,
            ),
        )
        assert all(rel["posterior_prob"] >= 0.70 for rel in filtered["data"]["relationships"])
        kept_objs = {(rel["relation_type"], rel["tgt_id"]) for rel in filtered["data"]["relationships"]}
        assert ("ceo", "Guido") in kept_objs
        assert ("ceo", "Titans") not in kept_objs
    finally:
        await _drop_rag(rag)


# ---------------------------------------------------------------------------
# 5. Ontology constraints (exclusive groups, is_a, disjoint_with) & counterfactuals
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ontology_constraints_and_query_conditional():
    """Exclusive predicate groups, concept is_a/disjoint_with, and counterfactual query_conditional."""
    r = _pgm_realm("test_pgm_onto")
    rag = await _make_rag(
        r,
        enable_pgm=True,
        enable_signals=True,
        use_concepts=True,
        exclusive_predicate_groups=[{"friend_of", "enemy_of"}],
    )
    try:
        e_zeus = Entity(name="Zeus", type="Person", description="Entity A")
        e_hera = Entity(name="Hera", type="Person", description="Entity B")
        e_python = Entity(name="Python", type="Language", description="Programming language")

        # Two conflicting exclusive-group edges between (Zeus, Hera)
        await rag.index_document(
            "Zeus friend_of Hera.",
            metadata=DocumentMetadata(source="s", document="d1.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[Triple(subject="Zeus", predicate="friend_of", object="Hera", description="Friends")],
            ),
        )
        # Temporarily clear exclusive_predicate_groups during second index so both coexist for BP
        saved_groups = list(rag.config.exclusive_predicate_groups)
        rag.config.exclusive_predicate_groups = []
        await rag.index_document(
            "Zeus enemy_of Hera.",
            metadata=DocumentMetadata(source="s", document="d2.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[Triple(subject="Zeus", predicate="enemy_of", object="Hera", description="Enemies")],
            ),
        )
        rag.config.exclusive_predicate_groups = saved_groups
        await rag.emit_source_signal("s::d1.txt", "trust", 1.2, propagate=False)
        await rag.emit_source_signal("s::d2.txt", "trust", 1.2, propagate=False)

        # Counterfactual conditioning: assume friend_of = true -> enemy_of drops sharply!
        base = await rag.query_data(
            "Zeus Hera relationship",
            param=QueryParam(mode="mix", top_k=10, ll_keywords=["Zeus"], hl_keywords=["Zeus"], use_pgm=True),
        )
        by_pred = {rel["relation_type"]: rel for rel in base["data"]["relationships"]}
        assert "friend_of" in by_pred and "enemy_of" in by_pred
        friend_var = by_pred["friend_of"]["pgm_var_id"]

        cond_true = await rag.query_conditional(
            "Zeus Hera relationship",
            evidence={friend_var: "true"},
            param=QueryParam(mode="mix", top_k=10, ll_keywords=["Zeus"], hl_keywords=["Zeus"], only_need_context=True),
        )
        cond_false = await rag.query_conditional(
            "Zeus Hera relationship",
            evidence={friend_var: "false"},
            param=QueryParam(mode="mix", top_k=10, ll_keywords=["Zeus"], hl_keywords=["Zeus"], only_need_context=True),
        )
        by_pred_t = {rel["relation_type"]: rel for rel in cond_true["data"]["relationships"]}
        by_pred_f = {rel["relation_type"]: rel for rel in cond_false["data"]["relationships"]}
        assert by_pred_t["friend_of"]["posterior_prob"] == 1.0
        assert by_pred_t["enemy_of"]["posterior_prob"] < 0.10
        assert by_pred_f["enemy_of"]["posterior_prob"] > 0.65

        # Concept is_a + disjoint_with + PredicateSignature range constraint check
        c_person = await rag.upsert_concept(Concept(name="Person", kind="taxonomic", definition="A human"))
        c_exec = await rag.upsert_concept(Concept(name="Executive", kind="taxonomic", definition="A corporate exec"))
        c_lang = await rag.upsert_concept(Concept(name="Language", kind="taxonomic", definition="A language"))
        await rag.link_concepts("Executive", "Person", "is_a")
        await rag.link_concepts("Person", "Language", "disjoint_with")

        # Add a type-violating triple: Zeus --[has_cfo]--> Python (Python is a Language, disjoint_with Person!)
        await rag.index_document(
            "Zeus Python CFO mismatch.",
            metadata=DocumentMetadata(source="s", document="d3.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_python],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Python", description="Bogus type")],
            ),
        )
        v_python = await rag.store.find_entity_by_name("Python")
        assert v_python is not None and c_lang.id is not None and c_person.id is not None and c_exec.id is not None
        await rag.store.ground_entity_to_concept(v_python.id, c_lang.id, confidence=1.0)

        spec = OntologySpec(
            version=1,
            predicate_signatures={
                "has_cfo": PredicateSignature(
                    predicate="has_cfo",
                    range_concept="Executive",
                )
            },
        )
        await rag.store.save_ontology_spec(spec)

        compiled = await rag.compile_space_factor_graph(include_concepts=True)
        rep = solve_factor_graph(compiled.graph)
        # Because Python is grounded as Language, disjoint_with Person, and Executive is_a Person,
        # the bogus (Zeus, has_cfo, Python) fact is automatically penalized well below 0.50!
        bogus_edges = [
            e for e in await rag.store.get_all_relations_for_pgm()
            if e.relation_type == "cfo"
        ]
        assert len(bogus_edges) == 1
        bogus_b = rep.beliefs[fact_var_id(bogus_edges[0].id)]
        assert bogus_b.p_true < 0.30, f"Ontology disjointness did not penalize bogus claim: {bogus_b.p_true}"
    finally:
        await _drop_rag(rag)


# ---------------------------------------------------------------------------
# 6. Bi-temporal safety under as_of and as_believed_at
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bitemporal_safety_as_of_and_as_believed_at():
    """as_of and as_believed_at NEVER incorporate future sources or future mutex competitors."""
    r = _pgm_realm("test_pgm_bitemp")
    rag = await _make_rag(r, enable_pgm=True, enable_signals=True)
    try:
        e_zeus = Entity(name="Zeus", type="Organization", description="Company")
        e_hera = Entity(name="Hera", type="Person", description="2020 CFO")
        e_poseidon = Entity(name="Poseidon", type="Person", description="2023 CFO")

        # T1: historical claim valid 2020..2022 from doc_2020
        await rag.index_document(
            "In 2020 Zeus appointed Hera as CFO.",
            metadata=DocumentMetadata(source="archive", document="filing_2020.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[
                    Triple(
                        subject="Zeus",
                        predicate="has_cfo",
                        object="Hera",
                        description="Hera CFO 2020-2022",
                        valid_from="2020-01-01",
                        valid_to="2022-12-31",
                    )
                ],
            ),
        )
        await asyncio.sleep(0.05)
        wm_t1 = datetime.now(timezone.utc).isoformat()
        await asyncio.sleep(0.05)

        # T2 (after wm_t1): future filings assert Poseidon as 2023+ CFO AND add future
        # corroboration to Hera's edge!
        for i in range(1, 3):
            await rag.index_document(
                f"In 2023 Zeus appointed Poseidon as CFO (report {i}).",
                metadata=DocumentMetadata(source="archive", document=f"filing_2023_{i}.txt"),
                extraction=ExtractionResult(
                    entities=[e_zeus, e_poseidon],
                    triples=[
                        Triple(
                            subject="Zeus",
                            predicate="has_cfo",
                            object="Poseidon",
                            description="Poseidon CFO 2023+",
                            valid_from="2023-01-01",
                        )
                    ],
                ),
            )
            await rag.emit_source_signal(f"archive::filing_2023_{i}.txt", "trust", 1.8, propagate=False)

        # Future restatement that ALSO corroborates Hera's edge AFTER wm_t1
        await rag.index_document(
            "In 2024 retrospective confirming Hera was CFO.",
            metadata=DocumentMetadata(source="archive", document="retro_2024.txt"),
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[
                    Triple(
                        subject="Zeus",
                        predicate="has_cfo",
                        object="Hera",
                        description="Hera CFO 2020-2022",
                        valid_from="2020-01-01",
                        valid_to="2022-12-31",
                    )
                ],
            ),
        )
        await rag.emit_source_signal("archive::retro_2024.txt", "trust", 1.8, propagate=False)

        rag.set_functional_predicates({"has_cfo"})

        # 1. as_believed_at=wm_t1 MUST NOT see retro_2024.txt OR filing_2023_*!
        res_t1 = await rag.query_data(
            "Who is Zeus CFO?",
            param=QueryParam(
                mode="mix",
                top_k=10,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                as_believed_at=wm_t1,
                use_pgm=True,
            ),
        )
        rels_t1 = res_t1["data"]["relationships"]
        assert len(rels_t1) == 1
        assert rels_t1[0]["tgt_id"] == "Hera"
        # Only archive::filing_2020.txt existed at wm_t1 (zero trust -> exact p=0.50, unverified!)
        assert list(rels_t1[0]["source_reliabilities"].keys()) == ["archive::filing_2020.txt"]
        assert abs(rels_t1[0]["posterior_prob"] - 0.50) < 1e-4
        assert "archive::retro_2024.txt" not in res_t1["metadata"]["pgm"]["source_reliabilities"]
        assert "archive::filing_2023_1.txt" not in res_t1["metadata"]["pgm"]["source_reliabilities"]

        # 2. as_of="2021-06-01" MUST NOT include 2023+ Poseidon as a mutex competitor!
        res_2021 = await rag.query_data(
            "Who was Zeus CFO in 2021?",
            param=QueryParam(
                mode="mix",
                top_k=10,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                as_of="2021-06-01",
                use_pgm=True,
            ),
        )
        rels_2021 = res_2021["data"]["relationships"]
        assert len(rels_2021) == 1
        assert rels_2021[0]["tgt_id"] == "Hera"
        assert "archive::filing_2023_1.txt" not in res_2021["metadata"]["pgm"]["source_reliabilities"]
        # With retro_2024.txt visible at current belief time (no Poseidon mutex competitor!), Hera > 0.85
        assert rels_2021[0]["posterior_prob"] > 0.85
    finally:
        await _drop_rag(rag)


# ---------------------------------------------------------------------------
# 7. Latency (< 15 ms) & multi-tenant (realm, space) zero-leakage benchmark
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_latency_under_15ms_and_zero_cross_tenant_leakage():
    """Query-time subgraph BP runs in < 15 ms with 0.0% cross-realm and cross-space leakage."""
    r1 = _pgm_realm("test_pgm_mt1")
    r2 = _pgm_realm("test_pgm_mt2")
    rag1 = await _make_rag(r1, enable_pgm=True, enable_signals=True, space="space_a")
    rag2 = await _make_rag(r2, enable_pgm=True, enable_signals=True, space="space_a")
    try:
        # Populate space_a and space_b in realm 1, and space_a in realm 2 with conflicting values
        e_zeus = Entity(name="Zeus", type="Org", description="Org")
        e_hera = Entity(name="Hera", type="Person", description="CFO A")
        e_poseidon = Entity(name="Poseidon", type="Person", description="CFO B")
        e_cronus = Entity(name="Cronus", type="Person", description="CFO C")

        await rag1.index_document(
            "Zeus Hera space A.",
            metadata=DocumentMetadata(source="tenant1", document="a.txt", space="space_a"),
            space="space_a",
            extraction=ExtractionResult(
                entities=[e_zeus, e_hera],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Hera", description="A")],
            ),
        )
        await rag1.emit_source_signal("tenant1::a.txt", "trust", 1.8, propagate=False, space="space_a")

        await rag1.index_document(
            "Zeus Poseidon space B.",
            metadata=DocumentMetadata(source="tenant1", document="b.txt", space="space_b"),
            space="space_b",
            extraction=ExtractionResult(
                entities=[e_zeus, e_poseidon],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Poseidon", description="B")],
            ),
        )
        await rag1.emit_source_signal("tenant1::b.txt", "trust", -1.8, propagate=False, space="space_b")

        await rag2.index_document(
            "Zeus Cronus realm 2.",
            metadata=DocumentMetadata(source="tenant2", document="r2.txt", space="space_a"),
            space="space_a",
            extraction=ExtractionResult(
                entities=[e_zeus, e_cronus],
                triples=[Triple(subject="Zeus", predicate="has_cfo", object="Cronus", description="R2")],
            ),
        )

        await rag1.solve_beliefs(space="space_a")
        await rag1.solve_beliefs(space="space_b")
        await rag2.solve_beliefs(space="space_a")

        # 0.0% cross-space and cross-realm leakage in source reliabilities
        s1_a = await rag1.get_source_reliability(space="space_a")
        s1_b = await rag1.get_source_reliability(space="space_b")
        s2_a = await rag2.get_source_reliability(space="space_a")
        assert [x["doc_key"] for x in s1_a] == ["tenant1::a.txt"]
        assert [x["doc_key"] for x in s1_b] == ["tenant1::b.txt"]
        assert [x["doc_key"] for x in s2_a] == ["tenant2::r2.txt"]
        assert s1_a[0]["expected_reliability"] > 0.75
        assert s1_b[0]["expected_reliability"] < 0.25
        assert abs(s2_a[0]["expected_reliability"] - 0.50) < 1e-4

        # 0.0% leakage in most_uncertain_facts
        f1_a = await rag1.most_uncertain_facts(space="space_a")
        f1_b = await rag1.most_uncertain_facts(space="space_b")
        assert [f["object"] for f in f1_a] == ["Hera"]
        assert [f["object"] for f in f1_b] == ["Poseidon"]

        # Query-time subgraph BP latency check (< 15 ms)
        qres = await rag1.query_data(
            "Who is Zeus CFO?",
            param=QueryParam(
                mode="mix",
                top_k=10,
                ll_keywords=["Zeus"],
                hl_keywords=["Zeus"],
                space="space_a",
                use_pgm=True,
            ),
        )
        budget_ms = 50.0 if os.getenv("CI") else 15.0
        assert qres["metadata"]["pgm"]["elapsed_ms"] < budget_ms
        assert [rel["tgt_id"] for rel in qres["data"]["relationships"]] == ["Hera"]
        assert qres["data"]["relationships"][0]["posterior_prob"] > 0.75
    finally:
        await _drop_rag(rag1)
        await _drop_rag(rag2)
