"""End-to-end Signals evaluation for post-graph-rag>=1.25.0 + post-graph>=1.19.0.

Runs 5 quantitative experiments against real PostgreSQL 18 and local Ollama
(qwen3-8b-nothink + nomic-embed-text) over the real Wikipedia corpus in
``evaluation/corpus/`` (Ada Lovelace, Charles Babbage, Analytical Engine,
Difference Engine). All database access goes strictly through post-graph-rag
and post-graph APIs.
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from post_graph import SignalSpec

from post_graph_rag import GraphRAG, QueryParam, RAGConfig
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "evaluation" / "corpus"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

# Real corpus documents (concise real lead sections from evaluation/corpus/)
CORPUS_SPECS: List[Tuple[str, str, int]] = [
    ("Ada_Lovelace.txt", "ada_lovelace", 1900),
    ("Charles_Babbage.txt", "charles_babbage", 1900),
    ("Analytical_engine.txt", "analytical_engine", 1900),
    ("Difference_engine.txt", "difference_engine", 1900),
]

CONTROL_QUERIES: List[str] = [
    "How did Ada Lovelace contribute to the Analytical Engine?",
    "Why was Charles Babbage unable to finish building his Difference Engine?",
    "What mathematical concepts and algorithms were associated with the Analytical Engine?",
    "Who introduced Ada Lovelace to Charles Babbage and collaborated with them?",
]

CROSS_TOPIC_QUERIES: List[str] = [
    "Compare Charles Babbage's mechanical calculating machines and how they worked.",
    "What were the major engineering and intellectual achievements surrounding Babbage's engines?",
    "How did Babbage's computing machines differ in design, purpose, and legacy?",
    "Who contributed to designing, funding, or documenting Babbage's mechanical computers?",
]

SALIENCE_QUERIES: List[str] = [
    "What did Ada Lovelace write in her notes on Luigi Menabrea's paper?",
    "How did Ada Lovelace compute Bernoulli numbers on the Analytical Engine?",
    "What did Ada Lovelace mean by poetical science and encoding music?",
    "How did Mary Somerville connect Ada Lovelace with Charles Babbage?",
    "Why is Ada Lovelace considered the first computer programmer?",
]


def load_real_excerpt(filename: str, max_chars: int) -> str:
    """Load a clean paragraph-bounded excerpt from a real corpus file."""
    path = CORPUS_DIR / filename
    text = path.read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    return cut.strip()


def pick_entity_by_keywords(
    entities: List[Any],
    degree_map: Dict[str, int],
    include_terms: Tuple[str, ...],
    exclude_terms: Tuple[str, ...] = (),
) -> Optional[Any]:
    """Select the highest-degree real extracted entity matching keywords."""
    candidates = []
    for v in entities:
        name = str(v.payload.get("name", "")).strip()
        low = name.lower()
        if any(t in low for t in include_terms) and not any(t in low for t in exclude_terms):
            candidates.append((degree_map.get(str(v.id), 0), name, v))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    return candidates[0][2]


def build_config(
    realm: str,
    *,
    enable_signals: bool,
    use_signals_in_retrieval: bool = False,
    retrieval_signal_channel: str = "trust",
    retrieval_signal_weight: float = 0.25,
    include_signals_in_context: bool = False,
    auto_reinforce_salience: bool = False,
    auto_reinforce_salience_delta: float = 0.15,
    on_usage=None,
) -> RAGConfig:
    return RAGConfig(
        api_base=API_BASE,
        api_key="ollama",
        model=MODEL_NAME,
        embedding_model=EMBED_MODEL,
        embedding_dim=EMBED_DIM,
        db_uri=DB_URI,
        realm=realm,
        schema_per_realm=True,
        pool_min_size=2,
        pool_max_size=6,
        gleaning_passes=0,
        max_concurrent_chunks=1,
        chunk_chars=2200,
        enable_signals=enable_signals,
        signal_scope="space",
        use_signals_in_retrieval=use_signals_in_retrieval,
        retrieval_signal_channel=retrieval_signal_channel,
        retrieval_signal_weight=retrieval_signal_weight,
        include_signals_in_context=include_signals_in_context,
        auto_reinforce_salience=auto_reinforce_salience,
        auto_reinforce_salience_delta=auto_reinforce_salience_delta,
        on_usage=on_usage,
    )


async def run_evaluation(reuse_realm: Optional[str] = None, keep_realm: bool = False) -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = reuse_realm or f"eval_signals_{run_id}"
    usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "embedding_calls": 0}

    def on_usage(ev: Any) -> None:
        usage_totals["calls"] += 1
        usage_totals["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage_totals["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)
        if getattr(ev, "op", "") == "embedding":
            usage_totals["embedding_calls"] += 1

    print(
        f"=== Starting Signals Eval in realm={realm} "
        f"(reuse={bool(reuse_realm)}, model={MODEL_NAME}, embed={EMBED_MODEL}) ==="
    )

    rag = GraphRAG(build_config(realm, enable_signals=True, on_usage=on_usage))
    await rag.initialize()

    results: Dict[str, Any] = {
        "realm": realm,
        "reused_graph": bool(reuse_realm),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "embedding_model": EMBED_MODEL,
        "embedding_dim": EMBED_DIM,
        "corpus": [],
        "graph_stats": {},
        "experiments": {},
    }

    try:
        # ------------------------------------------------------------------
        # Stage 0: Index real corpus documents in space="primary" and one in "isolated"
        # ------------------------------------------------------------------
        t_idx_start = time.perf_counter()
        doc_entity_map: Dict[str, Set[str]] = defaultdict(set)

        if not reuse_realm:
            for filename, tag, max_chars in CORPUS_SPECS:
                excerpt = load_real_excerpt(filename, max_chars)
                t0 = time.perf_counter()
                res = await rag.index_document(
                    excerpt,
                    metadata={"source": f"evaluation/corpus/{filename}", "document": filename, "category": tag},
                    space="primary",
                )
                dt = time.perf_counter() - t0
                print(
                    f"Indexed {filename} ({len(excerpt)} chars) in {dt:.1f}s: "
                    f"entities={res.get('entities_extracted')}, chunks={res.get('chunks_processed')}"
                )
                results["corpus"].append({
                    "file": filename,
                    "tag": tag,
                    "chars": len(excerpt),
                    "index_seconds": round(dt, 2),
                    "entities_extracted": res.get("entities_extracted"),
                })

            # Index a real excerpt in a separate space="isolated" to test space isolation
            iso_excerpt = load_real_excerpt("Ada_Lovelace.txt", 900)
            await rag.index_document(
                iso_excerpt,
                metadata={"source": "evaluation/corpus/Ada_Lovelace.txt", "document": "Ada_Lovelace_iso.txt"},
                space="isolated",
            )
            total_index_s = time.perf_counter() - t_idx_start
        else:
            # Clear any leftover signals from an earlier interrupted run on this realm
            existing_ents = await rag.store.client.get_vertices("entities", realm, space="primary")
            for v in existing_ents:
                for ch in ("trust", "salience", "relevance", "editorial_trust", "topic_polarity"):
                    if getattr(v, "signals", None) and ch in v.signals:
                        await rag.clear_entity_signal(str(v.id), ch, propagate=False, space="primary")
            # Remove test entity if it exists from an earlier interrupted run
            for v in existing_ents:
                if v.payload.get("name") == "Expired Test Monument":
                    await rag.store.client.delete_vertex("entities", realm, str(v.id))
            total_index_s = 0.0
            for filename, tag, max_chars in CORPUS_SPECS:
                excerpt = load_real_excerpt(filename, max_chars)
                results["corpus"].append({"file": filename, "tag": tag, "chars": len(excerpt)})

        # Inspect real extracted graph strictly via post-graph APIs
        primary_entities = await rag.store.client.get_vertices("entities", realm, space="primary")
        isolated_entities = await rag.store.client.get_vertices("entities", realm, space="isolated")
        primary_relations = await rag.store.client.get_edges("relations", realm, space="primary")
        primary_docs = await rag.store.client.get_vertices("documents", realm, space="primary")
        mentions = await rag.store.client.get_edges("doc_mentions", realm, space="primary")

        doc_tag_by_id = {
            str(d.id): str(d.payload.get("category") or d.payload.get("document") or "")
            for d in primary_docs
        }
        entity_tags: Dict[str, Set[str]] = defaultdict(set)
        for m in mentions:
            tag = doc_tag_by_id.get(str(m.from_id))
            if tag:
                entity_tags[str(m.to_id)].add(tag)
                doc_entity_map[tag].add(str(m.to_id))

        degree_map: Dict[str, int] = defaultdict(int)
        adj_map: Dict[str, Set[str]] = defaultdict(set)
        for e in primary_relations:
            u, v = str(e.from_id), str(e.to_id)
            degree_map[u] += 1
            degree_map[v] += 1
            adj_map[u].add(v)
            adj_map[v].add(u)

        ent_by_id = {str(v.id): v for v in primary_entities}
        results["graph_stats"] = {
            "primary_entities": len(primary_entities),
            "primary_relations": len(primary_relations),
            "isolated_entities": len(isolated_entities),
            "total_index_seconds": round(total_index_s, 2),
        }
        print(
            f"Graph built: {len(primary_entities)} primary entities, "
            f"{len(primary_relations)} primary relations, "
            f"{len(isolated_entities)} isolated entities in {total_index_s:.1f}s"
        )

        # ------------------------------------------------------------------
        # Experiment 1: Zero-Signal Neutrality & Backward Compatibility
        # ------------------------------------------------------------------
        print("\n=== Experiment 1: Zero-Signal Neutrality ===")
        rag_legacy = GraphRAG(
            build_config(realm, enable_signals=False, use_signals_in_retrieval=False)
        )
        await rag_legacy.initialize()
        rag_sig_empty = GraphRAG(
            build_config(
                realm,
                enable_signals=True,
                use_signals_in_retrieval=True,
                retrieval_signal_channel="trust",
                retrieval_signal_weight=0.5,
            )
        )
        await rag_sig_empty.initialize()

        exp1_rows = []
        try:
            for q in CONTROL_QUERIES:
                # Extract keywords once via the real LLM so both legacy and signals-enabled
                # paths receive identical keywords (eliminating sampling temperature noise).
                kw = await rag.extractor.extract_keywords(q)
                hl = list(kw.high_level_keywords or [])
                ll = list(kw.low_level_keywords or [])

                t0 = time.perf_counter()
                r_leg = await rag_legacy.query_data(
                    q, QueryParam(mode="mix", top_k=6, space="primary", hl_keywords=hl, ll_keywords=ll)
                )
                dt_leg = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                r_sig = await rag_sig_empty.query_data(
                    q, QueryParam(mode="mix", top_k=6, space="primary", hl_keywords=hl, ll_keywords=ll)
                )
                dt_sig = (time.perf_counter() - t1) * 1000.0

                leg_ents = [e["entity_name"] for e in r_leg["data"]["entities"]]
                sig_ents = [e["entity_name"] for e in r_sig["data"]["entities"]]
                leg_rels = [
                    (r["src_id"], r["relation_type"], r["tgt_id"])
                    for r in r_leg["data"]["relationships"][:15]
                ]
                sig_rels = [
                    (r["src_id"], r["relation_type"], r["tgt_id"])
                    for r in r_sig["data"]["relationships"][:15]
                ]
                exp1_rows.append({
                    "query": q,
                    "entity_order_exact_match": leg_ents == sig_ents,
                    "relation_order_exact_match": leg_rels == sig_rels,
                    "entities_count": len(leg_ents),
                    "relations_count": len(leg_rels),
                    "legacy_ms": round(dt_leg, 1),
                    "signals_empty_ms": round(dt_sig, 1),
                    "overhead_ms": round(dt_sig - dt_leg, 1),
                })
        finally:
            await rag_legacy.close()
            await rag_sig_empty.close()

        exp1_summary = {
            "queries_tested": len(exp1_rows),
            "entity_exact_match_rate": sum(r["entity_order_exact_match"] for r in exp1_rows) / len(exp1_rows),
            "relation_exact_match_rate": sum(r["relation_order_exact_match"] for r in exp1_rows) / len(exp1_rows),
            "median_overhead_ms": round(statistics.median(r["overhead_ms"] for r in exp1_rows), 1),
            "details": exp1_rows,
        }
        results["experiments"]["exp1_zero_signal_neutrality"] = exp1_summary
        print(
            f"Exp 1: entity_exact={exp1_summary['entity_exact_match_rate']*100:.0f}%, "
            f"rel_exact={exp1_summary['relation_exact_match_rate']*100:.0f}%, "
            f"median_overhead={exp1_summary['median_overhead_ms']}ms"
        )

        # ------------------------------------------------------------------
        # Experiment 2: Multi-Hop Ripple, Attenuation, Retraction, Space & Bi-Temporal Safety
        # ------------------------------------------------------------------
        print("\n=== Experiment 2: Ripple, Attenuation, Retraction & Safety ===")
        anchor_ada = pick_entity_by_keywords(primary_entities, degree_map, ("ada", "lovelace"))
        anchor_ae = pick_entity_by_keywords(primary_entities, degree_map, ("analytical engine",))
        anchor_de = pick_entity_by_keywords(primary_entities, degree_map, ("difference engine",))

        seed_pos = anchor_ae or anchor_ada or primary_entities[0]
        seed_neg = anchor_de or primary_entities[-1]
        seed_pos_id = str(seed_pos.id)
        seed_neg_id = str(seed_neg.id)
        print(
            f"Anchors: seed_pos={seed_pos.payload.get('name')} (deg={degree_map[seed_pos_id]}), "
            f"seed_neg={seed_neg.payload.get('name')} (deg={degree_map[seed_neg_id]})"
        )

        # Compute hop-1 and hop-2 neighbors of seed_pos in active relation graph
        hop1_ids = set(adj_map.get(seed_pos_id, set())) - {seed_pos_id}
        hop2_ids = set()
        for h1 in hop1_ids:
            hop2_ids.update(adj_map.get(h1, set()))
        hop2_ids -= hop1_ids
        hop2_ids.discard(seed_pos_id)

        # Create a controlled expired relation from seed_pos to an isolated test entity
        # strictly via post-graph-rag's store APIs to test bi-temporal ripple blocking
        expired_target = await rag.store.upsert_entity(
            name="Expired Test Monument",
            entity_type="OTHER",
            description="Entity linked solely via a bi-temporally expired relation for ripple safety verification.",
            embedding=await rag.llm.get_embedding("Expired Test Monument"),
            space="primary",
        )
        await rag.store.client.add_edge(
            "relations",
            realm,
            from_id=str(seed_pos_id),
            to_id=str(expired_target.id),
            relation_type="OBSOLETE_LINK",
            payload={
                "description": "Expired test link that ripples must never cross.",
                "weight": 9.0,
                "t_expired": "1850-01-01T00:00:00Z",
            },
            space="primary",
        )

        receipt_pos = await rag.emit_entity_signal(
            seed_pos_id, "trust", 1.0, propagate=True, space="primary"
        )
        top_primary = await rag.get_top_entities_by_signal("trust", limit=100, space="primary")
        top_isolated = await rag.get_top_entities_by_signal("trust", limit=100, space="isolated")

        val_map = {str(v.id): val for v, val in top_primary}
        seed_val = val_map.get(seed_pos_id, 0.0)
        hop1_vals = [val_map[i] for i in hop1_ids if i in val_map]
        hop2_vals = [val_map[i] for i in hop2_ids if i in val_map]
        expired_val = val_map.get(str(expired_target.id), 0.0)

        # Verify retraction via clear_entity_signal(..., propagate=True)
        receipt_clear = await rag.clear_entity_signal(
            seed_pos_id, "trust", propagate=True, space="primary"
        )
        after_clear = await rag.get_top_entities_by_signal("trust", limit=100, space="primary")
        max_residual_after_clear = max((abs(val) for _, val in after_clear), default=0.0)

        exp2_summary = {
            "seed_entity": seed_pos.payload.get("name"),
            "seed_degree": degree_map[seed_pos_id],
            "rippled_targets": receipt_pos.nodes_updated,
            "max_hop_reached": receipt_pos.max_hop_reached,
            "seed_value": round(seed_val, 4),
            "hop1_reached": len(hop1_vals),
            "hop1_mean": round(statistics.mean(hop1_vals), 4) if hop1_vals else 0.0,
            "hop2_reached": len(hop2_vals),
            "hop2_mean": round(statistics.mean(hop2_vals), 4) if hop2_vals else 0.0,
            "monotonic_attenuation": (
                (seed_val > (statistics.mean(hop1_vals) if hop1_vals else 0.0))
                and (
                    not hop2_vals
                    or statistics.mean(hop1_vals) > statistics.mean(hop2_vals) > 0.0
                )
            ),
            "expired_edge_leakage": round(expired_val, 6),
            "bitemporal_safety_passed": expired_val == 0.0,
            "isolated_space_nonzero_count": len([1 for _, val in top_isolated if abs(val) > 1e-9]),
            "space_isolation_passed": all(abs(val) <= 1e-9 for _, val in top_isolated),
            "retract_targets_updated": receipt_clear.nodes_updated,
            "max_residual_after_clear": round(max_residual_after_clear, 6),
            "retraction_clean": max_residual_after_clear < 1e-6,
        }
        results["experiments"]["exp2_ripple_and_safety"] = exp2_summary
        print(
            f"Exp 2: seed={exp2_summary['seed_value']}, hop1_mean={exp2_summary['hop1_mean']} "
            f"(n={exp2_summary['hop1_reached']}), hop2_mean={exp2_summary['hop2_mean']} "
            f"(n={exp2_summary['hop2_reached']}), bitemporal_safe={exp2_summary['bitemporal_safety_passed']}, "
            f"space_iso={exp2_summary['space_isolation_passed']}, retract_clean={exp2_summary['retraction_clean']}"
        )

        # ------------------------------------------------------------------
        # Experiment 3: Signal-Guided Retrieval Reranking, Filtering & LLM Synthesis Shift
        # ------------------------------------------------------------------
        print("\n=== Experiment 3: Retrieval Reranking Lift & Filtering ===")
        # Build ground-truth cluster membership from real document provenance
        ae_only_ids = {
            eid for eid, tags in entity_tags.items()
            if tags.intersection({"ada_lovelace", "analytical_engine"})
            and "difference_engine" not in tags
        }
        de_only_ids = {
            eid for eid, tags in entity_tags.items()
            if "difference_engine" in tags
            and not tags.intersection({"ada_lovelace", "analytical_engine"})
        }
        ae_only_names = {str(ent_by_id[i].payload.get("name", "")) for i in ae_only_ids if i in ent_by_id}
        de_only_names = {str(ent_by_id[i].payload.get("name", "")) for i in de_only_ids if i in ent_by_id}

        editorial_spec = SignalSpec(
            name="editorial_trust",
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity", scope="space", max_hops=2, hop_decay=0.55, degree_damping=True
            ),
            description="Domain editorial preference channel for evaluation.",
        )
        rag.register_signal_spec(editorial_spec)

        # Emit +1.0 on Analytical Engine / Ada anchors and -1.0 on Difference Engine anchors
        pos_seeds = [v for v in [anchor_ae, anchor_ada] if v is not None]
        neg_seeds = [v for v in [anchor_de] if v is not None]
        # Add top-degree Difference Engine exclusive entity as second negative seed if available
        de_ranked = sorted(
            [(degree_map[i], ent_by_id[i]) for i in de_only_ids if i in ent_by_id and (anchor_de is None or i != str(anchor_de.id))],
            key=lambda x: x[0],
            reverse=True,
        )
        if de_ranked:
            neg_seeds.append(de_ranked[0][1])

        for v in pos_seeds:
            await rag.emit_entity_signal(str(v.id), "editorial_trust", 1.0, spec=editorial_spec, propagate=True, space="primary")
        for v in neg_seeds:
            await rag.emit_entity_signal(str(v.id), "editorial_trust", -1.0, spec=editorial_spec, propagate=True, space="primary")

        exp3_rows = []
        for q in CROSS_TOPIC_QUERIES:
            kw = await rag.extractor.extract_keywords(q)
            hl = list(kw.high_level_keywords or [])
            ll = list(kw.low_level_keywords or [])

            r_base = await rag.query_data(
                q, QueryParam(mode="mix", top_k=8, space="primary", hl_keywords=hl, ll_keywords=ll)
            )
            r_mod = await rag.query_data(
                q,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="primary",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="editorial_trust",
                    signal_weight=0.65,
                    include_signals_in_context=True,
                ),
            )
            r_filt = await rag.query_data(
                q,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="primary",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="editorial_trust",
                    signal_weight=0.65,
                    min_signal=-0.1,
                    include_signals_in_context=True,
                ),
            )

            def _cluster_metrics(resp: Dict[str, Any]) -> Dict[str, Any]:
                ents = [e["entity_name"] for e in resp["data"]["entities"][:5]]
                rels = resp["data"]["relationships"][:10]
                ae_ent_hits = sum(1 for n in ents if n in ae_only_names)
                de_ent_hits = sum(1 for n in ents if n in de_only_names)
                ae_rel_hits = sum(
                    1 for r in rels if r["src_id"] in ae_only_names or r["tgt_id"] in ae_only_names
                )
                de_rel_hits = sum(
                    1 for r in rels if r["src_id"] in de_only_names or r["tgt_id"] in de_only_names
                )
                # MRR of promoted cluster in top-5 entities
                ae_mrr = 0.0
                for idx, n in enumerate(ents, 1):
                    if n in ae_only_names:
                        ae_mrr = 1.0 / idx
                        break
                sig_annotated = sum(1 for e in resp["data"]["entities"] if e.get("signals"))
                return {
                    "top5_entities": ents,
                    "ae_top5_entities": ae_ent_hits,
                    "de_top5_entities": de_ent_hits,
                    "ae_top10_rels": ae_rel_hits,
                    "de_top10_rels": de_rel_hits,
                    "ae_mrr": round(ae_mrr, 3),
                    "signal_annotated_entities": sig_annotated,
                }

            m_base = _cluster_metrics(r_base)
            m_mod = _cluster_metrics(r_mod)
            m_filt = _cluster_metrics(r_filt)
            exp3_rows.append({
                "query": q,
                "baseline": m_base,
                "modulated": m_mod,
                "filtered": m_filt,
            })

        # Also run one full end-to-end LLM synthesis comparison with real qwen3-8b-nothink
        synth_q = CROSS_TOPIC_QUERIES[0]
        ans_base = await rag.query(synth_q, QueryParam(mode="mix", top_k=6, space="primary"))
        ans_sig = await rag.query(
            synth_q,
            QueryParam(
                mode="mix",
                top_k=6,
                space="primary",
                signal_channel="editorial_trust",
                signal_weight=0.65,
                min_signal=-0.1,
                include_signals_in_context=True,
            ),
        )

        exp3_summary = {
            "promoted_seeds": [v.payload.get("name") for v in pos_seeds],
            "demoted_seeds": [v.payload.get("name") for v in neg_seeds],
            "ae_exclusive_pool_size": len(ae_only_names),
            "de_exclusive_pool_size": len(de_only_names),
            "baseline_avg_ae_top5": round(statistics.mean(r["baseline"]["ae_top5_entities"] for r in exp3_rows), 2),
            "modulated_avg_ae_top5": round(statistics.mean(r["modulated"]["ae_top5_entities"] for r in exp3_rows), 2),
            "filtered_avg_ae_top5": round(statistics.mean(r["filtered"]["ae_top5_entities"] for r in exp3_rows), 2),
            "baseline_avg_de_top5": round(statistics.mean(r["baseline"]["de_top5_entities"] for r in exp3_rows), 2),
            "modulated_avg_de_top5": round(statistics.mean(r["modulated"]["de_top5_entities"] for r in exp3_rows), 2),
            "filtered_avg_de_top5": round(statistics.mean(r["filtered"]["de_top5_entities"] for r in exp3_rows), 2),
            "baseline_avg_ae_top10_rels": round(statistics.mean(r["baseline"]["ae_top10_rels"] for r in exp3_rows), 2),
            "modulated_avg_ae_top10_rels": round(statistics.mean(r["modulated"]["ae_top10_rels"] for r in exp3_rows), 2),
            "filtered_avg_ae_top10_rels": round(statistics.mean(r["filtered"]["ae_top10_rels"] for r in exp3_rows), 2),
            "baseline_avg_de_top10_rels": round(statistics.mean(r["baseline"]["de_top10_rels"] for r in exp3_rows), 2),
            "filtered_avg_de_top10_rels": round(statistics.mean(r["filtered"]["de_top10_rels"] for r in exp3_rows), 2),
            "baseline_ae_mrr": round(statistics.mean(r["baseline"]["ae_mrr"] for r in exp3_rows), 3),
            "modulated_ae_mrr": round(statistics.mean(r["modulated"]["ae_mrr"] for r in exp3_rows), 3),
            "filtered_ae_mrr": round(statistics.mean(r["filtered"]["ae_mrr"] for r in exp3_rows), 3),
            "synthesis_comparison": {
                "query": synth_q,
                "baseline_answer_excerpt": str(ans_base.get("answer", ""))[:600],
                "signal_filtered_answer_excerpt": str(ans_sig.get("answer", ""))[:600],
                "baseline_mentions_difference": "difference engine" in str(ans_base.get("answer", "")).lower(),
                "filtered_mentions_difference": "difference engine" in str(ans_sig.get("answer", "")).lower(),
                "filtered_mentions_analytical": "analytical engine" in str(ans_sig.get("answer", "")).lower(),
            },
            "details": exp3_rows,
        }
        results["experiments"]["exp3_retrieval_modulation"] = exp3_summary
        print(
            f"Exp 3: AE top5 {exp3_summary['baseline_avg_ae_top5']} -> {exp3_summary['modulated_avg_ae_top5']} "
            f"(filtered {exp3_summary['filtered_avg_ae_top5']}), "
            f"DE top5 {exp3_summary['baseline_avg_de_top5']} -> {exp3_summary['filtered_avg_de_top5']}, "
            f"AE MRR {exp3_summary['baseline_ae_mrr']} -> {exp3_summary['filtered_ae_mrr']}"
        )

        # ------------------------------------------------------------------
        # Experiment 4: Cold-Start Signal Inference (infer_entity_signal & infer_relation_signal)
        # ------------------------------------------------------------------
        print("\n=== Experiment 4: Cold-Start Signal Inference ===")
        pol_spec = SignalSpec(
            name="topic_polarity",
            half_life_seconds=None,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity",
                scope="space",
                max_hops=2,
                hop_decay=0.6,
                degree_damping=True,
                use_embedding_similarity=True,
            ),
            description="Zero-propagation cold-start inference benchmark channel.",
        )
        rag.register_signal_spec(pol_spec)

        # Seed ONLY direct signals (propagate=False!) on 2 AE seeds (+1) and 2 DE seeds (-1)
        ae_ranked = sorted(
            [(degree_map[i], ent_by_id[i]) for i in ae_only_ids if i in ent_by_id],
            key=lambda x: x[0],
            reverse=True,
        )
        de_all_ranked = sorted(
            [(degree_map[i], ent_by_id[i]) for i in de_only_ids if i in ent_by_id],
            key=lambda x: x[0],
            reverse=True,
        )
        inf_pos_seeds = [v for _, v in ae_ranked[:2]]
        inf_neg_seeds = [v for _, v in de_all_ranked[:2]]
        seed_id_set = {str(v.id) for v in inf_pos_seeds + inf_neg_seeds}

        for v in inf_pos_seeds:
            await rag.emit_entity_signal(str(v.id), "topic_polarity", 1.0, spec=pol_spec, propagate=False, space="primary")
        for v in inf_neg_seeds:
            await rag.emit_entity_signal(str(v.id), "topic_polarity", -1.0, spec=pol_spec, propagate=False, space="primary")

        # Evaluate on all held-out exclusive entities (zero direct signal!)
        held_out: List[Tuple[Any, int]] = []
        for _, v in ae_ranked[2:]:
            if str(v.id) not in seed_id_set:
                held_out.append((v, +1))
        for _, v in de_all_ranked[2:]:
            if str(v.id) not in seed_id_set:
                held_out.append((v, -1))

        inferred_count = 0
        correct_sign = 0
        magnitudes = []
        pos_inferred_vals = []
        neg_inferred_vals = []
        sample_inferences = []

        for v, expected_sign in held_out:
            inf = await rag.infer_entity_signal(
                str(v.id), "topic_polarity", spec=pol_spec, space="primary"
            )
            if abs(inf.value) > 1e-6:
                inferred_count += 1
                magnitudes.append(abs(inf.value))
                pred_sign = 1 if inf.value > 0 else -1
                if pred_sign == expected_sign:
                    correct_sign += 1
                if expected_sign > 0:
                    pos_inferred_vals.append(inf.value)
                else:
                    neg_inferred_vals.append(inf.value)
                if len(sample_inferences) < 10:
                    sample_inferences.append({
                        "entity": v.payload.get("name"),
                        "expected_sign": expected_sign,
                        "inferred_value": round(inf.value, 4),
                        "inferred_z": round(inf.inferred_z, 4),
                        "support_count": int(inf.contributors),
                    })

        # Also test infer_relation_signal on a held-out AE pair vs cross-topic pair
        rel_inf_examples = []
        if len(ae_ranked) >= 4 and len(de_all_ranked) >= 3:
            u_ae, v_ae = ae_ranked[2][1], ae_ranked[3][1]
            u_de = de_all_ranked[2][1]
            inf_same = await rag.infer_relation_signal(
                str(u_ae.id), str(v_ae.id), "topic_polarity", spec=pol_spec, space="primary"
            )
            inf_cross = await rag.infer_relation_signal(
                str(u_ae.id), str(u_de.id), "topic_polarity", spec=pol_spec, space="primary"
            )
            rel_inf_examples = [
                {
                    "pair": f"{u_ae.payload.get('name')} <-> {v_ae.payload.get('name')}",
                    "type": "same_cluster_ae",
                    "value": round(inf_same.value, 4),
                    "contributors": int(inf_same.contributors),
                },
                {
                    "pair": f"{u_ae.payload.get('name')} <-> {u_de.payload.get('name')}",
                    "type": "cross_cluster_ae_de",
                    "value": round(inf_cross.value, 4),
                    "contributors": int(inf_cross.contributors),
                },
            ]

        exp4_summary = {
            "pos_seeds": [v.payload.get("name") for v in inf_pos_seeds],
            "neg_seeds": [v.payload.get("name") for v in inf_neg_seeds],
            "held_out_total": len(held_out),
            "inferred_coverage": round(inferred_count / len(held_out), 3) if held_out else 0.0,
            "inferred_count": inferred_count,
            "sign_accuracy_on_inferred": round(correct_sign / inferred_count, 3) if inferred_count else 0.0,
            "mean_abs_inferred": round(statistics.mean(magnitudes), 4) if magnitudes else 0.0,
            "mean_pos_cluster_value": round(statistics.mean(pos_inferred_vals), 4) if pos_inferred_vals else 0.0,
            "mean_neg_cluster_value": round(statistics.mean(neg_inferred_vals), 4) if neg_inferred_vals else 0.0,
            "samples": sample_inferences,
            "relation_inference": rel_inf_examples,
        }
        results["experiments"]["exp4_cold_start_inference"] = exp4_summary
        print(
            f"Exp 4: coverage={exp4_summary['inferred_coverage']*100:.1f}% ({inferred_count}/{len(held_out)}), "
            f"sign_acc={exp4_summary['sign_accuracy_on_inferred']*100:.1f}%, "
            f"pos_mean={exp4_summary['mean_pos_cluster_value']}, neg_mean={exp4_summary['mean_neg_cluster_value']}"
        )

        # ------------------------------------------------------------------
        # Experiment 5: Auto-Reinforcing Salience & Half-Life Decay Dynamics
        # ------------------------------------------------------------------
        print("\n=== Experiment 5: Auto-Reinforcing Salience & Decay ===")
        rag_sal = GraphRAG(
            build_config(
                realm,
                enable_signals=True,
                use_signals_in_retrieval=True,
                retrieval_signal_channel="salience",
                retrieval_signal_weight=0.25,
                auto_reinforce_salience=True,
                auto_reinforce_salience_delta=0.15,
            )
        )
        await rag_sal.initialize()
        sal_latencies = []
        try:
            for q in SALIENCE_QUERIES:
                t0 = time.perf_counter()
                await rag_sal.query_data(q, QueryParam(mode="mix", top_k=5, space="primary"))
                sal_latencies.append((time.perf_counter() - t0) * 1000.0)

            now_utc = datetime.now(timezone.utc)
            top_t0 = await rag_sal.get_top_entities_by_signal("salience", limit=10, space="primary", now=now_utc)
            top_t14 = await rag_sal.get_top_entities_by_signal(
                "salience", limit=10, space="primary", now=now_utc + timedelta(days=14)
            )
            top_t28 = await rag_sal.get_top_entities_by_signal(
                "salience", limit=10, space="primary", now=now_utc + timedelta(days=28)
            )
            top_t42 = await rag_sal.get_top_entities_by_signal(
                "salience", limit=10, space="primary", now=now_utc + timedelta(days=42)
            )
        finally:
            await rag_sal.close()

        t0_map = {str(v.id): val for v, val in top_t0}
        t14_map = {str(v.id): val for v, val in top_t14}
        t28_map = {str(v.id): val for v, val in top_t28}
        t42_map = {str(v.id): val for v, val in top_t42}

        top_ent_id = str(top_t0[0][0].id) if top_t0 else ""
        top_ent_name = top_t0[0][0].payload.get("name") if top_t0 else ""
        v0 = t0_map.get(top_ent_id, 0.0)
        v14 = t14_map.get(top_ent_id, 0.0)
        v28 = t28_map.get(top_ent_id, 0.0)
        v42 = t42_map.get(top_ent_id, 0.0)

        # Verify exact theoretical tanh(atanh(v0) * 0.5^k) decay law
        raw0 = math.atanh(v0) if 0.0 < abs(v0) < 1.0 else 0.0
        expected_v14 = math.tanh(raw0 * 0.5)
        expected_v28 = math.tanh(raw0 * 0.25)
        expected_v42 = math.tanh(raw0 * 0.125)

        exp5_summary = {
            "queries_run": len(SALIENCE_QUERIES),
            "median_query_ms": round(statistics.median(sal_latencies), 1),
            "entities_with_salience": len(top_t0),
            "top_entities_t0": [
                {"entity": v.payload.get("name"), "salience_t0": round(val, 4)}
                for v, val in top_t0[:6]
            ],
            "decay_curve_top_entity": {
                "entity": top_ent_name,
                "t0": round(v0, 4),
                "t_plus_14d_observed": round(v14, 4),
                "t_plus_14d_expected": round(expected_v14, 4),
                "t_plus_28d_observed": round(v28, 4),
                "t_plus_28d_expected": round(expected_v28, 4),
                "t_plus_42d_observed": round(v42, 4),
                "t_plus_42d_expected": round(expected_v42, 4),
                "max_decay_error": round(
                    max(abs(v14 - expected_v14), abs(v28 - expected_v28), abs(v42 - expected_v42)),
                    6,
                ),
            },
        }
        results["experiments"]["exp5_salience_and_decay"] = exp5_summary
        print(
            f"Exp 5: top={top_ent_name} (t0={v0:.4f}, +14d={v14:.4f}, +28d={v28:.4f}, +42d={v42:.4f}, "
            f"max_err={exp5_summary['decay_curve_top_entity']['max_decay_error']})"
        )

        results["usage"] = {**usage_totals, "api_cost_usd": 0.0}

        # Clean up temporary evaluation realm tables cleanly via post-graph API
        if not keep_realm:
            await rag.store.client.drop_realm(realm, cascade=True)
            print(f"Cleaned up temporary eval realm '{realm}'.")

    finally:
        await rag.close()

    # Save JSON and Markdown reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "signals_eval_qwen3_8b.json"
    md_path = REPORTS_DIR / "signals_eval_qwen3_8b.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(results), encoding="utf-8")
    print(f"\nWrote reports:\n  {json_path}\n  {md_path}")
    return results


def render_markdown_report(res: Dict[str, Any]) -> str:
    gs = res["graph_stats"]
    e1 = res["experiments"]["exp1_zero_signal_neutrality"]
    e2 = res["experiments"]["exp2_ripple_and_safety"]
    e3 = res["experiments"]["exp3_retrieval_modulation"]
    e4 = res["experiments"]["exp4_cold_start_inference"]
    e5 = res["experiments"]["exp5_salience_and_decay"]
    u = res["usage"]
    dc = e5["decay_curve_top_entity"]

    lines = [
        "# Signals Layer Evaluation Report (Local Ollama `qwen3:8b` + `nomic-embed-text`)",
        "",
        f"* **Timestamp (UTC):** `{res['timestamp_utc']}`",
        f"* **Stack:** `post-graph==1.19.0`, `post-graph-rag==1.25.0`, PostgreSQL 18, Ollama (`{res['model']}` + `{res['embedding_model']}` {res['embedding_dim']}-d)",
        "* **Corpus:** 4 real Wikipedia articles from `evaluation/corpus/` (Ada Lovelace, Charles Babbage, Analytical Engine, Difference Engine)",
        f"* **Extracted Graph:** {gs['primary_entities']} entities, {gs['primary_relations']} relations (indexed in {gs['total_index_seconds']}s)",
        f"* **LLM Usage & Cost:** {u['calls']} calls ({u['prompt_tokens']:,} prompt tokens, {u['completion_tokens']:,} completion tokens, {u['embedding_calls']} embedding calls), **\\$0.00 API cost**",
        "",
        "## Summary Scorecard",
        "",
        "| Experiment | Key Metric | Observed Result | Verdict |",
        "| --- | --- | --- | --- |",
        f"| **1. Zero-Signal Neutrality** | Exact entity & relation rank match (no signals) | {e1['entity_exact_match_rate']*100:.0f}% entity / {e1['relation_exact_match_rate']*100:.0f}% relation, median overhead {e1['median_overhead_ms']} ms | {'PASS' if e1['entity_exact_match_rate'] == 1.0 and e1['relation_exact_match_rate'] == 1.0 else 'CHECK'} |",
        f"| **2. Ripple, Retraction & Safety** | Attenuation, bi-temporal block, space isolation, clear | hop0={e2['seed_value']} > hop1={e2['hop1_mean']} > hop2={e2['hop2_mean']}; expired_leak={e2['expired_edge_leakage']}; iso_leak={e2['isolated_space_nonzero_count']}; clear_residual={e2['max_residual_after_clear']} | {'PASS' if e2['monotonic_attenuation'] and e2['bitemporal_safety_passed'] and e2['space_isolation_passed'] and e2['retraction_clean'] else 'CHECK'} |",
        f"| **3. Retrieval Reranking & Filtering** | Promoted AE top-5 / MRR & demoted DE suppression | AE top-5: {e3['baseline_avg_ae_top5']} -> {e3['modulated_avg_ae_top5']} (filtered {e3['filtered_avg_ae_top5']}); DE top-5: {e3['baseline_avg_de_top5']} -> {e3['filtered_avg_de_top5']}; AE MRR: {e3['baseline_ae_mrr']} -> {e3['filtered_ae_mrr']} | {'PASS' if e3['filtered_avg_ae_top5'] >= e3['baseline_avg_ae_top5'] and e3['filtered_avg_de_top5'] <= e3['baseline_avg_de_top5'] else 'CHECK'} |",
        f"| **4. Cold-Start Signal Inference** | Unlabeled entity coverage & sign accuracy | Coverage {e4['inferred_coverage']*100:.1f}% ({e4['inferred_count']}/{e4['held_out_total']}), Sign accuracy {e4['sign_accuracy_on_inferred']*100:.1f}% (pos={e4['mean_pos_cluster_value']}, neg={e4['mean_neg_cluster_value']}) | {'PASS' if e4['sign_accuracy_on_inferred'] >= 0.7 else 'CHECK'} |",
        f"| **5. Auto-Salience & Half-Life Decay** | 14-day exponential decay accuracy | Top `{dc['entity']}`: t0={dc['t0']}, +14d={dc['t_plus_14d_observed']} (exp {dc['t_plus_14d_expected']}), +42d={dc['t_plus_42d_observed']} (exp {dc['t_plus_42d_expected']}), max_err={dc['max_decay_error']} | {'PASS' if dc['max_decay_error'] < 0.001 else 'CHECK'} |",
        "",
        "## Experiment Details",
        "",
        "### Experiment 2: Ripple & Safety",
        f"* Seed entity: `{e2['seed_entity']}` (degree {e2['seed_degree']}), updated {e2['rippled_targets']} targets on emit.",
        f"* Attenuation: seed `{e2['seed_value']}` -> hop-1 mean `{e2['hop1_mean']}` (n={e2['hop1_reached']}) -> hop-2 mean `{e2['hop2_mean']}` (n={e2['hop2_reached']}).",
        f"* Bi-temporal expired relation leakage: `{e2['expired_edge_leakage']}` (passed={e2['bitemporal_safety_passed']}).",
        f"* Space isolation leakage (`isolated` space): `{e2['isolated_space_nonzero_count']}` (passed={e2['space_isolation_passed']}).",
        f"* Retraction via `clear_entity_signal`: updated {e2['retract_targets_updated']} targets, max residual `{e2['max_residual_after_clear']}`.",
        "",
        "### Experiment 3: Signal-Guided Retrieval & Synthesis",
        f"* Promoted seeds (+1.0): {', '.join(str(s) for s in e3['promoted_seeds'])}",
        f"* Demoted seeds (-1.0): {', '.join(str(s) for s in e3['demoted_seeds'])}",
        f"* Top-10 relations: AE hits {e3['baseline_avg_ae_top10_rels']} -> {e3['modulated_avg_ae_top10_rels']} (filtered {e3['filtered_avg_ae_top10_rels']}); DE hits {e3['baseline_avg_de_top10_rels']} -> {e3['filtered_avg_de_top10_rels']}.",
        f"* Synthesis shift (`{e3['synthesis_comparison']['query']}`): baseline mentions Difference Engine={e3['synthesis_comparison']['baseline_mentions_difference']}, signal-filtered mentions Difference Engine={e3['synthesis_comparison']['filtered_mentions_difference']} and Analytical Engine={e3['synthesis_comparison']['filtered_mentions_analytical']}.",
        "",
        "### Experiment 4: Cold-Start Inference Samples",
        "| Held-Out Entity | Ground-Truth Cluster | Inferred Value | Latent Z | Contributors |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for s in e4["samples"]:
        cl = "AE / Ada (+)" if s["expected_sign"] > 0 else "DE (-)"
        lines.append(
            f"| {s['entity']} | {cl} | {s['inferred_value']:+.4f} | {s['inferred_z']:+.4f} | {s['support_count']} |"
        )
    if e4["relation_inference"]:
        lines.append("")
        lines.append("#### Unconnected Pair Relation Signal Inference")
        for r in e4["relation_inference"]:
            lines.append(f"* `{r['pair']}` ({r['type']}): value=`{r['value']:+.4f}`, contributors=`{r['contributors']}`")

    lines.extend([
        "",
        "### Experiment 5: Top Auto-Reinforced Salience Entities",
        "| Entity | Salience (t0) |",
        "| --- | ---: |",
    ])
    for item in e5["top_entities_t0"]:
        lines.append(f"| {item['entity']} | {item['salience_t0']:.4f} |")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    reuse = sys.argv[1] if len(sys.argv) > 1 else None
    keep = "--keep-realm" in sys.argv
    if reuse == "--keep-realm":
        reuse = None
    asyncio.run(run_evaluation(reuse_realm=reuse, keep_realm=keep))
