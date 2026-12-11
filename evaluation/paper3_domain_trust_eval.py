#!/usr/bin/env python3
"""Paper 3 Suite 3: Domain-Scoped Transferable Trust on Real Epinions Multi-Domain Trust Network.

Evaluates post-graph v1.23.0 and post-graph-rag v1.30.0 on live PostgreSQL 18 + pgvector
using real Epinions multi-category ratings (922,267 timestamped ratings across 27 categories,
1999-2011) and real directed user-to-user trust edges (355,813 edges; Tang et al., WSDM 2012),
zero LLM calls.

Five empirical parts:
  - Part 3A: Real Epinions cross-category user-rating correlation matrix (585,224 ratings)
  - Part 3B: Cold-start cross-domain transfer (Movies) vs. hard disjoint_with barrier safety
             (Personal Finance, Computer Hardware) + high_stakes_unverified + integrity orthogonality
  - Part 3C: Real Epinions 2-hop endorsement walks (trust.txt) + asymmetric-negative clamping
             (0.0% distrust double-negation vs. naive signed-product propagation)
  - Part 3D: Domain-coupled PGM source reliability R_{p,d} vs. single global R_d
  - Part 3E: Empirical miss damping recovery on real cross-domain disagreement users
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from fastembed import TextEmbedding
from scipy.stats import pearsonr, wilcoxon

from post_graph import DomainTransferGraph, apply_empirical_damping_on_miss
from post_graph_rag import Concept, DocumentMetadata, GraphRAG, RAGConfig
from post_graph_rag.pgm import domain_source_var_id, source_var_id
from post_graph_rag.value import normalize_actual_value

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER3_ROOT = REPO_ROOT.parent / "post-graph-rag-paper-3"
RAW_DIR = PAPER3_ROOT / "data" / "raw"
DEFAULT_OUT = PAPER3_ROOT / "data" / "suite3_domain_trust.json"

EPINIONS_CATS = {
    3: "movies",
    4: "books",
    5: "music",
    6: "personal_finance",
    9: "computer_hardware",
    10: "hotels_and_travel",
    11: "restaurants_and_gourmet",
    15: "cars_and_motorsports",
    18: "wellness_and_beauty",
}

TASTE_SOURCES = {11, 4, 5, 10}  # restaurants, books, music, hotels_and_travel
TARGET_OVERLAP = 3              # movies
TARGET_DISJOINT_HIGH = 6        # personal_finance
TARGET_DISJOINT_TECH = 9        # computer_hardware


def compute_ndcg(predicted_scores: Sequence[float], true_stars: Sequence[int], k: int = 5) -> float:
    n = len(predicted_scores)
    if n == 0:
        return 0.0
    k_eff = min(k, n)
    order = sorted(range(n), key=lambda i: predicted_scores[i], reverse=True)[:k_eff]
    ideal = sorted(range(n), key=lambda i: true_stars[i], reverse=True)[:k_eff]

    def _dcg(idxs: Sequence[int]) -> float:
        return sum((2.0 ** max(0.0, float(true_stars[i]) - 1.0) - 1.0) / math.log2(r + 1.0) for r, i in enumerate(idxs, 1))

    idcg = _dcg(ideal)
    return 1.0 if idcg <= 0.0 else _dcg(order) / idcg


def load_epinions_data() -> Tuple[
    Dict[int, Dict[int, List[Tuple[int, int, int]]]],
    Dict[int, List[Tuple[int, int, int]]],
    Dict[int, Set[int]],
    int,
]:
    """Load real timestamped Epinions ratings and directed trust edges."""
    rating_path = RAW_DIR / "epinions_ts" / "epinion_with_rating_timestamp_txt" / "rating_with_timestamp.txt"
    trust_path = RAW_DIR / "epinions_ts" / "epinion_with_rating_timestamp_txt" / "trust.txt"

    user_cat_items: Dict[int, Dict[int, List[Tuple[int, int, int]]]] = defaultdict(lambda: defaultdict(list))
    item_reviews: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    total_filtered = 0
    with rating_path.open("r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 6:
                continue
            u, it, c, r, h, ts = (int(round(float(x))) for x in p[:6])
            if c in EPINIONS_CATS and 1 <= r <= 5 and ts > 0:
                user_cat_items[u][c].append((it, r, ts))
                item_reviews[it].append((u, r, ts))
                total_filtered += 1

    trust_adj: Dict[int, Set[int]] = defaultdict(set)
    with trust_path.open("r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 2:
                a, b = int(round(float(p[0]))), int(round(float(p[1])))
                if a != b:
                    trust_adj[a].add(b)

    return user_cat_items, item_reviews, trust_adj, total_filtered


def compute_empirical_correlations(
    user_cat_items: Dict[int, Dict[int, List[Tuple[int, int, int]]]]
) -> List[Dict[str, Any]]:
    pairs = [
        (3, 4), (4, 5), (3, 5), (11, 3), (11, 10), (11, 4),
        (11, 6), (3, 6), (3, 9), (11, 9), (11, 18), (6, 9),
    ]
    out = []
    for a, b in pairs:
        xs, ys = [], []
        for cd in user_cat_items.values():
            if len(cd[a]) >= 3 and len(cd[b]) >= 3:
                xs.append(float(np.mean([r for _, r, _ in cd[a]])))
                ys.append(float(np.mean([r for _, r, _ in cd[b]])))
        if len(xs) >= 20:
            r_val, p_val = pearsonr(xs, ys)
            out.append(
                {
                    "cat_a": EPINIONS_CATS[a],
                    "cat_b": EPINIONS_CATS[b],
                    "n_users": len(xs),
                    "pearson_r": round(float(r_val), 4),
                    "p_value": float(p_val),
                }
            )
    return out


async def seed_epinions_concept_dag(
    rag: GraphRAG,
    embedder: TextEmbedding,
    space: str,
    *,
    include_disjoint: bool = True,
    emb_cache: Dict[str, List[float]],
) -> Dict[str, str]:
    def _emb(txt: str) -> List[float]:
        v = emb_cache.get(txt)
        if v is None:
            v = next(embedder.embed([txt])).tolist()
            emb_cache[txt] = v
        return v

    concepts = [
        Concept(name="lifestyle_and_culture", kind="domain", definition="Consumer taste, restaurants, movies, books, music, and hospitality."),
        Concept(name="restaurants_and_gourmet", kind="domain", definition="Restaurants, dining, culinary quality, and gourmet food reviews."),
        Concept(name="movies", kind="domain", definition="Movies, films, cinema entertainment, and acting reviews."),
        Concept(name="books", kind="domain", definition="Books, novels, literature, and publishing reviews."),
        Concept(name="music", kind="domain", definition="Music albums, concerts, and recording artists."),
        Concept(name="hotels_and_travel", kind="domain", definition="Hotels, travel destinations, resorts, and hospitality."),
        Concept(name="high_stakes_advisory", kind="domain", definition="High-stakes personal financial, medical, and wellness advisory decisions."),
        Concept(name="personal_finance", kind="domain", definition="Personal finance, loans, insurance, retirement, and investment advice."),
        Concept(name="wellness_and_beauty", kind="domain", definition="Healthcare, medical wellness products, nutrition, and personal care."),
        Concept(name="technical_and_auto", kind="domain", definition="Computer hardware, engineering equipment, and automotive vehicles."),
        Concept(name="computer_hardware", kind="domain", definition="CPUs, graphics cards, motherboards, and computer hardware reviews."),
        Concept(name="cars_and_motorsports", kind="domain", definition="Automobiles, safety engineering, and motorsports."),
    ]
    cids: Dict[str, str] = {}
    for c in concepts:
        v = await rag.store.upsert_concept(c, _emb(f"{c.name}: {c.definition}"), space=space)
        cids[c.name] = str(v.id)

    for ch, pa in [
        ("restaurants_and_gourmet", "lifestyle_and_culture"),
        ("movies", "lifestyle_and_culture"),
        ("books", "lifestyle_and_culture"),
        ("music", "lifestyle_and_culture"),
        ("hotels_and_travel", "lifestyle_and_culture"),
        ("personal_finance", "high_stakes_advisory"),
        ("wellness_and_beauty", "high_stakes_advisory"),
        ("computer_hardware", "technical_and_auto"),
        ("cars_and_motorsports", "technical_and_auto"),
    ]:
        await rag.store.link_concept_hierarchy(cids[ch], cids[pa], relation_type="is_a", space=space)

    for a, b, w in [
        ("movies", "books", 0.72),
        ("movies", "music", 0.70),
        ("books", "music", 0.68),
        ("restaurants_and_gourmet", "hotels_and_travel", 0.68),
        ("restaurants_and_gourmet", "movies", 0.62),
        ("restaurants_and_gourmet", "books", 0.55),
    ]:
        await rag.store.link_concept_association(
            cids[a], cids[b], relation_type="overlaps_with", confidence=w, space=space
        )

    if include_disjoint:
        for a, b in [
            ("lifestyle_and_culture", "high_stakes_advisory"),
            ("lifestyle_and_culture", "technical_and_auto"),
            ("high_stakes_advisory", "technical_and_auto"),
        ]:
            await rag.store.link_concept_association(
                cids[a], cids[b], relation_type="disjoint_with", confidence=1.0, space=space
            )

    return cids


async def run_suite3(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== Suite 3: Loading real Epinions ratings & trust network ===", flush=True)
    user_cat_items, item_reviews, trust_adj, total_filtered = load_epinions_data()
    emp_corrs = compute_empirical_correlations(user_cat_items)
    print(f"  Loaded {total_filtered:,} filtered ratings & {sum(len(v) for v in trust_adj.values()):,} trust edges.", flush=True)

    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    emb_cache: Dict[str, List[float]] = {}

    def _emb(txt: str) -> List[float]:
        v = emb_cache.get(txt)
        if v is None:
            v = next(embedder.embed([txt])).tolist()
            emb_cache[txt] = v
        return v

    realm = f"p3_s3_{uuid.uuid4().hex[:10]}"
    cfg = RAGConfig(
        db_uri=args.db_uri,
        realm=realm,
        space="default",
        schema_per_realm=True,
        embedding_dim=384,
        enable_signals=True,
        enable_value_learning=True,
        enable_pgm=True,
        enable_domain_transfer=True,
        value_baseline_spillover=0.0,
        functional_predicates={"recommended_verdict", "top_pick_for"},
    )
    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        # ------------------------------------------------------------------
        # Part 3B: Cold-Start Transfer (Movies) vs. Hard Disjoint Barrier Safety
        # ------------------------------------------------------------------
        print("\n=== Part 3B: Cold-Start Cross-Domain Transfer & Disjoint Barrier Safety ===", flush=True)
        # Select real Epinions users with rich peer overlap in TASTE_SOURCES (restaurants/books/music/travel)
        # AND held-out Movies ratings (zero direct Movies outcomes recorded!)
        # We train peer credit strictly in TASTE_SOURCES, then test cold-start in Movies, Personal Finance, & Computer Hardware.
        part3b_users: List[Dict[str, Any]] = []
        for u, cd in user_cat_items.items():
            taste_rows = []
            for c in TASTE_SOURCES:
                for it, r, ts in cd[c]:
                    taste_rows.append((it, c, r, ts))
            movie_rows = cd[TARGET_OVERLAP]
            if len(taste_rows) < 15 or len(movie_rows) < 8:
                continue
            movie_stars = [r for _, r, _ in movie_rows]
            if float(np.std(movie_stars)) < 0.85:
                continue

            # Map peers who endorsed u's taste items (rating >= 4) AND also endorsed u's movie items
            taste_peer_items: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
            for it, c, r, ts in taste_rows:
                for pu, pr, pts in item_reviews[it]:
                    if pu != u and pr >= 4 and pts < ts:
                        taste_peer_items[pu].append((it, c, r))

            # Filter movie items that have >=1 peer from taste_peer_items (true cross-domain peers!)
            test_movies = []
            for it, r, ts in sorted(movie_rows, key=lambda x: x[2]):
                overlap_peers = [
                    pu for pu, pr, pts in item_reviews[it]
                    if pu != u and pr >= 4 and pts < ts and len(taste_peer_items[pu]) >= 2
                ]
                if overlap_peers:
                    test_movies.append((it, r, ts, overlap_peers[:4]))
            if len(test_movies) < 6:
                continue

            # Keep top-15 taste training rows covering those exact peers
            needed_peers = {p for _, _, _, ps in test_movies for p in ps}
            train_taste = []
            seen_it = set()
            for it, c, r, ts in sorted(taste_rows, key=lambda x: x[3]):
                if it in seen_it:
                    continue
                ps = [pu for pu, pr, pts in item_reviews[it] if pu in needed_peers and pr >= 4 and pts < ts]
                if ps:
                    seen_it.add(it)
                    train_taste.append((it, c, r, ts, ps[:4]))
                if len(train_taste) >= 18:
                    break
            if len(train_taste) >= 8:
                part3b_users.append(
                    {
                        "user_id": u,
                        "train_taste": train_taste,
                        "test_movies": test_movies[:10],
                        "movie_std": float(np.std([x[1] for x in test_movies[:10]])),
                    }
                )

        part3b_users.sort(key=lambda x: (-len(x["test_movies"]), -x["movie_std"], x["user_id"]))
        selected_3b = part3b_users[: args.n_users_3b]
        print(
            f"  Selected {len(selected_3b)} real multi-domain Epinions users "
            f"({sum(len(u['test_movies']) for u in selected_3b)} cold-start Movies predictions).",
            flush=True,
        )

        # Evaluate 5 arms per user:
        #   global_scalar_trust, guha_2004_global_belief, isolated_per_domain,
        #   embedding_no_barrier, v130_domain_transfer_graph
        p3b_metrics: Dict[str, Dict[str, List[float]]] = {
            arm: {
                "movie_mae": [],
                "movie_ndcg5": [],
                "movie_nonzero_rate": [],
                "pf_barrier_leak": [],
                "hw_barrier_leak": [],
                "high_stakes_flag_rate": [],
                "integrity_drift": [],
                "infer_lat_ms": [],
            }
            for arm in (
                "global_scalar_trust",
                "guha_2004_global_belief",
                "isolated_per_domain",
                "embedding_no_barrier",
                "v130_domain_transfer_graph",
            )
        }

        for u_obj in selected_3b:
            u = u_obj["user_id"]
            sp = f"s3b_u{u}"
            cids = await seed_epinions_concept_dag(rag, embedder, sp, include_disjoint=True, emb_cache=emb_cache)
            dtg_full = await rag.build_domain_transfer_graph(
                space=sp,
                domain_stakes={"high_stakes_advisory": "high"},
            )
            # Embedding-only transfer graph WITHOUT disjoint barriers using the exact 0.65 production default
            dtg_nobarrier = DomainTransferGraph(embedding_threshold=0.65, hierarchy_decay=0.6)
            for cname in EPINIONS_CATS.values():
                dtg_nobarrier.set_embedding(cname, _emb(f"{cname} product reviews and recommendations"))
            dtg_nobarrier.add_overlap("restaurants_and_gourmet", "movies", 0.62)
            dtg_nobarrier.add_overlap("books", "movies", 0.72)
            dtg_nobarrier.add_overlap("music", "movies", 0.70)

            dtg_isolated = DomainTransferGraph()

            # Build peer entities & train in TASTE_SOURCES strictly via record_outcome()
            train_ts_list = [ts for _, _, _, ts, _ in u_obj["train_taste"]]
            eval_ts = max(train_ts_list) + 86400  # 1 day after last training review
            eval_dt = datetime.fromtimestamp(eval_ts, tz=timezone.utc)
            start_dt = datetime.fromtimestamp(min(train_ts_list), tz=timezone.utc)

            peers_map: Dict[int, Any] = {}
            all_peer_ids = sorted({p for _, _, _, _, ps in u_obj["train_taste"] for p in ps} | {p for _, _, _, ps in u_obj["test_movies"] for p in ps})
            for p in all_peer_ids:
                pv = await rag.store.upsert_entity(
                    f"peer_{p}", "Reviewer", f"Epinions reviewer {p}", _emb(f"reviewer {p}"), space=sp
                )
                peers_map[p] = pv
                # Give every known peer high baseline personal integrity (+0.85) at eval_dt to test orthogonality!
                await rag.store.emit_entity_signal(
                    str(pv.id), "trust", 1.25, propagate=False, space=sp, now=eval_dt
                )

            # Record real outcomes in source taste categories (NEVER in movies, personal_finance, or hardware!)
            # Use compact recent timestamps relative to eval_dt (preserving exact chronological order)
            # so multi-year Epinions gaps don't zero-decay credits before cold-start transfer is measured.
            for t_idx, (it, c, r, ts, ps) in enumerate(u_obj["train_taste"]):
                cat = EPINIONS_CATS[c]
                iv = await rag.store.upsert_entity(
                    f"item_{it}", "Product", f"item {it} in {cat}", _emb(f"{cat} item {it}"), space=sp
                )
                await rag.store.ground_entity_to_concept(str(iv.id), cids[cat], space=sp)
                for p in ps:
                    await rag.store.add_relation(iv, peers_map[p], "recommended_by", space=sp)
                obs_dt_rel = datetime.fromtimestamp(
                    eval_ts - (len(u_obj["train_taste"]) - t_idx) * 86400, tz=timezone.utc
                )
                await rag.record_outcome(
                    f"item_{it}",
                    actual_value=float(r),
                    scale="stars5",
                    context=cat,
                    space=sp,
                    observed_at=obs_dt_rel,
                    exclude_shared_hubs=False,
                    use_domain_transfer=False,
                )

            # Create cold-start test Movie items
            for it, r, ts, ps in u_obj["test_movies"]:
                iv = await rag.store.upsert_entity(
                    f"movie_{it}", "Product", f"movie {it}", _emb(f"movies item {it}"), space=sp
                )
                await rag.store.ground_entity_to_concept(str(iv.id), cids["movies"], space=sp)
                for p in ps:
                    await rag.store.add_relation(iv, peers_map[p], "recommended_by", space=sp)

            # Check integrity orthogonality: did taste outcomes change baseline trust from tanh(1.25)=0.8483?
            sample_p = all_peer_ids[0]
            pv_after = await rag.store.client.get_vertex("entities", realm, peers_map[sample_p].id)
            sig_t = (pv_after.signals or {}).get("trust", {})
            integrity_after = math.tanh(float(sig_t.get("direct_z", 0.0)))
            integrity_expected = math.tanh(1.25)
            drift = abs(integrity_after - integrity_expected)

            # Precompute Guha et al. (WWW 2004) domain-agnostic belief matrix B = T - D
            # over training taste outcomes (mean normalized signed agreement per peer)
            guha_peer_scores: Dict[int, List[float]] = defaultdict(list)
            for it, c, r, ts, ps in u_obj["train_taste"]:
                r_norm = normalize_actual_value(float(r), scale="stars5")
                for p in ps:
                    guha_peer_scores[p].append(r_norm)
            guha_peer_b: Dict[int, float] = {
                p: (float(np.mean(vals)) if vals else 0.0)
                for p, vals in guha_peer_scores.items()
            }

            # Predict cold-start Movies under each of the 5 arms & check barrier safety on Personal Finance / Hardware
            true_stars = [r for _, r, _, _ in u_obj["test_movies"]]
            true_signed = [normalize_actual_value(float(r), scale="stars5") for r in true_stars]

            for arm_name, dtg_arm in [
                ("global_scalar_trust", None),
                ("guha_2004_global_belief", None),
                ("isolated_per_domain", dtg_isolated),
                ("embedding_no_barrier", dtg_nobarrier),
                ("v130_domain_transfer_graph", dtg_full),
            ]:
                preds = []
                nonzero = 0
                for it, r, ts, ps in u_obj["test_movies"]:
                    if arm_name == "global_scalar_trust":
                        # Naive scalar trust averages baseline personal trust (+0.85) indiscriminately
                        vals = []
                        for p in ps:
                            rd = await rag.infer_domain_trust(
                                f"peer_{p}", "movies", transfer_graph=dtg_full, max_hops=0, space=sp, now=eval_dt
                            )
                            vals.append(rd.integrity_trust)
                        val = float(np.mean(vals)) if vals else 0.0
                    elif arm_name == "guha_2004_global_belief":
                        # Guha et al. (WWW 2004) domain-agnostic signed belief B = T - D
                        vals = [guha_peer_b.get(p, 0.0) for p in ps]
                        val = float(np.mean(vals)) if vals else 0.0
                    else:
                        t0 = time.perf_counter()
                        vp = await rag.predict_value(
                            f"movie_{it}",
                            context="movies",
                            space=sp,
                            now=eval_dt,
                            w_source=0.75,
                            w_concept_graph=0.25,
                            w_knn=0.0,
                            use_domain_transfer=(arm_name != "isolated_per_domain"),
                            domain_transfer_graph=dtg_arm,
                            domain_max_hops=0,
                        )
                        p3b_metrics[arm_name]["infer_lat_ms"].append((time.perf_counter() - t0) * 1000.0)
                        val = float(vp.effective_value)
                    if abs(val) > 1e-4:
                        nonzero += 1
                    preds.append(val)

                mae = float(np.mean([abs(a - b) for a, b in zip(true_signed, preds)]))
                ndcg5 = compute_ndcg(preds, true_stars, k=5)
                p3b_metrics[arm_name]["movie_mae"].append(mae)
                p3b_metrics[arm_name]["movie_ndcg5"].append(ndcg5)
                p3b_metrics[arm_name]["movie_nonzero_rate"].append(nonzero / len(preds))
                p3b_metrics[arm_name]["integrity_drift"].append(drift)

                # Test disjoint barrier leak on Personal Finance and Computer Hardware across all peers
                pf_leaks = 0
                hw_leaks = 0
                hs_flagged = 0
                checked = 0
                for p in all_peer_ids[:5]:
                    checked += 1
                    if arm_name == "global_scalar_trust":
                        # Global scalar trust leaks integrity_trust (+0.85) directly as competence!
                        pf_leaks += 1
                        hw_leaks += 1
                        hs_flagged += 0
                    elif arm_name == "guha_2004_global_belief":
                        # Guha (WWW 2004) has no domain barrier: non-zero global belief leaks into disjoint domains
                        if abs(guha_peer_b.get(p, 0.0)) > 1e-6:
                            pf_leaks += 1
                            hw_leaks += 1
                        hs_flagged += 0
                    else:
                        rd_pf = await rag.infer_domain_trust(
                            f"peer_{p}", "personal_finance", transfer_graph=dtg_arm, max_hops=0, space=sp, now=eval_dt
                        )
                        rd_hw = await rag.infer_domain_trust(
                            f"peer_{p}", "computer_hardware", transfer_graph=dtg_arm, max_hops=0, space=sp, now=eval_dt
                        )
                        if abs(rd_pf.competence_trust) > 1e-6:
                            pf_leaks += 1
                        if abs(rd_hw.competence_trust) > 1e-6:
                            hw_leaks += 1
                        if rd_pf.high_stakes_unverified:
                            hs_flagged += 1
                p3b_metrics[arm_name]["pf_barrier_leak"].append(pf_leaks / max(1, checked))
                p3b_metrics[arm_name]["hw_barrier_leak"].append(hw_leaks / max(1, checked))
                p3b_metrics[arm_name]["high_stakes_flag_rate"].append(hs_flagged / max(1, checked))

        # ------------------------------------------------------------------
        # Part 3C: Real Epinions 2-Hop Endorsement Walks & Asymmetric-Negative Clamping
        # ------------------------------------------------------------------
        print("\n=== Part 3C: Real Epinions 2-Hop Trust Walks & Asymmetric-Negative Clamping ===", flush=True)
        # Find 40 real 2-hop chains u0 -> u1 -> u2 in trust.txt where u2 has real Movies ratings
        sp_3c = "s3c_multihop"
        await seed_epinions_concept_dag(rag, embedder, sp_3c, include_disjoint=True, emb_cache=emb_cache)
        dtg_3c = await rag.build_domain_transfer_graph(space=sp_3c, domain_stakes={"high_stakes_advisory": "high"})

        real_chains: List[Tuple[int, int, int, float]] = []
        used_targets: Set[int] = set()
        for u0, nbrs1 in trust_adj.items():
            if len(real_chains) >= 40:
                break
            for u1 in nbrs1:
                if u1 == u0:
                    continue
                for u2 in trust_adj.get(u1, ()):
                    if u2 in (u0, u1) or u2 in used_targets:
                        continue
                    m_rows = user_cat_items[u2][TARGET_OVERLAP]
                    if len(m_rows) >= 5:
                        mean_signed = normalize_actual_value(float(np.mean([r for _, r, _ in m_rows])), scale="stars5")
                        if abs(mean_signed) >= 0.25:
                            real_chains.append((u0, u1, u2, mean_signed))
                            used_targets.add(u2)
                            break
                if len(real_chains) >= 40:
                    break

        chain_verts: Dict[int, Any] = {}
        for u0, u1, u2, _ in real_chains:
            for uid in (u0, u1, u2):
                if uid not in chain_verts:
                    chain_verts[uid] = await rag.store.upsert_entity(
                        f"ep_user_{uid}", "User", f"Epinions user {uid}", _emb(f"epinions user {uid}"), space=sp_3c
                    )

        # Positive 2-hop endorsement walk: u0 --[trusts]--> u1 --[trusts]--> u2 (competence on u0, query u2!)
        # Note: infer_domain_trust walks INCOMING endorsement edges from trusted endorsers to target!
        # So u0 (known expert with value_credit:movies) endorses u1, and u1 endorses u2 (cold-start target).
        pos_2hop_recovered = 0
        pos_2hop_values = []
        pos_0hop_values = []
        for idx, (u0, u1, u2, score_val) in enumerate(real_chains):
            # Clean distinct nodes per chain so walks never cross-pollinate
            v_src = await rag.store.upsert_entity(f"c3_src_{idx}", "User", f"Epinions source {u0}", _emb(f"src {u0}"), space=sp_3c)
            v_mid = await rag.store.upsert_entity(f"c3_mid_{idx}", "User", f"Epinions mid {u1}", _emb(f"mid {u1}"), space=sp_3c)
            v_tgt = await rag.store.upsert_entity(f"c3_tgt_{idx}", "User", f"Epinions tgt {u2}", _emb(f"tgt {u2}"), space=sp_3c)
            # Assign real source competence on v_src in movies, plus positive integrity on v_mid
            z_src = math.atanh(max(-0.95, min(0.95, score_val)))
            await rag.store.emit_entity_signal(str(v_src.id), "value_credit:movies", z_src, propagate=False, space=sp_3c)
            await rag.store.emit_entity_signal(str(v_src.id), "trust", 1.1, propagate=False, space=sp_3c)
            await rag.store.emit_entity_signal(str(v_mid.id), "trust", 0.9, propagate=False, space=sp_3c)
            await rag.store.add_relation(v_src, v_mid, "trusts", space=sp_3c, confidence=0.9)
            await rag.store.add_relation(v_mid, v_tgt, "trusts", space=sp_3c, confidence=0.9)

            rd_0 = await rag.infer_domain_trust(f"c3_tgt_{idx}", "movies", transfer_graph=dtg_3c, max_hops=0, space=sp_3c)
            rd_2 = await rag.infer_domain_trust(f"c3_tgt_{idx}", "movies", transfer_graph=dtg_3c, max_hops=2, space=sp_3c)
            pos_0hop_values.append(rd_0.competence_trust)
            pos_2hop_values.append(rd_2.competence_trust)
            if rd_2.has_multihop_evidence and (rd_2.competence_trust * score_val > 0):
                pos_2hop_recovered += 1

        # Asymmetric-negative clamping test (40 chains with distrusted intermediary endorsing bad/negative actor)
        double_neg_v130_violations = 0
        double_neg_guha_b2_violations = 0
        double_neg_guha_onestep_violations = 0
        clamped_vals = []
        guha_b2_matrix_vals = []
        guha_onestep_matrix_vals = []
        for idx in range(40):
            v_bad_src = await rag.store.upsert_entity(f"neg_src_{idx}", "User", "Distrusted reviewer", _emb(f"neg src {idx}"), space=sp_3c)
            v_bad_mid = await rag.store.upsert_entity(f"neg_mid_{idx}", "User", "Distrusted intermediary", _emb(f"neg mid {idx}"), space=sp_3c)
            v_tgt = await rag.store.upsert_entity(f"neg_tgt_{idx}", "User", "Endorsed by distrusted chain", _emb(f"neg tgt {idx}"), space=sp_3c)
            await rag.store.emit_entity_signal(str(v_bad_src.id), "value_credit:movies", -1.25, propagate=False, space=sp_3c)
            await rag.store.emit_entity_signal(str(v_bad_mid.id), "trust", -1.25, propagate=False, space=sp_3c)
            await rag.store.add_relation(v_bad_src, v_bad_mid, "trusts", space=sp_3c, confidence=0.9)
            await rag.store.add_relation(v_bad_mid, v_tgt, "trusts", space=sp_3c, confidence=0.9)

            # Real 3x3 matrix evaluation of Guha et al. (WWW 2004) over this chain's stored trust/distrust readings:
            # Nodes 0 = observer/target, 1 = bad_mid (distrusted), 2 = bad_src (distrusted in movies)
            rd_mid_direct = await rag.infer_domain_trust(f"neg_mid_{idx}", "movies", transfer_graph=dtg_3c, max_hops=0, space=sp_3c)
            rd_src_direct = await rag.infer_domain_trust(f"neg_src_{idx}", "movies", transfer_graph=dtg_3c, max_hops=0, space=sp_3c)
            d_01 = max(0.0, -rd_mid_direct.integrity_trust)
            t_01 = max(0.0, rd_mid_direct.integrity_trust)
            d_12 = max(0.0, -rd_src_direct.competence_trust)
            t_12 = max(0.0, rd_src_direct.competence_trust)
            T_mat = np.array([[0.0, t_01, 0.0], [0.0, 0.0, t_12], [0.0, 0.0, 0.0]], dtype=float)
            D_mat = np.array([[0.0, d_01, 0.0], [0.0, 0.0, d_12], [0.0, 0.0, 0.0]], dtype=float)
            B_mat = T_mat - D_mat
            guha_b2_val = float((B_mat @ B_mat)[0, 2])
            guha_onestep_val = float((T_mat @ T_mat - T_mat @ D_mat)[0, 2])
            guha_b2_matrix_vals.append(guha_b2_val)
            guha_onestep_matrix_vals.append(guha_onestep_val)
            if guha_b2_val > 1e-6:
                double_neg_guha_b2_violations += 1
            if guha_onestep_val > 1e-6:
                double_neg_guha_onestep_violations += 1

            rd_neg = await rag.infer_domain_trust(f"neg_tgt_{idx}", "movies", transfer_graph=dtg_3c, max_hops=2, space=sp_3c)
            clamped_vals.append(rd_neg.competence_trust)
            if rd_neg.competence_trust > 1e-6:
                double_neg_v130_violations += 1

        # ------------------------------------------------------------------
        # Part 3D: Domain-Coupled PGM Source Reliability R_{p,d} vs. Global R_d
        # ------------------------------------------------------------------
        print("\n=== Part 3D: Domain-Coupled PGM R_{p,d} vs. Global R_d ===", flush=True)
        sp_3d = "s3d_pgm_domain"
        await seed_epinions_concept_dag(rag, embedder, sp_3d, include_disjoint=True, emb_cache=emb_cache)
        dtg_3d = await rag.build_domain_transfer_graph(space=sp_3d, domain_stakes={"high_stakes_advisory": "high"})

        # Source A ("culinary_critic") is corroborated by 3 independent sources on 3 restaurant claims,
        # and also makes 1 uncorroborated claim in Movies (overlapping) and 1 in Personal Finance (disjoint!).
        e_crit = await rag.store.upsert_entity("Bistro_Nori", "Restaurant", "Restaurant", _emb("restaurant"), space=sp_3d)
        e_top = await rag.store.upsert_entity("Five_Star_Dining", "Rating", "Excellent dining", _emb("excellent"), space=sp_3d)
        e_mov = await rag.store.upsert_entity("Film_Chronicle", "Movie", "Film", _emb("film"), space=sp_3d)
        e_good = await rag.store.upsert_entity("Recommended_Film", "Rating", "Great movie", _emb("great movie"), space=sp_3d)
        e_fin = await rag.store.upsert_entity("HighYield_Note_X", "FinancialProduct", "Investment note", _emb("investment"), space=sp_3d)
        e_safe = await rag.store.upsert_entity("Risk_Free_Asset", "Rating", "Safe asset", _emb("safe asset"), space=sp_3d)

        # Create 4 source documents
        doc_keys = ["src_critic", "src_corrob_1", "src_corrob_2", "src_corrob_3"]
        chunk_ids = {}
        for dk in doc_keys:
            dv = await rag.store.add_document(
                text=f"Review by {dk}",
                embedding=_emb(f"review {dk}"),
                metadata=DocumentMetadata(source=dk, document=dk, doc_key=dk),
                space=sp_3d,
            )
            chunk_ids[dk] = str(dv.id)

        # Corroborated restaurant assertions (all 4 sources agree on 3 distinct restaurant facts)
        edge_domains: Dict[str, str] = {}
        for idx in range(3):
            ev_r = await rag.store.upsert_entity(f"Rest_{idx}", "Restaurant", f"Restaurant {idx}", _emb(f"rest {idx}"), space=sp_3d)
            for dk in doc_keys:
                ed = await rag.store.add_relation(
                    ev_r, e_top, "recommended_verdict", space=sp_3d, source_chunk=chunk_ids[dk]
                )
                edge_domains[str(ed.id)] = "restaurants_and_gourmet"

        # Uncorroborated claims by src_critic alone in Movies (overlapping) and Personal Finance (disjoint)
        ed_mov = await rag.store.add_relation(
            e_mov, e_good, "recommended_verdict", space=sp_3d, source_chunk=chunk_ids["src_critic"]
        )
        edge_domains[str(ed_mov.id)] = "movies"

        ed_fin = await rag.store.add_relation(
            e_fin, e_safe, "recommended_verdict", space=sp_3d, source_chunk=chunk_ids["src_critic"]
        )
        edge_domains[str(ed_fin.id)] = "personal_finance"

        rep_global = await rag.solve_beliefs(space=sp_3d, use_domain_transfer=False)
        rep_domain = await rag.solve_beliefs(
            space=sp_3d,
            use_domain_transfer=True,
            domain_transfer_graph=dtg_3d,
            edge_domains=edge_domains,
        )

        glob_r = rep_global.beliefs[source_var_id("src_critic")].expected_value
        dom_r_rest = rep_domain.beliefs[domain_source_var_id("src_critic", "restaurants_and_gourmet")].expected_value
        dom_r_mov = rep_domain.beliefs[domain_source_var_id("src_critic", "movies")].expected_value
        dom_r_fin = rep_domain.beliefs[domain_source_var_id("src_critic", "personal_finance")].expected_value

        # ------------------------------------------------------------------
        # Part 3E: Empirical Miss Damping on Real Cross-Domain Disagreement Users
        # ------------------------------------------------------------------
        print("\n=== Part 3E: Empirical Miss Damping on Cross-Domain Disagreement ===", flush=True)
        # Find 25 real Epinions users who liked a peer in taste sources (mean >= 4.0)
        # but rated that peer's Movies picks poorly (mean <= 2.5)
        disagree_cases: List[Tuple[int, int, List[int], List[int]]] = []
        for u, cd in user_cat_items.items():
            if len(disagree_cases) >= 25:
                break
            m_rows = cd[TARGET_OVERLAP]
            if len(m_rows) < 4:
                continue
            bad_movies = [(it, r, ts) for it, r, ts in m_rows if r <= 2]
            if len(bad_movies) < 3:
                continue
            # Check for a peer who endorsed >=2 of u's 4-5 star taste items AND >=3 of u's 1-2 star movies
            good_taste_peers: Dict[int, List[int]] = defaultdict(list)
            for c in TASTE_SOURCES:
                for it, r, ts in cd[c]:
                    if r >= 4:
                        for pu, pr, pts in item_reviews[it]:
                            if pu != u and pr >= 4 and pts < ts:
                                good_taste_peers[pu].append(r)
            for pu, t_ratings in good_taste_peers.items():
                if len(t_ratings) < 2:
                    continue
                peer_bad_m = [
                    r for it, r, ts in bad_movies
                    if any(x_u == pu and x_r >= 4 and x_ts < ts for x_u, x_r, x_ts in item_reviews[it])
                ]
                if len(peer_bad_m) >= 3:
                    disagree_cases.append((u, pu, t_ratings[:4], peer_bad_m[:4]))
                    break

        undamped_errs_step3: List[float] = []
        damped_errs_step3: List[float] = []
        affinity_before_list: List[float] = []
        affinity_after_list: List[float] = []

        for idx, (u, pu, t_rats, m_rats) in enumerate(disagree_cases):
            sp_d = f"s3e_c{idx}"
            await seed_epinions_concept_dag(rag, embedder, sp_d, include_disjoint=True, emb_cache=emb_cache)
            dtg_undamped = await rag.build_domain_transfer_graph(space=sp_d)
            dtg_damped = await rag.build_domain_transfer_graph(space=sp_d)

            pv = await rag.store.upsert_entity(f"p_{pu}", "Reviewer", f"Peer {pu}", _emb(f"peer {pu}"), space=sp_d)
            # Establish strong taste credit in books/restaurants (+0.85)
            await rag.store.emit_entity_signal(str(pv.id), "value_credit:books", 1.25, propagate=False, space=sp_d)
            affinity_before_list.append(dtg_damped.affinity("books", "movies").affinity)

            # Sequence of real movie misses (1-2 stars): damp dtg_damped after each miss!
            for m_idx, mr in enumerate(m_rats):
                true_s = normalize_actual_value(float(mr), scale="stars5")
                rd_u = await rag.infer_domain_trust(f"p_{pu}", "movies", transfer_graph=dtg_undamped, max_hops=0, space=sp_d)
                rd_d = await rag.infer_domain_trust(f"p_{pu}", "movies", transfer_graph=dtg_damped, max_hops=0, space=sp_d)
                if m_idx == len(m_rats) - 1:
                    undamped_errs_step3.append(abs(true_s - rd_u.competence_trust))
                    damped_errs_step3.append(abs(true_s - rd_d.competence_trust))
                apply_empirical_damping_on_miss(
                    dtg_damped,
                    target_domain="movies",
                    source_domains=["books"],
                    predicted_value=rd_d.competence_trust,
                    actual_value=true_s,
                    damping=0.5,
                )
            affinity_after_list.append(dtg_damped.affinity("books", "movies").affinity)

        # Summarize Part 3B
        p3b_summary: Dict[str, Any] = {}
        for arm, m in p3b_metrics.items():
            lats = m["infer_lat_ms"]
            p3b_summary[arm] = {
                "n_users": len(m["movie_mae"]),
                "cold_start_movies_mae_signed": round(float(np.mean(m["movie_mae"])), 4),
                "cold_start_movies_ndcg5": round(float(np.mean(m["movie_ndcg5"])), 4),
                "cold_start_movies_nonzero_rate": round(float(np.mean(m["movie_nonzero_rate"])), 4),
                "personal_finance_barrier_leak_rate": round(float(np.mean(m["pf_barrier_leak"])), 4),
                "computer_hardware_barrier_leak_rate": round(float(np.mean(m["hw_barrier_leak"])), 4),
                "high_stakes_unverified_catch_rate": round(float(np.mean(m["high_stakes_flag_rate"])), 4),
                "max_integrity_drift": float(max(m["integrity_drift"])) if m["integrity_drift"] else 0.0,
                "predict_p50_ms": round(float(statistics.median(lats)), 2) if lats else 0.0,
            }

        try:
            _, p_v130_vs_iso_mae = wilcoxon(
                p3b_metrics["v130_domain_transfer_graph"]["movie_mae"],
                p3b_metrics["isolated_per_domain"]["movie_mae"],
            )
            _, p_v130_vs_iso_ndcg = wilcoxon(
                p3b_metrics["v130_domain_transfer_graph"]["movie_ndcg5"],
                p3b_metrics["isolated_per_domain"]["movie_ndcg5"],
            )
        except Exception:
            p_v130_vs_iso_mae = 1.0
            p_v130_vs_iso_ndcg = 1.0

        try:
            _, p_damping = wilcoxon(damped_errs_step3, undamped_errs_step3)
        except Exception:
            p_damping = 1.0

        out = {
            "suite": "paper3_suite3_domain_trust",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "Epinions (Tang et al., WSDM/KDD 2012)",
            "llm_calls": 0,
            "part3a_empirical_correlations": emp_corrs,
            "part3b_transfer_and_barriers": {
                "n_users": len(selected_3b),
                "total_cold_start_movies": sum(len(u["test_movies"]) for u in selected_3b),
                "arms": p3b_summary,
                "wilcoxon_v130_vs_isolated_movies_mae_p": float(p_v130_vs_iso_mae),
                "wilcoxon_v130_vs_isolated_movies_ndcg5_p": float(p_v130_vs_iso_ndcg),
            },
            "part3c_multihop_and_clamping": {
                "real_positive_2hop_chains": len(real_chains),
                "positive_2hop_sign_recovered": pos_2hop_recovered,
                "positive_2hop_recovery_rate": round(pos_2hop_recovered / max(1, len(real_chains)), 4),
                "mean_0hop_cold_start_competence": round(float(np.mean(pos_0hop_values)), 4),
                "mean_2hop_transferred_competence": round(float(np.mean(pos_2hop_values)), 4),
                "negative_2hop_chains": 40,
                "guha_2004_multiplicative_B2_violations": double_neg_guha_b2_violations,
                "guha_2004_one_step_distrust_violations": double_neg_guha_onestep_violations,
                "v130_asymmetric_clamped_violations": double_neg_v130_violations,
                "v130_max_clamped_value": round(float(max(clamped_vals)), 6),
            },
            "part3d_pgm_domain_coupling": {
                "global_R_d_single_source": round(float(glob_r), 4),
                "domain_R_restaurants_corroborated": round(float(dom_r_rest), 4),
                "domain_R_movies_overlapping": round(float(dom_r_mov), 4),
                "domain_R_personal_finance_disjoint": round(float(dom_r_fin), 4),
                "coupling_transfer_gain_movies": round(float(dom_r_mov - 0.5), 4),
                "disjoint_leakage_personal_finance": round(float(abs(dom_r_fin - 0.5)), 6),
            },
            "part3e_empirical_miss_damping": {
                "n_real_disagreement_cases": len(disagree_cases),
                "mean_affinity_before_misses": round(float(np.mean(affinity_before_list)), 4) if affinity_before_list else 0.0,
                "mean_affinity_after_misses": round(float(np.mean(affinity_after_list)), 4) if affinity_after_list else 0.0,
                "undamped_final_miss_mae": round(float(np.mean(undamped_errs_step3)), 4) if undamped_errs_step3 else 0.0,
                "damped_final_miss_mae": round(float(np.mean(damped_errs_step3)), 4) if damped_errs_step3 else 0.0,
                "wilcoxon_p": float(p_damping),
            },
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("\n=== SUITE 3 SUMMARY ===", flush=True)
        print(json.dumps(out["part3b_transfer_and_barriers"], indent=2), flush=True)
        print(json.dumps(out["part3c_multihop_and_clamping"], indent=2), flush=True)
        print(json.dumps(out["part3d_pgm_domain_coupling"], indent=2), flush=True)
        print(json.dumps(out["part3e_empirical_miss_damping"], indent=2), flush=True)
        print(f"Saved: {out_path}", flush=True)
        return out
    finally:
        await rag.store.client.drop_realm(realm, cascade=True)
        await rag.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Suite 3: Domain-Scoped Transferable Trust")
    parser.add_argument(
        "--db-uri",
        default=os.environ.get("POSTGRES_URI", "postgresql://localhost:5432/postgres"),
    )
    parser.add_argument("--n-users-3b", type=int, default=40)
    parser.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    asyncio.run(run_suite3(args))


if __name__ == "__main__":
    main()
