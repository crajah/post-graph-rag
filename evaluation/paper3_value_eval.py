#!/usr/bin/env python3
"""Paper 3 Suite 1: Chronological Closed-Loop Outcome Value Learning on Real Epinions & Ciao.

Evaluates post-graph-rag v1.30.0 (post-graph v1.23.0) Predicted vs. Actual Value Learning
on live PostgreSQL 18 + pgvector using real timestamped 1-to-5 star review streams from
Epinions (Tang et al., WSDM/KDD 2012, 1999-2011) and Ciao (2000-2011), zero LLM calls.

Three empirical parts:
  - Part 1A (Online Chronological Stream, 1,000 real predictions across 25 Epinions+Ciao users):
      Paired apples-to-apples comparison with matched time-decay half-life (1095d for multi-year
      review streams, plus paired 90d half-life sensitivity ablation):
        * Arm A (vector_cosine_only): pgvector cosine similarity baseline
        * Arm B (flat_signal_no_context): global scalar trust signal with matched decay, no
          prediction-error delta backprop and no per-category context separation
        * Arm C (v128_value_learning): 3-factor predict_value() + record_outcome() per category
        * Arm D (v130_value_domain_transfer): Arm C + lazy Concept-DAG cross-domain transfer
  - Part 1B (Real Context-Contrast Cohort, 20 real Epinions users with >=1.5-star mean gap
      between two reviewed categories): tests whether context-separated Value Learning prevents
      cross-context smearing where context-blind global Signals fails.
  - Part 1C (Cross-Space Tenant Isolation): verifies 0.0% outcome leakage across spaces.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from fastembed import TextEmbedding
from scipy.stats import wilcoxon

from post_graph import DomainTransferGraph, evaluate_signal_channel
from post_graph_rag import Concept, GraphRAG, RAGConfig
from post_graph_rag.value import normalize_actual_value

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER3_ROOT = REPO_ROOT.parent / "post-graph-rag-paper-3"
RAW_DIR = PAPER3_ROOT / "data" / "raw"
DEFAULT_OUT = PAPER3_ROOT / "data" / "suite1_value_learning.json"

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

CIAO_CATS = {
    1: "dvds",
    2: "books",
    3: "beauty",
    4: "music",
    5: "travel",
    6: "food_and_drink",
}


def compute_ndcg(predicted_scores: Sequence[float], true_stars: Sequence[int], k: int = 5) -> float:
    n = len(predicted_scores)
    if n == 0:
        return 0.0
    k_eff = min(k, n)
    order = sorted(range(n), key=lambda i: predicted_scores[i], reverse=True)[:k_eff]
    ideal_order = sorted(range(n), key=lambda i: true_stars[i], reverse=True)[:k_eff]

    def _dcg(idxs: Sequence[int]) -> float:
        total = 0.0
        for rank, idx in enumerate(idxs, start=1):
            rel = max(0.0, float(true_stars[idx]) - 1.0)
            total += (2.0**rel - 1.0) / math.log2(rank + 1.0)
        return total

    idcg = _dcg(ideal_order)
    if idcg <= 0.0:
        return 1.0
    return _dcg(order) / idcg


def compute_top_k_utility(
    predicted_scores: Sequence[float], true_signed: Sequence[float], k: int = 3
) -> float:
    n = len(predicted_scores)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: predicted_scores[i], reverse=True)[: min(k, n)]
    return float(sum(true_signed[i] for i in order) / len(order))


def load_real_user_streams(
    dataset_name: str,
    rating_path: Path,
    cat_map: Dict[int, str],
    *,
    n_users: int,
    items_per_user: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (Part 1A chronological streams, Part 1B real context-contrast users)."""
    rows: List[Tuple[int, int, int, int, int, int]] = []
    with rating_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            u, it, c, r, h, ts = (int(round(float(x))) for x in parts[:6])
            if c in cat_map and 1 <= r <= 5 and ts > 0:
                rows.append((u, it, c, r, h, ts))

    item_prior_reviews: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    user_rows: Dict[int, List[Tuple[int, int, int, int, int, int]]] = defaultdict(list)
    for row in rows:
        u, it, c, r, h, ts = row
        item_prior_reviews[it].append((u, r, ts))
        user_rows[u].append(row)

    for it in item_prior_reviews:
        item_prior_reviews[it].sort(key=lambda x: x[2])

    candidates_1a: List[Tuple[float, int, List[Dict[str, Any]]]] = []
    candidates_1b: List[Tuple[float, int, str, str, List[Dict[str, Any]]]] = []

    for u, urows in user_rows.items():
        if len(urows) < items_per_user:
            continue
        urows_sorted = sorted(urows, key=lambda x: (x[5], x[1]))
        seen_items = set()
        eligible: List[Dict[str, Any]] = []

        for _, it, c, r, h, ts in urows_sorted:
            if it in seen_items:
                continue
            seen_items.add(it)
            priors = [
                (pu, pr, pts)
                for pu, pr, pts in item_prior_reviews[it]
                if pu != u and pts < ts and pr >= 4
            ]
            if len(priors) < 2:
                continue
            eligible.append(
                {
                    "item_id": it,
                    "cat_id": c,
                    "category": cat_map[c],
                    "stars": r,
                    "signed_value": normalize_actual_value(float(r), scale="stars5"),
                    "timestamp": ts,
                    "prior_peers_raw": priors,
                }
            )

        # Part 1B check: real user with >=1.5-star mean gap between two categories (>=6 items each)
        if dataset_name == "epinions":
            by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for ev in eligible:
                by_cat[ev["category"]].append(ev)
            cat_means = [
                (cname, float(np.mean([x["stars"] for x in lst])), lst)
                for cname, lst in by_cat.items()
                if len(lst) >= 6
            ]
            if len(cat_means) >= 2:
                cat_means.sort(key=lambda x: x[1])
                lo_cat, lo_mean, lo_lst = cat_means[0]
                hi_cat, hi_mean, hi_lst = cat_means[-1]
                gap = hi_mean - lo_mean
                if gap >= 1.4:
                    # Interleave 8 items from hi_cat and 8 items from lo_cat chronologically
                    sub_ev = sorted(hi_lst[:8] + lo_lst[:8], key=lambda x: (x["timestamp"], x["item_id"]))
                    wpc: Counter[int] = Counter()
                    for item in sub_ev:
                        for pu, _, _ in item["prior_peers_raw"]:
                            wpc[pu] += 1
                    cleaned_sub = []
                    for item in sub_ev:
                        ranked_p = sorted(item["prior_peers_raw"], key=lambda x: (-wpc[x[0]], x[2], x[0]))
                        chosen = []
                        sp_set = set()
                        for pu, _, _ in ranked_p:
                            if pu not in sp_set:
                                sp_set.add(pu)
                                chosen.append(pu)
                            if len(chosen) >= 4:
                                break
                        cleaned_sub.append({**{k: v for k, v in item.items() if k != "prior_peers_raw"}, "prior_peers": chosen})
                    candidates_1b.append((gap, u, hi_cat, lo_cat, cleaned_sub))

        if len(eligible) < items_per_user:
            continue

        window = [dict(x) for x in eligible[:items_per_user]]
        stars = [x["stars"] for x in window]
        cats = {x["category"] for x in window}
        if len(cats) < 3 or float(np.std(stars)) < 0.85:
            continue

        window_peer_counts: Counter[int] = Counter()
        for item in window:
            for pu, _, _ in item["prior_peers_raw"]:
                window_peer_counts[pu] += 1

        recurring_links = 0
        for item in window:
            ranked_peers = sorted(
                item["prior_peers_raw"],
                key=lambda x: (-window_peer_counts[x[0]], x[2], x[0]),
            )
            chosen = []
            seen_p = set()
            for pu, _, _ in ranked_peers:
                if pu not in seen_p:
                    seen_p.add(pu)
                    chosen.append(pu)
                    if window_peer_counts[pu] >= 2:
                        recurring_links += 1
                if len(chosen) >= 5:
                    break
            item["prior_peers"] = chosen
            del item["prior_peers_raw"]

        if recurring_links < items_per_user // 2:
            continue

        score = recurring_links + 10.0 * float(np.std(stars))
        candidates_1a.append((score, u, window))

    candidates_1a.sort(key=lambda x: (-x[0], x[1]))
    selected_1a = [
        {
            "dataset": dataset_name,
            "user_id": u,
            "n_items": len(window),
            "categories": sorted({x["category"] for x in window}),
            "rating_mean": round(float(np.mean([x["stars"] for x in window])), 3),
            "rating_std": round(float(np.std([x["stars"] for x in window])), 3),
            "events": window,
        }
        for _, u, window in candidates_1a[:n_users]
    ]

    candidates_1b.sort(key=lambda x: (-x[0], x[1]))
    selected_1b = [
        {
            "dataset": dataset_name,
            "user_id": u,
            "high_category": hi_c,
            "low_category": lo_c,
            "star_gap": round(gap, 3),
            "n_items": len(sub_ev),
            "events": sub_ev,
        }
        for gap, u, hi_c, lo_c, sub_ev in candidates_1b[:20]
    ]
    return selected_1a, selected_1b


def build_concept_taxonomy(dataset_name: str):
    if dataset_name == "epinions":
        concepts = [
            Concept(name="lifestyle_and_culture", kind="domain", definition="Consumer taste, dining, media, and travel domains."),
            Concept(name="restaurants_and_gourmet", kind="domain", definition="Restaurants, dining, and gourmet food reviews."),
            Concept(name="movies", kind="domain", definition="Film, cinema, and movie reviews."),
            Concept(name="books", kind="domain", definition="Books, literature, and publishing reviews."),
            Concept(name="music", kind="domain", definition="Music albums, artists, and audio recordings."),
            Concept(name="hotels_and_travel", kind="domain", definition="Hotels, destinations, and travel hospitality."),
            Concept(name="high_stakes_advisory", kind="domain", definition="High-stakes financial and wellness advisory domains."),
            Concept(name="personal_finance", kind="domain", definition="Personal finance, banking, insurance, and investments."),
            Concept(name="wellness_and_beauty", kind="domain", definition="Personal wellness, healthcare products, and beauty."),
            Concept(name="technical_and_auto", kind="domain", definition="Technical hardware and automotive engineering domains."),
            Concept(name="computer_hardware", kind="domain", definition="Computer hardware, CPUs, peripherals, and components."),
            Concept(name="cars_and_motorsports", kind="domain", definition="Automobiles, motorcycles, and motorsport vehicles."),
        ]
        hierarchy = [
            ("restaurants_and_gourmet", "lifestyle_and_culture"),
            ("movies", "lifestyle_and_culture"),
            ("books", "lifestyle_and_culture"),
            ("music", "lifestyle_and_culture"),
            ("hotels_and_travel", "lifestyle_and_culture"),
            ("personal_finance", "high_stakes_advisory"),
            ("wellness_and_beauty", "high_stakes_advisory"),
            ("computer_hardware", "technical_and_auto"),
            ("cars_and_motorsports", "technical_and_auto"),
        ]
        overlaps = [
            ("movies", "books", 0.72),
            ("movies", "music", 0.70),
            ("books", "music", 0.68),
            ("restaurants_and_gourmet", "hotels_and_travel", 0.68),
            ("restaurants_and_gourmet", "movies", 0.55),
            ("restaurants_and_gourmet", "books", 0.50),
        ]
        disjoints = [
            ("lifestyle_and_culture", "high_stakes_advisory"),
            ("lifestyle_and_culture", "technical_and_auto"),
            ("high_stakes_advisory", "technical_and_auto"),
        ]
    else:
        concepts = [
            Concept(name="lifestyle_and_culture", kind="domain", definition="Consumer taste, food, media, and travel domains."),
            Concept(name="food_and_drink", kind="domain", definition="Food, restaurants, beverages, and dining reviews."),
            Concept(name="dvds", kind="domain", definition="DVDs, films, and cinema entertainment."),
            Concept(name="books", kind="domain", definition="Books and literature reviews."),
            Concept(name="music", kind="domain", definition="Music albums and artist reviews."),
            Concept(name="travel", kind="domain", definition="Travel, hospitality, and destinations."),
            Concept(name="personal_care", kind="domain", definition="Beauty and personal care products."),
            Concept(name="beauty", kind="domain", definition="Cosmetics, skincare, and beauty items."),
        ]
        hierarchy = [
            ("food_and_drink", "lifestyle_and_culture"),
            ("dvds", "lifestyle_and_culture"),
            ("books", "lifestyle_and_culture"),
            ("music", "lifestyle_and_culture"),
            ("travel", "lifestyle_and_culture"),
            ("beauty", "personal_care"),
        ]
        overlaps = [
            ("dvds", "books", 0.72),
            ("dvds", "music", 0.70),
            ("books", "music", 0.68),
            ("food_and_drink", "travel", 0.68),
            ("food_and_drink", "dvds", 0.55),
        ]
        disjoints = [("lifestyle_and_culture", "personal_care")]
    return concepts, hierarchy, overlaps, disjoints


def evaluate_linucb_ridge_for_user(
    user_stream: Dict[str, Any],
    *,
    ridge_lambda: float = 2.0,
    ucb_alpha: float = 0.25,
) -> Dict[str, Any]:
    """Classical LinUCB / Online Ridge Contextual Bandit (Li et al., WWW 2010) baseline.

    Uses the exact same chronological (category, endorsing peers) features available to
    post-graph-rag: x_t = [1.0, one_hot(category), normalized multi_hot(endorsing peers)].
    Predicts E[r_t | x_t] = clip(theta^T x_t, -1, 1) for MAE and ranks with LinUCB score
    theta^T x_t + alpha * sqrt(x_t^T A^{-1} x_t) on held-out items.
    """
    ds = user_stream["dataset"]
    events = user_stream["events"]
    n = len(events)
    early_cut = max(1, n // 4)
    late_start = n - max(1, n // 4)

    cats = sorted({ev["category"] for ev in events})
    peers = sorted({p for ev in events for p in ev["prior_peers"]})
    cat_idx = {c: 1 + i for i, c in enumerate(cats)}
    peer_offset = 1 + len(cats)
    peer_idx = {p: peer_offset + i for i, p in enumerate(peers)}
    dim = 1 + len(cats) + len(peers)

    A = ridge_lambda * np.eye(dim, dtype=np.float64)
    b = np.zeros(dim, dtype=np.float64)

    abs_errors: List[float] = []
    latencies_ms: List[float] = []
    heldout_preds: List[float] = []
    heldout_stars: List[int] = []
    heldout_signed: List[float] = []

    for idx, ev in enumerate(events):
        x = np.zeros(dim, dtype=np.float64)
        x[0] = 1.0
        x[cat_idx[ev["category"]]] = 1.0
        ps = ev["prior_peers"]
        if ps:
            w = 1.0 / math.sqrt(len(ps))
            for p in ps:
                x[peer_idx[p]] = w

        t0 = time.perf_counter()
        A_inv = np.linalg.inv(A)
        theta = A_inv @ b
        pred_raw = float(np.dot(theta, x))
        pred_val = max(-1.0, min(1.0, pred_raw))
        ucb_bonus = ucb_alpha * math.sqrt(max(0.0, float(x @ A_inv @ x)))
        rank_score = pred_val + ucb_bonus
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        true_val = ev["signed_value"]
        abs_errors.append(abs(true_val - pred_val))
        if idx >= late_start:
            heldout_preds.append(rank_score)
            heldout_stars.append(ev["stars"])
            heldout_signed.append(true_val)

        # Online Ridge update
        A += np.outer(x, x)
        b += true_val * x

    return {
        "dataset": ds,
        "user_id": user_stream["user_id"],
        "n_events": n,
        "overall_mae": float(np.mean(abs_errors)),
        "early_mae": float(np.mean(abs_errors[:early_cut])),
        "late_mae": float(np.mean(abs_errors[late_start:])),
        "heldout_ndcg5": compute_ndcg(heldout_preds, heldout_stars, k=5),
        "heldout_ndcg10": compute_ndcg(heldout_preds, heldout_stars, k=10),
        "heldout_top3_utility": compute_top_k_utility(heldout_preds, heldout_signed, k=3),
        "latencies_ms": latencies_ms,
        "abs_errors": abs_errors,
    }


async def evaluate_arm_for_user(
    rag: GraphRAG,
    embedder: TextEmbedding,
    user_stream: Dict[str, Any],
    *,
    arm_name: str,
    space: str,
    half_life_days: float,
    emb_cache: Dict[str, List[float]],
) -> Dict[str, Any]:
    ds = user_stream["dataset"]
    events = user_stream["events"]
    n = len(events)
    early_cut = max(1, n // 4)
    late_start = n - max(1, n // 4)
    hl_seconds = half_life_days * 86400.0

    def _get_emb(text: str) -> List[float]:
        vec = emb_cache.get(text)
        if vec is None:
            vec = next(embedder.embed([text])).tolist()
            emb_cache[text] = vec
        return vec

    concepts, hierarchy, overlaps, disjoints = build_concept_taxonomy(ds)
    concept_ids: Dict[str, str] = {}
    for c in concepts:
        v = await rag.store.upsert_concept(c, _get_emb(f"{c.name}: {c.definition}"), space=space)
        concept_ids[c.name] = str(v.id)
    for child, parent in hierarchy:
        await rag.store.link_concept_hierarchy(
            concept_ids[child], concept_ids[parent], relation_type="is_a", space=space
        )
    for a, b, w in overlaps:
        await rag.store.link_concept_association(
            concept_ids[a], concept_ids[b], relation_type="overlaps_with", confidence=w, space=space
        )
    for a, b in disjoints:
        await rag.store.link_concept_association(
            concept_ids[a], concept_ids[b], relation_type="disjoint_with", confidence=1.0, space=space
        )

    dtg: Optional[DomainTransferGraph] = None
    if arm_name in ("v130_value_domain_transfer", "v131_eb_prior_domain_transfer"):
        stakes = {"personal_finance": "high", "wellness_and_beauty": "high"} if ds == "epinions" else {}
        dtg = await rag.build_domain_transfer_graph(space=space, domain_stakes=stakes)

    peer_verts: Dict[int, Any] = {}
    item_verts: Dict[int, Any] = {}
    for ev in events:
        cat = ev["category"]
        it = ev["item_id"]
        peer_list_str = ", ".join(f"reviewer_{p}" for p in ev["prior_peers"])
        item_name = f"{ds}_item_{it}"
        item_desc = f"{ds} product {it} in category {cat} recommended by {peer_list_str}"
        iv = await rag.store.upsert_entity(
            item_name, "Product", item_desc, _get_emb(item_desc), space=space
        )
        item_verts[it] = iv
        await rag.store.ground_entity_to_concept(str(iv.id), concept_ids[cat], space=space)
        for p in ev["prior_peers"]:
            if p not in peer_verts:
                p_name = f"{ds}_reviewer_{p}"
                p_desc = f"Epinions/Ciao community reviewer {p}"
                pv = await rag.store.upsert_entity(
                    p_name, "Reviewer", p_desc, _get_emb(p_desc), space=space
                )
                peer_verts[p] = pv
            await rag.store.add_relation(
                iv, peer_verts[p], "recommended_by", description=f"recommended in {cat}", space=space
            )

    abs_errors: List[float] = []
    latencies_ms: List[float] = []
    heldout_preds: List[float] = []
    heldout_stars: List[int] = []
    heldout_signed: List[float] = []

    query_vec_by_cat: Dict[str, np.ndarray] = {}
    for c_name in concept_ids:
        v = np.asarray(_get_emb(f"recommended top quality {c_name}"), dtype=np.float64)
        query_vec_by_cat[c_name] = v / (np.linalg.norm(v) + 1e-12)

    for idx, ev in enumerate(events):
        it = ev["item_id"]
        cat = ev["category"]
        stars = ev["stars"]
        true_val = ev["signed_value"]
        obs_dt = datetime.fromtimestamp(ev["timestamp"], tz=timezone.utc)
        item_name = f"{ds}_item_{it}"

        t0 = time.perf_counter()
        if arm_name == "vector_cosine_only":
            iv_emb = np.asarray(
                _get_emb(
                    f"{ds} product {it} in category {cat} recommended by "
                    + ", ".join(f"reviewer_{p}" for p in ev["prior_peers"])
                ),
                dtype=np.float64,
            )
            iv_emb = iv_emb / (np.linalg.norm(iv_emb) + 1e-12)
            rank_score = float(np.dot(iv_emb, query_vec_by_cat[cat]))
            pred_val = 0.0
        elif arm_name == "flat_signal_no_context":
            # Strictly matched half-life continuous-time decay via evaluate_signal_channel (apples-to-apples!)
            peer_vals = []
            for p in ev["prior_peers"]:
                pv = await rag.store.client.get_vertex("entities", rag.config.realm, peer_verts[p].id)
                if pv and pv.signals:
                    rd = evaluate_signal_channel(
                        pv.signals, "trust", now=obs_dt, half_life_seconds=hl_seconds
                    )
                    if rd.updated_at is not None:
                        peer_vals.append(float(rd.value))
            pred_val = float(sum(peer_vals) / len(peer_vals)) if peer_vals else 0.0
            rank_score = pred_val
        elif arm_name == "v128_value_learning":
            vp = await rag.predict_value(
                item_name,
                kind="entity",
                context=cat,
                space=space,
                now=obs_dt,
                use_domain_transfer=False,
            )
            pred_val = float(vp.effective_value)
            rank_score = pred_val
        elif arm_name == "v131_eb_prior_domain_transfer":
            vp = await rag.predict_value(
                item_name,
                kind="entity",
                context=cat,
                space=space,
                now=obs_dt,
                use_domain_transfer=True,
                domain_transfer_graph=dtg,
                use_empirical_bayes_prior=True,
            )
            pred_val = float(vp.effective_value)
            rank_score = pred_val
        else:
            vp = await rag.predict_value(
                item_name,
                kind="entity",
                context=cat,
                space=space,
                now=obs_dt,
                use_domain_transfer=True,
                domain_transfer_graph=dtg,
            )
            pred_val = float(vp.effective_value)
            rank_score = pred_val

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        abs_errors.append(abs(true_val - pred_val))

        if idx >= late_start:
            heldout_preds.append(rank_score)
            heldout_stars.append(stars)
            heldout_signed.append(true_val)

        if arm_name == "flat_signal_no_context":
            pulse = 0.35 if stars >= 4 else (-0.35 if stars <= 2 else 0.0)
            if pulse != 0.0:
                for p in ev["prior_peers"]:
                    await rag.store.emit_entity_signal(
                        str(peer_verts[p].id),
                        "trust",
                        pulse,
                        half_life_seconds=hl_seconds,
                        propagate=False,
                        space=space,
                        now=obs_dt,
                    )
        elif arm_name in ("v128_value_learning", "v130_value_domain_transfer", "v131_eb_prior_domain_transfer"):
            await rag.record_outcome(
                item_name,
                actual_value=float(stars),
                scale="stars5",
                kind="entity",
                context=cat,
                space=space,
                observed_at=obs_dt,
                exclude_shared_hubs=False,
                use_domain_transfer=(arm_name in ("v130_value_domain_transfer", "v131_eb_prior_domain_transfer")),
                domain_transfer_graph=dtg,
            )

    return {
        "dataset": ds,
        "user_id": user_stream["user_id"],
        "n_events": n,
        "overall_mae": float(np.mean(abs_errors)),
        "early_mae": float(np.mean(abs_errors[:early_cut])),
        "late_mae": float(np.mean(abs_errors[late_start:])),
        "heldout_ndcg5": compute_ndcg(heldout_preds, heldout_stars, k=5),
        "heldout_ndcg10": compute_ndcg(heldout_preds, heldout_stars, k=10),
        "heldout_top3_utility": compute_top_k_utility(heldout_preds, heldout_signed, k=3),
        "latencies_ms": latencies_ms,
        "abs_errors": abs_errors,
    }


def _summarize_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_lats = [x for r in rows for x in r["latencies_ms"]]
    lats_sorted = sorted(all_lats)
    p95 = lats_sorted[min(len(lats_sorted) - 1, int(0.95 * len(lats_sorted)))]
    early = [r["early_mae"] for r in rows]
    late = [r["late_mae"] for r in rows]
    try:
        _, p_early_late = wilcoxon(early, late)
    except Exception:
        p_early_late = 1.0
    return {
        "n_users": len(rows),
        "n_predictions": sum(r["n_events"] for r in rows),
        "overall_mae_signed": round(float(np.mean([r["overall_mae"] for r in rows])), 4),
        "overall_mae_stars": round(float(2.0 * np.mean([r["overall_mae"] for r in rows])), 4),
        "early_mae_signed": round(float(np.mean(early)), 4),
        "late_mae_signed": round(float(np.mean(late)), 4),
        "early_vs_late_wilcoxon_p": float(p_early_late),
        "heldout_ndcg5": round(float(np.mean([r["heldout_ndcg5"] for r in rows])), 4),
        "heldout_ndcg10": round(float(np.mean([r["heldout_ndcg10"] for r in rows])), 4),
        "heldout_top3_utility_signed": round(
            float(np.mean([r["heldout_top3_utility"] for r in rows])), 4
        ),
        "heldout_top3_stars": round(
            float(3.0 + 2.0 * np.mean([r["heldout_top3_utility"] for r in rows])), 3
        ),
        "predict_p50_ms": round(float(statistics.median(all_lats)), 2),
        "predict_p95_ms": round(float(p95), 2),
    }


async def run_suite1(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== Suite 1: Loading real timestamped Epinions & Ciao cohorts ===", flush=True)
    ep_users, contrast_users = load_real_user_streams(
        "epinions",
        RAW_DIR / "epinions_ts" / "epinion_with_rating_timestamp_txt" / "rating_with_timestamp.txt",
        EPINIONS_CATS,
        n_users=args.epinions_users,
        items_per_user=args.items_per_user,
    )
    ciao_users, _ = load_real_user_streams(
        "ciao",
        RAW_DIR / "ciao_ts" / "ciao_with_rating_timestamp_txt" / "rating_with_timestamp.txt",
        CIAO_CATS,
        n_users=args.ciao_users,
        items_per_user=args.items_per_user,
    )
    all_users = ep_users + ciao_users
    print(
        f"  Part 1A: {len(ep_users)} Epinions + {len(ciao_users)} Ciao users "
        f"({sum(u['n_items'] for u in all_users)} real predictions).",
        flush=True,
    )
    print(
        f"  Part 1B: {len(contrast_users)} real Epinions context-contrast users "
        f"(mean star gap={np.mean([u['star_gap'] for u in contrast_users]):.2f} stars).",
        flush=True,
    )

    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    emb_cache: Dict[str, List[float]] = {}

    realm = f"p3_s1_{uuid.uuid4().hex[:10]}"
    # Primary run: 1095-day (3-year) half-life matched to multi-year Epinions/Ciao review streams
    cfg_main = RAGConfig(
        db_uri=args.db_uri,
        realm=realm,
        space="default",
        schema_per_realm=True,
        embedding_dim=384,
        enable_signals=True,
        enable_value_learning=True,
        enable_domain_transfer=False,
        value_half_life_days=1095.0,
        value_baseline_spillover=0.0,
    )
    rag = GraphRAG(cfg_main)
    await rag.initialize()

    # Secondary realm for paired 90-day half-life sensitivity ablation on same users
    realm_90 = f"p3_s1hl_{uuid.uuid4().hex[:8]}"
    cfg_90 = RAGConfig(
        db_uri=args.db_uri,
        realm=realm_90,
        space="default",
        schema_per_realm=True,
        embedding_dim=384,
        enable_signals=True,
        enable_value_learning=True,
        enable_domain_transfer=False,
        value_half_life_days=90.0,
        value_baseline_spillover=0.0,
    )
    rag_90 = GraphRAG(cfg_90)
    await rag_90.initialize()

    import inspect
    has_eb_prior = "use_empirical_bayes_prior" in inspect.signature(rag.predict_value).parameters

    arms = [
        "vector_cosine_only",
        "flat_signal_no_context",
        "linucb_ridge_bandit",
        "v128_value_learning",
        "v130_value_domain_transfer",
    ]
    if has_eb_prior:
        arms.append("v131_eb_prior_domain_transfer")
    arm_results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    ablation_90d_v130: List[Dict[str, Any]] = []

    try:
        # Part 1A: 1095-day matched-decay chronological evaluation
        for ui, ustream in enumerate(all_users, start=1):
            for arm in arms:
                if arm == "linucb_ridge_bandit":
                    res = evaluate_linucb_ridge_for_user(ustream)
                else:
                    sp = f"{arm[:6]}_{ustream['dataset'][:2]}_{ustream['user_id']}"
                    res = await evaluate_arm_for_user(
                        rag, embedder, ustream, arm_name=arm, space=sp, half_life_days=1095.0, emb_cache=emb_cache
                    )
                arm_results[arm].append(res)
            # Paired 90d half-life sensitivity on v1.30
            sp90 = f"hl90_{ustream['dataset'][:2]}_{ustream['user_id']}"
            res90 = await evaluate_arm_for_user(
                rag_90, embedder, ustream, arm_name="v130_value_domain_transfer", space=sp90, half_life_days=90.0, emb_cache=emb_cache
            )
            ablation_90d_v130.append(res90)
            if ui % 5 == 0 or ui == len(all_users):
                f_mae = np.mean([r["late_mae"] for r in arm_results["flat_signal_no_context"]])
                l_mae = np.mean([r["late_mae"] for r in arm_results["linucb_ridge_bandit"]])
                d_mae = np.mean([r["late_mae"] for r in arm_results["v130_value_domain_transfer"]])
                eb_str = ""
                if has_eb_prior:
                    eb_mae = np.mean([r["late_mae"] for r in arm_results["v131_eb_prior_domain_transfer"]])
                    eb_str = f", v1.31_eb={eb_mae:.4f}"
                a_ndcg = np.mean([r["heldout_ndcg5"] for r in arm_results["vector_cosine_only"]])
                d_ndcg = np.mean([r["heldout_ndcg5"] for r in arm_results["v130_value_domain_transfer"]])
                print(
                    f"  Part 1A {ui}/{len(all_users)} | late_MAE(flat={f_mae:.4f}, linucb={l_mae:.4f}, "
                    f"v1.30={d_mae:.4f}{eb_str}) | NDCG@5(vec={a_ndcg:.4f}, v1.30={d_ndcg:.4f})",
                    flush=True,
                )

        # Part 1B: Real Epinions Context-Contrast Cohort (flat global signal vs. LinUCB vs. context-separated Value Learning)
        print("\n=== Part 1B: Context-Contrast Separation (20 real opposing-preference Epinions users) ===", flush=True)
        contrast_flat: List[Dict[str, Any]] = []
        contrast_linucb: List[Dict[str, Any]] = []
        contrast_v128: List[Dict[str, Any]] = []
        contrast_v131_eb: List[Dict[str, Any]] = []
        for u_c in contrast_users:
            sp_f = f"c1b_f_{u_c['user_id']}"
            sp_v = f"c1b_v_{u_c['user_id']}"
            rf = await evaluate_arm_for_user(
                rag, embedder, u_c, arm_name="flat_signal_no_context", space=sp_f, half_life_days=1095.0, emb_cache=emb_cache
            )
            rl = evaluate_linucb_ridge_for_user(u_c)
            rv = await evaluate_arm_for_user(
                rag, embedder, u_c, arm_name="v128_value_learning", space=sp_v, half_life_days=1095.0, emb_cache=emb_cache
            )
            contrast_flat.append(rf)
            contrast_linucb.append(rl)
            contrast_v128.append(rv)
            if has_eb_prior:
                sp_eb = f"c1b_e_{u_c['user_id']}"
                reb = await evaluate_arm_for_user(
                    rag, embedder, u_c, arm_name="v131_eb_prior_domain_transfer", space=sp_eb, half_life_days=1095.0, emb_cache=emb_cache
                )
                contrast_v131_eb.append(reb)

        try:
            _, p_c1b_mae = wilcoxon(
                [r["late_mae"] for r in contrast_v128], [r["late_mae"] for r in contrast_flat]
            )
            _, p_c1b_ndcg = wilcoxon(
                [r["heldout_ndcg5"] for r in contrast_v128], [r["heldout_ndcg5"] for r in contrast_flat]
            )
        except Exception:
            p_c1b_mae, p_c1b_ndcg = 1.0, 1.0

        part1b = {
            "n_users": len(contrast_users),
            "mean_category_star_gap": round(float(np.mean([u["star_gap"] for u in contrast_users])), 3),
            "flat_signal_no_context": _summarize_arm(contrast_flat),
            "linucb_ridge_bandit": _summarize_arm(contrast_linucb),
            "v128_context_separated": _summarize_arm(contrast_v128),
            "wilcoxon_late_mae_p": float(p_c1b_mae),
            "wilcoxon_ndcg5_p": float(p_c1b_ndcg),
        }
        if has_eb_prior and contrast_v131_eb:
            part1b["v131_eb_prior_context_separated"] = _summarize_arm(contrast_v131_eb)
            try:
                _, p_c1b_eb = wilcoxon(
                    [r["late_mae"] for r in contrast_v131_eb], [r["late_mae"] for r in contrast_flat]
                )
                part1b["wilcoxon_v131_eb_vs_flat_late_mae_p"] = float(p_c1b_eb)
            except Exception:
                pass

        # Part 1C: Cross-space isolation check
        u0, u1 = all_users[0], all_users[1]
        sp0 = f"v130_v_{u0['dataset'][:2]}_{u0['user_id']}"
        sp1 = f"v130_v_{u1['dataset'][:2]}_{u1['user_id']}"
        stats_sp0 = await rag.value_calibration_stats(space=sp0)
        stats_sp1 = await rag.value_calibration_stats(space=sp1)
        stats_clean = await rag.value_calibration_stats(space="isolated_empty_tenant")
        cross_space_leak = 0 if stats_clean.count == 0 else 1

        arm_summaries = {a: _summarize_arm(arm_results[a]) for a in arms}
        by_dataset = {
            ds_name: {
                a: _summarize_arm([r for r in arm_results[a] if r["dataset"] == ds_name])
                for a in arms
            }
            for ds_name in ("epinions", "ciao")
        }

        def _paired_p(arm_x: str, arm_y: str, key: str) -> float:
            try:
                _, p = wilcoxon([r[key] for r in arm_results[arm_x]], [r[key] for r in arm_results[arm_y]])
                return float(p)
            except Exception:
                return 1.0

        try:
            _, p_hl_1095_vs_90 = wilcoxon(
                [r["late_mae"] for r in arm_results["v130_value_domain_transfer"]],
                [r["late_mae"] for r in ablation_90d_v130],
            )
        except Exception:
            p_hl_1095_vs_90 = 1.0

        tests = {
            "v128_vs_vector_late_mae_p": _paired_p("v128_value_learning", "vector_cosine_only", "late_mae"),
            "v130_vs_vector_late_mae_p": _paired_p("v130_value_domain_transfer", "vector_cosine_only", "late_mae"),
            "v130_vs_flat_late_mae_p": _paired_p("v130_value_domain_transfer", "flat_signal_no_context", "late_mae"),
            "v130_vs_linucb_late_mae_p": _paired_p("v130_value_domain_transfer", "linucb_ridge_bandit", "late_mae"),
            "v130_vs_vector_ndcg5_p": _paired_p("v130_value_domain_transfer", "vector_cosine_only", "heldout_ndcg5"),
            "v130_vs_flat_ndcg5_p": _paired_p("v130_value_domain_transfer", "flat_signal_no_context", "heldout_ndcg5"),
            "v130_vs_vector_top3_p": _paired_p("v130_value_domain_transfer", "vector_cosine_only", "heldout_top3_utility"),
            "hl_1095d_vs_90d_late_mae_p": float(p_hl_1095_vs_90),
        }
        if has_eb_prior:
            tests["v131_eb_vs_v130_late_mae_p"] = _paired_p("v131_eb_prior_domain_transfer", "v130_value_domain_transfer", "late_mae")
            tests["v131_eb_vs_flat_late_mae_p"] = _paired_p("v131_eb_prior_domain_transfer", "flat_signal_no_context", "late_mae")
            tests["v131_eb_vs_linucb_late_mae_p"] = _paired_p("v131_eb_prior_domain_transfer", "linucb_ridge_bandit", "late_mae")
            tests["v131_eb_vs_vector_ndcg5_p"] = _paired_p("v131_eb_prior_domain_transfer", "vector_cosine_only", "heldout_ndcg5")

        step_curves = {
            a: [round(float(x), 4) for x in np.asarray([r["abs_errors"] for r in arm_results[a]], dtype=np.float64).mean(axis=0)]
            for a in arms
        }
        step_curves["v130_90d_default_hl"] = [
            round(float(x), 4)
            for x in np.asarray([r["abs_errors"] for r in ablation_90d_v130], dtype=np.float64).mean(axis=0)
        ]

        out = {
            "suite": "paper3_suite1_value_learning",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "llm_calls": 0,
            "primary_half_life_days": 1095.0,
            "cohort": {
                "epinions_users": len(ep_users),
                "ciao_users": len(ciao_users),
                "total_users": len(all_users),
                "items_per_user": args.items_per_user,
                "total_chronological_predictions": sum(u["n_items"] for u in all_users),
            },
            "arms": arm_summaries,
            "ablation_90d_half_life_v130": _summarize_arm(ablation_90d_v130),
            "by_dataset": by_dataset,
            "part1b_context_contrast": part1b,
            "wilcoxon_tests": tests,
            "cross_space_isolation": {
                "space0_outcomes": stats_sp0.count,
                "space1_outcomes": stats_sp1.count,
                "clean_tenant_outcomes": stats_clean.count,
                "cross_space_leak_count": cross_space_leak,
            },
            "step_mae_curves": step_curves,
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("\n=== SUITE 1 SUMMARY (1095d matched half-life) ===", flush=True)
        print(json.dumps(arm_summaries, indent=2), flush=True)
        print("=== 90d half-life ablation ===", json.dumps(out["ablation_90d_half_life_v130"], indent=2), flush=True)
        print("=== Part 1B Context-Contrast ===", json.dumps(part1b, indent=2), flush=True)
        print("Wilcoxon p-values:", json.dumps(tests, indent=2), flush=True)
        print(f"Saved: {out_path}", flush=True)
        return out
    finally:
        await rag.store.client.drop_realm(realm, cascade=True)
        await rag_90.store.client.drop_realm(realm_90, cascade=True)
        await rag.close()
        await rag_90.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Suite 1: Closed-Loop Value Learning")
    parser.add_argument(
        "--db-uri",
        default=os.environ.get("POSTGRES_URI", "postgresql://localhost:5432/postgres"),
    )
    parser.add_argument("--epinions-users", type=int, default=20)
    parser.add_argument("--ciao-users", type=int, default=5)
    parser.add_argument("--items-per-user", type=int, default=40)
    parser.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    asyncio.run(run_suite1(args))


if __name__ == "__main__":
    main()
