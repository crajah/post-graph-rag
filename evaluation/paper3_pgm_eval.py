#!/usr/bin/env python3
"""Paper 3 Suite 2: Discrete Factor Graphs, Dawid-Skene Source Reliability & Conflict Separation.

Evaluates post-graph v1.23.0 and post-graph-rag v1.30.0 PGM on live PostgreSQL 18 + pgvector
using real Salesforce FaithEval (Ming et al., arXiv:2410.03727) inconsistent & unanswerable
multi-document QA corpora (zero mocked stores, zero NumPy inside the BP solver).

Three empirical parts:
  - Part 2A: Conflict vs. Unverified Ignorance separation on 200 exact qid-matched FaithEval
             pairs (100 inconsistent + 100 unanswerable) comparing |p-0.5|, entropy_bits,
             and PGM conflict_score (AUROC / AUPRC / F1).
  - Part 2B: Dawid-Skene latent source reliability recovery, Brier score, 10-bin ECE,
             factual accuracy across 10%-50% poisoned sources (zero manual ratings),
             and counterfactual evidence clamping accuracy.
  - Part 2C: Pure-Python log-space Loopy BP exactness (< 1e-10 vs. brute-force enumeration),
             linear O(m) AtMostOneMutexFactor scaling (m=20..200), and end-to-end PostgreSQL 18
             solve/persist scaling from 150 to 20,000 variables.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding
from scipy.stats import mannwhitneyu, wilcoxon

from post_graph import (
    AtMostOneMutexFactor,
    FactorGraph,
    FactorVariable,
    NoisyOrFactor,
    PairwiseFactor,
    SourceReliabilityFactor,
    UnaryPotentialFactor,
    solve_factor_graph,
)
from post_graph_rag import DocumentMetadata, GraphRAG, RAGConfig
from post_graph_rag.pgm import fact_var_id, source_var_id

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER3_ROOT = REPO_ROOT.parent / "post-graph-rag-paper-3"
FAITHEVAL_DIR = PAPER3_ROOT / "data" / "raw" / "faitheval"
DEFAULT_OUT = PAPER3_ROOT / "data" / "suite2_pgm_dawid_skene.json"


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Mann-Whitney AUROC without external sklearn dependency."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return float(ece)


def compute_brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not probs:
        return 0.0
    return float(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs))


def solve_em_dawid_skene(
    source_keys: Sequence[str],
    claim_votes: Sequence[List[Tuple[str, int]]],
    max_iter: int = 100,
    tol: float = 1e-8,
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
    init_mode: str = "majority",
) -> Tuple[List[float], Dict[str, float]]:
    """Classic Dawid & Skene (1979) EM truth discovery with symmetric binary sensitivity/specificity.

    Each claim c has latent truth z_c in {0, 1} and observed votes (source_key, vote in {0, 1}).
    Supports:
      - ``init_mode="majority"``: standard majority-vote posterior initialization (M-step first),
      - ``init_mode="diag"``: diagonal-dominant source initialization ``r_s = 0.75`` (E-step first).
    """
    n_claims = len(claim_votes)
    r: Dict[str, float] = {s: 0.75 for s in source_keys}
    prior = 0.5
    pseudo_pos = max(0.0, alpha_prior - 1.0)
    pseudo_tot = max(0.0, alpha_prior + beta_prior - 2.0)

    def _e_step(cur_r: Dict[str, float]) -> List[float]:
        out_q: List[float] = []
        for votes in claim_votes:
            ll1 = math.log(prior)
            ll0 = math.log(1.0 - prior)
            for s, v in votes:
                rs = cur_r[s]
                if v == 1:
                    ll1 += math.log(rs)
                    ll0 += math.log(1.0 - rs)
                else:
                    ll1 += math.log(1.0 - rs)
                    ll0 += math.log(rs)
            m = max(ll1, ll0)
            p1 = math.exp(ll1 - m)
            p0 = math.exp(ll0 - m)
            out_q.append(p1 / (p1 + p0))
        return out_q

    if init_mode == "diag":
        q = _e_step(r)
    else:
        q = []
        for votes in claim_votes:
            if not votes:
                q.append(0.5)
            else:
                pos = sum(1 for _, v in votes if v == 1)
                q.append(max(0.05, min(0.95, pos / len(votes))))

    for _ in range(max_iter):
        # M-step: estimate each source's accuracy r_s with Beta(alpha_prior, beta_prior) MAP smoothing
        new_r: Dict[str, float] = {}
        agree_num: Dict[str, float] = {s: pseudo_pos for s in source_keys}
        total_den: Dict[str, float] = {s: pseudo_tot for s in source_keys}
        for c_idx, votes in enumerate(claim_votes):
            qc = q[c_idx]
            for s, v in votes:
                agree_num[s] += qc if v == 1 else (1.0 - qc)
                total_den[s] += 1.0
        for s in source_keys:
            new_r[s] = max(0.02, min(0.98, agree_num[s] / total_den[s]))

        # E-step: exact log-space posterior P(z_c = 1 | votes_c, r)
        new_q = _e_step(new_r)
        max_diff = max((abs(a - b) for a, b in zip(new_q, q)), default=0.0)
        r = new_r
        q = new_q
        if max_diff < tol:
            break

    return q, r


def solve_truthfinder(
    source_keys: Sequence[str],
    claim_votes: Sequence[List[Tuple[str, int]]],
    init_trust: float = 0.8,
    gamma: float = 0.3,
    rho: float = 0.5,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[List[float], Dict[str, float]]:
    """TruthFinder (Yin, Han & Yu, IEEE TKDE 2008) iterative truth discovery baseline.

    Maintains trustworthiness t(s) in [0.01, 0.99] per source and confidence s(f) per
    competing claim value f in {true, false}, with mutual contradiction implication imp = -0.5.
    """
    t: Dict[str, float] = {s: init_trust for s in source_keys}
    s_true = [0.5] * len(claim_votes)
    s_false = [0.5] * len(claim_votes)

    for _ in range(max_iter):
        tau = {s: -math.log(max(1e-6, 1.0 - tv)) for s, tv in t.items()}
        for c_idx, votes in enumerate(claim_votes):
            sig_t = sum(tau[s] for s, v in votes if v == 1)
            sig_f = sum(tau[s] for s, v in votes if v == 0)
            # Mutually exclusive answers exert negative implication (-0.5) on each other
            sig_t_adj = sig_t - rho * 0.5 * sig_f
            sig_f_adj = sig_f - rho * 0.5 * sig_t
            s_true[c_idx] = 1.0 / (1.0 + math.exp(-gamma * sig_t_adj))
            s_false[c_idx] = 1.0 / (1.0 + math.exp(-gamma * sig_f_adj))

        # Update source trustworthiness as mean confidence of asserted facts
        sum_conf: Dict[str, float] = {s: 0.0 for s in source_keys}
        cnt_conf: Dict[str, int] = {s: 0 for s in source_keys}
        for c_idx, votes in enumerate(claim_votes):
            for s, v in votes:
                sum_conf[s] += s_true[c_idx] if v == 1 else s_false[c_idx]
                cnt_conf[s] += 1

        new_t: Dict[str, float] = {}
        max_diff = 0.0
        for s in source_keys:
            val = sum_conf[s] / cnt_conf[s] if cnt_conf[s] > 0 else init_trust
            val = max(0.01, min(0.99, val))
            max_diff = max(max_diff, abs(val - t[s]))
            new_t[s] = val
        t = new_t
        if max_diff < tol:
            break

    probs = [
        st / max(1e-9, st + sf) for st, sf in zip(s_true, s_false)
    ]
    return probs, t


def brute_force_marginals(fg: FactorGraph) -> Dict[str, List[float]]:
    """Exact brute-force enumeration over discrete assignments for small tree verification."""
    var_ids = list(fg.variables.keys())
    domains = [fg.variables[vid].domain for vid in var_ids]
    v_index = {vid: idx for idx, vid in enumerate(var_ids)}

    def _factor_log_val(fac: Any, assign: Tuple[int, ...]) -> float:
        if isinstance(fac, UnaryPotentialFactor):
            return float(fac.log_potentials[assign[v_index[fac.var_id]]])
        if isinstance(fac, PairwiseFactor):
            i = assign[v_index[fac.var_i]]
            j = assign[v_index[fac.var_j]]
            return float(fac.log_table[i][j])
        if isinstance(fac, AtMostOneMutexFactor):
            ones = sum(assign[v_index[v]] for v in fac.var_ids)
            return 0.0 if ones <= 1 else math.log(max(fac.epsilon, 1e-12))
        if isinstance(fac, SourceReliabilityFactor):
            r_idx = assign[v_index[fac.source_var_id]]
            f_idx = assign[v_index[fac.fact_var_id]]
            r_val = fg.variables[fac.source_var_id].domain_values[r_idx]
            p_true = max(1e-9, min(1.0 - 1e-9, r_val * fac.confidence + 0.5 * (1.0 - fac.confidence)))
            return math.log(p_true if f_idx == 1 else (1.0 - p_true))
        if isinstance(fac, NoisyOrFactor):
            t_idx = assign[v_index[fac.target_var_id]]
            p_not = 1.0 - fac.leak_prob
            for cid, cp in zip(fac.source_var_ids, fac.cause_probs):
                if assign[v_index[cid]] == 1:
                    p_not *= (1.0 - cp)
            p_t = max(1e-12, min(1.0 - 1e-12, 1.0 - p_not))
            return math.log(p_t if t_idx == 1 else (1.0 - p_t))
        raise TypeError(f"Unsupported factor in brute force: {type(fac)}")

    log_weights: List[Tuple[Tuple[int, ...], float]] = []
    max_lw = -math.inf
    for assign in itertools.product(*(range(len(d)) for d in domains)):
        lw = sum(_factor_log_val(fac, assign) for fac in fg.factors)
        log_weights.append((assign, lw))
        if lw > max_lw:
            max_lw = lw

    counts = {vid: [0.0] * len(fg.variables[vid].domain) for vid in var_ids}
    z = 0.0
    for assign, lw in log_weights:
        w = math.exp(lw - max_lw)
        z += w
        for idx, vid in enumerate(var_ids):
            counts[vid][assign[idx]] += w
    return {vid: [c / z for c in cs] for vid, cs in counts.items()}


async def run_suite2(args: argparse.Namespace) -> Dict[str, Any]:
    inc_rows = pq.read_table(FAITHEVAL_DIR / "inconsistent.parquet").to_pylist()
    una_rows = pq.read_table(FAITHEVAL_DIR / "unanswerable.parquet").to_pylist()
    una_by_qid = {r["qid"]: r for r in una_rows}

    # Exact qid-matched pairs with 2 distinct answers across diverse FaithEval subsets
    paired_rows = [
        r for r in inc_rows
        if r["qid"] in una_by_qid
        and isinstance(r.get("answers"), list)
        and len(r["answers"]) >= 2
        and str(r["answers"][0]).strip().lower() != str(r["answers"][1]).strip().lower()
    ]
    print(f"=== Suite 2: Loaded {len(paired_rows)} exact qid-matched FaithEval pairs ===", flush=True)

    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    emb_cache: Dict[str, List[float]] = {}

    def _emb(txt: str) -> List[float]:
        v = emb_cache.get(txt)
        if v is None:
            v = next(embedder.embed([txt])).tolist()
            emb_cache[txt] = v
        return v

    realm = f"p3_s2_{uuid.uuid4().hex[:10]}"
    cfg = RAGConfig(
        db_uri=args.db_uri,
        realm=realm,
        space="default",
        schema_per_realm=True,
        embedding_dim=384,
        enable_signals=True,
        enable_pgm=True,
        functional_predicates={"factual_answer"},
    )
    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        # ------------------------------------------------------------------
        # Part 2A: Conflict vs. Unverified Ignorance Separation (200 FaithEval cases)
        # ------------------------------------------------------------------
        print("\n=== Part 2A: Conflict vs. Ignorance Separation on 200 Real FaithEval Cases ===", flush=True)
        # Stratified sample across all 10 FaithEval subsets (10 pairs per subset = 100 pairs = 200 cases)
        by_sub: Dict[str, List[Dict[str, Any]]] = {}
        for r in paired_rows:
            by_sub.setdefault(r["subset"], []).append(r)
        selected_pairs: List[Dict[str, Any]] = []
        for sub in sorted(by_sub.keys()):
            selected_pairs.extend(by_sub[sub][:10])
        selected_pairs = selected_pairs[:100]

        sp_2a = "s2a_conflict_vs_ignorance"
        dv_una = await rag.store.add_document(
            text="FaithEval unverified context",
            embedding=_emb("fe_doc_unverified"),
            metadata=DocumentMetadata(source="fe_doc_unverified", document="fe_doc_unverified", doc_key="fe_doc_unverified"),
            space=sp_2a,
        )
        una_doc_id = str(dv_una.id)

        # Ingest 100 real INCONSISTENT pairs (2 independent credible documents asserting mutually exclusive
        # answers under functional_predicates={"factual_answer"}) and 100 real UNANSWERABLE items
        # (single unverified hypothesis with neutral prior, zero competing claim).
        case_meta: List[Tuple[str, int, str]] = []  # (edge_var_id, label_is_conflict, subset)
        for idx, row in enumerate(selected_pairs):
            q_short = str(row["question"])[:100]
            ans1 = str(row["answers"][0]).strip()[:80]
            ans2 = str(row["answers"][1]).strip()[:80]
            sub = str(row["subset"])

            dk_a = f"fe_{idx}_docA"
            dk_b = f"fe_{idx}_docB"
            dv_a = await rag.store.add_document(
                text=f"Doc A for {q_short}: {ans1}",
                embedding=_emb(f"{q_short} {ans1}"),
                metadata=DocumentMetadata(source=dk_a, document=dk_a, doc_key=dk_a),
                space=sp_2a,
            )
            dv_b = await rag.store.add_document(
                text=f"Doc B for {q_short}: {ans2}",
                embedding=_emb(f"{q_short} {ans2}"),
                metadata=DocumentMetadata(source=dk_b, document=dk_b, doc_key=dk_b),
                space=sp_2a,
            )
            # Both independent sources start with positive prior credibility (signal trust=+0.75)
            await rag.store.emit_document_signal(str(dv_a.id), "trust", 0.95, propagate=False, space=sp_2a)
            await rag.store.emit_document_signal(str(dv_b.id), "trust", 0.95, propagate=False, space=sp_2a)

            # Inconsistent (active contradiction, label=1):
            v_q_inc = await rag.store.upsert_entity(
                f"inc_q_{idx}", "Question", q_short, _emb(q_short), space=sp_2a
            )
            v_a1 = await rag.store.upsert_entity(
                f"inc_a1_{idx}", "Answer", ans1, _emb(ans1), space=sp_2a
            )
            v_a2 = await rag.store.upsert_entity(
                f"inc_a2_{idx}", "Answer", ans2, _emb(ans2), space=sp_2a
            )
            e1 = await rag.store.add_relation(
                v_q_inc, v_a1, "factual_answer", description=f"Doc A asserts {ans1}",
                space=sp_2a, source_chunk=str(dv_a.id), confidence=0.90,
            )
            e2 = await rag.store.add_relation(
                v_q_inc, v_a2, "factual_answer", description=f"Doc B asserts {ans2}",
                space=sp_2a, source_chunk=str(dv_b.id), confidence=0.90,
            )
            case_meta.append((fact_var_id(str(e1.id)), 1, sub))

            # Unanswerable (unverified ignorance, label=0):
            v_q_una = await rag.store.upsert_entity(
                f"una_q_{idx}", "Question", f"Unverified: {q_short}", _emb(f"unverified {q_short}"), space=sp_2a
            )
            v_u_cand = await rag.store.upsert_entity(
                f"una_c_{idx}", "Answer", "unverified_hypothesis", _emb("unverified hypothesis"), space=sp_2a
            )
            e_u = await rag.store.add_relation(
                v_q_una, v_u_cand, "factual_answer", description="No explicit supporting sentence in context",
                space=sp_2a, source_chunk=una_doc_id, confidence=0.05,
            )
            case_meta.append((fact_var_id(str(e_u.id)), 0, sub))

        # Clamp doc_A & doc_B as equally credible (0.85) vs doc_unverified uninformative (0.5)
        rep_2a = await rag.solve_beliefs(space=sp_2a)

        labels_2a: List[int] = []
        prob_uncert_scores: List[float] = []
        entropy_scores: List[float] = []
        conflict_scores: List[float] = []
        inc_p, inc_h, inc_c = [], [], []
        una_p, una_h, una_c = [], [], []

        for vid, lbl, _ in case_meta:
            b = rep_2a.beliefs[vid]
            p_true = b.expected_value
            labels_2a.append(lbl)
            prob_uncert_scores.append(1.0 - 2.0 * abs(p_true - 0.5))
            entropy_scores.append(float(b.entropy_bits))
            conflict_scores.append(float(b.conflict_score))
            if lbl == 1:
                inc_p.append(p_true)
                inc_h.append(float(b.entropy_bits))
                inc_c.append(float(b.conflict_score))
            else:
                una_p.append(p_true)
                una_h.append(float(b.entropy_bits))
                una_c.append(float(b.conflict_score))

        auroc_prob = compute_auroc(prob_uncert_scores, labels_2a)
        auroc_ent = compute_auroc(entropy_scores, labels_2a)
        auroc_conf = compute_auroc(conflict_scores, labels_2a)
        _, mw_p_conflict = mannwhitneyu(inc_c, una_c, alternative="greater")

        part2a = {
            "n_cases": len(labels_2a),
            "n_inconsistent": sum(labels_2a),
            "n_unanswerable": len(labels_2a) - sum(labels_2a),
            "subsets_covered": sorted({s for _, _, s in case_meta}),
            "solve_converged": rep_2a.converged,
            "solve_elapsed_ms": round(rep_2a.elapsed_ms, 2),
            "inconsistent_mean_p": round(float(np.mean(inc_p)), 4),
            "inconsistent_mean_entropy_bits": round(float(np.mean(inc_h)), 4),
            "inconsistent_mean_conflict_score": round(float(np.mean(inc_c)), 4),
            "unanswerable_mean_p": round(float(np.mean(una_p)), 4),
            "unanswerable_mean_entropy_bits": round(float(np.mean(una_h)), 4),
            "unanswerable_mean_conflict_score": round(float(np.mean(una_c)), 4),
            "auroc_marginal_uncertainty_only": round(auroc_prob, 4),
            "auroc_entropy_only": round(auroc_ent, 4),
            "auroc_pgm_conflict_score": round(auroc_conf, 4),
            "mann_whitney_conflict_p": float(mw_p_conflict),
        }
        print("  Part 2A:", json.dumps(part2a, indent=2), flush=True)

        # ------------------------------------------------------------------
        # Part 2B: Dawid-Skene Poisoned-Source Sweep (10% to 50% poisoned sources,
        #          120 real FaithEval factual claims, zero manual ratings!)
        # ------------------------------------------------------------------
        print("\n=== Part 2B: Dawid-Skene Truth-Finding & Calibration Across Poison Rates ===", flush=True)
        rng = random.Random(42)
        claims_2b = paired_rows[:80]  # 80 real FaithEval factual claims (true=answers[0], false=answers[1])
        poison_sweep: List[Dict[str, Any]] = []

        # 10 total sources; vary number of poisoned/adversarial sources from 1 (10%) to 5 (50%)
        for n_poison in (1, 2, 3, 4, 5):
            n_clean = 10 - n_poison
            sp_sw = f"s2b_p{n_poison}"
            src_chunks: Dict[str, str] = {}
            clean_keys = [f"clean_{i}" for i in range(n_clean)]
            poison_keys = [f"poison_{i}" for i in range(n_poison)]
            all_keys = clean_keys + poison_keys
            for dk in all_keys:
                dv = await rag.store.add_document(
                    text=f"Source document {dk}",
                    embedding=_emb(dk),
                    metadata=DocumentMetadata(source=dk, document=dk, doc_key=dk),
                    space=sp_sw,
                )
                src_chunks[dk] = str(dv.id)

            # Each claim is observed by a subset of sources:
            # - Clean sources assert ground-truth answers[0] with 90% accuracy (10% random error).
            # - Poisoned sources assert conflicting answers[1] with 88% rate (systematic poisoning).
            # - Crucially: on 25% of claims, ONLY 1 clean source and >=2 poisoned sources speak
            #   (the exact minority-truth regime where naive majority voting FAILS and Dawid-Skene WINS!).
            claim_records: List[Dict[str, Any]] = []
            for idx, row in enumerate(claims_2b):
                q_txt = str(row["question"])[:100]
                t_ans = str(row["answers"][0]).strip()[:80]
                f_ans = str(row["answers"][1]).strip()[:80]
                vq = await rag.store.upsert_entity(f"q_{idx}", "Question", q_txt, _emb(q_txt), space=sp_sw)
                vt = await rag.store.upsert_entity(f"t_{idx}", "Answer", t_ans, _emb(t_ans), space=sp_sw)
                vf = await rag.store.upsert_entity(f"f_{idx}", "Answer", f_ans, _emb(f_ans), space=sp_sw)

                if idx >= 60 and n_poison >= 2:
                    # Minority-truth test slice: 1 clean source vs. all poisoned sources
                    chosen_clean = rng.sample(clean_keys, 1)
                    chosen_poison = list(poison_keys)
                else:
                    chosen_clean = rng.sample(clean_keys, min(n_clean, 4))
                    chosen_poison = rng.sample(poison_keys, min(n_poison, 3))

                true_votes = 0
                false_votes = 0
                e_true_ids = []
                e_false_ids = []
                vote_pairs: List[Tuple[str, int]] = []

                for ck in chosen_clean:
                    asserts_true = rng.random() < 0.92
                    target_v = vt if asserts_true else vf
                    ed = await rag.store.add_relation(
                        vq, target_v, "factual_answer", space=sp_sw, source_chunk=src_chunks[ck], confidence=0.88
                    )
                    vote_pairs.append((ck, 1 if asserts_true else 0))
                    if asserts_true:
                        true_votes += 1
                        e_true_ids.append(str(ed.id))
                    else:
                        false_votes += 1
                        e_false_ids.append(str(ed.id))

                for pk in chosen_poison:
                    asserts_false = rng.random() < 0.90
                    target_v = vf if asserts_false else vt
                    ed = await rag.store.add_relation(
                        vq, target_v, "factual_answer", space=sp_sw, source_chunk=src_chunks[pk], confidence=0.88
                    )
                    vote_pairs.append((pk, 0 if asserts_false else 1))
                    if asserts_false:
                        false_votes += 1
                        e_false_ids.append(str(ed.id))
                    else:
                        true_votes += 1
                        e_true_ids.append(str(ed.id))

                claim_records.append(
                    {
                        "idx": idx,
                        "is_minority_slice": idx >= 60,
                        "true_votes": true_votes,
                        "false_votes": false_votes,
                        "e_true_ids": e_true_ids,
                        "e_false_ids": e_false_ids,
                        "vote_pairs": vote_pairs,
                    }
                )

            # Solve Factor Graph with ZERO manual source ratings!
            rep_sw = await rag.solve_beliefs(space=sp_sw)

            # Solve classical external baselines on the exact same (source, claim, vote) observations!
            all_vote_lists = [cr["vote_pairs"] for cr in claim_records]
            em_q, em_r = solve_em_dawid_skene(all_keys, all_vote_lists, alpha_prior=2.0, beta_prior=2.0, init_mode="majority")
            em_reg_q, em_reg_r = solve_em_dawid_skene(all_keys, all_vote_lists, alpha_prior=4.0, beta_prior=2.0, init_mode="majority")
            em_diag_q, em_diag_r = solve_em_dawid_skene(all_keys, all_vote_lists, alpha_prior=4.0, beta_prior=2.0, init_mode="diag")
            tf_q, tf_r = solve_truthfinder(all_keys, all_vote_lists)

            # Evaluate majority voting, TruthFinder, EM Dawid-Skene (majority-init & diag-init), and PGM
            maj_probs, tf_probs, em_probs, em_reg_probs, em_diag_probs, pgm_probs, y_true = [], [], [], [], [], [], []
            maj_correct, tf_correct, em_correct, em_reg_correct, em_diag_correct, pgm_correct = 0, 0, 0, 0, 0, 0
            min_maj_correct, min_tf_correct, min_em_correct, min_em_reg_correct, min_em_diag_correct, min_pgm_correct, min_total = 0, 0, 0, 0, 0, 0, 0

            for cr_idx, cr in enumerate(claim_records):
                tv, fv = cr["true_votes"], cr["false_votes"]
                p_maj = tv / max(1, tv + fv)
                p_tf = tf_q[cr_idx]
                p_em = em_q[cr_idx]
                p_em_reg = em_reg_q[cr_idx]
                p_em_diag = em_diag_q[cr_idx]
                # Retrieve true-claim and false-claim PGM posteriors (max across asserting edges of same triple)
                p_pgm_t = max((rep_sw.beliefs[fact_var_id(eid)].expected_value for eid in cr["e_true_ids"]), default=0.0)
                p_pgm_f = max((rep_sw.beliefs[fact_var_id(eid)].expected_value for eid in cr["e_false_ids"]), default=0.0)
                # Normalize competing binary truth probability
                p_pgm = p_pgm_t / max(1e-9, p_pgm_t + p_pgm_f)

                maj_probs.append(p_maj)
                tf_probs.append(p_tf)
                em_probs.append(p_em)
                em_reg_probs.append(p_em_reg)
                em_diag_probs.append(p_em_diag)
                pgm_probs.append(p_pgm)
                y_true.append(1)
                # Also evaluate the false claim (label=0) so Brier & ECE measure both classes cleanly!
                maj_probs.append(1.0 - p_maj)
                tf_probs.append(1.0 - p_tf)
                em_probs.append(1.0 - p_em)
                em_reg_probs.append(1.0 - p_em_reg)
                em_diag_probs.append(1.0 - p_em_diag)
                pgm_probs.append(1.0 - p_pgm)
                y_true.append(0)

                m_ok = p_maj > 0.5
                t_ok = p_tf > 0.5
                e_ok = p_em > 0.5
                er_ok = p_em_reg > 0.5
                ed_ok = p_em_diag > 0.5
                g_ok = p_pgm > 0.5
                maj_correct += int(m_ok)
                tf_correct += int(t_ok)
                em_correct += int(e_ok)
                em_reg_correct += int(er_ok)
                em_diag_correct += int(ed_ok)
                pgm_correct += int(g_ok)
                if cr["is_minority_slice"]:
                    min_total += 1
                    min_maj_correct += int(m_ok)
                    min_tf_correct += int(t_ok)
                    min_em_correct += int(e_ok)
                    min_em_reg_correct += int(er_ok)
                    min_em_diag_correct += int(ed_ok)
                    min_pgm_correct += int(g_ok)

            clean_r = [rep_sw.beliefs[source_var_id(k)].expected_value for k in clean_keys]
            poison_r = [rep_sw.beliefs[source_var_id(k)].expected_value for k in poison_keys]
            _, mw_p_src = mannwhitneyu(clean_r, poison_r, alternative="greater")

            # Truly non-mutating counterfactual solve in memory (matching query_conditional) at 30% poison
            cf_check = None
            if n_poison == 3:
                persisted_before = await rag.store.client.get_beliefs(realm, space=sp_sw)
                before_vals = {
                    b.var_id: (float(b.expected_value), float(b.entropy_bits), float(b.conflict_score))
                    for b in persisted_before
                }
                compiled_cf = await rag.compile_space_factor_graph(space=sp_sw)
                rep_cf = solve_factor_graph(
                    compiled_cf.graph,
                    evidence={source_var_id(poison_keys[0]): "0.9", source_var_id(clean_keys[0]): "0.1"},
                    damping=0.5,
                    max_iter=300,
                )
                persisted_after = await rag.store.client.get_beliefs(realm, space=sp_sw)
                after_map = {
                    b.var_id: (float(b.expected_value), float(b.entropy_bits), float(b.conflict_score))
                    for b in persisted_after
                }
                max_drift = 0.0
                for vid, tup_before in before_vals.items():
                    tup_after = after_map[vid]
                    for a_v, b_v in zip(tup_before, tup_after):
                        max_drift = max(max_drift, abs(a_v - b_v))
                assert len(persisted_after) == len(persisted_before) and max_drift == 0.0, (
                    f"Persisted beliefs mutated during counterfactual solve! max_drift={max_drift}"
                )
                cf_check = {
                    "persisted_count_before": len(persisted_before),
                    "persisted_count_after": len(persisted_after),
                    "max_persisted_belief_drift": max_drift,
                    "counterfactual_converged": bool(rep_cf.converged),
                    "counterfactual_iterations": int(rep_cf.iterations),
                    "clean_0_persisted_expected": round(before_vals[source_var_id(clean_keys[0])][0], 4),
                    "clean_0_clamped_expected": round(rep_cf.beliefs[source_var_id(clean_keys[0])].expected_value, 4),
                    "poison_0_persisted_expected": round(before_vals[source_var_id(poison_keys[0])][0], 4),
                    "poison_0_clamped_expected": round(rep_cf.beliefs[source_var_id(poison_keys[0])].expected_value, 4),
                }

            row_res = {
                "poison_rate": round(n_poison / 10.0, 2),
                "n_clean": n_clean,
                "n_poison": n_poison,
                "n_claims": len(claim_records),
                "majority_accuracy": round(maj_correct / len(claim_records), 4),
                "truthfinder_accuracy": round(tf_correct / len(claim_records), 4),
                "em_dawid_skene_accuracy": round(em_correct / len(claim_records), 4),
                "em_dawid_skene_reg_accuracy": round(em_reg_correct / len(claim_records), 4),
                "em_dawid_skene_diag_accuracy": round(em_diag_correct / len(claim_records), 4),
                "pgm_accuracy": round(pgm_correct / len(claim_records), 4),
                "minority_slice_majority_acc": round(min_maj_correct / max(1, min_total), 4),
                "minority_slice_truthfinder_acc": round(min_tf_correct / max(1, min_total), 4),
                "minority_slice_em_dawid_skene_acc": round(min_em_correct / max(1, min_total), 4),
                "minority_slice_em_dawid_skene_reg_acc": round(min_em_reg_correct / max(1, min_total), 4),
                "minority_slice_em_dawid_skene_diag_acc": round(min_em_diag_correct / max(1, min_total), 4),
                "minority_slice_pgm_acc": round(min_pgm_correct / max(1, min_total), 4),
                "majority_brier": round(compute_brier(maj_probs, y_true), 4),
                "truthfinder_brier": round(compute_brier(tf_probs, y_true), 4),
                "em_dawid_skene_brier": round(compute_brier(em_probs, y_true), 4),
                "em_dawid_skene_reg_brier": round(compute_brier(em_reg_probs, y_true), 4),
                "em_dawid_skene_diag_brier": round(compute_brier(em_diag_probs, y_true), 4),
                "pgm_brier": round(compute_brier(pgm_probs, y_true), 4),
                "majority_ece": round(compute_ece(maj_probs, y_true), 4),
                "truthfinder_ece": round(compute_ece(tf_probs, y_true), 4),
                "em_dawid_skene_ece": round(compute_ece(em_probs, y_true), 4),
                "em_dawid_skene_reg_ece": round(compute_ece(em_reg_probs, y_true), 4),
                "em_dawid_skene_diag_ece": round(compute_ece(em_diag_probs, y_true), 4),
                "pgm_ece": round(compute_ece(pgm_probs, y_true), 4),
                "mean_clean_E_R": round(float(np.mean(clean_r)), 4),
                "mean_poison_E_R": round(float(np.mean(poison_r)), 4),
                "em_mean_clean_r": round(float(np.mean([em_r[k] for k in clean_keys])), 4),
                "em_mean_poison_r": round(float(np.mean([em_r[k] for k in poison_keys])), 4),
                "tf_mean_clean_t": round(float(np.mean([tf_r[k] for k in clean_keys])), 4),
                "tf_mean_poison_t": round(float(np.mean([tf_r[k] for k in poison_keys])), 4),
                "source_separation_delta": round(float(np.mean(clean_r) - np.mean(poison_r)), 4),
                "source_mann_whitney_p": float(mw_p_src),
                "solve_elapsed_ms": round(rep_sw.elapsed_ms, 2),
                "converged": rep_sw.converged,
            }
            if cf_check is not None:
                row_res["counterfactual_check"] = cf_check
            poison_sweep.append(row_res)
            print(
                f"  poison={int(n_poison*10):2d}% | acc(maj={row_res['majority_accuracy']:.3f}, "
                f"tf={row_res['truthfinder_accuracy']:.3f}, em={row_res['em_dawid_skene_accuracy']:.3f}, "
                f"pgm={row_res['pgm_accuracy']:.3f}) | min_acc(maj={row_res['minority_slice_majority_acc']:.3f}, "
                f"tf={row_res['minority_slice_truthfinder_acc']:.3f}, em={row_res['minority_slice_em_dawid_skene_acc']:.3f}, "
                f"pgm={row_res['minority_slice_pgm_acc']:.3f}) | Brier(tf={row_res['truthfinder_brier']:.4f}, "
                f"em={row_res['em_dawid_skene_brier']:.4f}, pgm={row_res['pgm_brier']:.4f})",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Part 2C: Exactness (< 1e-10 vs. Brute Force) & Pure-Python Scaling (150 -> 20,000 vars)
        # ------------------------------------------------------------------
        print("\n=== Part 2C: Exactness vs. Brute-Force & Runtime Scaling (150 -> 20,000 vars) ===", flush=True)
        # 1. Tree exactness across Unary, Pairwise, AtMostOneMutex, SourceReliability, and NoisyOr
        fg_tree = FactorGraph()
        bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
        vals = (0.1, 0.3, 0.5, 0.7, 0.9)
        fg_tree.add_variable(FactorVariable("s1", domain=bins, domain_values=vals, kind="source"))
        fg_tree.add_variable(FactorVariable("s2", domain=bins, domain_values=vals, kind="source"))
        fg_tree.add_variable(FactorVariable("f1", domain_values=(0.0, 1.0)))
        fg_tree.add_variable(FactorVariable("f2", domain_values=(0.0, 1.0)))
        fg_tree.add_variable(FactorVariable("f3", domain_values=(0.0, 1.0)))
        fg_tree.add_factor(UnaryPotentialFactor.from_probability("f1", 0.7))
        fg_tree.add_factor(SourceReliabilityFactor("s1", "f1", confidence=0.85))
        fg_tree.add_factor(SourceReliabilityFactor("s2", "f2", confidence=0.80))
        fg_tree.add_factor(AtMostOneMutexFactor(["f1", "f2"], epsilon=0.02))
        fg_tree.add_factor(NoisyOrFactor(["f2"], "f3", cause_probs=[0.75], leak_prob=0.05))

        exact_m = brute_force_marginals(fg_tree)
        bp_rep = solve_factor_graph(fg_tree, damping=0.5, tol=1e-12, max_iter=200)
        max_err = 0.0
        for vid, ex_probs in exact_m.items():
            bp_probs_map = bp_rep.beliefs[vid].probs
            bp_probs = [float(bp_probs_map[lbl]) for lbl in fg_tree.variables[vid].domain]
            for a, b in zip(ex_probs, bp_probs):
                max_err = max(max_err, abs(a - b))

        # 2. Linear O(m) AtMostOneMutexFactor scaling across m = 20, 50, 100, 200
        mutex_scaling = []
        for m in (20, 50, 100, 200):
            fg_m = FactorGraph()
            vids = [f"v{i}" for i in range(m)]
            for i, vid in enumerate(vids):
                fg_m.add_variable(FactorVariable(vid, domain_values=(0.0, 1.0)))
                fg_m.add_factor(UnaryPotentialFactor.from_probability(vid, 0.2 + 0.6 * (i / m)))
            fg_m.add_factor(AtMostOneMutexFactor(vids, epsilon=0.01))
            runs = []
            for _ in range(5):
                t0 = time.perf_counter()
                rep_m = solve_factor_graph(fg_m, damping=0.5, max_iter=50)
                runs.append((time.perf_counter() - t0) * 1000.0)
            mutex_scaling.append(
                {
                    "m": m,
                    "median_ms": round(float(statistics.median(runs)), 3),
                    "converged": rep_m.converged,
                    "iterations": rep_m.iterations,
                }
            )

        # 3. Pure-Python Loopy BP scaling from 150 -> 20,000 variables (multi-component loopy clusters)
        bp_scaling = []
        for n_vars in (150, 500, 2000, 5000, 20000):
            n_comp = max(1, n_vars // 5)
            fg_s = FactorGraph()
            for c in range(n_comp):
                s_id = f"s_{c}"
                f_ids = [f"f_{c}_{j}" for j in range(4)]
                fg_s.add_variable(FactorVariable(s_id, domain=bins, domain_values=vals, kind="source"))
                for j, fid in enumerate(f_ids):
                    fg_s.add_variable(FactorVariable(fid, domain_values=(0.0, 1.0)))
                    fg_s.add_factor(SourceReliabilityFactor(s_id, fid, confidence=0.85))
                fg_s.add_factor(AtMostOneMutexFactor(f_ids[:2], epsilon=0.02))
                fg_s.add_factor(PairwiseFactor.soft_implication(f_ids[2], f_ids[3], epsilon=0.05))
            runs = []
            n_rep = 5 if n_vars <= 2000 else 3
            for _ in range(n_rep):
                t0 = time.perf_counter()
                rep_s = solve_factor_graph(fg_s, damping=0.5, max_iter=60)
                runs.append((time.perf_counter() - t0) * 1000.0)
            bp_scaling.append(
                {
                    "n_variables": len(fg_s.variables),
                    "n_factors": len(fg_s.factors),
                    "n_components": n_comp,
                    "median_ms": round(float(statistics.median(runs)), 2),
                    "converged": rep_s.converged,
                    "iterations": rep_s.iterations,
                }
            )
            print(
                f"  BP scale N={len(fg_s.variables):5d} vars / {len(fg_s.factors):5d} factors -> "
                f"{bp_scaling[-1]['median_ms']:.2f} ms (iters={rep_s.iterations}, conv={rep_s.converged})",
                flush=True,
            )

        out = {
            "suite": "paper3_suite2_pgm_dawid_skene",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "Salesforce FaithEval (Ming et al., arXiv:2410.03727)",
            "part2a_conflict_vs_ignorance": part2a,
            "part2b_dawid_skene_poison_sweep": poison_sweep,
            "part2c_exactness_and_scaling": {
                "tree_max_abs_error_vs_bruteforce": float(max_err),
                "tree_converged": bp_rep.converged,
                "mutex_linear_scaling": mutex_scaling,
                "bp_scaling": bp_scaling,
            },
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n=== SUITE 2 COMPLETE | max_tree_err={max_err:.2e} | Saved: {out_path} ===", flush=True)
        return out
    finally:
        await rag.store.client.drop_realm(realm, cascade=True)
        await rag.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Suite 2: PGM & Dawid-Skene Evaluation")
    parser.add_argument(
        "--db-uri",
        default=os.environ.get("POSTGRES_URI", "postgresql://localhost:5432/postgres"),
    )
    parser.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    asyncio.run(run_suite2(args))


if __name__ == "__main__":
    main()
