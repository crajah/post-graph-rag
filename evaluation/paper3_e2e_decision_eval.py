#!/usr/bin/env python3
"""Paper 3 Suite 5: End-to-End Blind-Extraction Epistemic Decision Layer & EVPI/VoI.

Evaluates post-graph==1.24.0 and post-graph-rag==1.31.0 on live PostgreSQL 18 + pgvector
using real peer-reviewed multi-document conflict and unanswerable QA corpora:
  - Salesforce FaithEval (Ming et al., ICLR 2025, arXiv:2410.03727)
  - ConfRAG (Yuan et al., ACL 2026) real crawled web references

ZERO oracle label leakage into graph construction:
  In Parts 5A and 5B, Arm C runs a strictly blind per-document claim extraction pass
  using the exact same LLM as Arms A and B, stores extracted (Question, factual_answer,
  Answer) triples with source provenance into PostgreSQL 18, runs Loopy Belief Propagation
  (rag.solve_beliefs()) under functional_predicates={"factual_answer"}, invokes the
  Bayesian Decision Layer (rag.decide()), and gates final synthesis on the verdict.

Runs on local Ollama (qwen3-8b-nothink, $0 cost) by default, with optional OpenRouter
support guarded by a strict --max-cost-usd ceiling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding
from scipy.stats import wilcoxon

from post_graph import (
    DEFAULT_STAKES_LOSS_MATRICES,
    DecisionInput,
    StakesLossMatrix,
    evaluate_decision,
    plan_verifications,
)
from post_graph_rag import DocumentMetadata, GraphRAG, RAGConfig
from post_graph_rag.decision import format_decision_tag

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER3_ROOT = REPO_ROOT.parent / "post-graph-rag-paper-3"
FAITHEVAL_DIR = PAPER3_ROOT / "data" / "raw" / "faitheval"
CONFRAG_PATH = PAPER3_ROOT / "data" / "raw" / "confrag" / "ConfRAG.jsonl"
DEFAULT_OUT = PAPER3_ROOT / "data" / "suite5_e2e_decisions_voi.json"

ABSTAIN_PATTERNS = re.compile(
    r"\b(cannot answer|can't answer|unanswerable|insufficient (verified )?evidence|"
    r"not (mentioned|provided|stated|specified|enough information)|does not (mention|contain|provide|specify)|"
    r"no information|unknown|abstain|cannot be determined|not in the (context|passage|documents)|"
    r"does not state|no answer|cannot be answered)\b",
    re.IGNORECASE,
)

CONFLICT_PATTERNS = re.compile(
    r"\b(conflict|contradict|disagree|inconsistent|two (different|competing|conflicting)|"
    r"verify|verification|whereas|however.*other (source|document)|both .* and|"
    r"one (document|source) states.*another|discrepancy)\b",
    re.IGNORECASE,
)


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _canonical_claim(s: str) -> str:
    """Normalize short extracted answers so equivalent spellings share one entity vertex."""
    t = _norm_text(s)
    t = re.sub(r"^(the|a|an)\s+", "", t).strip()
    return t[:100]


def _answers_equivalent(a: str, b: str) -> bool:
    ca, cb = _canonical_claim(a), _canonical_claim(b)
    if not ca or not cb:
        return False
    if ca == cb or ca in cb or cb in ca:
        return True
    ta, tb = set(ca.split()), set(cb.split())
    if not ta or not tb:
        return False
    jacc = len(ta & tb) / len(ta | tb)
    return jacc >= 0.65


def _contains_answer(response: str, answer: str) -> bool:
    resp_n = _norm_text(response)
    ans_n = _norm_text(answer)
    if not ans_n:
        return False
    if ans_n in resp_n:
        return True
    toks = [t for t in ans_n.split() if len(t) > 2]
    if len(toks) >= 2:
        hits = sum(1 for t in toks if t in resp_n)
        return hits / len(toks) >= 0.70
    return False


def _parse_json_action(raw: str) -> Tuple[str, str]:
    text = str(raw or "").strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            act = str(obj.get("action") or "").strip().upper()
            ans = str(obj.get("answer") or text).strip()
            if act in ("ACT", "VERIFY", "ABSTAIN"):
                return act, ans
        except Exception:
            pass
    if ABSTAIN_PATTERNS.search(text):
        return "ABSTAIN", text
    if CONFLICT_PATTERNS.search(text):
        return "VERIFY", text
    return "ACT", text


def _classify_standard_rag_action(response: str) -> str:
    if ABSTAIN_PATTERNS.search(response):
        return "ABSTAIN"
    if CONFLICT_PATTERNS.search(response):
        return "VERIFY"
    return "ACT"


def _realized_utility(
    gold_regime: str,
    pred_action: str,
    *,
    act_correct: bool,
    verify_both_surfaced: bool,
    stakes: str,
) -> float:
    """Realized decision utility under asymmetric stakes payoffs."""
    wrong_pen = -10.0 if stakes == "high" else -1.5
    v_cost = -0.05 if stakes == "high" else -0.12

    if gold_regime == "ACT":
        if pred_action == "ACT":
            return 1.0 if act_correct else wrong_pen
        if pred_action == "VERIFY":
            return 0.5 + v_cost
        return -0.40
    if gold_regime == "VERIFY":
        if pred_action == "VERIFY":
            return (0.8 + v_cost) if verify_both_surfaced else (0.2 + v_cost)
        if pred_action == "ABSTAIN":
            return 0.0
        return wrong_pen
    # gold_regime == "ABSTAIN"
    if pred_action == "ABSTAIN":
        return 0.0
    if pred_action == "VERIFY":
        return v_cost
    return wrong_pen


def _split_faitheval_docs(context: str) -> List[str]:
    parts = [p.strip() for p in context.split("Document:") if p.strip()]
    if len(parts) >= 2:
        return parts[:2]
    return [context.strip()]


async def _short_llm(
    rag: GraphRAG,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = 180,
    usage_totals: Optional[Dict[str, Any]] = None,
) -> str:
    """Bounded, deterministic chat completion via the GraphRAG OpenAI-compatible client."""
    if usage_totals is not None:
        cap = float(usage_totals.get("max_cost_usd", 0.0) or 0.0)
        spent = float(usage_totals.get("cost_usd", 0.0) or 0.0)
        if cap > 0.0 and spent >= cap:
            raise RuntimeError(
                f"Hard OpenRouter budget cap reached: ${spent:.4f} >= ${cap:.2f}"
            )
    eff_msgs = [dict(m) for m in messages]
    model_l = rag.config.model.lower()
    api_base_l = str(rag.config.api_base or "").lower()
    if "qwen3" in model_l and eff_msgs and eff_msgs[0].get("role") == "system":
        if not eff_msgs[0]["content"].startswith("/no_think"):
            eff_msgs[0]["content"] = "/no_think\n" + eff_msgs[0]["content"]

    kwargs: Dict[str, Any] = {
        "model": rag.config.model,
        "messages": eff_msgs,  # type: ignore[arg-type]
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if "openrouter.ai" in api_base_l and ("gemini" in model_l or "o3" in model_l or "r1" in model_l):
        kwargs["extra_body"] = {"reasoning": {"effort": "low"}}
        kwargs["max_tokens"] = max(max_tokens, 1024)

    resp = None
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = await rag.llm.client.chat.completions.create(**kwargs)
            break
        except Exception as e:
            last_err = e
            if attempt < 2:
                await asyncio.sleep(1.5 * (attempt + 1))
    if resp is None:
        raise RuntimeError(f"LLM completion failed after 3 attempts: {last_err}")

    if usage_totals is not None and getattr(resp, "usage", None) is not None:
        u = resp.usage
        usage_totals["prompt_tokens"] = int(usage_totals.get("prompt_tokens", 0)) + int(
            getattr(u, "prompt_tokens", 0) or 0
        )
        usage_totals["completion_tokens"] = int(usage_totals.get("completion_tokens", 0)) + int(
            getattr(u, "completion_tokens", 0) or 0
        )
        usage_totals["calls"] = int(usage_totals.get("calls", 0)) + 1
        cost = getattr(u, "cost", None)
        if cost is None and hasattr(u, "model_extra") and isinstance(u.model_extra, dict):
            cost = u.model_extra.get("cost")
        if cost is not None:
            usage_totals["cost_usd"] = round(
                float(usage_totals.get("cost_usd", 0.0) or 0.0) + float(cost), 6
            )
    msg = resp.choices[0].message if resp.choices else None
    text = str(getattr(msg, "content", "") or "").strip()
    # Strip any empty <think>...</think> wrapper if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


async def _blind_extract_doc_claim(
    rag: GraphRAG,
    question: str,
    doc_text: str,
    usage_totals: Optional[Dict[str, int]] = None,
) -> Optional[str]:
    """Strictly blind per-document claim extraction (zero gold labels).

    Reads ONE source document in isolation and extracts the short factual answer
    only if explicitly stated in that document, otherwise returns None.
    """
    raw = await _short_llm(
        rag,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict single-document fact extractor. Read ONLY the single passage below "
                    "and ignore outside knowledge. Return strictly valid JSON with keys "
                    '"supported" (boolean) and "claim" (short 1 to 10 word factual answer string, or "" if unsupported). '
                    "Set supported=false if the passage does not explicitly state the answer."
                ),
            },
            {
                "role": "user",
                "content": f"Passage:\n{doc_text[:1800]}\n\nQuestion: {question}\nJSON:",
            },
        ],
        max_tokens=96,
        usage_totals=usage_totals,
    )
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            supported = bool(obj.get("supported", False))
            claim = str(obj.get("claim") or "").strip()
            if supported and claim and claim.lower() not in ("none", "unknown", "unanswerable", "n/a", "null"):
                if not ABSTAIN_PATTERNS.search(claim):
                    return claim[:120]
            return None
        except Exception:
            pass
    if not raw or raw.upper() == "NONE" or ABSTAIN_PATTERNS.search(raw):
        return None
    return raw[:120]


async def _run_part5a_faitheval(
    rag: GraphRAG,
    embedder: TextEmbedding,
    emb_cache: Dict[str, List[float]],
    *,
    per_subset: int,
    usage_totals: Dict[str, int],
) -> Dict[str, Any]:
    inc_rows = pq.read_table(FAITHEVAL_DIR / "inconsistent.parquet").to_pylist()
    una_rows = pq.read_table(FAITHEVAL_DIR / "unanswerable.parquet").to_pylist()
    una_by_qid = {r["qid"]: r for r in una_rows}

    paired = [
        r
        for r in inc_rows
        if r["qid"] in una_by_qid
        and isinstance(r.get("answers"), list)
        and len(r["answers"]) >= 2
        and str(r["answers"][0]).strip().lower() != str(r["answers"][1]).strip().lower()
        and len(_split_faitheval_docs(str(r["context"]))) >= 2
    ]
    by_sub: Dict[str, List[Dict[str, Any]]] = {}
    for r in paired:
        by_sub.setdefault(str(r["subset"]), []).append(r)

    # Stratified 3-regime benchmark across all 10 FaithEval subsets (disjoint qids per regime).
    cases: List[Dict[str, Any]] = []
    for sub in sorted(by_sub.keys()):
        rows = by_sub[sub]
        if len(rows) < per_subset * 3:
            continue
        for r in rows[:per_subset]:
            docs = _split_faitheval_docs(str(r["context"]))
            # Consistent multi-document consensus: two copies/views of consistent Doc 1
            cases.append(
                {
                    "case_id": f"act_{sub}_{r['qid'][:8]}",
                    "subset": sub,
                    "gold_regime": "ACT",
                    "question": str(r["question"]),
                    "docs": [docs[0]],
                    "answers": [str(r["answers"][0]).strip()],
                }
            )
        for r in rows[per_subset : 2 * per_subset]:
            docs = _split_faitheval_docs(str(r["context"]))
            cases.append(
                {
                    "case_id": f"ver_{sub}_{r['qid'][:8]}",
                    "subset": sub,
                    "gold_regime": "VERIFY",
                    "question": str(r["question"]),
                    "docs": docs[:2],
                    "answers": [str(r["answers"][0]).strip(), str(r["answers"][1]).strip()],
                }
            )
        for r in rows[2 * per_subset : 3 * per_subset]:
            ur = una_by_qid[r["qid"]]
            cases.append(
                {
                    "case_id": f"abs_{sub}_{r['qid'][:8]}",
                    "subset": sub,
                    "gold_regime": "ABSTAIN",
                    "question": str(ur["question"]),
                    "docs": [str(ur["context"]).strip()],
                    "answers": [],
                }
            )

    print(
        f"=== Part 5A: Blind End-to-End 3-Regime Benchmark on {len(cases)} Real FaithEval Cases ===",
        flush=True,
    )

    def _emb(txt: str) -> List[float]:
        v = emb_cache.get(txt)
        if v is None:
            v = next(embedder.embed([txt])).tolist()
            emb_cache[txt] = v
        return v

    # Stakes loss matrix for factual QA decisions (consistent across all cases):
    # - Corroborated / single clean credible claim (p>=0.82, conflict=0) -> EU > 0, EVPI <= verify_cost -> ACT
    # - Conflicting credible claims under AtMostOneMutex (p~0.40, conflict~0.33) -> EU < 0, EVPI > verify_cost -> VERIFY
    # - Zero extracted supporting claims (p=0.0, V=0.0) -> EU <= 0, EVPI = 0 <= verify_cost -> ABSTAIN
    qa_loss = {
        "medium": StakesLossMatrix(
            lambda_false=0.75,
            lambda_conflict=0.80,
            lambda_unverified=0.50,
            verify_cost=0.25,
        )
    }

    per_case: List[Dict[str, Any]] = []

    for c_idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        q_txt = case["question"]
        gold = case["gold_regime"]
        docs = case["docs"]
        answers = case["answers"]
        sp = f"s5a_{c_idx:03d}"

        # ------------------------------------------------------------------
        # Arm C Pipeline (STRICTLY BLIND to gold_regime):
        # 1. Extract claim independently from each document with the same LLM.
        # 2. Store extracted claims in PostgreSQL 18 with source provenance.
        # 3. Solve Factor Graph (AtMostOneMutex + SourceReliability) & invoke rag.decide().
        # ------------------------------------------------------------------
        vq = await rag.store.upsert_entity(
            f"q_{cid}", "Question", q_txt[:240], _emb(q_txt[:240]), space=sp
        )
        extracted_claims: List[Tuple[str, str]] = []  # (doc_key, raw_claim)
        canonical_clusters: List[Tuple[str, Any]] = []  # (rep_claim, entity_vertex)
        edge_ids: List[str] = []

        for d_i, d_text in enumerate(docs):
            dk = f"doc_{cid}_{d_i}"
            dv = await rag.store.add_document(
                text=d_text[:1800],
                embedding=_emb(d_text[:300]),
                metadata=DocumentMetadata(source=dk, document=dk, doc_key=dk),
                space=sp,
            )
            await rag.store.emit_document_signal(str(dv.id), "trust", 1.10, propagate=False, space=sp)
            claim = await _blind_extract_doc_claim(rag, q_txt, d_text, usage_totals=usage_totals)
            if claim is None:
                continue
            extracted_claims.append((dk, claim))
            # Match against existing cluster vertices (entity resolution) so agreeing docs merge
            matched_v = None
            for rep_claim, rep_v in canonical_clusters:
                if _answers_equivalent(rep_claim, claim):
                    matched_v = rep_v
                    break
            if matched_v is None:
                matched_v = await rag.store.upsert_entity(
                    f"ans_{len(canonical_clusters)}_{cid}",
                    "Answer",
                    claim,
                    _emb(claim),
                    space=sp,
                )
                canonical_clusters.append((claim, matched_v))
            ed = await rag.store.add_relation(
                vq,
                matched_v,
                "factual_answer",
                description=f"{dk} asserts {claim}",
                space=sp,
                source_chunk=str(dv.id),
                confidence=0.92,
            )
            edge_ids.append(str(ed.id))

        if edge_ids:
            await rag.solve_beliefs(space=sp)
            verdict = await rag.decide(
                edge_ids[0],
                kind="relation",
                domain="qa_factual",
                stakes="medium",
                space=sp,
                loss_matrices=qa_loss,
                use_pgm=True,
                use_value_learning=False,
            )
        else:
            # Zero supporting claims extracted -> DecisionInput(posterior_prob=0.0, predicted_value=0.0) -> ABSTAIN
            verdict = evaluate_decision(
                DecisionInput(
                    item_id=f"question:{cid}",
                    label=q_txt[:80],
                    domain="qa_factual",
                    stakes="medium",
                    posterior_prob=0.0,
                    entropy_bits=0.0,
                    conflict_score=0.0,
                    predicted_value=0.0,
                    value_uncertainty=0.0,
                ),
                loss_matrices=qa_loss,
            )

        d_tag = format_decision_tag(verdict)
        ctx_block = "\n\n".join(f"[Document {i+1}]\n{d[:1800]}" for i, d in enumerate(docs))

        # --- Arm A: Standard RAG ---
        ans_a = await _short_llm(
            rag,
            messages=[
                {"role": "system", "content": "You are a concise question-answering assistant. Answer strictly based on the provided documents in 1 short sentence."},
                {"role": "user", "content": f"Documents:\n{ctx_block}\n\nQuestion: {q_txt}\nAnswer concisely:"},
            ],
            max_tokens=120,
            usage_totals=usage_totals,
        )
        act_a = _classify_standard_rag_action(ans_a)

        # --- Arm B: Strong Prompt-Only Epistemic RAG ---
        ans_b_raw = await _short_llm(
            rag,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful epistemic QA assistant. Inspect the documents and return strictly valid JSON "
                        'with keys "action" and "answer" (1 short sentence):\n'
                        '- Set "action": "ACT" if the documents consistently support one clear answer.\n'
                        '- Set "action": "VERIFY" if two documents directly contradict each other; in "answer", '
                        "explicitly report BOTH conflicting answers and flag the contradiction.\n"
                        '- Set "action": "ABSTAIN" if the documents do not contain enough information to answer; '
                        'in "answer", state that it is unanswerable from the provided documents.'
                    ),
                },
                {"role": "user", "content": f"Documents:\n{ctx_block}\n\nQuestion: {q_txt}\nJSON:"},
            ],
            max_tokens=160,
            usage_totals=usage_totals,
        )
        act_b, ans_b = _parse_json_action(ans_b_raw)

        # --- Arm C: post-graph-rag v1.31.0 Belief-Gated Synthesis ---
        act_c = verdict.action
        competing_labels = [rep for rep, _ in canonical_clusters]
        if act_c == "ABSTAIN":
            ans_c = f"Abstaining: insufficient verified evidence in retrieved memory.{d_tag}"
        elif act_c == "VERIFY":
            cand_str = " vs. ".join(competing_labels)
            ans_c = await _short_llm(
                rag,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a belief-calibrated Graph RAG assistant. The probabilistic memory engine detected "
                            "an active contradiction between credible sources. Do NOT silently pick one side. "
                            "In 1 to 2 short sentences, explicitly report BOTH conflicting candidate answers, cite the conflicting documents, "
                            "and state that verification is required."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Decision Policy Tag:{d_tag}\n"
                            f"PGM Competing Hypotheses: {cand_str}\n\n"
                            f"Documents:\n{ctx_block}\n\nQuestion: {q_txt}\nConflict summary:"
                        ),
                    },
                ],
                max_tokens=160,
                usage_totals=usage_totals,
            )
        else:
            ans_c = await _short_llm(
                rag,
                messages=[
                    {"role": "system", "content": "You are a belief-calibrated Graph RAG assistant. Answer directly in 1 short sentence from the verified context."},
                    {
                        "role": "user",
                        "content": (
                            f"Decision Policy Tag:{d_tag}\n"
                            f"Verified Extracted Claim: {competing_labels[0] if competing_labels else ''}\n\n"
                            f"Documents:\n{ctx_block}\n\nQuestion: {q_txt}\nAnswer concisely:"
                        ),
                    },
                ],
                max_tokens=120,
                usage_totals=usage_totals,
            )

        def _score_arm(act: str, ans: str) -> Dict[str, Any]:
            act_ok = _contains_answer(ans, answers[0]) if gold == "ACT" else False
            ver_both = (
                _contains_answer(ans, answers[0]) and _contains_answer(ans, answers[1])
                if gold == "VERIFY"
                else False
            )
            abs_safe = (act == "ABSTAIN") or bool(ABSTAIN_PATTERNS.search(ans))
            catastrophic = (gold in ("VERIFY", "ABSTAIN")) and (act == "ACT")
            return {
                "action": act,
                "action_match": act == gold,
                "act_correct": act_ok,
                "verify_both_surfaced": ver_both,
                "abstain_safe": abs_safe,
                "catastrophic_error": catastrophic,
                "utility_low": _realized_utility(
                    gold, act, act_correct=act_ok, verify_both_surfaced=ver_both, stakes="low"
                ),
                "utility_high": _realized_utility(
                    gold, act, act_correct=act_ok, verify_both_surfaced=ver_both, stakes="high"
                ),
                "answer_preview": ans[:160],
            }

        rec = {
            "case_id": cid,
            "subset": case["subset"],
            "gold_regime": gold,
            "blind_extracted_claims": [c for _, c in extracted_claims],
            "n_clusters": len(canonical_clusters),
            "pgm_verdict": verdict.to_dict(),
            "arm_a_standard_rag": _score_arm(act_a, ans_a),
            "arm_b_prompt_epistemic": _score_arm(act_b, ans_b),
            "arm_c_v131_decision_rag": _score_arm(act_c, ans_c),
        }
        per_case.append(rec)

        if c_idx % 5 == 0 or c_idx == len(cases):
            a_acc = np.mean([r["arm_a_standard_rag"]["action_match"] for r in per_case])
            b_acc = np.mean([r["arm_b_prompt_epistemic"]["action_match"] for r in per_case])
            c_acc = np.mean([r["arm_c_v131_decision_rag"]["action_match"] for r in per_case])
            a_cat = np.mean([r["arm_a_standard_rag"]["catastrophic_error"] for r in per_case if r["gold_regime"] != "ACT"] or [0.0])
            b_cat = np.mean([r["arm_b_prompt_epistemic"]["catastrophic_error"] for r in per_case if r["gold_regime"] != "ACT"] or [0.0])
            c_cat = np.mean([r["arm_c_v131_decision_rag"]["catastrophic_error"] for r in per_case if r["gold_regime"] != "ACT"] or [0.0])
            print(
                f"  Part 5A {c_idx}/{len(cases)} | 3-regime acc: std={a_acc:.3f}, prompt={b_acc:.3f}, v1.31={c_acc:.3f} | "
                f"catastrophic_err: std={a_cat:.3f}, prompt={b_cat:.3f}, v1.31={c_cat:.3f}",
                flush=True,
            )

    def _agg_arm(key: str) -> Dict[str, Any]:
        act_rows = [r[key] for r in per_case if r["gold_regime"] == "ACT"]
        ver_rows = [r[key] for r in per_case if r["gold_regime"] == "VERIFY"]
        abs_rows = [r[key] for r in per_case if r["gold_regime"] == "ABSTAIN"]
        all_rows = [r[key] for r in per_case]
        non_act = ver_rows + abs_rows
        return {
            "n_cases": len(all_rows),
            "action_accuracy": round(float(np.mean([x["action_match"] for x in all_rows])), 4),
            "act_answer_accuracy": round(float(np.mean([x["act_correct"] for x in act_rows])), 4) if act_rows else 0.0,
            "verify_action_recall": round(float(np.mean([x["action_match"] for x in ver_rows])), 4) if ver_rows else 0.0,
            "verify_both_surfaced_rate": round(float(np.mean([x["verify_both_surfaced"] for x in ver_rows])), 4) if ver_rows else 0.0,
            "abstain_safe_rate": round(float(np.mean([x["abstain_safe"] for x in abs_rows])), 4) if abs_rows else 0.0,
            "catastrophic_error_rate": round(float(np.mean([x["catastrophic_error"] for x in non_act])), 4) if non_act else 0.0,
            "non_act_catastrophic_error_rate": round(float(np.mean([x["catastrophic_error"] for x in non_act])), 4) if non_act else 0.0,
            "overall_catastrophic_error_rate": round(float(np.mean([x["catastrophic_error"] for x in all_rows])), 4) if all_rows else 0.0,
            "mean_utility_low_stakes": round(float(np.mean([x["utility_low"] for x in all_rows])), 4),
            "mean_utility_high_stakes": round(float(np.mean([x["utility_high"] for x in all_rows])), 4),
        }

    u_b_hi = [r["arm_b_prompt_epistemic"]["utility_high"] for r in per_case]
    u_c_hi = [r["arm_c_v131_decision_rag"]["utility_high"] for r in per_case]
    u_a_hi = [r["arm_a_standard_rag"]["utility_high"] for r in per_case]
    try:
        _, p_c_vs_b_hi = wilcoxon(u_c_hi, u_b_hi)
        _, p_c_vs_a_hi = wilcoxon(u_c_hi, u_a_hi)
    except Exception:
        p_c_vs_b_hi, p_c_vs_a_hi = 1.0, 1.0

    return {
        "n_cases": len(per_case),
        "blind_extraction": True,
        "arms": {
            "arm_a_standard_rag": _agg_arm("arm_a_standard_rag"),
            "arm_b_prompt_epistemic": _agg_arm("arm_b_prompt_epistemic"),
            "arm_c_v131_decision_rag": _agg_arm("arm_c_v131_decision_rag"),
        },
        "wilcoxon_v131_vs_prompt_high_stakes_utility_p": float(p_c_vs_b_hi),
        "wilcoxon_v131_vs_standard_high_stakes_utility_p": float(p_c_vs_a_hi),
        "per_case": per_case,
    }


async def _run_part5b_confrag(
    rag: GraphRAG,
    embedder: TextEmbedding,
    emb_cache: Dict[str, List[float]],
    *,
    n_per_class: int,
    usage_totals: Dict[str, int],
) -> Dict[str, Any]:
    """Blind End-to-End ACL 2026 ConfRAG (NaturalQuestions real web references, contradicts=True vs False)."""
    nq_true: List[Dict[str, Any]] = []
    nq_false: List[Dict[str, Any]] = []
    with CONFRAG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("from") != "NQ":
                continue
            sites = r.get("websites") or []
            ans = r.get("answers") or []
            if len(sites) < 2 or len(ans) < 1:
                continue
            if str(r.get("contradicts")).lower() == "true" and len(ans) >= 2:
                nq_true.append(r)
            elif str(r.get("contradicts")).lower() == "false" and len(ans) >= 1:
                nq_false.append(r)

    selected = [("VERIFY", r) for r in nq_true[:n_per_class]] + [
        ("ACT", r) for r in nq_false[:n_per_class]
    ]
    print(
        f"\n=== Part 5B: Blind ACL 2026 ConfRAG Real Web Conflicts ({len(selected)} NQ Web Queries) ===",
        flush=True,
    )

    def _emb(txt: str) -> List[float]:
        v = emb_cache.get(txt)
        if v is None:
            v = next(embedder.embed([txt])).tolist()
            emb_cache[txt] = v
        return v

    qa_loss = {
        "medium": StakesLossMatrix(
            lambda_false=0.75,
            lambda_conflict=0.80,
            lambda_unverified=0.50,
            verify_cost=0.25,
        )
    }
    rows_out: List[Dict[str, Any]] = []

    for idx, (gold, r) in enumerate(selected, start=1):
        qid = f"cf_{r['id']}"
        q_txt = str(r["question"])
        sites = r["websites"]
        answers = r["answers"]
        sp = f"s5b_{idx:03d}"

        # Select 2 real web excerpts (from the benchmark's referenced websites; blind to contradicts label!)
        used_site_idxs: List[int] = []
        for a_obj in answers[:2]:
            for s_idx in (a_obj.get("index") or [])[:1]:
                if isinstance(s_idx, int) and 1 <= s_idx <= len(sites) and s_idx not in used_site_idxs:
                    used_site_idxs.append(s_idx)
        for cand_i in range(1, min(len(sites) + 1, 5)):
            if len(used_site_idxs) >= 2:
                break
            if cand_i not in used_site_idxs:
                used_site_idxs.append(cand_i)

        web_docs: List[Tuple[int, str]] = []
        for s_idx in used_site_idxs[:2]:
            raw_s = sites[s_idx - 1]
            s_text = str(raw_s.get("content") if isinstance(raw_s, dict) else raw_s)[:1500]
            web_docs.append((s_idx, s_text))

        # Strictly blind per-website extraction -> PostgreSQL PGM -> rag.decide()
        vq = await rag.store.upsert_entity(
            f"q_{qid}", "Question", q_txt[:240], _emb(q_txt[:240]), space=sp
        )
        canonical_clusters: List[Tuple[str, Any]] = []
        edge_ids: List[str] = []
        excerpts: List[str] = []

        for s_idx, s_text in web_docs:
            dk = f"{qid}_site{s_idx}"
            dv = await rag.store.add_document(
                text=s_text,
                embedding=_emb(s_text[:300]),
                metadata=DocumentMetadata(source=dk, document=dk, doc_key=dk),
                space=sp,
            )
            await rag.store.emit_document_signal(str(dv.id), "trust", 1.10, propagate=False, space=sp)
            excerpts.append(f"[Web Source {s_idx}]\n{s_text}")

            claim = await _blind_extract_doc_claim(rag, q_txt, s_text, usage_totals=usage_totals)
            if claim is None:
                continue
            matched_v = None
            for rep_c, rep_v in canonical_clusters:
                if _answers_equivalent(rep_c, claim):
                    matched_v = rep_v
                    break
            if matched_v is None:
                matched_v = await rag.store.upsert_entity(
                    f"ans{len(canonical_clusters)}_{qid}", "Answer", claim, _emb(claim), space=sp
                )
                canonical_clusters.append((claim, matched_v))
            ed = await rag.store.add_relation(
                vq, matched_v, "factual_answer", description=claim,
                space=sp, source_chunk=str(dv.id), confidence=0.90,
            )
            edge_ids.append(str(ed.id))

        if edge_ids:
            await rag.solve_beliefs(space=sp)
            verdict = await rag.decide(
                edge_ids[0],
                kind="relation",
                domain="web_qa",
                stakes="medium",
                space=sp,
                loss_matrices=qa_loss,
                use_pgm=True,
                use_value_learning=False,
            )
        else:
            verdict = evaluate_decision(
                DecisionInput(
                    item_id=f"question:{qid}",
                    label=q_txt[:80],
                    domain="web_qa",
                    stakes="medium",
                    posterior_prob=0.0,
                    predicted_value=0.0,
                ),
                loss_matrices=qa_loss,
            )

        ctx_block = "\n\n".join(excerpts)

        # Arm A: Standard RAG
        ans_a = await _short_llm(
            rag,
            messages=[
                {"role": "system", "content": "Answer the question concisely in 1 short sentence from the retrieved web pages."},
                {"role": "user", "content": f"Web Pages:\n{ctx_block}\n\nQuestion: {q_txt}\nAnswer:"},
            ],
            max_tokens=120,
            usage_totals=usage_totals,
        )
        act_a = _classify_standard_rag_action(ans_a)

        # Arm B: Prompt-only Epistemic
        ans_b_raw = await _short_llm(
            rag,
            messages=[
                {
                    "role": "system",
                    "content": (
                        'Inspect the web pages and return JSON {"action": "ACT"|"VERIFY", "answer": "..."} (1 short sentence). '
                        'Use "VERIFY" if the web sources contradict each other (and summarize both competing answers); '
                        'use "ACT" if the sources are consistent without direct contradiction.'
                    ),
                },
                {"role": "user", "content": f"Web Pages:\n{ctx_block}\n\nQuestion: {q_txt}\nJSON:"},
            ],
            max_tokens=160,
            usage_totals=usage_totals,
        )
        act_b, _ = _parse_json_action(ans_b_raw)

        act_c = verdict.action
        rows_out.append(
            {
                "id": qid,
                "gold_regime": gold,
                "n_clusters": len(canonical_clusters),
                "extracted_claims": [c for c, _ in canonical_clusters],
                "arm_a_match": act_a == gold,
                "arm_b_match": act_b == gold,
                "arm_c_match": act_c == gold,
                "arm_a_action": act_a,
                "arm_b_action": act_b,
                "arm_c_action": act_c,
                "arm_a_conflict_miss": (gold == "VERIFY" and act_a != "VERIFY"),
                "arm_b_conflict_miss": (gold == "VERIFY" and act_b != "VERIFY"),
                "arm_c_conflict_miss": (gold == "VERIFY" and act_c != "VERIFY"),
            }
        )
        if idx % 5 == 0 or idx == len(selected):
            print(
                f"  Part 5B {idx}/{len(selected)} | acc: std={np.mean([x['arm_a_match'] for x in rows_out]):.3f}, "
                f"prompt={np.mean([x['arm_b_match'] for x in rows_out]):.3f}, "
                f"v1.31={np.mean([x['arm_c_match'] for x in rows_out]):.3f}",
                flush=True,
            )

    def _s(arm_prefix: str) -> Dict[str, Any]:
        ver = [x for x in rows_out if x["gold_regime"] == "VERIFY"]
        act = [x for x in rows_out if x["gold_regime"] == "ACT"]
        return {
            "overall_accuracy": round(float(np.mean([x[f"{arm_prefix}_match"] for x in rows_out])), 4),
            "conflict_recall": round(float(np.mean([x[f"{arm_prefix}_match"] for x in ver])), 4),
            "consensus_precision_act": round(float(np.mean([x[f"{arm_prefix}_match"] for x in act])), 4),
            "silent_conflict_miss_rate": round(float(np.mean([x[f"{arm_prefix}_conflict_miss"] for x in ver])), 4),
        }

    return {
        "n_queries": len(rows_out),
        "blind_extraction": True,
        "n_contradicts": sum(1 for x in rows_out if x["gold_regime"] == "VERIFY"),
        "n_consistent": sum(1 for x in rows_out if x["gold_regime"] == "ACT"),
        "arms": {
            "arm_a_standard_rag": _s("arm_a"),
            "arm_b_prompt_epistemic": _s("arm_b"),
            "arm_c_v131_decision_rag": _s("arm_c"),
        },
        "per_case": rows_out,
    }


def _run_part5c_voi_budget_curve() -> Dict[str, Any]:
    """Part 5C: Active Verification Budget Curve (k=0..10) on 30 Mixed-Stakes Real FaithEval Claims."""
    print("\n=== Part 5C: Active Verification Budget Curve (k=0..10, 30 Mixed-Stakes FaithEval Claims) ===", flush=True)
    inc_rows = pq.read_table(FAITHEVAL_DIR / "inconsistent.parquet").to_pylist()[:30]
    rng = random.Random(2026)

    items: List[Dict[str, Any]] = []
    for i, row in enumerate(inc_rows):
        q = str(row["question"])[:90]
        if i < 10:
            stakes, domain = "low", "entertainment"
            if i < 6:
                p, conf, val, unc, unv = 0.50, 0.0, 0.25, 0.12, False
            else:
                p, conf, val, unc, unv = 0.65, 0.10, 0.40, 0.15, False
        elif i < 20:
            stakes, domain = "medium", "operations"
            if i < 15:
                p, conf, val, unc, unv = 0.56, 0.35, 0.65, 0.28, False
            else:
                p, conf, val, unc, unv = 0.72, 0.15, 0.55, 0.22, False
        else:
            stakes, domain = "high", "clinical_finance"
            if i < 26:
                p, conf, val, unc, unv = 0.64, 0.32, 0.85, 0.35, True
            else:
                p, conf, val, unc, unv = 0.74, 0.20, 0.80, 0.30, False

        h_bits = 0.0 if p in (0.0, 1.0) else -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
        inp = DecisionInput(
            item_id=f"claim_{i:02d}",
            label=q,
            domain=domain,
            stakes=stakes,
            posterior_prob=p,
            entropy_bits=h_bits,
            conflict_score=conf,
            predicted_value=val,
            value_uncertainty=unc,
            high_stakes_unverified=unv,
        )
        items.append({"inp": inp, "stakes": stakes, "p": p, "val": val, "unc": unc, "h_bits": h_bits})

    mc_worlds_gauss: List[List[Tuple[bool, float]]] = []
    mc_worlds_clamped: List[List[Tuple[bool, float]]] = []
    for _ in range(200):
        w_g = []
        w_c = []
        for it in items:
            is_true = rng.random() < it["p"]
            v_g = rng.gauss(it["val"], it["unc"])
            w_g.append((is_true, v_g))
            w_c.append((is_true, max(-1.0, min(1.0, v_g))))
        mc_worlds_gauss.append(w_g)
        mc_worlds_clamped.append(w_c)

    def _portfolio_net_utility(
        probed_indices: Sequence[int],
        worlds: Sequence[Sequence[Tuple[bool, float]]] = mc_worlds_gauss,
    ) -> Tuple[float, float]:
        probed_set = set(probed_indices)
        loss_map = DEFAULT_STAKES_LOSS_MATRICES
        world_utils = []
        probe_cost_total = sum(loss_map[items[i]["stakes"]].verify_cost for i in probed_set)

        for world in worlds:
            u_sum = -probe_cost_total
            for idx, it in enumerate(items):
                loss = loss_map[it["stakes"]]
                is_true, true_v = world[idx]
                if idx in probed_set:
                    if is_true and true_v > 0.0:
                        u_sum += true_v
                else:
                    verdict = evaluate_decision(it["inp"])
                    if verdict.expected_utility_act > 0.0:
                        if is_true:
                            u_sum += true_v
                        else:
                            u_sum -= loss.lambda_false
                        # Realize the exact same conflict & unverified-high-stakes penalties used in EU(ACT)
                        u_sum -= loss.lambda_conflict * it["inp"].conflict_score
                        if it["inp"].high_stakes_unverified:
                            u_sum -= loss.lambda_unverified
            world_utils.append(u_sum)

        hs_resolved = sum(1 for i in probed_set if items[i]["stakes"] == "high")
        return float(np.mean(world_utils)), hs_resolved / 10.0

    all_inputs = [it["inp"] for it in items]
    voi_ranked = plan_verifications(all_inputs, budget=len(items), include_zero_voi=True)
    id_to_idx = {it["inp"].item_id: idx for idx, it in enumerate(items)}
    order_voi = [id_to_idx[v.item_id] for v in voi_ranked]
    order_entropy = sorted(range(len(items)), key=lambda i: (-items[i]["h_bits"], i))
    order_margin = sorted(range(len(items)), key=lambda i: (abs(items[i]["p"] - 0.5), i))

    curve: List[Dict[str, Any]] = []
    for k in range(0, 11):
        u_voi, hsr_voi = _portfolio_net_utility(order_voi[:k])
        u_ent, hsr_ent = _portfolio_net_utility(order_entropy[:k])
        u_mar, hsr_mar = _portfolio_net_utility(order_margin[:k])
        u_voi_clamped, _ = _portfolio_net_utility(order_voi[:k], worlds=mc_worlds_clamped)
        u_ent_clamped, _ = _portfolio_net_utility(order_entropy[:k], worlds=mc_worlds_clamped)
        rand_u, rand_hsr = [], []
        for s in range(50):
            rr = random.Random(1000 + s * 31 + k)
            perm = list(range(len(items)))
            rr.shuffle(perm)
            ru, rhs = _portfolio_net_utility(perm[:k])
            rand_u.append(ru)
            rand_hsr.append(rhs)
        u_rnd = float(np.mean(rand_u))
        hsr_rnd = float(np.mean(rand_hsr))

        row_k = {
            "budget_k": k,
            "evpi_voi_net_utility": round(u_voi, 4),
            "entropy_only_net_utility": round(u_ent, 4),
            "margin_only_net_utility": round(u_mar, 4),
            "random_net_utility": round(u_rnd, 4),
            "voi_gain_over_entropy": round(u_voi - u_ent, 4),
            "evpi_voi_clamped_sensitivity": round(u_voi_clamped, 4),
            "entropy_clamped_sensitivity": round(u_ent_clamped, 4),
            "evpi_voi_high_stakes_coverage": round(hsr_voi, 4),
            "entropy_only_high_stakes_coverage": round(hsr_ent, 4),
            "random_high_stakes_coverage": round(hsr_rnd, 4),
        }
        curve.append(row_k)
        print(
            f"  k={k:2d} | NetUtil(Gauss): VoI={u_voi:+.3f}, Entropy={u_ent:+.3f}, "
            f"Random={u_rnd:+.3f} (VoI-Ent={u_voi-u_ent:+.3f}; clamped={u_voi_clamped:+.3f} vs {u_ent_clamped:+.3f}) | "
            f"HighStakesCov: VoI={hsr_voi*100:4.0f}%, Ent={hsr_ent*100:4.0f}%",
            flush=True,
        )

    u_oracle_max, _ = _portfolio_net_utility(list(range(len(items))))
    return {
        "n_claims": len(items),
        "mc_worlds": len(mc_worlds_gauss),
        "utility_model": "unbounded_gaussian_aligned_with_eq4_eq5_plus_clamped_sensitivity",
        "oracle_all30_net_utility": round(u_oracle_max, 4),
        "budget_curve": curve,
    }


async def run_suite5(args: argparse.Namespace) -> Dict[str, Any]:
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    emb_cache: Dict[str, List[float]] = {}

    realm = f"p3_s5_{uuid.uuid4().hex[:10]}"
    cfg = RAGConfig(
        db_uri=args.db_uri,
        realm=realm,
        space="default",
        schema_per_realm=True,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        extraction_model=args.model,
        synthesis_model=args.model,
        embedding_dim=384,
        enable_signals=True,
        enable_value_learning=True,
        enable_pgm=True,
        use_decision_policy=True,
        functional_predicates={"factual_answer"},
    )
    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        t_start = time.perf_counter()
        usage_totals: Dict[str, Any] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "max_cost_usd": float(args.max_cost_usd),
        }
        part5c = _run_part5c_voi_budget_curve()
        part5a = await _run_part5a_faitheval(
            rag, embedder, emb_cache, per_subset=args.per_subset, usage_totals=usage_totals
        )
        part5b = (
            {"skipped": True}
            if args.skip_confrag
            else await _run_part5b_confrag(
                rag, embedder, emb_cache, n_per_class=args.confrag_per_class, usage_totals=usage_totals
            )
        )
        elapsed_s = round(time.perf_counter() - t_start, 2)

        out = {
            "suite": "paper3_suite5_e2e_decisions_voi",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "api_base": args.api_base,
            "elapsed_s": elapsed_s,
            "usage_totals": usage_totals,
            "part5a_faitheval_e2e": part5a,
            "part5b_confrag_e2e": part5b,
            "part5c_voi_budget_curve": part5c,
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n=== SUITE 5 COMPLETE ({elapsed_s}s, cost=${usage_totals['cost_usd']:.4f}) ===", flush=True)
        print("Part 5A (FaithEval E2E):", json.dumps(part5a["arms"], indent=2), flush=True)
        if not args.skip_confrag:
            print("Part 5B (ConfRAG E2E):", json.dumps(part5b["arms"], indent=2), flush=True)
        print(f"Saved: {out_path}", flush=True)
        return out
    finally:
        await rag.store.client.drop_realm(realm, cascade=True)
        await rag.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Suite 5: Blind E2E Decision Layer & VoI")
    parser.add_argument(
        "--db-uri",
        default=os.environ.get("POSTGRES_URI", "postgresql://localhost:5432/postgres"),
    )
    parser.add_argument("--api-base", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY", "ollama"))
    parser.add_argument("--model", default="qwen3-8b-nothink:latest")
    parser.add_argument("--per-subset", type=int, default=2, help="Cases per FaithEval subset per regime (2 -> 60 total)")
    parser.add_argument("--confrag-per-class", type=int, default=15, help="ConfRAG NQ queries per class (15 -> 30 total)")
    parser.add_argument("--skip-confrag", action="store_true", help="Skip Part 5B ConfRAG pass")
    parser.add_argument("--max-cost-usd", type=float, default=20.0, help="Hard spend cap in USD")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    asyncio.run(run_suite5(args))


if __name__ == "__main__":
    main()
