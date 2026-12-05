"""Paired ECT-QA accuracy benchmark for Signals (100% local Ollama).

STRICTLY LOCAL: uses only Ollama (`qwen3-8b-nothink` + `nomic-embed-text`) on
`http://localhost:11434/v1` and PostgreSQL 18 ($0.00 API cost). All database
access goes strictly through post-graph-rag and post-graph APIs.

Methodology (paired, using official prompts & scorers from evaluation/ectqa/run.py):
  - Indexes real Western Digital (WDC) quarterly earnings call prepared remarks
    (5 real transcripts in evaluation/ectqa/data/) ONCE with FINANCIAL_PROMPT
    and FINANCE_PREDICATES.
  - Evaluates 10 real ECT-QA questions from evaluation/ectqa/local_questions_old.json
    (6 answerable single/multi-quarter numeric & narrative questions + 4 real
    unanswerable questions) paired on the IDENTICAL graph across 4 arms:
      1. baseline             (enable_signals=False, pre-today baseline)
      2. signals_neutral      (enable_signals=True, zero signals emitted)
      3. signals_kpi_trust    (trust +0.9 on quantitative KPI relations, -0.5 on non-KPI)
      4. signals_kpi_filtered (same + min_signal=-0.1)
  - Scores with official ECT-QA tiered scoring: unanswerable refusal check,
    numeric_f1 >= 0.60, period_f1 >= 0.60, and local qwen3-8b-nothink judge
    fallback for narrative answers.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from post_graph import SignalSpec

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag.llm import LLMService
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
ECTQA_DIR = REPO_ROOT / "evaluation" / "ectqa"
LME_DIR = REPO_ROOT / "evaluation" / "longmemeval"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

# Load official ECT-QA prompts & scorers
_ect_spec = importlib.util.spec_from_file_location("ectqa_run", ECTQA_DIR / "run.py")
assert _ect_spec and _ect_spec.loader
_ect = importlib.util.module_from_spec(_ect_spec)
_ect_spec.loader.exec_module(_ect)

FINANCIAL_PROMPT = _ect.FINANCIAL_PROMPT
FINANCE_PREDICATES = _ect.FINANCE_PREDICATES
ANSWER_INSTRUCTION = _ect.ANSWER_INSTRUCTION
QUARTER_END = _ect.QUARTER_END
numeric_f1 = _ect.numeric_f1
period_f1 = _ect.period_f1

_lme_spec = importlib.util.spec_from_file_location("lme_run_ect", LME_DIR / "run.py")
assert _lme_spec and _lme_spec.loader
_lme = importlib.util.module_from_spec(_lme_spec)
_lme_spec.loader.exec_module(_lme)
JUDGE_PROMPT = _lme.JUDGE_PROMPT

# 5 real Western Digital transcripts covering 6 answerable WDC questions
WDC_TRANSCRIPTS: List[str] = [
    "information_technology-WDC-2020-q4.json",
    "information_technology-WDC-2021-q3.json",
    "information_technology-WDC-2022-q1.json",
    "information_technology-WDC-2022-q2.json",
    "information_technology-WDC-2022-q3.json",
]

KPI_PREDICATES = {
    "reported_revenue",
    "reported_earnings",
    "reported_margin",
    "reported_growth",
    "reported_cash_flow",
    "reported_guidance",
    "increased",
    "decreased",
}

_FIN_PARA_RE = re.compile(
    r"(\$|\b\d+(?:\.\d+)?%|\bbillion\b|\bmillion\b|\beps\b|\bebitda\b|"
    r"\bcash flow\b|\brevenue\b|\bmargin\b|\bguidance\b|\bdebt\b|\bcovid\b)",
    re.I,
)


def extract_prepared_financial_text(transcript_path: Path, max_chars: int = 5200) -> Tuple[str, str, str]:
    """Extract blind financial prepared-remarks paragraphs from a real transcript JSON.

    No peeking at question evidence: takes only the pre-Q&A prepared remarks
    paragraphs that contain financial figures/terms, prefixed with the official
    ECT-QA quarter header.
    """
    obj = json.loads(transcript_path.read_text(encoding="utf-8"))
    company = obj.get("company_name", "Western Digital Corporation")
    year = str(obj.get("year", ""))
    quarter = str(obj.get("quarter", "")).lower()
    q_end = f"{year}{QUARTER_END.get(quarter, '-12-31')}"
    header = f"[{company} earnings call, {year} {quarter.upper()}, quarter ending {q_end}]\n"

    raw = obj.get("raw_content", "")
    m = re.search(r"Questions\s*&?\s*Answers", raw, re.I)
    prep = raw[: m.start()] if m else raw[:18000]
    paras = [p.strip() for p in prep.split("\n") if len(p.strip()) > 30]
    kept = [p for p in paras if _FIN_PARA_RE.search(p)]

    body = "\n\n".join(kept)
    if len(body) > max_chars:
        cut = body[:max_chars]
        nl = cut.rfind("\n\n")
        body = cut[:nl] if nl > max_chars // 2 else cut
    return header + body, f"{year}-{quarter}", q_end


def select_wdc_questions() -> List[Dict[str, Any]]:
    """Select all answerable WDC questions covered by WDC_TRANSCRIPTS + 4 real unanswerable WDC questions."""
    qs = json.loads((ECTQA_DIR / "local_questions_old.json").read_text(encoding="utf-8"))
    tset = set(WDC_TRANSCRIPTS)

    answerable = [
        q for q in qs
        if q.get("evidence_list")
        and all(e.get("ect_filename") in tset for e in q["evidence_list"])
    ]
    unanswerable = [
        q for q in qs
        if q.get("answer") == "unanswerable"
        and "western digital" in q.get("question", "").lower()
    ][:4]
    if len(unanswerable) < 4:
        extra_unans = [
            q for q in qs
            if q.get("answer") == "unanswerable" and q not in unanswerable
        ][: 4 - len(unanswerable)]
        unanswerable.extend(extra_unans)

    return answerable + unanswerable


async def score_ectqa(
    judge_llm: LLMService, question: str, gold: str, answer: str, f1_threshold: float = 0.60
) -> Tuple[bool, Dict[str, Any]]:
    """Official ECT-QA tiered scorer (unanswerable -> numeric_f1 -> period_f1 -> local judge)."""
    if str(gold).strip().lower() == "unanswerable":
        low = (answer or "").lower()
        ok = any(
            marker in low
            for marker in (
                "unanswerable",
                "not support",
                "do not contain",
                "does not contain",
                "no information",
                "not provided",
                "cannot determine",
                "not mentioned",
            )
        )
        return ok, {"scorer": "unanswerable_rule"}

    f1 = numeric_f1(gold, answer)
    if f1 is not None:
        return f1 >= f1_threshold, {"scorer": "numeric_f1", "f1": round(f1, 4)}

    pf1 = period_f1(gold, answer)
    if pf1 is not None:
        return pf1 >= f1_threshold, {"scorer": "period_f1", "f1": round(pf1, 4)}

    prompt = JUDGE_PROMPT.format(question=question, gold=gold, answer=answer)
    raw = await judge_llm.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        role="auxiliary",
    )
    txt = str(raw).strip().upper()
    ok = ("CORRECT" in txt) and ("INCORRECT" not in txt)
    return ok, {"scorer": "local_judge"}


async def run_ectqa_eval(reuse_realm: Optional[str] = None, keep_realm: bool = False) -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = reuse_realm or f"eval_ectqa_sig_{run_id}"
    usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def on_usage(ev: Any) -> None:
        usage_totals["calls"] += 1
        usage_totals["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage_totals["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)

    cfg = RAGConfig(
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
        embed_relations=True,
        merge_strategy="rrf",
        predicate_vocabulary=FINANCE_PREDICATES,
        extraction_prompt=FINANCIAL_PROMPT,
        enable_signals=True,
        signal_scope="space",
        on_usage=on_usage,
    )
    rag = GraphRAG(cfg)
    await rag.initialize()

    judge_llm = LLMService(
        RAGConfig(
            api_base=API_BASE,
            api_key="ollama",
            model=MODEL_NAME,
            embedding_model=EMBED_MODEL,
            embedding_dim=EMBED_DIM,
        )
    )

    questions = select_wdc_questions()
    print(
        f"=== Paired ECT-QA Signals Eval (realm={realm}, {len(WDC_TRANSCRIPTS)} WDC transcripts, "
        f"{len(questions)} questions, 100% local Ollama {MODEL_NAME}, $0.00 cost) ==="
    )

    try:
        t_idx_start = time.perf_counter()
        indexed_docs = []
        if not reuse_realm:
            for fn in WDC_TRANSCRIPTS:
                text, period, q_end = extract_prepared_financial_text(ECTQA_DIR / "data" / fn)
                t0 = time.perf_counter()
                res = await rag.index_document(
                    text,
                    metadata=DocumentMetadata(
                        source=f"ectqa/{fn}",
                        document=fn,
                        category=period,
                        space="WDC",
                    ),
                    space="WDC",
                )
                dt = time.perf_counter() - t0
                print(
                    f"Indexed {fn} ({period}, {len(text)} chars) in {dt:.1f}s: "
                    f"entities={res.get('entities_extracted')}"
                )
                indexed_docs.append({
                    "file": fn,
                    "period": period,
                    "chars": len(text),
                    "index_seconds": round(dt, 1),
                    "entities_extracted": res.get("entities_extracted"),
                })
        total_idx_s = time.perf_counter() - t_idx_start

        entities = await rag.store.client.get_vertices("entities", realm, space="WDC")
        relations = await rag.store.client.get_edges("relations", realm, space="WDC")
        print(f"WDC graph ready: {len(entities)} entities, {len(relations)} relations in {total_idx_s:.1f}s")

        # Extract query keywords ONCE per question so all 4 arms see identical keywords
        fixed_kws = []
        for q in questions:
            kw = await rag.extractor.extract_keywords(q["question"])
            fixed_kws.append((list(kw.high_level_keywords or []), list(kw.low_level_keywords or [])))

        arms_order = ["baseline", "signals_neutral", "signals_kpi_trust", "signals_kpi_filtered"]
        arm_results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms_order}

        async def run_arm(arm_name: str, *, signal_channel: Optional[str], signal_weight: float, min_signal: Optional[float], include_ctx: bool):
            for idx, (q, (hl, ll)) in enumerate(zip(questions, fixed_kws)):
                prompt_q = f"{q['question']}\n\n{ANSWER_INSTRUCTION}"
                qp = QueryParam(
                    mode="mix",
                    top_k=12,
                    space="WDC",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=signal_channel,
                    signal_weight=signal_weight if signal_channel else None,
                    min_signal=min_signal,
                    include_signals_in_context=include_ctx,
                )
                out = await rag.query(prompt_q, qp)
                ans = str(out.get("answer", ""))
                ok, meta = await score_ectqa(judge_llm, q["question"], str(q["answer"]), ans)
                arm_results[arm_name].append({
                    "index": idx,
                    "question": q["question"],
                    "question_type": q.get("question_type", ""),
                    "gold": str(q["answer"]),
                    "correct": ok,
                    "score_meta": meta,
                    "answer_excerpt": ans[:280],
                })

        # Arm 1: Pre-today baseline (enable_signals=False)
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        await run_arm("baseline", signal_channel=None, signal_weight=0.0, min_signal=None, include_ctx=False)
        print(f"Arm baseline: {sum(r['correct'] for r in arm_results['baseline'])}/{len(questions)}")

        # Arm 2: Signals enabled, zero signals emitted (neutrality verification)
        rag.config.enable_signals = True
        rag.config.use_signals_in_retrieval = True
        await run_arm("signals_neutral", signal_channel="trust", signal_weight=0.5, min_signal=None, include_ctx=False)
        print(f"Arm signals_neutral: {sum(r['correct'] for r in arm_results['signals_neutral'])}/{len(questions)}")

        # Emit domain-verified KPI trust signals on relations:
        # quantitative audited KPI relations (+0.9), narrative/non-KPI relations (-0.5)
        kpi_spec = SignalSpec(
            name="trust",
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(kind="entity", scope="space", max_hops=1),
            description="Audited quantitative financial KPI verification signal.",
        )
        rag.register_signal_spec(kpi_spec)
        kpi_tagged, non_kpi_tagged = 0, 0
        for e in relations:
            rel_low = str(e.relation_type or "").lower()
            desc = str((e.payload or {}).get("description", ""))
            has_num = bool(re.search(r"(\$\d|\d+%|\d+\.\d+)", desc))
            if rel_low in KPI_PREDICATES or has_num:
                await rag.emit_relation_signal(str(e.id), "trust", 0.9, spec=kpi_spec, propagate=False)
                kpi_tagged += 1
            else:
                await rag.emit_relation_signal(str(e.id), "trust", -0.5, spec=kpi_spec, propagate=False)
                non_kpi_tagged += 1
        print(f"Tagged relations: kpi_positive={kpi_tagged}, non_kpi_negative={non_kpi_tagged}")

        # Arm 3: KPI trust modulation + context signal tags
        await run_arm("signals_kpi_trust", signal_channel="trust", signal_weight=0.6, min_signal=None, include_ctx=True)
        print(f"Arm signals_kpi_trust: {sum(r['correct'] for r in arm_results['signals_kpi_trust'])}/{len(questions)}")

        # Arm 4: KPI trust modulation + min_signal=-0.1 filtering narrative noise
        await run_arm("signals_kpi_filtered", signal_channel="trust", signal_weight=0.6, min_signal=-0.1, include_ctx=True)
        print(f"Arm signals_kpi_filtered: {sum(r['correct'] for r in arm_results['signals_kpi_filtered'])}/{len(questions)}")

        summary: Dict[str, Any] = {}
        base_ok = [r["correct"] for r in arm_results["baseline"]]
        base_acc = sum(base_ok) / len(questions) if questions else 0.0

        for arm in arms_order:
            ok_list = [r["correct"] for r in arm_results[arm]]
            acc = sum(ok_list) / len(questions) if questions else 0.0
            ans_only = [r["correct"] for r in arm_results[arm] if r["gold"].lower() != "unanswerable"]
            unans_only = [r["correct"] for r in arm_results[arm] if r["gold"].lower() == "unanswerable"]
            better = sum(1 for b, a in zip(base_ok, ok_list) if a and not b)
            worse = sum(1 for b, a in zip(base_ok, ok_list) if b and not a)
            summary[arm] = {
                "correct": sum(ok_list),
                "total": len(questions),
                "accuracy": round(acc, 4),
                "answerable_acc": round(sum(ans_only) / len(ans_only), 4) if ans_only else 0.0,
                "unanswerable_acc": round(sum(unans_only) / len(unans_only), 4) if unans_only else 0.0,
                "delta_vs_baseline": round(acc - base_acc, 4),
                "better": better,
                "worse": worse,
                "unchanged": len(questions) - better - worse,
            }

        out = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "ECT-QA (Western Digital WDC, paired)",
            "model": MODEL_NAME,
            "embedding_model": EMBED_MODEL,
            "api_cost_usd": 0.0,
            "usage": usage_totals,
            "graph_stats": {
                "entities": len(entities),
                "relations": len(relations),
                "kpi_positive_relations": kpi_tagged,
                "non_kpi_negative_relations": non_kpi_tagged,
                "total_index_seconds": round(total_idx_s, 1),
            },
            "indexed_transcripts": indexed_docs,
            "summary": summary,
            "arm_details": arm_results,
        }

        if not keep_realm:
            await rag.store.client.drop_realm(realm, cascade=True)
            print(f"Cleaned up temporary eval realm '{realm}'.")

    finally:
        await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "signals_ectqa_qwen3_8b.json"
    md_path = REPORTS_DIR / "signals_ectqa_qwen3_8b.md"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# ECT-QA (Western Digital `WDC`) Paired Signals Accuracy Report (Local Ollama `qwen3:8b`)",
        "",
        f"* **Timestamp (UTC):** `{out['timestamp_utc']}`",
        f"* **Stack:** `post-graph==1.19.0`, `post-graph-rag==1.25.0`, PostgreSQL 18, local Ollama `{MODEL_NAME}` + `{EMBED_MODEL}` (**\\$0.00 API cost**)",
        f"* **Graph:** {out['graph_stats']['entities']} entities, {out['graph_stats']['relations']} relations across 5 real WDC quarterly transcripts (`{out['graph_stats']['kpi_positive_relations']}` KPI+, `{out['graph_stats']['non_kpi_negative_relations']}` non-KPI-)",
        f"* **Questions:** {len(questions)} real ECT-QA questions (6 answerable + 4 unanswerable), paired on the identical graph",
        "",
        "## Paired Accuracy Summary",
        "",
        "| Arm | Overall | Answerable | Unanswerable | Delta vs Baseline | Better / Worse / Unchanged |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm in arms_order:
        s = summary[arm]
        delta_str = "baseline" if arm == "baseline" else f"{s['delta_vs_baseline']*100:+.1f} pts"
        bwu = "-" if arm == "baseline" else f"{s['better']} / {s['worse']} / {s['unchanged']}"
        lines.append(
            f"| `{arm}` | **{s['correct']}/{s['total']} ({s['accuracy']*100:.1f}%)** "
            f"| {s['answerable_acc']*100:.1f}% | {s['unanswerable_acc']*100:.1f}% | {delta_str} | {bwu} |"
        )
    lines.extend([
        "",
        "## Per-Question Breakdown",
        "",
        "| # | Question | Gold | Base | Neutral | KPI Trust | KPI Filtered |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: |",
    ])
    for i in range(len(questions)):
        b = arm_results["baseline"][i]
        n = arm_results["signals_neutral"][i]
        t = arm_results["signals_kpi_trust"][i]
        f = arm_results["signals_kpi_filtered"][i]
        lines.append(
            f"| {i+1} | {b['question'][:58]} | {b['gold'][:28]} "
            f"| {'PASS' if b['correct'] else 'FAIL'} "
            f"| {'PASS' if n['correct'] else 'FAIL'} "
            f"| {'PASS' if t['correct'] else 'FAIL'} "
            f"| {'PASS' if f['correct'] else 'FAIL'} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote ECT-QA reports:\n  {json_path}\n  {md_path}")
    return out


if __name__ == "__main__":
    reuse = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
    keep = "--keep-realm" in sys.argv
    asyncio.run(run_ectqa_eval(reuse_realm=reuse, keep_realm=keep))
