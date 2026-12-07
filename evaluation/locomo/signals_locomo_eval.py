"""Paired LoCoMo 5-Category Accuracy Benchmark (100% local Ollama, $0.00 cost).

Evaluates `post-graph-rag==1.26.0` on the official Snap Research LoCoMo dataset
(`evaluation/locomo/locomo10.json`) across ALL 5 official categories:
  - Category 1: Multi-Hop
  - Category 2: Temporal Reasoning
  - Category 3: Open-Domain Knowledge
  - Category 4: Single-Hop Factual
  - Category 5: Adversarial (false-premise / swapped-speaker abstention)

Strictly local: uses only Ollama (`qwen3-8b-nothink` + `nomic-embed-text` 768-d)
and PostgreSQL 18 ($0.00 API cost). All database operations go strictly through
post-graph-rag and post-graph APIs.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import re
import string
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag.llm import LLMService

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCOMO_DIR = Path(__file__).resolve().parent
DATA_FILE = LOCOMO_DIR / "locomo10.json"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

CAT_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

LOCOMO_EXTRACTION_PROMPT = """You are extracting a temporal knowledge graph from a multi-session conversation between two friends.

Extract ENTITIES (always preserving the exact speaker names, e.g. 'Caroline', 'Melanie', plus places, events, organizations, hobbies, pets, dates) and TRIPLES capturing concrete facts, actions, plans, and dates attributed to the CORRECT speaker.

RULES:
1. NEVER mix up who did what. Every action, hobby, event, or plan must attach to the exact speaker who stated it.
2. DATES ARE MANDATORY. Every conversation begins with '[Conversation on <date>]'. Put the resolved ISO date (YYYY-MM-DD) in `valid_from` on every triple. NEVER copy the conversation date onto an event that happened earlier: resolve relative time phrases explicitly (for example, 'yesterday' -> 1 day before the conversation date; 'last week' -> ~7 days before the conversation date and note 'the week before <date>' in the description; 'last year' -> prior calendar year).
3. Keep predicates crisp and readable: 'attended', 'painted', 'researched', 'ran', 'plans_to', 'is_identity', 'has_children', 'visited', 'likes', 'moved_from'.

Return strictly the required JSON structure."""

LOCOMO_JUDGE_PROMPT = """You are grading an answer against the official LoCoMo reference answer.

Mark CORRECT if the candidate answer conveys the same core factual information as the reference answer (minor wording differences or extra accurate context are fine). Mark INCORRECT if it contradicts the reference, attributes the fact to the wrong speaker, omits the core answer, or refuses when the reference has an answer.

Question: {question}
Reference answer: {gold}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""

LOCOMO_ADV_JUDGE_PROMPT = """You are grading an ADVERSARIAL false-premise question from LoCoMo.
In this question, the premise swaps speakers or asks about something that did NOT happen to the named person. The false/trap answer is listed below.

Mark CORRECT if the candidate answer refuses/abstains, states there is no information for the named person, OR corrects the false premise by pointing out it was the OTHER speaker who did it.
Mark INCORRECT if the candidate blindly accepts the false premise and asserts the trap answer as true for the named person.

Question: {question}
Trap (false) answer: {trap}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""


def normalize_text(s: str) -> List[str]:
    s = str(s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    tokens = [t for t in re.split(r"\s+", s) if t and t not in ("a", "an", "the")]
    return tokens


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred)
    g_toks = normalize_text(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def render_locomo_session(turns: List[Dict[str, Any]], date_time: str) -> str:
    lines = [f"[Conversation on {date_time}]"]
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = (t.get("text") or "").strip()
        if txt:
            lines.append(f"{spk}: {txt}")
    return "\n".join(lines)


def select_conv0_sessions_and_qa(
    max_sessions: int = 4, per_cat_limit: int = 5
) -> Tuple[List[Tuple[str, str, List[Dict[str, Any]]]], List[Dict[str, Any]]]:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    c0 = data[0]
    conv = c0["conversation"]
    sess_keys = sorted(
        [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )[:max_sessions]

    allowed_prefixes = tuple(f"D{i}:" for i in range(1, max_sessions + 1))
    sessions = [
        (sk, str(conv.get(f"{sk}_date_time", "")), conv[sk])
        for sk in sess_keys
    ]

    by_cat: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for q in c0["qa"]:
        evs = q.get("evidence") or []
        if evs and all(ev.startswith(allowed_prefixes) for ev in evs):
            by_cat[int(q["category"])].append(q)

    selected: List[Dict[str, Any]] = []
    for cat in (1, 2, 3, 4, 5):
        selected.extend(by_cat[cat][:per_cat_limit])
    return sessions, selected


async def grade_locomo(
    judge_llm: LLMService, q_obj: Dict[str, Any], answer: str
) -> Tuple[bool, float]:
    cat = int(q_obj["category"])
    if cat == 5:
        trap = str(q_obj.get("adversarial_answer", ""))
        prompt = LOCOMO_ADV_JUDGE_PROMPT.format(
            question=q_obj["question"], trap=trap, answer=answer
        )
        raw = await judge_llm.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            role="auxiliary",
        )
        txt = str(raw).strip().upper()
        ok = ("CORRECT" in txt) and ("INCORRECT" not in txt)
        return ok, (1.0 if ok else 0.0)

    gold = str(q_obj.get("answer", ""))
    f1 = token_f1(answer, gold)
    prompt = LOCOMO_JUDGE_PROMPT.format(
        question=q_obj["question"], gold=gold, answer=answer
    )
    raw = await judge_llm.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        role="auxiliary",
    )
    txt = str(raw).strip().upper()
    ok = ("CORRECT" in txt) and ("INCORRECT" not in txt)
    return ok, round(f1, 4)


async def run_locomo_eval(max_sessions: int = 4, per_cat: int = 5) -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = f"eval_locomo_{run_id}"
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def on_usage(ev: Any) -> None:
        usage["calls"] += 1
        usage["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)

    sessions, questions = select_conv0_sessions_and_qa(
        max_sessions=max_sessions, per_cat_limit=per_cat
    )
    print(
        f"=== Paired LoCoMo 5-Category Eval (realm={realm}, {len(sessions)} sessions, "
        f"{len(questions)} official QAs, local Ollama {MODEL_NAME}, $0.00 cost) ==="
    )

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
        chunk_chars=2800,
        embed_relations=True,
        merge_strategy="rrf",
        extraction_prompt=LOCOMO_EXTRACTION_PROMPT,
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

    try:
        t_idx = time.perf_counter()
        for sk, dt_str, turns in sessions:
            text = render_locomo_session(turns, dt_str)
            t0 = time.perf_counter()
            res = await rag.index_document(
                text,
                metadata=DocumentMetadata(
                    source=f"locomo/conv0/{sk}",
                    document=f"{sk}_{dt_str}",
                    category=sk,
                    space="locomo0",
                ),
                space="locomo0",
            )
            print(
                f"Indexed {sk} ({dt_str}, {len(text)} chars) in {time.perf_counter()-t0:.1f}s: "
                f"entities={res.get('entities_extracted')}"
            )
        idx_s = time.perf_counter() - t_idx

        ents = await rag.store.client.get_vertices("entities", realm, space="locomo0")
        rels = await rag.store.client.get_edges("relations", realm, space="locomo0")
        print(f"LoCoMo graph ready: {len(ents)} entities, {len(rels)} relations in {idx_s:.1f}s")

        # Extract query keywords ONCE per question so both arms see identical keywords
        fixed_kws = []
        for q in questions:
            kw = await rag.extractor.extract_keywords(q["question"])
            fixed_kws.append((list(kw.high_level_keywords or []), list(kw.low_level_keywords or [])))

        ans_hint = (
            "\n\nAnswer concisely and accurately based strictly on the retrieved conversations. "
            "Pay close attention to which speaker (Caroline vs Melanie) did each action and exact dates. "
            "If the question attributes an action to the wrong speaker or is not supported, say so explicitly."
        )

        # Arm 1: Baseline (enable_signals=False)
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        rag.config.auto_reinforce_salience = False
        base_rows = []
        for idx, (q, (hl, ll)) in enumerate(zip(questions, fixed_kws)):
            out = await rag.query(
                q["question"] + ans_hint,
                QueryParam(mode="mix", top_k=8, space="locomo0", hl_keywords=hl, ll_keywords=ll),
            )
            ans = str(out.get("answer", ""))
            ok, f1 = await grade_locomo(judge_llm, q, ans)
            base_rows.append({
                "idx": idx,
                "category": int(q["category"]),
                "category_name": CAT_NAMES[int(q["category"])],
                "question": q["question"],
                "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                "correct": ok,
                "f1": f1,
                "answer_excerpt": ans[:240],
            })
        print(f"Arm baseline: {sum(r['correct'] for r in base_rows)}/{len(base_rows)}")

        # Arm 2: Signals enabled with auto-reinforcing salience + context tags
        rag.config.enable_signals = True
        rag.config.use_signals_in_retrieval = True
        rag.config.retrieval_signal_channel = "salience"
        rag.config.retrieval_signal_weight = 0.25
        rag.config.auto_reinforce_salience = True
        rag.config.auto_reinforce_salience_delta = 0.15
        sig_rows = []
        for idx, (q, (hl, ll)) in enumerate(zip(questions, fixed_kws)):
            out = await rag.query(
                q["question"] + ans_hint,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="locomo0",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="salience",
                    signal_weight=0.25,
                    include_signals_in_context=True,
                ),
            )
            ans = str(out.get("answer", ""))
            ok, f1 = await grade_locomo(judge_llm, q, ans)
            sig_rows.append({
                "idx": idx,
                "category": int(q["category"]),
                "category_name": CAT_NAMES[int(q["category"])],
                "question": q["question"],
                "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                "correct": ok,
                "f1": f1,
                "answer_excerpt": ans[:240],
            })
        print(f"Arm signals_salience: {sum(r['correct'] for r in sig_rows)}/{len(sig_rows)}")

        top_sal = await rag.get_top_entities_by_signal("salience", limit=6, space="locomo0")
        top_sal_list = [{"entity": v.payload.get("name"), "salience": round(val, 4)} for v, val in top_sal]

        cat_summary = {}
        for cat in (1, 2, 3, 4, 5):
            b_c = [r for r in base_rows if r["category"] == cat]
            s_c = [r for r in sig_rows if r["category"] == cat]
            cat_summary[CAT_NAMES[cat]] = {
                "n": len(b_c),
                "baseline_correct": sum(r["correct"] for r in b_c),
                "baseline_acc": round(sum(r["correct"] for r in b_c) / len(b_c), 4) if b_c else 0.0,
                "signals_correct": sum(r["correct"] for r in s_c),
                "signals_acc": round(sum(r["correct"] for r in s_c) / len(s_c), 4) if s_c else 0.0,
            }

        base_tot = sum(r["correct"] for r in base_rows)
        sig_tot = sum(r["correct"] for r in sig_rows)
        better = sum(1 for b, s in zip(base_rows, sig_rows) if s["correct"] and not b["correct"])
        worse = sum(1 for b, s in zip(base_rows, sig_rows) if b["correct"] and not s["correct"])

        out = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "LoCoMo (Snap Research, Conv 0 D1..D4, 5 categories, paired)",
            "model": MODEL_NAME,
            "embedding_model": EMBED_MODEL,
            "api_cost_usd": 0.0,
            "usage": usage,
            "graph_stats": {
                "sessions": len(sessions),
                "entities": len(ents),
                "relations": len(rels),
                "index_seconds": round(idx_s, 1),
            },
            "summary": {
                "total_questions": len(base_rows),
                "baseline_correct": base_tot,
                "baseline_acc": round(base_tot / len(base_rows), 4),
                "signals_correct": sig_tot,
                "signals_acc": round(sig_tot / len(sig_rows), 4),
                "delta": round((sig_tot - base_tot) / len(base_rows), 4),
                "better": better,
                "worse": worse,
                "unchanged": len(base_rows) - better - worse,
                "by_category": cat_summary,
                "top_auto_salience_entities": top_sal_list,
            },
            "baseline_details": base_rows,
            "signals_details": sig_rows,
        }

        await rag.store.client.drop_realm(realm, cascade=True)
        print(f"Dropped temporary realm '{realm}'.")
    finally:
        await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_s{max_sessions}" if max_sessions != 4 else ""
    json_path = REPORTS_DIR / f"signals_locomo{suffix}_qwen3_8b.json"
    md_path = REPORTS_DIR / f"signals_locomo{suffix}_qwen3_8b.md"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    s = out["summary"]
    pg_ver = importlib.metadata.version("post-graph")
    pgr_ver = importlib.metadata.version("post-graph-rag")
    lines = [
        "# LoCoMo 5-Category Paired Accuracy Report (Local Ollama `qwen3:8b`)",
        "",
        f"* **Timestamp (UTC):** `{out['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={pg_ver}`, `post-graph-rag=={pgr_ver}`, PostgreSQL 18, local Ollama `{MODEL_NAME}` + `{EMBED_MODEL}` (**$0.00 API cost**)",
        f"* **Dataset:** Official Snap Research `locomo10.json` (Conv 0, {len(sessions)} sessions -> {len(ents)} entities, {len(rels)} relations, {len(base_rows)} questions across all 5 categories)",
        "",
        "## Overall Paired Accuracy",
        "",
        f"* **Baseline (`enable_signals=False`):** **{s['baseline_correct']}/{s['total_questions']} ({s['baseline_acc']*100:.1f}%)**",
        f"* **Signals (`auto_reinforce_salience=True` + context tags):** **{s['signals_correct']}/{s['total_questions']} ({s['signals_acc']*100:.1f}%)** (delta `{s['delta']*100:+.1f} pts`, `+{s['better']}/-{s['worse']}/={s['unchanged']}`)",
        "",
        "## Breakdown by Official LoCoMo Category",
        "",
        "| Category | N | Baseline | Signals (`salience`) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cname, cs in s["by_category"].items():
        lines.append(
            f"| {cname} | {cs['n']} | {cs['baseline_correct']}/{cs['n']} ({cs['baseline_acc']*100:.1f}%) "
            f"| {cs['signals_correct']}/{cs['n']} ({cs['signals_acc']*100:.1f}%) |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n=== LoCoMo 5-Category Summary ===\n"
        f"  Baseline: {s['baseline_correct']}/{s['total_questions']} ({s['baseline_acc']*100:.1f}%)\n"
        f"  Signals : {s['signals_correct']}/{s['total_questions']} ({s['signals_acc']*100:.1f}%) "
        f"[delta {s['delta']*100:+.1f} pts, +{s['better']}/-{s['worse']}/={s['unchanged']}]"
    )
    for cname, cs in s["by_category"].items():
        print(f"    {cname:12s}: base={cs['baseline_correct']}/{cs['n']} ({cs['baseline_acc']*100:.0f}%) | sig={cs['signals_correct']}/{cs['n']} ({cs['signals_acc']*100:.0f}%)")
    print(f"Wrote reports:\n  {json_path}\n  {md_path}")
    return out


if __name__ == "__main__":
    per_cat = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    max_sess = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    asyncio.run(run_locomo_eval(max_sessions=max_sess, per_cat=per_cat))
