"""v1.27.0 Batched Provenance, UPDATE-Only Tombstoning, and Vector Similarity Eval.

Runs a reproducible end-to-end evaluation against real PostgreSQL 18 (pgvector)
using strictly local Ollama embeddings (nomic-embed-text, 768-d, $0.00 cost,
zero cloud model calls, zero chat-LLM calls).

All database operations go strictly through post-graph-rag and post-graph APIs
(no raw SQL, no direct asyncpg usage).

Real corpus excerpts loaded verbatim from disk:
  - evaluation/sec_boeing/01_Boeing_10K_FY2006.txt
  - evaluation/sec_boeing/03_Boeing_10K_FY2018.txt
  - evaluation/sec_boeing/04_Boeing_10K_FY2020.txt
  - evaluation/sec_boeing/05_Boeing_10K_FY2024.txt
  - evaluation/corpus/Ada_Lovelace.txt
  - evaluation/corpus/Analytical_engine.txt

Verifies all 5 v1.27.0 production invariants on a disposable PostgreSQL 18 realm:
  1. Batched include_provenance=True source_doc_keys (100% precision & recall)
  2. Numeric distance & similarity consistency (|sim - (1 - dist)| < 1e-6) and
     monotonic ranking on chunks and entities
  3. Explicit metadata["doc_key"] deduplication (skip_unchanged_documents=True)
     and clean replacement on modified content
  4. UPDATE-only tombstone_document(): 0.0% stale chunk/entity/relation leak,
     shared entity/relation provenance shrinking to active filing only,
     sole-source entity dormancy, idempotency, and non-destructive row
     preservation verified via post-graph vertex reads
  5. Zero-leak cross-space isolation: tombstoning doc_keys in space A leaves
     identical doc_keys in space B 100% untouched
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from post_graph_rag import GraphRAG, QueryParam, RAGConfig
from post_graph_rag.extractor import Entity, ExtractionResult, Triple

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
CORPUS_DIR = REPO_ROOT / "evaluation" / "corpus"
REPORTS_DIR = REPO_ROOT / "reports"

API_BASE = "http://localhost:11434/v1"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
MODEL_NAME = "qwen3-8b-nothink"
DB_URI = "postgresql://localhost:5432/postgres"

SPACE_PRIMARY = "boeing_primary"
SPACE_MIRROR = "boeing_mirror"
SPACE_DEDUP = "corpus_dedup"


@dataclass(frozen=True)
class FilingSpec:
    doc_key: str
    filename: str
    era: str
    filing_date: str
    line_numbers: Tuple[int, ...]
    stale: bool
    extraction: ExtractionResult


def load_real_lines(path: Path, line_numbers: Sequence[int]) -> str:
    """Load exact 1-based real paragraphs (>= 40 chars) verbatim from a corpus file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    selected: List[str] = []
    for num in line_numbers:
        if num < 1 or num > len(lines):
            raise ValueError(f"Line {num} out of range for {path.name} ({len(lines)} lines)")
        para = lines[num - 1].strip()
        if len(para) < 40:
            raise ValueError(
                f"Line {num} in {path.name} is shorter than 40 chars ({len(para)}); "
                "select full paragraphs so paragraph_chunker preserves exact text."
            )
        selected.append(para)
    return "\n".join(selected)


def build_boeing_filing_specs() -> List[FilingSpec]:
    """Build the 4 real Boeing 10-K filing specs with verbatim structured extractions."""
    boeing_ent = Entity(
        name="Boeing",
        type="Organization",
        description=(
            "Global aerospace manufacturer of commercial jetliners, military "
            "aircraft, satellites, missile defense, and launch systems."
        ),
    )
    bca_ent = Entity(
        name="Commercial Airplanes",
        type="BusinessSegment",
        description="Boeing Commercial Airplanes (BCA) commercial jetliner business segment.",
    )
    kc46_ent = Entity(
        name="KC-46A Tanker",
        type="Program",
        description="Aerial refueling tanker development and production program with reach-forward losses.",
    )

    return [
        FilingSpec(
            doc_key="sec:boeing:10k:fy2006",
            filename="01_Boeing_10K_FY2006.txt",
            era="fy2006",
            filing_date="2006-12-31",
            line_numbers=(2, 6, 7, 15, 26),
            stale=True,
            extraction=ExtractionResult(
                entities=[
                    boeing_ent,
                    bca_ent,
                    Entity(
                        name="Rocketdyne",
                        type="BusinessUnit",
                        description="Propulsion business sold by Boeing IDS in 2005 for a $569 million net gain.",
                    ),
                    Entity(
                        name="AEW&C",
                        type="Program",
                        description="Airborne Early Warning and Control development program recording $770 million in charges in 2006.",
                    ),
                    Entity(
                        name="U.S. Department of Justice",
                        type="Regulator",
                        description="Federal agency involved in the 2006 global settlement with Boeing.",
                    ),
                ],
                triples=[
                    Triple(
                        subject="Boeing",
                        object="Commercial Airplanes",
                        predicate="operates",
                        description="Boeing operates the Commercial Airplanes segment, whose backlog grew 40% in 2006.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="Rocketdyne",
                        predicate="divested",
                        description="Boeing sold its Rocketdyne business in 2005 for a $569 million net gain.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="AEW&C",
                        predicate="recorded_charges_on",
                        description="Boeing recorded $770 million of charges on the AEW&C development program in 2006.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="U.S. Department of Justice",
                        predicate="settled_with",
                        description="Boeing recorded a non-deductible global settlement with the U.S. Department of Justice in 2006.",
                    ),
                ],
            ),
        ),
        FilingSpec(
            doc_key="sec:boeing:10k:fy2018",
            filename="03_Boeing_10K_FY2018.txt",
            era="fy2018",
            filing_date="2018-12-31",
            line_numbers=(2, 6, 12, 13),
            stale=True,
            extraction=ExtractionResult(
                entities=[
                    boeing_ent,
                    bca_ent,
                    kc46_ent,
                    Entity(
                        name="KLX Inc.",
                        type="Organization",
                        description="Aerospace parts distributor acquired by Boeing Global Services in 2018.",
                    ),
                    Entity(
                        name="T-X Trainer",
                        type="Program",
                        description="U.S. Air Force trainer competition won by Boeing BDS in 2018.",
                    ),
                ],
                triples=[
                    Triple(
                        subject="Boeing",
                        object="Commercial Airplanes",
                        predicate="operates",
                        description="Boeing operates Commercial Airplanes, whose revenues rose $2,701 million in 2018.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="KLX Inc.",
                        predicate="acquired",
                        description="Boeing Global Services acquired KLX Inc., driving higher 2018 parts revenue.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="T-X Trainer",
                        predicate="won_contract_for",
                        description="Boeing BDS won the T-X Trainer competition in 2018 with associated charges.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="KC-46A Tanker",
                        predicate="recorded_losses_on",
                        description="Boeing recorded $736 million in reach-forward losses on the KC-46A Tanker program in 2018.",
                    ),
                ],
            ),
        ),
        FilingSpec(
            doc_key="sec:boeing:10k:fy2020",
            filename="04_Boeing_10K_FY2020.txt",
            era="fy2020",
            filing_date="2020-12-31",
            line_numbers=(2, 3, 16, 17, 60),
            stale=True,
            extraction=ExtractionResult(
                entities=[
                    boeing_ent,
                    bca_ent,
                    kc46_ent,
                    Entity(
                        name="COVID-19 Pandemic",
                        type="Event",
                        description="Global pandemic causing an unprecedented shock to air travel demand and a 60% drop in 2020 passenger traffic.",
                    ),
                    Entity(
                        name="737 MAX Grounding",
                        type="Event",
                        description="Regulatory grounding of the 737 MAX causing $8,259 million in customer considerations and suspended deliveries.",
                    ),
                ],
                triples=[
                    Triple(
                        subject="Boeing",
                        object="Commercial Airplanes",
                        predicate="operates",
                        description="Boeing operates Commercial Airplanes, which incurred heavy losses in 2020.",
                    ),
                    Triple(
                        subject="COVID-19 Pandemic",
                        object="Commercial Airplanes",
                        predicate="disrupted",
                        description="The COVID-19 pandemic caused an unprecedented demand shock to Commercial Airplanes in 2020.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="737 MAX Grounding",
                        predicate="incurred_considerations_from",
                        description="Boeing recorded $8,259 million in customer considerations related to the 737 MAX grounding.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="KC-46A Tanker",
                        predicate="recorded_losses_on",
                        description="Boeing BDS recorded $1,320 million of charges on the KC-46A Tanker in 2020.",
                    ),
                ],
            ),
        ),
        FilingSpec(
            doc_key="sec:boeing:10k:fy2024",
            filename="05_Boeing_10K_FY2024.txt",
            era="fy2024",
            filing_date="2024-12-31",
            line_numbers=(2, 3, 5, 7, 17),
            stale=False,
            extraction=ExtractionResult(
                entities=[
                    boeing_ent,
                    bca_ent,
                    Entity(
                        name="IAM 751",
                        type="LaborUnion",
                        description="Machinists union whose 2024 work stoppage significantly reduced Boeing aircraft deliveries.",
                    ),
                    Entity(
                        name="Alaska Airlines",
                        type="Organization",
                        description="Airline operating the January 5, 2024 737-9 flight where a mid-exit door plug detached in flight.",
                    ),
                    Entity(
                        name="FAA",
                        type="Regulator",
                        description="Federal Aviation Administration that grounded and mandated inspections of 737-9 aircraft in January 2024.",
                    ),
                ],
                triples=[
                    Triple(
                        subject="Boeing",
                        object="Commercial Airplanes",
                        predicate="operates",
                        description="Boeing operates Commercial Airplanes, whose revenues decreased $11,040 million in 2024.",
                    ),
                    Triple(
                        subject="IAM 751",
                        object="Commercial Airplanes",
                        predicate="paused_production_at",
                        description="The IAM 751 work stoppage significantly reduced Commercial Airplanes deliveries in late 2024.",
                    ),
                    Triple(
                        subject="FAA",
                        object="Alaska Airlines",
                        predicate="grounded_aircraft_for",
                        description="Following the January 5, 2024 Alaska Airlines 737-9 incident, the FAA grounded 737-9 aircraft.",
                    ),
                    Triple(
                        subject="Boeing",
                        object="IAM 751",
                        predicate="negotiated_contract_with",
                        description="Boeing ratified a new contract with IAM 751 in 2024 that impacted financial results.",
                    ),
                ],
            ),
        ),
    ]


EVAL_QUERIES: List[Dict[str, Any]] = [
    {
        "id": "q_fy2006_rocketdyne",
        "question": "What happened with Boeing Rocketdyne sale, AEW&C charges, and the U.S. Department of Justice settlement in 2006?",
        "hl_keywords": ["divestiture", "settlement", "development charges"],
        "ll_keywords": ["Boeing", "Rocketdyne", "AEW&C", "U.S. Department of Justice"],
        "expected_top_doc_before": "sec:boeing:10k:fy2006",
    },
    {
        "id": "q_fy2018_klx_tx",
        "question": "How did the KLX Inc. acquisition, T-X Trainer competition, and KC-46A Tanker losses affect Boeing in 2018?",
        "hl_keywords": ["acquisition", "defense contracts", "reach-forward losses"],
        "ll_keywords": ["Boeing", "KLX Inc.", "T-X Trainer", "KC-46A Tanker"],
        "expected_top_doc_before": "sec:boeing:10k:fy2018",
    },
    {
        "id": "q_fy2020_covid_max",
        "question": "How did the COVID-19 Pandemic, 737 MAX Grounding, and KC-46A Tanker charges impact Boeing in 2020?",
        "hl_keywords": ["pandemic shock", "grounding", "customer considerations"],
        "ll_keywords": ["Boeing", "Commercial Airplanes", "COVID-19 Pandemic", "737 MAX Grounding", "KC-46A Tanker"],
        "expected_top_doc_before": "sec:boeing:10k:fy2020",
    },
    {
        "id": "q_fy2024_iam_alaska_faa",
        "question": "How did the IAM 751 work stoppage, Alaska Airlines 737-9 incident, and FAA grounding affect Boeing in 2024?",
        "hl_keywords": ["work stoppage", "door plug", "regulatory grounding"],
        "ll_keywords": ["Boeing", "Commercial Airplanes", "IAM 751", "Alaska Airlines", "FAA"],
        "expected_top_doc_before": "sec:boeing:10k:fy2024",
    },
    {
        "id": "q_cross_bca_overview",
        "question": "What is Boeing Commercial Airplanes performance, deliveries, and major operational disruptions?",
        "hl_keywords": ["commercial jetliners", "segment performance", "deliveries"],
        "ll_keywords": ["Boeing", "Commercial Airplanes"],
        "expected_top_doc_before": None,
    },
]


def compute_expected_provenance(
    specs: Sequence[FilingSpec], active_doc_keys: Set[str]
) -> Tuple[Dict[str, List[str]], Dict[Tuple[str, str, str], List[str]]]:
    """Compute exact ground-truth source_doc_keys for every entity and relation."""
    ent_map: Dict[str, Set[str]] = {}
    rel_map: Dict[Tuple[str, str, str], Set[str]] = {}
    for spec in specs:
        if spec.doc_key not in active_doc_keys:
            continue
        for ent in spec.extraction.entities:
            ent_map.setdefault(ent.name, set()).add(spec.doc_key)
        for tr in spec.extraction.triples:
            rel_key = (tr.subject, tr.predicate, tr.object)
            rel_map.setdefault(rel_key, set()).add(spec.doc_key)
    return (
        {name: sorted(keys) for name, keys in ent_map.items()},
        {rkey: sorted(keys) for rkey, keys in rel_map.items()},
    )


def score_provenance_sets(
    observed: Dict[Any, List[str]], expected: Dict[Any, List[str]]
) -> Dict[str, Any]:
    """Compute micro precision, recall, F1, and exact-match accuracy over source_doc_keys."""
    tp = fp = fn = 0
    exact_matches = 0
    mismatches: List[Dict[str, Any]] = []
    for key, obs_list in observed.items():
        obs_set = set(obs_list)
        exp_list = expected.get(key, [])
        exp_set = set(exp_list)
        tp += len(obs_set & exp_set)
        fp += len(obs_set - exp_set)
        fn += len(exp_set - obs_set)
        if sorted(obs_set) == sorted(exp_set):
            exact_matches += 1
        else:
            mismatches.append({
                "item": str(key),
                "observed": sorted(obs_set),
                "expected": sorted(exp_set),
            })
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 1.0
    total = len(observed)
    return {
        "items_checked": total,
        "exact_matches": exact_matches,
        "exact_match_rate": round(exact_matches / total, 6) if total else 1.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mismatches": mismatches,
    }


def check_distance_similarity_list(
    items: Sequence[Dict[str, Any]], label: str
) -> Dict[str, Any]:
    """Validate finite float distance/similarity, |sim - (1-dist)| < 1e-6, and monotonicity."""
    max_err = 0.0
    distances: List[float] = []
    similarities: List[float] = []
    for idx, item in enumerate(items):
        dist = item.get("distance")
        sim = item.get("similarity")
        if not isinstance(dist, float) or not math.isfinite(dist):
            raise AssertionError(f"{label}[{idx}] has invalid distance: {dist!r}")
        if not isinstance(sim, float) or not math.isfinite(sim):
            raise AssertionError(f"{label}[{idx}] has invalid similarity: {sim!r}")
        err = abs(sim - (1.0 - dist))
        if err >= 1e-6:
            raise AssertionError(
                f"{label}[{idx}] identity violated: sim={sim}, 1-dist={1.0 - dist}, err={err}"
            )
        max_err = max(max_err, err)
        distances.append(dist)
        similarities.append(sim)

    dist_monotonic = all(
        distances[i] <= distances[i + 1] + 1e-12 for i in range(len(distances) - 1)
    )
    sim_monotonic = all(
        similarities[i] >= similarities[i + 1] - 1e-12 for i in range(len(similarities) - 1)
    )
    if not (dist_monotonic and sim_monotonic):
        raise AssertionError(
            f"{label} ranking not monotonic: distances={distances}, similarities={similarities}"
        )

    return {
        "count": len(items),
        "max_identity_error": max_err,
        "distance_min": round(min(distances), 6) if distances else None,
        "distance_max": round(max(distances), 6) if distances else None,
        "similarity_min": round(min(similarities), 6) if similarities else None,
        "similarity_max": round(max(similarities), 6) if similarities else None,
        "monotonic": True,
    }


async def run_eval() -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = f"eval_v127_{run_id}_{uuid.uuid4().hex[:6]}"
    t_eval_start = time.perf_counter()

    usage = {
        "total_calls": 0,
        "embedding_calls": 0,
        "chat_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    def on_usage(ev: Any) -> None:
        usage["total_calls"] += 1
        op = str(getattr(ev, "op", "") or "")
        if "embed" in op.lower():
            usage["embedding_calls"] += 1
        else:
            usage["chat_calls"] += 1
        usage["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)

    # Load real corpus excerpts from evaluation/corpus/ for Invariant 3 replacement check
    ada_text = load_real_lines(CORPUS_DIR / "Ada_Lovelace.txt", (1, 4))
    engine_text = load_real_lines(CORPUS_DIR / "Analytical_engine.txt", (1, 2, 3))

    ada_extraction = ExtractionResult(
        entities=[
            Entity(
                name="Ada Lovelace",
                type="Person",
                description="English mathematician who translated and annotated Menabrea's article on the analytical engine.",
            ),
            Entity(
                name="Charles Babbage",
                type="Person",
                description="British mathematician who proposed the analytical engine.",
            ),
            Entity(
                name="Analytical Engine",
                type="Machine",
                description="Proposed mechanical general-purpose computer designed by Charles Babbage.",
            ),
        ],
        triples=[
            Triple(
                subject="Ada Lovelace",
                object="Analytical Engine",
                predicate="published_algorithm_for",
                description="Ada Lovelace published notes describing how to compute Bernoulli numbers on the analytical engine.",
            ),
            Triple(
                subject="Charles Babbage",
                object="Analytical Engine",
                predicate="designed",
                description="Charles Babbage proposed and designed the mechanical analytical engine.",
            ),
        ],
    )

    engine_extraction = ExtractionResult(
        entities=[
            Entity(
                name="Charles Babbage",
                type="Person",
                description="English mathematician and computer pioneer who designed the analytical engine.",
            ),
            Entity(
                name="Analytical Engine",
                type="Machine",
                description="Turing-complete mechanical computer with an ALU, conditional branching, loops, and memory.",
            ),
            Entity(
                name="Konrad Zuse",
                type="Person",
                description="Engineer who built the Z3 general-purpose computer in 1941.",
            ),
        ],
        triples=[
            Triple(
                subject="Charles Babbage",
                object="Analytical Engine",
                predicate="designed",
                description="Charles Babbage first described the analytical engine in 1837.",
            ),
            Triple(
                subject="Konrad Zuse",
                object="Z3",
                predicate="built",
                description="Konrad Zuse built the Z3 general-purpose computer in 1941.",
            ),
        ],
    )

    def deterministic_extraction_fn(text: str, _context: Any = None) -> ExtractionResult:
        if "Konrad Zuse" in text:
            return engine_extraction
        if "Ada Lovelace" in text:
            return ada_extraction
        raise RuntimeError(
            "Unexpected extraction_fn call: unchanged documents must skip before extraction."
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
        chunk_chars=8000,
        chunk_overlap_chars=0,
        embed_relations=True,
        skip_unchanged_documents=True,
        enable_signals=False,
        extraction_fn=deterministic_extraction_fn,
        extraction_fn_mode="replace",
        on_usage=on_usage,
    )

    rag = GraphRAG(cfg)
    await rag.initialize()

    specs = build_boeing_filing_specs()
    stale_doc_keys = {s.doc_key for s in specs if s.stale}
    active_after_tombstone = {s.doc_key for s in specs if not s.stale}
    all_doc_keys = {s.doc_key for s in specs}

    report: Dict[str, Any] = {
        "eval_name": "v1.27.0 Batched Provenance, UPDATE-Only Tombstoning, and Vector Similarity Evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "realm": realm,
        "embedding_backend": {
            "provider": "local_ollama",
            "api_base": API_BASE,
            "embedding_model": EMBED_MODEL,
            "embedding_dim": EMBED_DIM,
            "api_cost_usd": 0.0,
        },
        "filings_ingested": [],
        "invariants": {},
        "usage": {},
        "all_invariants_passed": False,
    }

    print(f"=== v1.27.0 Evaluation starting in disposable realm={realm} ===")

    try:
        # ------------------------------------------------------------------
        # Stage 0: Index 4 real Boeing SEC 10-K filings into primary & mirror
        #          using index_document(..., extraction=...) + real Ollama
        #          nomic-embed-text 768-d embeddings.
        # ------------------------------------------------------------------
        primary_doc_ids: Dict[str, str] = {}
        mirror_doc_ids: Dict[str, str] = {}
        filing_texts: Dict[str, str] = {}

        t0_idx = time.perf_counter()
        for spec in specs:
            excerpt = load_real_lines(BOEING_DIR / spec.filename, spec.line_numbers)
            assert rag.chunker(excerpt) == [excerpt], (
                f"Chunker altered excerpt for {spec.filename}; expected single exact chunk."
            )
            filing_texts[spec.doc_key] = excerpt
            meta = {
                "source": f"evaluation/sec_boeing/{spec.filename}",
                "document": spec.filename,
                "category": spec.era,
                "filing_date": spec.filing_date,
                "doc_key": spec.doc_key,
            }
            t_one = time.perf_counter()
            res_p = await rag.index_document(
                excerpt,
                metadata=meta,
                space=SPACE_PRIMARY,
                extraction=spec.extraction,
            )
            dt_p = (time.perf_counter() - t_one) * 1000.0
            primary_doc_ids[spec.doc_key] = str(res_p["document_id"])

            res_m = await rag.index_document(
                excerpt,
                metadata=meta,
                space=SPACE_MIRROR,
                extraction=spec.extraction,
            )
            mirror_doc_ids[spec.doc_key] = str(res_m["document_id"])

            report["filings_ingested"].append({
                "doc_key": spec.doc_key,
                "filename": spec.filename,
                "era": spec.era,
                "stale_target": spec.stale,
                "chars": len(excerpt),
                "entities": len(spec.extraction.entities),
                "triples": len(spec.extraction.triples),
                "primary_doc_vertex_id": primary_doc_ids[spec.doc_key],
                "mirror_doc_vertex_id": mirror_doc_ids[spec.doc_key],
                "primary_index_ms": round(dt_p, 2),
            })
            print(
                f"Indexed {spec.doc_key} ({len(excerpt)} chars, "
                f"{len(spec.extraction.entities)} entities, {len(spec.extraction.triples)} triples) "
                f"in {dt_p:.1f} ms"
            )
        total_index_ms = (time.perf_counter() - t0_idx) * 1000.0
        report["indexing_total_ms"] = round(total_index_ms, 2)

        # ------------------------------------------------------------------
        # Invariant 1: Batched include_provenance=True source_doc_keys
        #              (100% precision & recall on entities and relations)
        # ------------------------------------------------------------------
        print("\n--- Invariant 1: Batched include_provenance=True ---")
        exp_ent_all, exp_rel_all = compute_expected_provenance(specs, all_doc_keys)

        # 1a. Verify default include_provenance=False omits source_doc_keys
        t0_noprov = time.perf_counter()
        res_noprov = await rag.query_data(
            EVAL_QUERIES[4]["question"],
            QueryParam(
                mode="mix",
                top_k=20,
                space=SPACE_PRIMARY,
                hl_keywords=EVAL_QUERIES[4]["hl_keywords"],
                ll_keywords=EVAL_QUERIES[4]["ll_keywords"],
                include_provenance=False,
            ),
        )
        noprov_ms = (time.perf_counter() - t0_noprov) * 1000.0
        assert len(res_noprov["data"]["entities"]) >= 1
        assert all("source_doc_keys" not in e for e in res_noprov["data"]["entities"])
        assert all("source_doc_keys" not in r for r in res_noprov["data"]["relationships"])

        # 1b. Query across all 5 evaluation queries with include_provenance=True
        observed_ent_prov: Dict[str, List[str]] = {}
        observed_rel_prov: Dict[Tuple[str, str, str], List[str]] = {}
        prov_latencies_ms: List[float] = []
        baseline_query_results: Dict[str, Dict[str, Any]] = {}

        for q in EVAL_QUERIES:
            tq = time.perf_counter()
            qres = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=20,
                    space=SPACE_PRIMARY,
                    hl_keywords=q["hl_keywords"],
                    ll_keywords=q["ll_keywords"],
                    include_provenance=True,
                ),
            )
            prov_latencies_ms.append((time.perf_counter() - tq) * 1000.0)
            baseline_query_results[q["id"]] = qres

            for ent in qres["data"]["entities"]:
                assert "source_doc_keys" in ent, f"Missing source_doc_keys on entity {ent}"
                observed_ent_prov[ent["entity_name"]] = list(ent["source_doc_keys"])
            for rel in qres["data"]["relationships"]:
                assert "source_doc_keys" in rel, f"Missing source_doc_keys on relation {rel}"
                rkey = (rel["src_id"], rel["relation_type"], rel["tgt_id"])
                observed_rel_prov[rkey] = list(rel["source_doc_keys"])

        # Ensure full coverage of all 13 entities and all 12 unique relations
        assert set(observed_ent_prov.keys()) == set(exp_ent_all.keys()), (
            f"Entity coverage mismatch: missing={set(exp_ent_all) - set(observed_ent_prov)}"
        )
        assert set(observed_rel_prov.keys()) == set(exp_rel_all.keys()), (
            f"Relation coverage mismatch: missing={set(exp_rel_all) - set(observed_rel_prov)}"
        )

        ent_prov_scores = score_provenance_sets(observed_ent_prov, exp_ent_all)
        rel_prov_scores = score_provenance_sets(observed_rel_prov, exp_rel_all)
        assert ent_prov_scores["precision"] == 1.0 and ent_prov_scores["recall"] == 1.0
        assert ent_prov_scores["exact_match_rate"] == 1.0
        assert rel_prov_scores["precision"] == 1.0 and rel_prov_scores["recall"] == 1.0
        assert rel_prov_scores["exact_match_rate"] == 1.0

        # Explicit shared & sole-source checks
        assert observed_ent_prov["Boeing"] == sorted(all_doc_keys)
        assert observed_ent_prov["Commercial Airplanes"] == sorted(all_doc_keys)
        assert observed_ent_prov["KC-46A Tanker"] == [
            "sec:boeing:10k:fy2018",
            "sec:boeing:10k:fy2020",
        ]
        assert observed_ent_prov["Rocketdyne"] == ["sec:boeing:10k:fy2006"]
        assert observed_ent_prov["IAM 751"] == ["sec:boeing:10k:fy2024"]

        report["invariants"]["invariant_1_provenance"] = {
            "passed": True,
            "default_omits_provenance": True,
            "no_provenance_query_ms": round(noprov_ms, 2),
            "with_provenance_mean_query_ms": round(
                sum(prov_latencies_ms) / len(prov_latencies_ms), 2
            ),
            "entities": ent_prov_scores,
            "relationships": rel_prov_scores,
            "sample_shared_entity_boeing": observed_ent_prov["Boeing"],
            "sample_two_filing_entity_kc46a": observed_ent_prov["KC-46A Tanker"],
            "sample_sole_source_fy2006_rocketdyne": observed_ent_prov["Rocketdyne"],
            "sample_sole_source_fy2024_iam751": observed_ent_prov["IAM 751"],
        }
        print(
            f"PASS Invariant 1: entities={ent_prov_scores['items_checked']}/{len(exp_ent_all)} "
            f"(P={ent_prov_scores['precision']:.4f}, R={ent_prov_scores['recall']:.4f}), "
            f"relations={rel_prov_scores['items_checked']}/{len(exp_rel_all)} "
            f"(P={rel_prov_scores['precision']:.4f}, R={rel_prov_scores['recall']:.4f})"
        )

        # ------------------------------------------------------------------
        # Invariant 2: distance & similarity consistency and monotonic ranking
        # ------------------------------------------------------------------
        print("\n--- Invariant 2: distance & similarity on chunks and entities ---")
        total_chunks_checked = 0
        total_entities_checked = 0
        max_identity_err = 0.0
        top1_hits = 0
        top1_total = 0
        per_query_similarity: List[Dict[str, Any]] = []

        for q in EVAL_QUERIES:
            qres_mix = baseline_query_results[q["id"]]
            ch_stats_mix = check_distance_similarity_list(
                qres_mix["data"]["chunks"], f"{q['id']}.mix.chunks"
            )
            ent_stats_mix = check_distance_similarity_list(
                qres_mix["data"]["entities"], f"{q['id']}.mix.entities"
            )
            assert ch_stats_mix["count"] == 4
            assert ent_stats_mix["count"] >= 4

            # Also check naive mode (pure vector chunk retrieval without mention expansion)
            qres_naive = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="naive",
                    top_k=4,
                    space=SPACE_PRIMARY,
                    hl_keywords=q["hl_keywords"],
                    ll_keywords=q["ll_keywords"],
                ),
            )
            ch_stats_naive = check_distance_similarity_list(
                qres_naive["data"]["chunks"], f"{q['id']}.naive.chunks"
            )
            assert ch_stats_naive["count"] == 4

            total_chunks_checked += ch_stats_mix["count"] + ch_stats_naive["count"]
            total_entities_checked += ent_stats_mix["count"]
            max_identity_err = max(
                max_identity_err,
                ch_stats_mix["max_identity_error"],
                ent_stats_mix["max_identity_error"],
                ch_stats_naive["max_identity_error"],
            )

            top_chunk = qres_naive["data"]["chunks"][0]
            top_dk = top_chunk["metadata"].get("doc_key")
            top_sim = top_chunk["similarity"]
            top_dist = top_chunk["distance"]
            if q["expected_top_doc_before"] is not None:
                top1_total += 1
                if top_dk == q["expected_top_doc_before"]:
                    top1_hits += 1

            per_query_similarity.append({
                "query_id": q["id"],
                "top1_doc_key": top_dk,
                "expected_top1_doc_key": q["expected_top_doc_before"],
                "top1_distance": round(top_dist, 6),
                "top1_similarity": round(top_sim, 6),
                "mix_chunks": ch_stats_mix["count"],
                "mix_entities": ent_stats_mix["count"],
                "naive_chunks": ch_stats_naive["count"],
            })

        assert max_identity_err < 1e-6
        assert top1_hits >= 1, (
            f"Expected positive semantic top-1 retrieval across filing queries, got {top1_hits}/{top1_total}"
        )

        report["invariants"]["invariant_2_distance_similarity"] = {
            "passed": True,
            "chunks_checked": total_chunks_checked,
            "entities_checked": total_entities_checked,
            "max_identity_error": max_identity_err,
            "tolerance": 1e-6,
            "all_rankings_monotonic": True,
            "semantic_top1_accuracy": round(top1_hits / top1_total, 6),
            "semantic_top1_hits": f"{top1_hits}/{top1_total}",
            "per_query": per_query_similarity,
        }
        print(
            f"PASS Invariant 2: chunks={total_chunks_checked}, entities={total_entities_checked}, "
            f"max|sim-(1-dist)|={max_identity_err:.2e}, top1={top1_hits}/{top1_total}"
        )

        # ------------------------------------------------------------------
        # Invariant 3: Explicit metadata["doc_key"] deduplication
        #              (skip_unchanged_documents=True) + modified replacement
        # ------------------------------------------------------------------
        print("\n--- Invariant 3: Explicit doc_key deduplication ---")
        fy24_spec = next(s for s in specs if s.doc_key == "sec:boeing:10k:fy2024")
        fy24_meta = {
            "source": f"evaluation/sec_boeing/{fy24_spec.filename}",
            "document": fy24_spec.filename,
            "category": fy24_spec.era,
            "filing_date": fy24_spec.filing_date,
            "doc_key": fy24_spec.doc_key,
        }
        chunks_before_skip = await rag.store.find_document_chunks(
            fy24_spec.doc_key, space=SPACE_PRIMARY
        )
        assert len(chunks_before_skip) == 1
        emb_before_skip = usage["embedding_calls"]
        chat_before_skip = usage["chat_calls"]

        t0_skip = time.perf_counter()
        skip_res_boeing = await rag.index_text(
            filing_texts[fy24_spec.doc_key],
            metadata=fy24_meta,
            space=SPACE_PRIMARY,
        )
        skip_ms_boeing = (time.perf_counter() - t0_skip) * 1000.0
        emb_delta_boeing_skip = usage["embedding_calls"] - emb_before_skip
        chat_delta_boeing_skip = usage["chat_calls"] - chat_before_skip
        chunks_after_skip = await rag.store.find_document_chunks(
            fy24_spec.doc_key, space=SPACE_PRIMARY
        )

        assert skip_res_boeing == [], f"Expected skipped=[] on unchanged Boeing doc, got {skip_res_boeing}"
        assert emb_delta_boeing_skip == 0
        assert chat_delta_boeing_skip == 0
        assert len(chunks_after_skip) == 1
        assert chunks_after_skip[0]["id"] == chunks_before_skip[0]["id"]

        # Also test full lifecycle (index -> skip unchanged -> replace modified) on
        # real evaluation/corpus/ excerpts in SPACE_DEDUP
        assert rag.chunker(ada_text) == [ada_text]
        assert rag.chunker(engine_text) == [engine_text]
        dedup_doc_key = "corpus:computing_pioneers:doc1"
        dedup_meta = {
            "source": "evaluation/corpus/Ada_Lovelace.txt",
            "document": "computing_pioneers.txt",
            "doc_key": dedup_doc_key,
        }
        res_v1 = await rag.index_document(
            ada_text,
            metadata=dedup_meta,
            space=SPACE_DEDUP,
            extraction=ada_extraction,
        )
        chunks_v1 = await rag.store.find_document_chunks(dedup_doc_key, space=SPACE_DEDUP)
        assert len(chunks_v1) == 1
        assert chunks_v1[0]["id"] == str(res_v1["document_id"])

        emb_before_corpus_skip = usage["embedding_calls"]
        skip_res_corpus = await rag.index_text(
            ada_text, metadata=dedup_meta, space=SPACE_DEDUP
        )
        emb_delta_corpus_skip = usage["embedding_calls"] - emb_before_corpus_skip
        chunks_v1_after_skip = await rag.store.find_document_chunks(
            dedup_doc_key, space=SPACE_DEDUP
        )
        assert skip_res_corpus == []
        assert emb_delta_corpus_skip == 0
        assert len(chunks_v1_after_skip) == 1
        assert chunks_v1_after_skip[0]["id"] == chunks_v1[0]["id"]

        # Modified real content with same explicit doc_key must replace cleanly (no duplicate)
        res_v2 = await rag.index_text(
            engine_text,
            metadata={
                "source": "evaluation/corpus/Analytical_engine.txt",
                "document": "computing_pioneers.txt",
                "doc_key": dedup_doc_key,
            },
            space=SPACE_DEDUP,
        )
        chunks_v2 = await rag.store.find_document_chunks(dedup_doc_key, space=SPACE_DEDUP)
        assert len(res_v2) == 1
        assert len(chunks_v2) == 1
        assert chunks_v2[0]["id"] != chunks_v1[0]["id"]
        assert "Konrad Zuse" in chunks_v2[0]["payload"]["text"]

        report["invariants"]["invariant_3_explicit_doc_key_dedup"] = {
            "passed": True,
            "boeing_fy2024_unchanged_skip": {
                "doc_key": fy24_spec.doc_key,
                "skipped": skip_res_boeing == [],
                "embedding_calls_delta": emb_delta_boeing_skip,
                "chat_calls_delta": chat_delta_boeing_skip,
                "chunks_before": len(chunks_before_skip),
                "chunks_after": len(chunks_after_skip),
                "vertex_id_preserved": chunks_after_skip[0]["id"] == chunks_before_skip[0]["id"],
                "skip_latency_ms": round(skip_ms_boeing, 2),
            },
            "corpus_replace_lifecycle": {
                "doc_key": dedup_doc_key,
                "v1_source": "evaluation/corpus/Ada_Lovelace.txt",
                "v2_source": "evaluation/corpus/Analytical_engine.txt",
                "unchanged_v1_skipped": skip_res_corpus == [],
                "unchanged_v1_embedding_calls_delta": emb_delta_corpus_skip,
                "chunks_after_v2_replace": len(chunks_v2),
                "vertex_id_rotated": chunks_v2[0]["id"] != chunks_v1[0]["id"],
            },
        }
        print(
            f"PASS Invariant 3: unchanged skip=True (0 embed calls, {skip_ms_boeing:.2f} ms), "
            f"modified replace kept chunk_count=1 with rotated vertex id"
        )

        # ------------------------------------------------------------------
        # Invariant 4: UPDATE-only tombstone_document()
        # ------------------------------------------------------------------
        print("\n--- Invariant 4: UPDATE-only tombstone_document() ---")

        # 4a. Measure baseline stale chunk/entity/relation exposure before tombstoning
        base_chunks_total = 0
        base_stale_chunks = 0
        base_entities_seen: Set[str] = set()
        base_relations_seen: Set[Tuple[str, str, str]] = set()
        for q in EVAL_QUERIES:
            qres = baseline_query_results[q["id"]]
            for ch in qres["data"]["chunks"]:
                base_chunks_total += 1
                if ch["metadata"].get("doc_key") in stale_doc_keys:
                    base_stale_chunks += 1
            for ent in qres["data"]["entities"]:
                base_entities_seen.add(ent["entity_name"])
            for rel in qres["data"]["relationships"]:
                base_relations_seen.add((rel["src_id"], rel["relation_type"], rel["tgt_id"]))

        baseline_stale_chunk_rate = base_stale_chunks / base_chunks_total
        assert baseline_stale_chunk_rate > 0.0, "Expected >0% stale chunk exposure at baseline"

        # 4b. Step 1: Tombstone FY2018 first and check intermediate provenance shrink on KC-46A Tanker
        t0_t18 = time.perf_counter()
        receipt_fy2018 = await rag.tombstone_document(
            "sec:boeing:10k:fy2018",
            space=SPACE_PRIMARY,
            reason="stale_filing_superseded",
        )
        t18_ms = (time.perf_counter() - t0_t18) * 1000.0
        assert receipt_fy2018["chunks"] == 1
        assert receipt_fy2018["dormant"] == 2  # KLX Inc. and T-X Trainer

        mid_res = await rag.query_data(
            "KC-46A Tanker KLX Inc. T-X Trainer Boeing",
            QueryParam(
                mode="mix",
                top_k=20,
                space=SPACE_PRIMARY,
                hl_keywords=["tanker losses", "trainer"],
                ll_keywords=["Boeing", "KC-46A Tanker", "KLX Inc.", "T-X Trainer"],
                include_provenance=True,
            ),
        )
        mid_ent_prov = {e["entity_name"]: e["source_doc_keys"] for e in mid_res["data"]["entities"]}
        mid_rel_prov = {
            (r["src_id"], r["relation_type"], r["tgt_id"]): r["source_doc_keys"]
            for r in mid_res["data"]["relationships"]
        }
        assert "KLX Inc." not in mid_ent_prov
        assert "T-X Trainer" not in mid_ent_prov
        assert mid_ent_prov["KC-46A Tanker"] == ["sec:boeing:10k:fy2020"]
        assert mid_rel_prov[("Boeing", "recorded_losses_on", "KC-46A Tanker")] == [
            "sec:boeing:10k:fy2020"
        ]
        assert mid_ent_prov["Boeing"] == [
            "sec:boeing:10k:fy2006",
            "sec:boeing:10k:fy2020",
            "sec:boeing:10k:fy2024",
        ]

        # 4c. Step 2: Tombstone remaining stale filings FY2006 and FY2020
        t0_t06 = time.perf_counter()
        receipt_fy2006 = await rag.tombstone_document(
            "sec:boeing:10k:fy2006",
            space=SPACE_PRIMARY,
            reason="stale_filing_superseded",
        )
        t06_ms = (time.perf_counter() - t0_t06) * 1000.0
        assert receipt_fy2006["chunks"] == 1
        assert receipt_fy2006["dormant"] == 3  # Rocketdyne, AEW&C, U.S. Department of Justice

        t0_t20 = time.perf_counter()
        receipt_fy2020 = await rag.tombstone_document(
            "sec:boeing:10k:fy2020",
            space=SPACE_PRIMARY,
            reason="stale_filing_superseded",
        )
        t20_ms = (time.perf_counter() - t0_t20) * 1000.0
        assert receipt_fy2020["chunks"] == 1
        assert receipt_fy2020["dormant"] == 3  # COVID-19 Pandemic, 737 MAX Grounding, KC-46A Tanker

        # 4d. Verify idempotency on repeated tombstone call
        t0_rep = time.perf_counter()
        receipt_repeat = await rag.tombstone_document(
            "sec:boeing:10k:fy2006",
            space=SPACE_PRIMARY,
            reason="stale_filing_superseded",
        )
        rep_ms = (time.perf_counter() - t0_rep) * 1000.0
        assert receipt_repeat == {
            "chunks": 0,
            "mentions": 0,
            "dormant": 0,
            "relations_withdrawn": 0,
            "relations_orphaned": 0,
        }

        # 4e. Re-run all 5 queries in SPACE_PRIMARY and verify 0.0% stale leaks
        exp_ent_post, exp_rel_post = compute_expected_provenance(specs, active_after_tombstone)
        stale_only_entities = set(exp_ent_all.keys()) - set(exp_ent_post.keys())
        stale_only_relations = set(exp_rel_all.keys()) - set(exp_rel_post.keys())
        assert len(stale_only_entities) == 8
        assert len(stale_only_relations) == 8

        post_chunks_total = 0
        post_stale_chunks = 0
        post_ent_prov: Dict[str, List[str]] = {}
        post_rel_prov: Dict[Tuple[str, str, str], List[str]] = {}
        post_stale_entities_leaked: Set[str] = set()
        post_stale_relations_leaked: Set[Tuple[str, str, str]] = set()
        post_max_identity_err = 0.0

        for q in EVAL_QUERIES:
            qres = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=20,
                    space=SPACE_PRIMARY,
                    hl_keywords=q["hl_keywords"],
                    ll_keywords=q["ll_keywords"],
                    include_provenance=True,
                ),
            )
            ch_st = check_distance_similarity_list(
                qres["data"]["chunks"], f"{q['id']}.post_tombstone.chunks"
            )
            ent_st = check_distance_similarity_list(
                qres["data"]["entities"], f"{q['id']}.post_tombstone.entities"
            )
            post_max_identity_err = max(
                post_max_identity_err,
                ch_st["max_identity_error"],
                ent_st["max_identity_error"],
            )

            for ch in qres["data"]["chunks"]:
                post_chunks_total += 1
                dk = ch["metadata"].get("doc_key")
                if dk in stale_doc_keys:
                    post_stale_chunks += 1
                assert dk == "sec:boeing:10k:fy2024", f"Unexpected non-FY2024 chunk leaked: {dk}"

            for ent in qres["data"]["entities"]:
                ename = ent["entity_name"]
                post_ent_prov[ename] = list(ent["source_doc_keys"])
                if ename in stale_only_entities:
                    post_stale_entities_leaked.add(ename)

            for rel in qres["data"]["relationships"]:
                rkey = (rel["src_id"], rel["relation_type"], rel["tgt_id"])
                post_rel_prov[rkey] = list(rel["source_doc_keys"])
                if rkey in stale_only_relations:
                    post_stale_relations_leaked.add(rkey)

        post_stale_chunk_rate = (
            post_stale_chunks / post_chunks_total if post_chunks_total > 0 else 0.0
        )
        assert post_chunks_total == len(EVAL_QUERIES)  # Exactly 1 live chunk (FY2024) per query
        assert post_stale_chunks == 0
        assert post_stale_chunk_rate == 0.0
        assert len(post_stale_entities_leaked) == 0
        assert len(post_stale_relations_leaked) == 0
        assert set(post_ent_prov.keys()) == set(exp_ent_post.keys())
        assert set(post_rel_prov.keys()) == set(exp_rel_post.keys())

        post_ent_scores = score_provenance_sets(post_ent_prov, exp_ent_post)
        post_rel_scores = score_provenance_sets(post_rel_prov, exp_rel_post)
        assert post_ent_scores["precision"] == 1.0 and post_ent_scores["recall"] == 1.0
        assert post_rel_scores["precision"] == 1.0 and post_rel_scores["recall"] == 1.0
        assert post_ent_prov["Boeing"] == ["sec:boeing:10k:fy2024"]
        assert post_ent_prov["Commercial Airplanes"] == ["sec:boeing:10k:fy2024"]
        assert post_rel_prov[("Boeing", "operates", "Commercial Airplanes")] == [
            "sec:boeing:10k:fy2024"
        ]

        # 4f. Verify non-destructive UPDATE-only preservation strictly via post-graph vertex reads
        preserved_tombstoned_docs: List[Dict[str, Any]] = []
        for dk in sorted(stale_doc_keys):
            v = await rag.store.client.get_vertex("documents", realm, primary_doc_ids[dk])
            assert v is not None, f"Tombstoned document row {dk} was deleted instead of updated!"
            assert v.payload.get("tombstoned") is True
            assert bool(v.payload.get("tombstoned_at"))
            assert v.payload.get("tombstone_reason") == "stale_filing_superseded"
            preserved_tombstoned_docs.append({
                "doc_key": dk,
                "vertex_id": str(v.id),
                "tombstoned": v.payload.get("tombstoned"),
                "tombstoned_at": v.payload.get("tombstoned_at"),
                "tombstone_reason": v.payload.get("tombstone_reason"),
            })

        all_primary_doc_vertices = await rag.store.client.get_vertices(
            "documents", realm, space=SPACE_PRIMARY
        )
        assert len(all_primary_doc_vertices) == 4, (
            f"Expected all 4 document rows preserved (0 DELETE), found {len(all_primary_doc_vertices)}"
        )

        # Verify dormancy state directly on entity vertices via post-graph get_vertices
        all_primary_entity_vertices = await rag.store.client.get_vertices(
            "entities", realm, space=SPACE_PRIMARY
        )
        dormant_names = {
            v.payload["name"]
            for v in all_primary_entity_vertices
            if v.payload.get("dormant_since") is not None
        }
        active_names = {
            v.payload["name"]
            for v in all_primary_entity_vertices
            if v.payload.get("dormant_since") is None
        }
        assert dormant_names == stale_only_entities, (
            f"Dormant entity mismatch: got={dormant_names}, expected={stale_only_entities}"
        )
        assert active_names == set(exp_ent_post.keys()), (
            f"Active entity mismatch: got={active_names}, expected={set(exp_ent_post.keys())}"
        )

        report["invariants"]["invariant_4_update_only_tombstone"] = {
            "passed": True,
            "baseline_stale_chunk_leak_rate": round(baseline_stale_chunk_rate, 6),
            "baseline_stale_chunks": f"{base_stale_chunks}/{base_chunks_total}",
            "post_tombstone_stale_chunk_leak_rate": 0.0,
            "post_tombstone_stale_chunks": f"{post_stale_chunks}/{post_chunks_total}",
            "post_tombstone_stale_entity_leak_count": len(post_stale_entities_leaked),
            "post_tombstone_stale_relation_leak_count": len(post_stale_relations_leaked),
            "intermediate_step_fy2018_kc46a_provenance": mid_ent_prov["KC-46A Tanker"],
            "post_tombstone_shared_boeing_provenance": post_ent_prov["Boeing"],
            "post_tombstone_shared_relation_provenance": post_rel_prov[
                ("Boeing", "operates", "Commercial Airplanes")
            ],
            "post_tombstone_entity_provenance_scores": post_ent_scores,
            "post_tombstone_relation_provenance_scores": post_rel_scores,
            "post_tombstone_max_similarity_identity_error": post_max_identity_err,
            "tombstone_receipts": {
                "fy2018": {**receipt_fy2018, "latency_ms": round(t18_ms, 2)},
                "fy2006": {**receipt_fy2006, "latency_ms": round(t06_ms, 2)},
                "fy2020": {**receipt_fy2020, "latency_ms": round(t20_ms, 2)},
                "fy2006_repeat_idempotent": {**receipt_repeat, "latency_ms": round(rep_ms, 2)},
            },
            "non_destructive_row_preservation": {
                "total_document_rows_in_primary": len(all_primary_doc_vertices),
                "tombstoned_rows_preserved": len(preserved_tombstoned_docs),
                "active_rows_remaining": len(all_primary_doc_vertices)
                - len(preserved_tombstoned_docs),
                "rows_deleted": 0,
                "dormant_entities_count": len(dormant_names),
                "active_entities_count": len(active_names),
                "dormant_entities": sorted(dormant_names),
                "active_entities": sorted(active_names),
                "tombstoned_documents": preserved_tombstoned_docs,
            },
        }
        print(
            f"PASS Invariant 4: stale chunk leak {baseline_stale_chunk_rate * 100:.1f}% -> 0.0%, "
            f"dormant entities={len(dormant_names)}/8, Boeing provenance shrunk 4 -> 1 "
            f"({post_ent_prov['Boeing']}), 4/4 doc rows preserved (0 DELETE)"
        )

        # ------------------------------------------------------------------
        # Invariant 5: Zero-leak cross-space isolation
        # ------------------------------------------------------------------
        print("\n--- Invariant 5: Zero-leak cross-space isolation ---")
        mirror_doc_vertices = await rag.store.client.get_vertices(
            "documents", realm, space=SPACE_MIRROR
        )
        assert len(mirror_doc_vertices) == 4
        mirror_tombstoned_count = sum(
            1 for v in mirror_doc_vertices if v.payload.get("tombstoned") is True
        )
        assert mirror_tombstoned_count == 0, (
            f"Space isolation breach: {mirror_tombstoned_count} mirror docs tombstoned!"
        )

        mirror_ent_vertices = await rag.store.client.get_vertices(
            "entities", realm, space=SPACE_MIRROR
        )
        mirror_dormant_count = sum(
            1 for v in mirror_ent_vertices if v.payload.get("dormant_since") is not None
        )
        assert mirror_dormant_count == 0, (
            f"Space isolation breach: {mirror_dormant_count} mirror entities went dormant!"
        )

        mirror_ent_prov: Dict[str, List[str]] = {}
        mirror_rel_prov: Dict[Tuple[str, str, str], List[str]] = {}
        mirror_chunk_dks: Set[str] = set()
        for q in EVAL_QUERIES:
            qres_m = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=20,
                    space=SPACE_MIRROR,
                    hl_keywords=q["hl_keywords"],
                    ll_keywords=q["ll_keywords"],
                    include_provenance=True,
                ),
            )
            for ch in qres_m["data"]["chunks"]:
                dk = ch["metadata"].get("doc_key")
                if dk:
                    mirror_chunk_dks.add(dk)
            for ent in qres_m["data"]["entities"]:
                mirror_ent_prov[ent["entity_name"]] = list(ent["source_doc_keys"])
            for rel in qres_m["data"]["relationships"]:
                rkey = (rel["src_id"], rel["relation_type"], rel["tgt_id"])
                mirror_rel_prov[rkey] = list(rel["source_doc_keys"])

        assert mirror_chunk_dks == all_doc_keys
        assert set(mirror_ent_prov.keys()) == set(exp_ent_all.keys())
        assert set(mirror_rel_prov.keys()) == set(exp_rel_all.keys())
        mirror_ent_scores = score_provenance_sets(mirror_ent_prov, exp_ent_all)
        mirror_rel_scores = score_provenance_sets(mirror_rel_prov, exp_rel_all)
        assert mirror_ent_scores["exact_match_rate"] == 1.0
        assert mirror_rel_scores["exact_match_rate"] == 1.0
        assert mirror_ent_prov["Boeing"] == sorted(all_doc_keys)
        assert mirror_ent_prov["Rocketdyne"] == ["sec:boeing:10k:fy2006"]
        assert mirror_ent_prov["KC-46A Tanker"] == [
            "sec:boeing:10k:fy2018",
            "sec:boeing:10k:fy2020",
        ]

        report["invariants"]["invariant_5_space_isolation"] = {
            "passed": True,
            "primary_space": SPACE_PRIMARY,
            "mirror_space": SPACE_MIRROR,
            "mirror_total_docs": len(mirror_doc_vertices),
            "mirror_tombstoned_docs": mirror_tombstoned_count,
            "mirror_dormant_entities": mirror_dormant_count,
            "mirror_active_doc_keys": sorted(mirror_chunk_dks),
            "mirror_boeing_provenance": mirror_ent_prov["Boeing"],
            "mirror_entity_provenance_scores": mirror_ent_scores,
            "mirror_relation_provenance_scores": mirror_rel_scores,
        }
        print(
            f"PASS Invariant 5: space={SPACE_MIRROR} untouched (0/4 tombstoned, 0/13 dormant, "
            f"Boeing cites all {len(mirror_ent_prov['Boeing'])} filings)"
        )

        # Verify strictly zero chat-LLM calls throughout the entire run
        assert usage["chat_calls"] == 0, f"Expected 0 chat-LLM calls, got {usage['chat_calls']}"
        assert usage["embedding_calls"] > 0, "Expected real Ollama embedding calls"

        report["usage"] = {
            **usage,
            "total_runtime_seconds": round(time.perf_counter() - t_eval_start, 2),
        }
        report["all_invariants_passed"] = True
        return report

    finally:
        try:
            await rag.store.client.drop_realm(realm, cascade=True)
            print(f"\nCleaned up disposable realm={realm}")
        finally:
            await rag.close()


def render_markdown(report: Dict[str, Any]) -> str:
    """Render a concise, factual Markdown report (strictly without em dashes)."""
    i1 = report["invariants"]["invariant_1_provenance"]
    i2 = report["invariants"]["invariant_2_distance_similarity"]
    i3 = report["invariants"]["invariant_3_explicit_doc_key_dedup"]
    i4 = report["invariants"]["invariant_4_update_only_tombstone"]
    i5 = report["invariants"]["invariant_5_space_isolation"]
    u = report["usage"]
    emb = report["embedding_backend"]

    lines: List[str] = [
        "# v1.27.0 Evaluation: Batched Provenance, UPDATE-Only Tombstoning, and Vector Similarity",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **PostgreSQL Realm:** `{report['realm']}` (disposable, dropped cleanly on completion)",
        f"- **Embedding Backend:** Local Ollama `{emb['embedding_model']}` ({emb['embedding_dim']}-d) at `{emb['api_base']}`",
        f"- **Chat LLM Calls:** `{u['chat_calls']}` (zero cloud calls, `$0.00` API cost)",
        f"- **Real Ollama Embedding Calls:** `{u['embedding_calls']}`",
        f"- **Total Runtime:** `{u['total_runtime_seconds']}s`",
        f"- **Overall Result:** `{'PASS (5/5 Invariants)' if report['all_invariants_passed'] else 'FAIL'}`",
        "",
        "## Corpus Used (Real Disk Excerpts)",
        "",
        "| doc_key | Source File | Era | Chars | Entities | Triples | Role |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for f in report["filings_ingested"]:
        role = "Stale (tombstoned in space A)" if f["stale_target"] else "Active authoritative"
        lines.append(
            f"| `{f['doc_key']}` | `{f['filename']}` | `{f['era']}` | "
            f"{f['chars']} | {f['entities']} | {f['triples']} | {role} |"
        )
    lines.extend([
        "",
        "Additional real excerpts from `evaluation/corpus/Ada_Lovelace.txt` and "
        "`evaluation/corpus/Analytical_engine.txt` were used in space `corpus_dedup` "
        "to verify modified-document replacement under an explicit `doc_key`.",
        "",
        "## Summary of Measured Invariants",
        "",
        "| Invariant | Key Measurement | Status |",
        "|---|---|---|",
        (
            f"| 1. Batched `include_provenance=True` | "
            f"Entities: {i1['entities']['exact_matches']}/{i1['entities']['items_checked']} "
            f"(P={i1['entities']['precision']:.4f}, R={i1['entities']['recall']:.4f}); "
            f"Relations: {i1['relationships']['exact_matches']}/{i1['relationships']['items_checked']} "
            f"(P={i1['relationships']['precision']:.4f}, R={i1['relationships']['recall']:.4f}); "
            f"default omits field |"
            f" PASS |"
        ),
        (
            f"| 2. `distance` & `similarity` | "
            f"{i2['chunks_checked']} chunks + {i2['entities_checked']} entities checked; "
            f"max `|similarity - (1 - distance)|` = `{i2['max_identity_error']:.2e}` (< 1e-6); "
            f"100% monotonic; semantic top-1 = `{i2['semantic_top1_hits']}` |"
            f" PASS |"
        ),
        (
            f"| 3. Explicit `doc_key` dedup | "
            f"Unchanged Boeing FY2024 skipped (`[]`, 0 embed calls, "
            f"{i3['boeing_fy2024_unchanged_skip']['skip_latency_ms']} ms, chunk count 1 -> 1); "
            f"modified corpus replace rotated vertex ID with chunk count 1 -> 1 |"
            f" PASS |"
        ),
        (
            f"| 4. `UPDATE`-only `tombstone_document()` | "
            f"Stale chunk leak `{i4['baseline_stale_chunk_leak_rate'] * 100:.1f}%` "
            f"(`{i4['baseline_stale_chunks']}`) -> `0.0%` (`{i4['post_tombstone_stale_chunks']}`); "
            f"8/8 stale entities dormant; `Boeing` provenance shrunk 4 -> 1 (`FY2024` only); "
            f"4/4 doc rows preserved (`0 DELETE`) |"
            f" PASS |"
        ),
        (
            f"| 5. Zero-leak space isolation | "
            f"Mirror space `{i5['mirror_space']}`: `0/4` tombstoned, `0/13` dormant, "
            f"`Boeing` retains all 4 `source_doc_keys`, "
            f"100% entity & relation provenance match |"
            f" PASS |"
        ),
        "",
        "## Detailed Breakdown",
        "",
        "### Invariant 1: Batched `source_doc_keys` Provenance",
        "",
        f"- Default (`include_provenance=False`) query latency: `{i1['no_provenance_query_ms']} ms` (confirmed `source_doc_keys` absent on all entities and relations).",
        f"- Provenance-enabled (`include_provenance=True`) mean query latency across 5 queries: `{i1['with_provenance_mean_query_ms']} ms`.",
        f"- Shared 4-filing entity `Boeing`: `{i1['sample_shared_entity_boeing']}`",
        f"- Shared 2-filing entity `KC-46A Tanker`: `{i1['sample_two_filing_entity_kc46a']}`",
        f"- Sole-source FY2006 entity `Rocketdyne`: `{i1['sample_sole_source_fy2006_rocketdyne']}`",
        f"- Sole-source FY2024 entity `IAM 751`: `{i1['sample_sole_source_fy2024_iam751']}`",
        "",
        "### Invariant 2: Vector `distance` and `similarity` Ranking",
        "",
        "| Query ID | Top-1 `doc_key` | Expected | Top-1 `distance` | Top-1 `similarity` |",
        "|---|---|---|---:|---:|",
    ])
    for row in i2["per_query"]:
        exp = row["expected_top1_doc_key"] or "(cross-filing)"
        lines.append(
            f"| `{row['query_id']}` | `{row['top1_doc_key']}` | `{exp}` | "
            f"{row['top1_distance']:.6f} | {row['top1_similarity']:.6f} |"
        )
    rec = i4["tombstone_receipts"]
    nd = i4["non_destructive_row_preservation"]
    lines.extend([
        "",
        "### Invariant 4: Stepwise `UPDATE`-Only Tombstoning Receipts",
        "",
        "| Filing Tombstoned | Chunks | Mentions | Entities Dormant | Relations Withdrawn | Relations Orphaned | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| `sec:boeing:10k:fy2018` | {rec['fy2018']['chunks']} | {rec['fy2018']['mentions']} | "
            f"{rec['fy2018']['dormant']} | {rec['fy2018']['relations_withdrawn']} | "
            f"{rec['fy2018']['relations_orphaned']} | {rec['fy2018']['latency_ms']} |"
        ),
        (
            f"| `sec:boeing:10k:fy2006` | {rec['fy2006']['chunks']} | {rec['fy2006']['mentions']} | "
            f"{rec['fy2006']['dormant']} | {rec['fy2006']['relations_withdrawn']} | "
            f"{rec['fy2006']['relations_orphaned']} | {rec['fy2006']['latency_ms']} |"
        ),
        (
            f"| `sec:boeing:10k:fy2020` | {rec['fy2020']['chunks']} | {rec['fy2020']['mentions']} | "
            f"{rec['fy2020']['dormant']} | {rec['fy2020']['relations_withdrawn']} | "
            f"{rec['fy2020']['relations_orphaned']} | {rec['fy2020']['latency_ms']} |"
        ),
        (
            f"| `sec:boeing:10k:fy2006` (repeat) | {rec['fy2006_repeat_idempotent']['chunks']} | "
            f"{rec['fy2006_repeat_idempotent']['mentions']} | {rec['fy2006_repeat_idempotent']['dormant']} | "
            f"{rec['fy2006_repeat_idempotent']['relations_withdrawn']} | "
            f"{rec['fy2006_repeat_idempotent']['relations_orphaned']} | "
            f"{rec['fy2006_repeat_idempotent']['latency_ms']} |"
        ),
        "",
        f"- Intermediate check after tombstoning FY2018 alone: `KC-46A Tanker` stayed active and its `source_doc_keys` shrank strictly to `{i4['intermediate_step_fy2018_kc46a_provenance']}`.",
        f"- After tombstoning all 3 stale filings: `Boeing` provenance shrank strictly to `{i4['post_tombstone_shared_boeing_provenance']}` and `(Boeing, operates, Commercial Airplanes)` shrank strictly to `{i4['post_tombstone_shared_relation_provenance']}`.",
        f"- Non-destructive verification via `post-graph` vertex reads: `{nd['total_document_rows_in_primary']}` total rows preserved (`{nd['tombstoned_rows_preserved']}` marked `tombstoned=True`, `{nd['active_rows_remaining']}` active, `{nd['rows_deleted']}` deleted).",
        f"- Dormant entities (`{nd['dormant_entities_count']}`): {', '.join(f'`{n}`' for n in nd['dormant_entities'])}.",
        f"- Active entities (`{nd['active_entities_count']}`): {', '.join(f'`{n}`' for n in nd['active_entities'])}.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    report = asyncio.run(run_eval())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "v127_provenance_tombstone_eval.json"
    md_path = REPORTS_DIR / "v127_provenance_tombstone_eval.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"\nWrote JSON report: {json_path}")
    print(f"Wrote Markdown report: {md_path}")


if __name__ == "__main__":
    main()
