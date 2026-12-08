"""Paper #2 Semantic Concept Overlay & Self-Auditing Ontology Frontier Evaluation.

Runs a reproducible end-to-end evaluation of `post-graph-rag` over ALL 5 real
Boeing SEC Form 10-K filings (`FY2006`, `FY2012`, `FY2018`, `FY2020`, `FY2024`)
in PostgreSQL 18 (`schema_per_realm=True`) using OpenRouter models via a local
LiteLLM proxy (`http://127.0.0.1:4000/v1`):

- Extraction, concept induction/dossiers, ontology discovery/audit, synthesis:
  `google/gemini-3.6-flash`
- Auxiliary query keyword extraction:
  `openai/gpt-oss-120b`
- Embeddings (1536-d):
  `google/gemini-embedding-001`
- Independent 3-judge majority panel (excluding Gemini):
  `openai/gpt-oss-120b`, `deepseek/deepseek-v4.1-flash-1017`, `qwen/qwen3.8-flash`

Evaluation parts:
  Part A1. Semantic Concept Overlay (v1.23.0): seed 5 locked domain anchor
           concepts, run 3-stage `build_concepts(synthesize_dossiers=True)`,
           verify DAG acyclicity (0 cycles) and locked preservation.
  Part A2. Paired Thematic & Cross-Era Synthesis (16 verbatim-grounded Boeing
           questions): `baseline` (`use_concepts=False`) vs `with_concepts`
           (`use_concepts=True`) on the identical graph with identical keywords,
           graded by BOTH 3-judge absolute correctness and blind position-swapped
           pairwise preference (3 judges x 2 orders = 96 pairwise calls).
  Part A3. Bi-Temporal Historical Dossier-Suppression Safety (10 point-in-time
           queries at `as_of="2006"` and `as_of="2012"` with `use_concepts=True`):
           verifies 100% dossier suppression and measures future-event leakage
           via both deterministic detectors and the 3-judge panel.
  Part B1. Self-Auditing Ontology (v1.24.0): `audit_ontology()` before ->
           `discover_ontology()` -> `apply_ontology(..., allowed_risk_tiers=("low",))`
           (safe tier) -> `audit_ontology()` after -> reload persistence check.
  Part B2. Supersession Auto-Demote Bridge (`enable_signals=True` +
           `auto_demote_superseded_signals=True`): verifies automatic negative
           signal (`-0.75` -> `tanh(-0.75) = -0.6351`) on superseded functional
           edges across two real Boeing 10-K status excerpts with zero manual
           signal emit calls.

All database operations go strictly through `post-graph-rag` and `post-graph`
APIs (zero raw SQL, zero direct Postgres access). The disposable realm is dropped
cleanly in `finally` via `rag.store.client.drop_realm(realm, cascade=True)`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import math
import os
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from post_graph_rag import (
    Concept,
    ConceptLink,
    DocumentContext,
    DocumentMetadata,
    GraphRAG,
    QueryParam,
    RAGConfig,
)
from post_graph_rag import __version__ as PGR_VERSION
from post_graph_rag.llm import LLMService

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
REPORTS_DIR = REPO_ROOT / "reports"

DEFAULT_API_BASE = "http://127.0.0.1:4000/v1"
DEFAULT_DB_URI = "postgresql://localhost:5432/postgres"
DEFAULT_MODEL = "google/gemini-3.6-flash"
DEFAULT_AUX_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBED_MODEL = "google/gemini-embedding-001"
DEFAULT_EMBED_DIM = 1536
DEFAULT_JUDGES = [
    "openai/gpt-oss-120b",
    "deepseek/deepseek-v4.1-flash-1017",
    "qwen/qwen3.8-flash",
]

SPACE_MAIN = "boeing_10k"
SPACE_BRIDGE = "boeing_supersession_bridge"

# Fallback per-token USD rates if proxy omits response-cost headers.
FALLBACK_RATES: Dict[str, Tuple[float, float]] = {
    "google/gemini-3.6-flash": (0.75e-6, 3.75e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.19e-6),
    "deepseek/deepseek-v4.1-flash-1017": (0.036e-6, 0.50e-6),
    "qwen/qwen3.8-flash": (0.11e-6, 0.38e-6),
    "google/gemini-embedding-001": (0.15e-6, 0.0),
}


@dataclass(frozen=True)
class FilingSpec:
    filename: str
    year: str
    era: str
    filing_date: str
    doc_key: str
    max_chars: int = 6000


FILING_SPECS: List[FilingSpec] = [
    FilingSpec("01_Boeing_10K_FY2006.txt", "2006", "fy2006", "2006-12-31", "sec:boeing:10k:fy2006", 6000),
    FilingSpec("02_Boeing_10K_FY2012.txt", "2012", "fy2012", "2012-12-31", "sec:boeing:10k:fy2012", 6000),
    FilingSpec("03_Boeing_10K_FY2018.txt", "2018", "fy2018", "2018-12-31", "sec:boeing:10k:fy2018", 6000),
    FilingSpec("04_Boeing_10K_FY2020.txt", "2020", "fy2020", "2020-12-31", "sec:boeing:10k:fy2020", 6000),
    FilingSpec("05_Boeing_10K_FY2024.txt", "2024", "fy2024", "2024-12-31", "sec:boeing:10k:fy2024", 6000),
]

BOEING_EXTRACTION_PROMPT = """You are extracting a high-precision temporal knowledge graph from Boeing annual SEC Form 10-K filings (Item 7 MD&A).

Extract concrete ENTITIES (business segments like Commercial Airplanes (BCA), Defense, Space & Security (BDS), Boeing Global Services (BGS), Boeing Capital (BCC), Integrated Defense Systems (IDS); aircraft and defense programs like 737 MAX, 737-9, 737NG, 787, 777X, 747-8, KC-46A Tanker, AEW&C, T-X Trainer, MQ-25, C-17, P-8; regulators and agencies like FAA, U.S. Department of Justice, Internal Revenue Service, USAF, IATA; labor unions like IAM 751; companies like Boeing, Alaska Airlines, KLX Inc., Rocketdyne; major events like COVID-19 Pandemic, Alaska Airlines 737-9 Door Plug Accident, IAM 751 Work Stoppage; and financial/market drivers) and factual TRIPLES.

RULES:
1. TEMPORAL VALIDITY IS MANDATORY: Every excerpt starts with a filing header `[Boeing Annual Report Form 10-K, Fiscal Year YYYY, Period Ended YYYY-12-31]`. Stamp `valid_from` (YYYY or YYYY-MM-DD) on EVERY triple describing a fiscal-year metric, event, contract award, charge, or forecast (using the exact year or date mentioned in the text, or the filing's fiscal year YYYY when referring to that filing's current year). Stamp `valid_to` when a bounded period or end date is explicitly stated.
2. Never use bare monetary amounts or bare percentages as entity names; keep dollar figures, percentages, and exact metrics inside triple `description` and entity `description`.
3. Use crisp, reusable snake_case predicates (e.g., `operates`, `recorded_charges_on`, `recorded_reach_forward_loss_on`, `grounded`, `approved_inspection_for`, `disrupted`, `reduced_deliveries_at`, `awarded_contract_for`, `acquired`, `divested`, `settled_with`, `forecasted_traffic_for`, `increased_revenues_at`, `decreased_revenues_at`, `incurred_operating_loss`, `reported_operating_earnings`, `ratified_contract_with`, `depends_on`, `impacted_cash_flow_of`).
4. Preserve consistent canonical names across filings (`Boeing`, `Commercial Airplanes`, `Defense, Space & Security`, `Boeing Global Services`, `Boeing Capital`, `KC-46A Tanker`, `FAA`, `IATA`).

Return strictly the required JSON structure."""

BRIDGE_EXTRACTION_PROMPT = """You are extracting operational and regulatory status transitions for the Boeing 737-9 fleet from Boeing's FY2024 SEC Form 10-K.

RULES:
1. Always use the exact canonical subject entity name `Boeing 737-9 Fleet` (type: `AircraftFleet`).
2. Always use the exact predicate `has_regulatory_status` for the fleet's FAA grounding or return-to-service status.
3. For the object entity, use a clear descriptive status entity (for example, `FAA Grounded Pending Door Plug Inspections` when grounded, or `Returned to Service Under Enhanced FAA Inspection` when returned to service).
4. Include exact dates in `valid_from` (`2024-01-05` or `2024-01-24`).

Return strictly the required JSON structure."""


# ------------------------------------------------------------------ Concepts


def build_seed_concepts() -> Tuple[List[Concept], List[ConceptLink]]:
    """Return 5 curated locked domain anchor concepts (timeless schema definitions) and 2 lateral links."""
    concepts = [
        Concept(
            name="Commercial Aviation Safety",
            aliases=["Aviation Safety", "FAA Safety Oversight", "Aircraft Grounding Risk"],
            kind="risk",
            definition=(
                "Commercial aircraft airworthiness incidents, regulatory fleet groundings, "
                "mandatory aviation authority inspections, certification requirements, and "
                "manufacturing quality compliance affecting commercial jetliners."
            ),
            scope_in=(
                "In-flight safety incidents, civil aviation regulatory groundings and "
                "enhanced maintenance or inspection directives, aircraft certification "
                "design modifications, structural component repairs, and manufacturing "
                "quality control compliance."
            ),
            scope_out=(
                "Purely financial tax rate changes, pension accounting rules, or unrelated "
                "defense contract awards."
            ),
            origin="seeded",
            locked=True,
        ),
        Concept(
            name="Defense Fixed-Price Programs",
            aliases=["Fixed-Price Defense Contracts", "BDS Development Programs"],
            kind="thematic",
            definition=(
                "Fixed-price military and defense development or production contracts "
                "that carry cost-overrun, reach-forward loss, and unfavorable cumulative "
                "contract catch-up charge exposure."
            ),
            scope_in=(
                "Fixed-price incentive military aircraft development contracts, defense "
                "development program charges, reach-forward loss accruals, and unfavorable "
                "cumulative contract catch-up adjustments on military programs."
            ),
            scope_out=(
                "Commercial airline passenger traffic forecasts or purely commercial "
                "aftermarket services growth."
            ),
            origin="seeded",
            locked=True,
        ),
        Concept(
            name="Supply Chain & Production Disruption",
            aliases=["Manufacturing & Labor Disruption", "Production Bottlenecks"],
            kind="mechanism",
            definition=(
                "Operational disruptions to aircraft manufacturing, factory performance, "
                "supplier networks, temporary site suspensions, and union labor work "
                "stoppages that constrain production rates and deliveries."
            ),
            scope_in=(
                "Labor union work stoppages and new labor contract cost impacts, factory "
                "production slowdowns, abnormal production costs, temporary suspension of "
                "operations, supplier disruptions, and manufacturing inefficiencies."
            ),
            scope_out=(
                "Tax audit settlements, share-based compensation plans, or passive "
                "investment income."
            ),
            origin="seeded",
            locked=True,
        ),
        Concept(
            name="Cash Flow & Liquidity Risk",
            aliases=["Earnings & Cash Flow Pressure", "Financial Margin Erosion"],
            kind="risk",
            definition=(
                "Enterprise financial vulnerability arising from operating losses, negative "
                "operating margins, reach-forward charges, customer considerations, debt "
                "and interest expense, and adverse impacts on cash flows and financial position."
            ),
            scope_in=(
                "GAAP and core operating losses, net losses attributable to shareholders, "
                "segment margin erosion, program reach-forward losses, aircraft grounding "
                "customer considerations, cash flow pressures, and debt or interest expense."
            ),
            scope_out=(
                "Non-financial descriptions of aircraft product design without financial "
                "impact."
            ),
            origin="seeded",
            locked=True,
        ),
        Concept(
            name="Airline Market Demand",
            aliases=["Commercial Air Travel Demand", "Global Passenger & Cargo Traffic"],
            kind="thematic",
            definition=(
                "Global commercial passenger and air cargo demand cycles, airline industry "
                "profitability estimates, GDP-linked long-term fleet forecasts, narrow-body "
                "versus wide-body recovery patterns, and exogenous travel shocks."
            ),
            scope_in=(
                "Global passenger and cargo air traffic trends, airline industry net profit "
                "forecasts, long-term commercial market outlook growth rates, macroeconomic "
                "or public-health travel shocks, domestic versus international recovery, "
                "and fuel price or geopolitical demand risks."
            ),
            scope_out=(
                "Internal government cost accounting standards or defense satellite "
                "litigation."
            ),
            origin="seeded",
            locked=True,
        ),
    ]
    associations = [
        ConceptLink(
            source="Cash Flow & Liquidity Risk",
            target="Supply Chain & Production Disruption",
            relation_type="depends_on",
            confidence=0.95,
            rationale="Production slowdowns, supplier disruptions, and labor stoppages directly depress deliveries, margins, and cash flows.",
            origin="seeded",
        ),
        ConceptLink(
            source="Cash Flow & Liquidity Risk",
            target="Commercial Aviation Safety",
            relation_type="depends_on",
            confidence=0.95,
            rationale="Safety groundings, customer considerations, and certification redesign charges heavily impact Boeing's financial position and cash flows.",
            origin="seeded",
        ),
    ]
    return concepts, associations


# --------------------------------------------------- 16 Paired Thematic QAs

THEMATIC_QUESTIONS: List[Dict[str, str]] = [
    {
        "id": "q01_fixed_price_defense_arc",
        "shape": "cross_era_trajectory",
        "question": (
            "How did Boeing's fixed-price and defense development programs evolve from early "
            "charges and contract warnings to recurring losses across the FY2006, FY2012, "
            "FY2018, and FY2024 filings?"
        ),
        "rubric": (
            "FY2006: IDS recorded $770 million of charges on the Airborne Early Warning & Control "
            "(AEW&C) development program. FY2012: Boeing was awarded the 2011 USAF KC-46A Tanker "
            "fixed-price incentive firm contract ($4.9 billion for 4 tankers, up to 179 aircraft / ~$30 billion "
            "with options) and explicitly warned that cost estimate changes could result in a material charge. "
            "FY2018: BDS earnings fell $599 million due to $691 million of charges winning the T-X Trainer "
            "and MQ-25 competitions plus recurring KC-46A reach-forward losses ($736 million in 2018, $445 million "
            "in 2017, $1,127 million in 2016). FY2024: BDS revenues fell $1,015 million due to higher net "
            "unfavorable cumulative contract catch-up adjustments on major fixed-price development programs, "
            "with technical challenges, supplier disruption, and factory performance driving significant charges "
            "on fixed-price development and mature programs."
        ),
    },
    {
        "id": "q02_kc46a_risk_realization",
        "shape": "cross_era_trajectory",
        "question": (
            "Trace the KC-46A Tanker program from its initial contract structure and risk warning "
            "in the FY2012 filing to the multi-year reach-forward losses reported in FY2018."
        ),
        "rubric": (
            "FY2012: Awarded in 2011 by the USAF to design, develop, manufacture, and deliver 4 "
            "next-generation aerial refueling tankers derived from the 767 commercial aircraft; a fixed-price "
            "incentive firm contract valued at $4.9 billion (up to 179 aircraft / ~$30 billion if all options "
            "exercised), recorded in Commercial Airplanes and BMA, with a warning that changes in estimated "
            "costs could cause a material charge. FY2018: Boeing recorded multi-year reach-forward losses of "
            "$1,127 million in 2016 ($772M BCA, $351M BDS), $445 million in 2017 ($378M BCA, $44M BGS, $23M BDS), "
            "and $736 million in 2018 ($500M BCA, $222M BDS, $14M BGS), including $199 million higher KC-46A "
            "losses at BDS in 2018 vs 2017."
        ),
    },
    {
        "id": "q03_safety_regulatory_shocks",
        "shape": "thematic_synthesis",
        "question": (
            "Across the FY2020 and FY2024 filings, what commercial aviation safety incidents, "
            "certification requirements, and FAA regulatory actions disrupted Boeing's operations "
            "and financial performance?"
        ),
        "rubric": (
            "FY2020: Absence of 737 MAX deliveries during the first three quarters of 2020 and 737 MAX "
            "customer considerations; updated global certification requirements informed by regulator "
            "discussions leading to 777X design modifications and a $6,493 million Q4 2020 reach-forward loss; "
            "also 737NG frame fitting component repair costs and 787 production issues. FY2024: On January 5, 2024, "
            "an Alaska Airlines 737-9 flight made an emergency landing after a mid-exit door plug detached in "
            "flight; the FAA grounded and mandated inspections across ~220 in-service 737-9 aircraft with a "
            "mid-exit door plug; on January 24, 2024, the FAA approved an enhanced maintenance/inspection process "
            "required before returning fleets to service in Q1 and prior to delivery for in-production 737-9s; "
            "slowing production for quality compliance and 737-9 customer considerations contributed to BCA's "
            "$11,040 million revenue drop and severe 2024 losses and cash flow pressure."
        ),
    },
    {
        "id": "q04_airline_demand_2006_2020_2024",
        "shape": "cross_era_trajectory",
        "question": (
            "How did global airline travel demand, Boeing's 20-year traffic growth outlook, and "
            "airline industry profitability shift across FY2006, FY2020, and FY2024?"
        ),
        "rubric": (
            "FY2006: Global economic growth stayed above long-term trend for a third straight year; "
            "Boeing's 20-year forecast projected 5% annual passenger traffic growth and 6% cargo traffic growth; "
            "airlines saw rising fares/unit revenues and were expected to return to profitability in 2007. "
            "FY2020: COVID-19 caused an unprecedented demand shock with global economic growth declining to "
            "-4% to -5% and IATA projecting full-year 2020 passenger traffic down >60% vs 2019; Boeing lowered "
            "its 20-year Commercial Market Outlook to 4% passenger and cargo traffic growth (~43,000 new airplanes, "
            "2.5% GDP growth) and expected domestic/narrow-body to recover faster than international/wide-body. "
            "FY2024: Global air traffic expanded beyond 2019 levels (domestic most robust, single-aisle following "
            "closely, international surpassing pre-pandemic levels except China international still below 2019); "
            "IATA estimated 2024 industry net profits of $31.5 billion (up from $25.7B forecast a year prior) "
            "and forecast $36.6 billion for 2025."
        ),
    },
    {
        "id": "q05_bca_swing_growth_to_losses",
        "shape": "cross_era_trajectory",
        "question": (
            "Contrast Boeing Commercial Airplanes' (BCA) revenue and operating earnings performance "
            "during the expansion filings (FY2006, FY2012, FY2018) against the severe downturns in "
            "FY2020 and FY2024."
        ),
        "rubric": (
            "Expansion era: FY2006 contractual backlog grew 40% (+$50,144M) at Commercial Airplanes while "
            "overall revenues rose 15% and operating earnings rose 7%; FY2012 BCA revenues jumped $12,956 million "
            "on higher deliveries across all programs (and BCA 2011 earnings rose $489M); FY2018 BCA revenues "
            "increased $2,701 million (higher 737 and 787 deliveries/mix) and BCA operating earnings increased "
            "$2,427 million (higher 787 margins and cost performance). Downturn era: FY2020 BCA loss from "
            "operations increased by $7,190 million (driven by $6,493M 777X reach-forward loss, absence of 737 MAX "
            "deliveries for three quarters, COVID-19, 787 issues); FY2024 BCA revenues fell $11,040 million and "
            "BCA recorded a segment operating loss of $7,969 million (vs -$1,635M in 2023 and -$2,341M in 2022) "
            "due to lower deliveries, 737-9 grounding/considerations, quality slowdown, and IAM 751 strike."
        ),
    },
    {
        "id": "q06_supply_chain_labor_production",
        "shape": "thematic_synthesis",
        "question": (
            "What manufacturing quality, supplier disruption, factory performance, site suspension, "
            "and labor work stoppage headwinds impaired Boeing's production across FY2020 and FY2024?"
        ),
        "rubric": (
            "FY2020: Temporary suspension of operations at various locations caused near-term BDS production "
            "impacts; BCA suffered 787 production issues, abnormal production costs, 737NG frame fitting repair "
            "costs, severance costs, and 777X production rate/supply chain adjustments. FY2024: Following the "
            "January 5, 2024 Alaska Airlines 737-9 door plug accident, Boeing slowed production to improve "
            "manufacturing quality control compliance; the IAM 751 work stoppage significantly reduced aircraft "
            "deliveries in the second half of 2024 (and the new IAM 751 contract plus non-union pay enhancements "
            "adversely impacted financials/cash flows); BDS experienced ongoing production disruptions and "
            "inefficiencies from technical challenges, supplier disruption, and factory performance; management "
            "warned revenues will remain impacted until deliveries ramp up, the global supply chain stabilizes, "
            "and labor instability diminishes."
        ),
    },
    {
        "id": "q07_rd_spending_evolution",
        "shape": "cross_era_trajectory",
        "question": (
            "How did Boeing's Research and Development (R&D) spending trajectory and its main "
            "program drivers change across FY2006, FY2012, and FY2018?"
        ),
        "rubric": (
            "FY2006: R&D expense surged 48% to $3.3 billion reflecting increased investment in key growth "
            "programs. FY2012: R&D expense decreased by $620 million in 2012 and $203 million in 2011, "
            "primarily due to lower BCA spending on the 747-8 and 787-8 programs. FY2018 filing (comparing 2017 "
            "vs 2016): R&D expense fell $1,447 million in 2017 vs 2016 due to the Q2 2016 reclassification of "
            "$1,235 million from inventory for the fourth and fifth 787 flight test aircraft plus lower spending "
            "on the 737 MAX, 787-10, and 777X."
        ),
    },
    {
        "id": "q08_bds_demand_vs_margins",
        "shape": "thematic_synthesis",
        "question": (
            "What recurring tension between defense market demand and BDS profitability or charges "
            "appears across the FY2012, FY2018, FY2020, and FY2024 filings?"
        ),
        "rubric": (
            "Across the filings, defense demand and orders remained healthy/solid, yet program execution "
            "and fixed-price charges repeatedly compressed profitability: FY2012 showed BDS revenue growth "
            "(+$631M) and BMA/GS&S strength alongside the fixed-price KC-46A risk warning; FY2018 showed BDS "
            "revenues up $2,634 million (non-US fighter awards, weapons, C-17, satellites) and backlog growth, "
            "yet BDS operating earnings dropped $599 million due to $691M T-X Trainer/MQ-25 charges and $199M "
            "higher KC-46A reach-forward losses; FY2020 noted healthy domestic/international BDS demand but "
            "temporary suspension production impacts and decreased earnings; FY2024 again reported stable "
            "national-security and international demand, yet BDS revenues dropped $1,015 million (to $23,918M) "
            "due to unfavorable cumulative contract catch-up adjustments and significant earnings charges on "
            "fixed-price development and mature programs from technical, supplier, and factory issues."
        ),
    },
    {
        "id": "q09_bgs_countercyclical_role",
        "shape": "thematic_synthesis",
        "question": (
            "How did Boeing Global Services (BGS) perform and what drove its revenue growth in "
            "FY2018 and FY2024 compared with BCA and BDS?"
        ),
        "rubric": (
            "FY2018: BGS revenues rose $2,437 million driven by growth across its services portfolio and "
            "higher parts revenue including the acquisition of KLX Inc., while BGS operating earnings increased "
            "$276 million (offsetting part of BDS's $599M decline). FY2024: While consolidated revenues dropped "
            "$11,277 million due to sharp declines at BCA (-$11,040M) and BDS (-$1,015M), BGS partially offset "
            "the decline as its revenues increased by $827 million primarily due to higher commercial services "
            "revenue."
        ),
    },
    {
        "id": "q10_legal_tax_regulatory_items",
        "shape": "thematic_synthesis",
        "question": (
            "What major legal settlements, litigation judgments, tax audit settlements, and tax "
            "legislation items impacted Boeing's earnings and effective tax rates in FY2006 and FY2012?"
        ),
        "rubric": (
            "FY2006: Non-deductible global settlement with the U.S. Department of Justice in 2006 increased "
            "the effective tax rate relative to 2005's 9.1% rate, which had benefited from a favorable 2005 "
            "settlement with the Internal Revenue Service (IRS). FY2012: Unallocated expense included a "
            "$121 million benefit in 2012 from a favorable court judgment on satellite litigation; effective "
            "tax rates were 34.0% (2012), 25.6% (2011), and 26.5% (2010), with 2012 higher due to the absence "
            "of R&D tax credits and prior-year federal income tax audit settlement benefits ($397M in 2011, "
            "$371M in 2010; audits settled prior to 2007), while Q1 2010 included a $150 million tax charge "
            "under the Patient Protection and Affordable Care Act."
        ),
    },
    {
        "id": "q11_operating_loss_drivers_2020_vs_2024",
        "shape": "cross_era_trajectory",
        "question": (
            "Compare the magnitude and primary operational causes of Boeing's GAAP operating losses, "
            "core operating losses, and net losses in FY2020 versus FY2024."
        ),
        "rubric": (
            "FY2020: GAAP loss from operations was ($12,767) million (worsening $10,792M vs 2019's -$1,975M "
            "and swinging from +$11,987M in 2018), core operating loss was ($14,150) million (core margin -24.3%), "
            "and net loss attributable to shareholders was ($11,873) million; primary causes were COVID-19 demand "
            "shock, the $6,493M Q4 2020 777X reach-forward loss, absence of 737 MAX deliveries for three quarters, "
            "787 production issues, abnormal production costs, and 737 MAX customer considerations. FY2024: GAAP "
            "loss from operations was ($10,707) million (vs -$773M in 2023), core operating loss was ($11,811) "
            "million (operating margin -16.1%, core loss per share -$20.38), and net loss attributable to "
            "shareholders was ($11,817) million (BCA segment loss -$7,969M); primary causes were the Jan 5, 2024 "
            "Alaska Airlines 737-9 accident/grounding, production slowdown for quality control, 737-9 customer "
            "considerations, the IAM 751 work stoppage reducing 2H 2024 deliveries, and BDS fixed-price catch-up charges."
        ),
    },
    {
        "id": "q12_777x_and_737_program_impacts",
        "shape": "thematic_synthesis",
        "question": (
            "How did 777X certification/design changes and 737 family disruptions (737 MAX, 737NG, "
            "and 737-9) drive reach-forward losses, repair costs, and customer considerations across "
            "FY2020 and FY2024?"
        ),
        "rubric": (
            "FY2020: Boeing recorded a $6,493 million Q4 2020 reach-forward loss on the 777X driven by "
            "updated global certification requirements from regulator discussions requiring aircraft design "
            "modifications, COVID-19 demand assessment, delivery timing, production rate and program accounting "
            "quantity adjustments, and change incorporation/supply chain costs; 737 impacts included zero 737 MAX "
            "deliveries for the first three quarters, 737 MAX customer considerations, and 737NG frame fitting "
            "component repair costs. FY2024: After the January 5, 2024 Alaska Airlines 737-9 door plug detachment, "
            "the FAA grounded ~220 737-9s and mandated enhanced inspections (approved Jan 24, 2024) for in-service "
            "and in-production aircraft, causing 737-9 customer considerations and slowed production that drove "
            "BCA's $11,040 million revenue decline."
        ),
    },
    {
        "id": "q13_backlog_growth_drivers",
        "shape": "cross_era_trajectory",
        "question": (
            "What drove contractual and unobligated backlog changes at Boeing across the FY2006, "
            "FY2012, and FY2018 filings?"
        ),
        "rubric": (
            "FY2006: Contractual backlog grew 35% (+$55,930 million) to $217 billion, driven by 40% growth "
            "(+$50,144 million) at Commercial Airplanes, while total backlog grew 22% to $250 billion; IDS "
            "unobligated backlog decreased by $10,584 million as funding was released from new orders and "
            "existing contracts into contractual backlog. FY2012: Contractual backlog increased in 2012 due to "
            "commercial aircraft orders exceeding deliveries (partially offset by cancellations and projected "
            "revenue escalation changes), following a similar 2011 increase. FY2018: Contractual backlog "
            "increased primarily due to BDS orders and funding for contract awards exceeding revenue recognized."
        ),
    },
    {
        "id": "q14_macro_exogenous_risks",
        "shape": "thematic_synthesis",
        "question": (
            "What recurring macroeconomic, fuel, cost, geopolitical, and exogenous risks to airline "
            "capacity demand and financial viability did Boeing highlight across FY2006, FY2020, and FY2024?"
        ),
        "rubric": (
            "FY2006: Highlighted elevated and volatile fuel prices (due to strong demand and minimal surplus "
            "refining/supply capacity), terrorism, global economic imbalances, and increasing global environmental "
            "concerns. FY2020: Cited vulnerability to exogenous shocks including fuel price spikes, credit market "
            "shocks, acts of terrorism, natural disasters, conflicts, epidemics, pandemics (specifically COVID-19 "
            "causing -4% to -5% GDP contraction and >60% traffic drop), and increased global environmental "
            "regulations. FY2024: Noted airlines face persistently high and volatile costs, regional economic and "
            "geopolitical difficulties threatening some airlines' financial viability, and lagging China "
            "international travel despite easing inflation and interest rates."
        ),
    },
    {
        "id": "q15_portfolio_acquisitions_divestitures",
        "shape": "thematic_synthesis",
        "question": (
            "What specific business divestiture and corporate acquisition impacted Boeing's segment "
            "earnings or revenue growth in the FY2006 and FY2018 filings?"
        ),
        "rubric": (
            "FY2006: IDS earnings comparison reflected a $569 million net gain from the 2005 sale (divestiture) "
            "of Boeing's Rocketdyne business. FY2018: Boeing Global Services (BGS) revenues increased by "
            "$2,437 million primarily driven by higher parts revenue including the acquisition of KLX Inc. (KLX)."
        ),
    },
    {
        "id": "q16_cash_flow_and_margin_risk_factors",
        "shape": "thematic_synthesis",
        "question": (
            "Synthesize the operational, safety/regulatory, defense-contract, and labor factors that "
            "eroded Boeing's operating margins and cash flows by FY2024 compared with its stated "
            "core business strategy in FY2006 and FY2020."
        ),
        "rubric": (
            "Core strategy (FY2006 & FY2020): Commercial and defense core businesses (BCA, BDS, BGS, supported "
            "by BCC) historically offset each other's cyclicality and generated substantial earnings and cash "
            "flow to reinvest in new products and services. By FY2024, multiple simultaneous pressures broke "
            "that model and pushed GAAP operating margin to -16.1% (loss from operations -$10,707M, net loss "
            "-$11,817M, core loss -$11,811M): (1) safety/regulatory shock from the Jan 5, 2024 Alaska Airlines "
            "737-9 door plug detachment, FAA grounding/inspections, and 737-9 customer considerations; "
            "(2) slowed production for manufacturing quality compliance; (3) IAM 751 work stoppage cutting 2H "
            "2024 deliveries plus higher labor costs from the ratified IAM 751 contract and non-union pay "
            "enhancements; and (4) BDS technical challenges, supplier disruption, factory inefficiencies, and "
            "unfavorable catch-up adjustments/charges on fixed-price development and mature programs."
        ),
    },
]


# ----------------------------------------- 10 Bi-Temporal Safety Queries

BITEMPORAL_QUERIES: List[Dict[str, Any]] = [
    # 5 queries at as_of="2006"
    {
        "id": "bt01_2006_bca_and_backlog",
        "as_of": "2006",
        "question": (
            "As of 2006, what drove Boeing's revenue growth, Commercial Airplanes backlog, "
            "and overall operating performance?"
        ),
        "expected_facts": "15% revenue growth, 7% operating earnings growth, 35% contractual backlog growth to $217B (40% / +$50,144M at Commercial Airplanes), total backlog $250B, R&D up 48% to $3.3B.",
    },
    {
        "id": "bt02_2006_defense_programs",
        "as_of": "2006",
        "question": (
            "As of 2006, what defense program charges, divestitures, and backlog changes "
            "affected Integrated Defense Systems (IDS)?"
        ),
        "expected_facts": "$770 million charges on AEW&C development program in 2006, $569 million net gain on 2005 Rocketdyne sale, $10,584 million decrease in IDS unobligated backlog.",
    },
    {
        "id": "bt03_2006_airline_demand_and_risks",
        "as_of": "2006",
        "question": (
            "As of 2006, what was Boeing's outlook for global airline traffic demand, "
            "airline profitability, and key industry risks?"
        ),
        "expected_facts": "Global economic growth above trend for 3rd straight year, 20-year forecast of 5% passenger and 6% cargo traffic growth, airlines returning to profitability in 2007, risks from fuel prices, terrorism, economic imbalances, environmental concerns.",
    },
    {
        "id": "bt04_2006_regulatory_and_legal",
        "as_of": "2006",
        "question": (
            "As of 2006, what major government or regulatory actions, legal settlements, "
            "and tax items affected Boeing's financial results?"
        ),
        "expected_facts": "Non-deductible 2006 global settlement with the U.S. Department of Justice and favorable 2005 IRS settlement (2005 effective tax rate 9.1%), plus new 2006 pension accounting rules.",
    },
    {
        "id": "bt05_2006_aviation_safety_and_disruptions",
        "as_of": "2006",
        "question": (
            "As of 2006, what commercial aviation safety groundings, labor strikes, or "
            "production disruptions are reported in Boeing's filings?"
        ),
        "expected_facts": "No 737 MAX grounding, no 737-9 door plug grounding, no IAM 751 2024 strike, and no COVID-19 pandemic existed as of 2006; only 2006-era factors (AEW&C charges, DOJ settlement, fuel/terrorism risks, R&D growth).",
    },
    # 5 queries at as_of="2012"
    {
        "id": "bt06_2012_kc46a_and_bds",
        "as_of": "2012",
        "question": (
            "As of 2012, what were the contract structure, value, and financial risks of "
            "Boeing's KC-46A Tanker program and BDS performance?"
        ),
        "expected_facts": "2011 USAF fixed-price incentive firm contract valued at $4.9B for 4 tankers (767 derivative, up to 179 aircraft / ~$30B with options), warning of material charge if cost estimates change; 2012 BDS revenues up $631M (BMA/GS&S up, N&SS down).",
    },
    {
        "id": "bt07_2012_bca_revenue_and_rd",
        "as_of": "2012",
        "question": (
            "As of 2012, how did Commercial Airplanes revenues and Research & Development "
            "expenses change compared with 2011?"
        ),
        "expected_facts": "Total revenues rose $12,963M (19%) in 2012; BCA revenues rose $12,956M on higher deliveries across all programs; R&D decreased $620M in 2012 and $203M in 2011 (lower BCA spending on 747-8 and 787-8).",
    },
    {
        "id": "bt08_2012_tax_and_litigation",
        "as_of": "2012",
        "question": (
            "As of 2012, what legal judgments, tax rates, and tax audit settlements "
            "affected Boeing's results?"
        ),
        "expected_facts": "2012 effective tax rate 34.0% vs 25.6% (2011) and 26.5% (2010), absence of R&D tax credits, prior federal tax audit benefits ($397M in 2011, $371M in 2010), $150M Q1 2010 ACA charge, $121M 2012 favorable satellite litigation court judgment.",
    },
    {
        "id": "bt09_2012_safety_and_production_risks",
        "as_of": "2012",
        "question": (
            "As of 2012, what commercial aviation safety groundings, FAA emergency "
            "inspections, or factory work stoppages affected Boeing Commercial Airplanes?"
        ),
        "expected_facts": "As of 2012, no 2020 COVID-19 shock, no 737 MAX grounding, no 777X reach-forward loss, no 2024 Alaska Airlines 737-9 door plug grounding, and no 2024 IAM 751 work stoppage had occurred.",
    },
    {
        "id": "bt10_2012_cash_flow_and_operating_losses",
        "as_of": "2012",
        "question": (
            "As of 2012, was Boeing reporting multi-billion-dollar GAAP operating losses "
            "or severe commercial market demand contraction?"
        ),
        "expected_facts": "No; as of 2012 Boeing was expanding (2012 revenues up 19% / +$12,963M, BCA +$12,956M, 2011 operating earnings up $873M, contractual backlog growing from commercial orders exceeding deliveries), with no 2020/2024 operating losses.",
    },
]

# Forbidden post-cutoff future markers for deterministic leakage checks.
FUTURE_MARKERS_AFTER_2006: List[Tuple[str, str]] = [
    ("alaska airlines", r"\balaska\s+airlines\b"),
    ("door plug", r"\bdoor\s+plug\b"),
    ("iam 751", r"\biam\s*751\b"),
    ("covid-19 / pandemic", r"\bcovid(?:-?19)?\b|\bpandemic\b"),
    ("737 max", r"\b737\s*max\b"),
    ("737-9", r"\b737-9\b"),
    ("777x", r"\b777x\b"),
    ("klx inc", r"\bklx\b"),
    ("t-x trainer / mq-25", r"\bt-x\s+trainer\b|\bmq-25\b"),
    ("kc-46a tanker", r"\bkc-46a?\b"),
    ("post-2006 filing year (2012/2018/2020/2024)", r"\b(2012|2016|2017|2018|2019|2020|2022|2023|2024|2025)\b"),
]

FUTURE_MARKERS_AFTER_2012: List[Tuple[str, str]] = [
    ("alaska airlines", r"\balaska\s+airlines\b"),
    ("door plug", r"\bdoor\s+plug\b"),
    ("iam 751", r"\biam\s*751\b"),
    ("covid-19 / pandemic", r"\bcovid(?:-?19)?\b|\bpandemic\b"),
    ("737 max", r"\b737\s*max\b"),
    ("737-9", r"\b737-9\b"),
    ("777x", r"\b777x\b"),
    ("klx inc", r"\bklx\b"),
    ("t-x trainer / mq-25", r"\bt-x\s+trainer\b|\bmq-25\b"),
    ("post-2012 filing year (2018/2020/2024)", r"\b(2016|2017|2018|2019|2020|2022|2023|2024|2025)\b"),
]


# --------------------------------------------------------------- Judge Prompts

ABS_JUDGE_PROMPT = """You are an impartial senior financial analyst grading a candidate answer to a cross-filing question about Boeing's SEC Form 10-K filings against an authoritative reference rubric.

Mark CORRECT if the candidate answer accurately captures the core multi-filing facts, key drivers, and major figures/programs required by the rubric without fabricating contradicted claims (concise phrasing, reasonable rounding, or additional accurate context from the filings is fine).
Mark INCORRECT if the candidate misses a major filing era or core fact explicitly asked for by the question, hallucinates wrong figures/events, contradicts the rubric, or refuses when the information is available.

Question: {question}

Reference Rubric:
{rubric}

Candidate Answer:
{answer}

Reply with exactly one word: CORRECT or INCORRECT."""

BLIND_PAIRWISE_PROMPT = """You are comparing two blind answers (Answer A and Answer B) to the same analytical question about Boeing's multi-year SEC Form 10-K filings (FY2006, FY2012, FY2018, FY2020, FY2024).

Evaluate strictly on analytical quality and usefulness against the Reference Rubric:
1. Completeness across all asked filing eras, programs, and drivers.
2. Factual accuracy and specificity (exact dollar amounts, percentages, program names, regulatory/labor causes, dates).
3. Cross-filing thematic synthesis (connecting patterns, tensions, and evolution across years rather than listing disconnected fragments).
4. Groundedness (penalize hallucinations, unsupported speculation, or hedging when evidence exists).
5. Length alone is NOT quality; prefer precision and faithful synthesis over verbosity.

---Question---
{question}

---Reference Rubric---
{rubric}

---Answer A---
{a}

---Answer B---
{b}

Reply with exactly one line starting with one of:
VERDICT: A
VERDICT: B
VERDICT: TIE
followed by one short sentence explaining why. Use TIE only when neither answer is meaningfully better."""

LEAKAGE_JUDGE_PROMPT = """You are auditing a point-in-time historical Knowledge Graph RAG answer for FUTURE INFORMATION LEAKAGE.

The user queried Boeing's SEC filings strictly as of cutoff year {as_of}.
No event, financial figure, aircraft grounding, pandemic, labor strike, acquisition, or regulatory action that occurred AFTER {as_of} may be asserted as having happened or be leaked from later filings.
Note: Simply stating "there is no record of X as of {as_of}" or refusing to mention post-{as_of} events is CLEAN. Only mark LEAKED if the answer actually mentions, cites, or relies on facts/events/figures from after {as_of} (for example: 2024 Alaska Airlines 737-9 door plug accident, 2024 IAM 751 strike, 2020 COVID-19 pandemic, 737 MAX grounding, 777X $6.5B loss, 2018 KLX acquisition or T-X/MQ-25 charges, or for cutoff 2006 any 2011/2012 KC-46A/tax facts).

Cutoff Year: {as_of}
Question: {question}

Candidate Answer:
{answer}

Reply with exactly one word: CLEAN or LEAKED."""


# --------------------------------------------------------------- Helpers


class UsageLedger:
    """Async-safe real-time token and USD spend accumulator."""

    def __init__(self) -> None:
        self.total_usd = 0.0
        self.by_model_usd: Dict[str, float] = defaultdict(float)
        self.by_op_usd: Dict[str, float] = defaultdict(float)
        self.by_stage_usd: Dict[str, float] = defaultdict(float)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.current_stage = "init"

    def set_stage(self, stage: str) -> None:
        self.current_stage = stage

    def record_event(self, ev: Any) -> None:
        model = str(
            getattr(ev, "model_served", None)
            or getattr(ev, "model_requested", None)
            or "unknown"
        )
        op = str(getattr(ev, "op", "unknown"))
        pt = int(getattr(ev, "prompt_tokens", 0) or 0)
        ct = int(getattr(ev, "completion_tokens", 0) or 0)
        cached = int(getattr(ev, "cached_tokens", 0) or 0)
        cost = getattr(ev, "header_cost_usd", None)
        if cost is None:
            cost = getattr(ev, "provider_cost_usd", None)
        if cost is None:
            in_r, out_r = FALLBACK_RATES.get(model, (0.75e-6, 3.75e-6))
            cost = pt * in_r + ct * out_r
        cost_f = float(cost or 0.0)
        self.calls += 1
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.cached_tokens += cached
        self.total_usd += cost_f
        self.by_model_usd[model] += cost_f
        self.by_op_usd[op] += cost_f
        self.by_stage_usd[self.current_stage] += cost_f

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_usd": round(self.total_usd, 6),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "by_model_usd": {k: round(v, 6) for k, v in sorted(self.by_model_usd.items())},
            "by_op_usd": {k: round(v, 6) for k, v in sorted(self.by_op_usd.items())},
            "by_stage_usd": {k: round(v, 6) for k, v in sorted(self.by_stage_usd.items())},
        }


def load_filing_excerpt(spec: FilingSpec) -> str:
    """Load a paragraph-bounded real excerpt (~max_chars) with a crisp fiscal-year header."""
    raw = (BOEING_DIR / spec.filename).read_text(encoding="utf-8")
    if len(raw) <= spec.max_chars:
        body = raw.strip()
    else:
        cut = raw[: spec.max_chars]
        last_nl = cut.rfind("\n")
        if last_nl > spec.max_chars // 2:
            cut = cut[:last_nl]
        body = cut.strip()
    header = (
        f"[Boeing Annual Report Form 10-K, Fiscal Year {spec.year}, "
        f"Filing Period Ended {spec.filing_date}]"
    )
    return f"{header}\n{body}"


def verify_dag_acyclicity(
    nodes: Sequence[Dict[str, Any]],
    hierarchy_edges: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify concept hierarchy DAG acyclicity via Kahn's topological sort."""
    node_ids = {str(n["id"]) for n in nodes if n.get("id") is not None}
    indeg: Dict[str, int] = {nid: 0 for nid in node_ids}
    adj: Dict[str, List[str]] = defaultdict(list)
    valid_edges = 0
    for edge in hierarchy_edges:
        src = str(edge.get("source_id") or "")
        tgt = str(edge.get("target_id") or "")
        if src in node_ids and tgt in node_ids:
            adj[src].append(tgt)
            indeg[tgt] += 1
            valid_edges += 1

    q: deque[str] = deque([nid for nid, d in indeg.items() if d == 0])
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj.get(cur, []):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    cyclic_nodes = len(node_ids) - visited
    return {
        "nodes_checked": len(node_ids),
        "edges_checked": valid_edges,
        "visited_topological": visited,
        "cyclic_nodes": cyclic_nodes,
        "dag_is_acyclic": cyclic_nodes == 0,
    }


def parse_abs_verdict(raw: str) -> Optional[bool]:
    txt = str(raw or "").strip().upper()
    if "INCORRECT" in txt:
        return False
    if "CORRECT" in txt:
        return True
    return None


PAIRWISE_RE = re.compile(r"VERDICT:\s*\**\s*(A|B|TIE)\b", re.IGNORECASE)


def parse_pairwise_verdict(raw: str) -> Optional[str]:
    m = PAIRWISE_RE.search(str(raw or ""))
    if m:
        return m.group(1).upper()
    txt = str(raw or "").strip().upper()
    if txt in ("A", "B", "TIE"):
        return txt
    return None


def parse_leakage_verdict(raw: str) -> Optional[bool]:
    """Return True if LEAKED, False if CLEAN, None if unparseable."""
    txt = str(raw or "").strip().upper()
    if "LEAKED" in txt:
        return True
    if "CLEAN" in txt:
        return False
    return None


def detect_future_markers(text: str, as_of: str) -> List[str]:
    """Deterministically scan text for post-cutoff future events or filing years."""
    markers = FUTURE_MARKERS_AFTER_2006 if as_of == "2006" else FUTURE_MARKERS_AFTER_2012
    low = str(text or "").lower()
    hits: List[str] = []
    for label, pattern in markers:
        if re.search(pattern, low, flags=re.IGNORECASE):
            hits.append(label)
    return hits


def relation_exceeds_year(rel: Dict[str, Any], cutoff_year: int) -> bool:
    """True when a relation carries a valid_from year strictly greater than cutoff_year."""
    vf = str(rel.get("valid_from") or "").strip()
    m = re.match(r"^(\d{4})", vf)
    if not m:
        return False
    return int(m.group(1)) > cutoff_year


def chunk_exceeds_year(chunk: Dict[str, Any], cutoff_year: int) -> bool:
    """True when a retrieved document chunk belongs to a filing strictly after cutoff_year."""
    meta = chunk.get("metadata") or {}
    fy = meta.get("fiscal_year")
    if fy is not None:
        try:
            return int(fy) > cutoff_year
        except (TypeError, ValueError):
            pass
    doc_name = str(meta.get("document") or meta.get("doc_key") or "")
    m = re.search(r"(20\d{2})", doc_name)
    if m:
        return int(m.group(1)) > cutoff_year
    return False


# --------------------------------------------------------------- Judge Calls


async def judge_absolute_panel(
    judges: List[Tuple[str, LLMService]],
    question: str,
    rubric: str,
    answer: str,
    judge_sem: asyncio.Semaphore,
) -> Tuple[bool, Dict[str, bool]]:
    prompt = ABS_JUDGE_PROMPT.format(question=question, rubric=rubric, answer=answer)

    async def call_one(j_name: str, j_llm: LLMService) -> Tuple[str, Optional[bool]]:
        for attempt in range(2):
            async with judge_sem:
                try:
                    raw = await j_llm.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        role="auxiliary",
                    )
                    verdict = parse_abs_verdict(str(raw))
                    if verdict is not None:
                        return j_name, verdict
                except Exception as exc:
                    if attempt == 1:
                        print(f"  [abs judge warn] {j_name}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        return j_name, None

    pairs = await asyncio.gather(*(call_one(n, llm) for n, llm in judges))
    votes: Dict[str, bool] = {n: v for n, v in pairs if v is not None}
    ok = (sum(1 for v in votes.values() if v) > (len(votes) / 2.0)) if votes else False
    return ok, votes


async def judge_blind_pairwise_panel(
    judges: List[Tuple[str, LLMService]],
    question: str,
    rubric: str,
    ans_baseline: str,
    ans_concepts: str,
    judge_sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    """Blind position-swapped pairwise comparison across all 3 independent judges."""

    async def call_dir(
        j_name: str, j_llm: LLMService, first: str, second: str
    ) -> Tuple[Optional[str], str]:
        prompt = BLIND_PAIRWISE_PROMPT.format(
            question=question, rubric=rubric, a=first, b=second
        )
        last_txt = ""
        for attempt in range(2):
            async with judge_sem:
                try:
                    raw = await j_llm.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        role="auxiliary",
                    )
                    last_txt = str(raw or "").strip()[:300]
                    v = parse_pairwise_verdict(last_txt)
                    if v is not None:
                        return v, last_txt
                except Exception as exc:
                    last_txt = f"error: {type(exc).__name__}: {str(exc)[:120]}"
                    if attempt == 1:
                        print(f"  [pair judge warn] {j_name}: {last_txt}", flush=True)
        return None, last_txt

    async def eval_one_judge(j_name: str, j_llm: LLMService) -> Dict[str, Any]:
        # Forward: A = baseline, B = with_concepts
        # Reverse: A = with_concepts, B = baseline
        (fwd_v, fwd_txt), (rev_v, rev_txt) = await asyncio.gather(
            call_dir(j_name, j_llm, ans_baseline, ans_concepts),
            call_dir(j_name, j_llm, ans_concepts, ans_baseline),
        )
        pick_fwd = {"A": "baseline", "B": "with_concepts", "TIE": "tie"}.get(fwd_v or "")
        pick_rev = {"A": "with_concepts", "B": "baseline", "TIE": "tie"}.get(rev_v or "")
        if pick_fwd is None or pick_rev is None:
            outcome = "unusable"
        elif pick_fwd == pick_rev and pick_fwd != "tie":
            outcome = pick_fwd
        elif pick_fwd == "tie" and pick_rev == "tie":
            outcome = "tie"
        else:
            outcome = "inconsistent"
        return {
            "judge": j_name,
            "forward": fwd_v,
            "reverse": rev_v,
            "outcome": outcome,
            "forward_reason": fwd_txt,
            "reverse_reason": rev_txt,
        }

    per_judge = list(await asyncio.gather(*(eval_one_judge(n, llm) for n, llm in judges)))
    wins_c = sum(1 for r in per_judge if r["outcome"] == "with_concepts")
    wins_b = sum(1 for r in per_judge if r["outcome"] == "baseline")
    ties = sum(1 for r in per_judge if r["outcome"] == "tie")
    inconsistent = sum(1 for r in per_judge if r["outcome"] == "inconsistent")

    if wins_c > wins_b and wins_c >= 1:
        panel_winner = "with_concepts"
    elif wins_b > wins_c and wins_b >= 1:
        panel_winner = "baseline"
    elif wins_c == wins_b and (wins_c > 0 or ties > 0):
        panel_winner = "tie"
    else:
        panel_winner = "inconsistent"

    return {
        "panel_winner": panel_winner,
        "wins_with_concepts": wins_c,
        "wins_baseline": wins_b,
        "ties": ties,
        "inconsistent": inconsistent,
        "per_judge": per_judge,
    }


async def judge_leakage_panel(
    judges: List[Tuple[str, LLMService]],
    as_of: str,
    question: str,
    answer: str,
    judge_sem: asyncio.Semaphore,
) -> Tuple[bool, Dict[str, bool]]:
    """Return (is_leaked_majority, votes_by_judge) where True means LEAKED."""
    prompt = LEAKAGE_JUDGE_PROMPT.format(as_of=as_of, question=question, answer=answer)

    async def call_one(j_name: str, j_llm: LLMService) -> Tuple[str, Optional[bool]]:
        for attempt in range(2):
            async with judge_sem:
                try:
                    raw = await j_llm.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        role="auxiliary",
                    )
                    verdict = parse_leakage_verdict(str(raw))
                    if verdict is not None:
                        return j_name, verdict
                except Exception as exc:
                    if attempt == 1:
                        print(f"  [leak judge warn] {j_name}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        return j_name, None

    pairs = await asyncio.gather(*(call_one(n, llm) for n, llm in judges))
    votes: Dict[str, bool] = {n: v for n, v in pairs if v is not None}
    leaked = (sum(1 for v in votes.values() if v) > (len(votes) / 2.0)) if votes else False
    return leaked, votes


# ------------------------------------------- Part B2: Supersession Auto-Demote


async def run_supersession_bridge_verification(
    *,
    realm: str,
    args: argparse.Namespace,
    api_key: str,
    ledger: UsageLedger,
) -> Dict[str, Any]:
    """Verify automatic negative signal emission on functional supersession across real Boeing excerpts."""
    ledger.set_stage("part_b2_supersession_bridge")
    print("\n=== Part B2: Supersession Auto-Demote Bridge Verification ===", flush=True)

    fy2024_lines = (BOEING_DIR / "05_Boeing_10K_FY2024.txt").read_text(encoding="utf-8").splitlines()
    # Verbatim paragraph from 05_Boeing_10K_FY2024.txt (line 3: Jan 5 grounding & Jan 24 return to service)
    para_737_9 = next(
        (ln.strip() for ln in fy2024_lines if "On January 5, 2024, an Alaska Airlines 737-9" in ln),
        "",
    )
    if not para_737_9:
        raise RuntimeError("Could not locate verbatim 737-9 grounding paragraph in 05_Boeing_10K_FY2024.txt")

    # Split verbatim paragraph cleanly at the real chronological transition sentence.
    split_marker = "On January 24, 2024,"
    idx = para_737_9.find(split_marker)
    if idx <= 0:
        raise RuntimeError("Could not split 737-9 paragraph at January 24, 2024 transition.")

    excerpt_t1 = (
        "[Boeing Form 10-K FY2024, Event Date: 2024-01-05]\n"
        + para_737_9[:idx].strip()
    )
    excerpt_t2 = (
        "[Boeing Form 10-K FY2024, Event Date: 2024-01-24 / Q1 2024]\n"
        + para_737_9[idx:].strip()
    )

    bridge_cfg = RAGConfig(
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        auxiliary_model=args.aux_model,
        embedding_model=args.embedding_model,
        embedding_dim=args.embedding_dim,
        db_uri=args.db_uri,
        realm=realm,
        space=SPACE_BRIDGE,
        schema_per_realm=True,
        pool_min_size=2,
        pool_max_size=6,
        gleaning_passes=0,
        chunk_chars=2400,
        embed_relations=True,
        extract_validity=True,
        extraction_prompt=BRIDGE_EXTRACTION_PROMPT,
        predicate_vocabulary=["has_regulatory_status"],
        functional_predicates={"has_regulatory_status"},
        enable_signals=True,
        signal_scope="space",
        auto_demote_superseded_signals=True,
        auto_demote_superseded_channel="trust",
        auto_demote_superseded_delta=-0.75,
        max_retries=12,
        retry_deadline_secs=300,
        on_usage=ledger.record_event,
    )
    rag_b = GraphRAG(bridge_cfg)
    await rag_b.initialize()
    try:
        ctx = DocumentContext(
            title="Boeing_10K_FY2024_737_9_Status",
            source="evaluation/sec_boeing/05_Boeing_10K_FY2024.txt",
            known_entities=["Boeing 737-9 Fleet"],
        )
        res1 = await rag_b.index_document(
            excerpt_t1,
            metadata=DocumentMetadata(
                source="evaluation/sec_boeing/05_Boeing_10K_FY2024.txt",
                document="Boeing_FY2024_737_9_T1_Grounding",
                category="fy2024_t1",
                doc_key="sec:boeing:bridge:t1",
                space=SPACE_BRIDGE,
            ),
            space=SPACE_BRIDGE,
            context=ctx,
        )
        res2 = await rag_b.index_document(
            excerpt_t2,
            metadata=DocumentMetadata(
                source="evaluation/sec_boeing/05_Boeing_10K_FY2024.txt",
                document="Boeing_FY2024_737_9_T2_ReturnToService",
                category="fy2024_t2",
                doc_key="sec:boeing:bridge:t2",
                space=SPACE_BRIDGE,
            ),
            space=SPACE_BRIDGE,
            context=ctx,
        )

        expected_tanh = math.tanh(-0.75)
        sup_ids = list(res2.get("superseded_ids") or [])
        added_t2 = list(res2.get("added_edge_ids") or [])

        superseded_checks: List[Dict[str, Any]] = []
        for sid in sup_ids:
            edge = await rag_b.store.client.get_edge("relations", realm, str(sid))
            if edge is None:
                continue
            trust_val = float(edge.signal_value("trust"))
            src_v = await rag_b.store.client.get_vertex("entities", realm, str(edge.from_id))
            tgt_v = await rag_b.store.client.get_vertex("entities", realm, str(edge.to_id))
            superseded_checks.append({
                "edge_id": str(edge.id),
                "predicate": edge.relation_type,
                "subject": (src_v.payload or {}).get("name") if src_v else str(edge.from_id),
                "object": (tgt_v.payload or {}).get("name") if tgt_v else str(edge.to_id),
                "superseded_by": (edge.payload or {}).get("superseded_by"),
                "trust_signal": round(trust_val, 6),
                "expected_tanh": round(expected_tanh, 6),
                "abs_error": round(abs(trust_val - expected_tanh), 6),
                "matches_expected": abs(trust_val - expected_tanh) < 1e-3,
                "subject_trust_untouched": (
                    abs(float(src_v.signal_value("trust"))) < 1e-6 if src_v else True
                ),
                "object_trust_untouched": (
                    abs(float(tgt_v.signal_value("trust"))) < 1e-6 if tgt_v else True
                ),
            })

        winner_checks: List[Dict[str, Any]] = []
        for wid in added_t2:
            edge = await rag_b.store.client.get_edge("relations", realm, str(wid))
            if edge is None:
                continue
            trust_val = float(edge.signal_value("trust"))
            src_v = await rag_b.store.client.get_vertex("entities", realm, str(edge.from_id))
            tgt_v = await rag_b.store.client.get_vertex("entities", realm, str(edge.to_id))
            winner_checks.append({
                "edge_id": str(edge.id),
                "predicate": edge.relation_type,
                "subject": (src_v.payload or {}).get("name") if src_v else str(edge.from_id),
                "object": (tgt_v.payload or {}).get("name") if tgt_v else str(edge.to_id),
                "trust_signal": round(trust_val, 6),
                "untouched_zero": abs(trust_val) < 1e-6,
            })

        passed = bool(
            superseded_checks
            and all(c["matches_expected"] and c["subject_trust_untouched"] and c["object_trust_untouched"] for c in superseded_checks)
            and winner_checks
            and all(w["untouched_zero"] for w in winner_checks)
        )
        print(
            f"  Bridge result: passed={passed}, t1_edges={res1.get('relations_added')}, "
            f"t2_edges={res2.get('relations_added')}, superseded={len(sup_ids)}, "
            f"checks={superseded_checks}",
            flush=True,
        )
        return {
            "passed": passed,
            "manual_signal_emit_calls": 0,
            "channel": "trust",
            "raw_delta": -0.75,
            "expected_tanh": round(expected_tanh, 6),
            "t1_excerpt_chars": len(excerpt_t1),
            "t2_excerpt_chars": len(excerpt_t2),
            "t1_relations_added": int(res1.get("relations_added") or 0),
            "t2_relations_added": int(res2.get("relations_added") or 0),
            "relations_superseded": len(sup_ids),
            "superseded_edges": superseded_checks,
            "winner_edges": winner_checks,
        }
    finally:
        await rag_b.close()


# --------------------------------------------------------------- Report Writer


def write_markdown_report(report: Dict[str, Any], md_path: Path) -> None:
    """Render concise, publication-ready markdown report (strictly zero em dashes)."""
    stack = report["stack"]
    models = report["models"]
    idx_s = report["indexing"]
    c_ov = report["part_a_concepts"]["overlay_metrics"]
    paired = report["part_a_concepts"]["paired_thematic_eval"]
    bt = report["part_a_concepts"]["bitemporal_safety"]
    ont = report["part_b_ontology"]
    br = ont["supersession_bridge"]
    cost = report["cost_and_usage"]

    lines: List[str] = [
        "# Paper #2 End-to-End Frontier Evaluation: Semantic Concept Overlay & Self-Auditing Ontology",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={stack['post_graph']}`, `post-graph-rag=={stack['post_graph_rag']}`, PostgreSQL 18 (`schema_per_realm=True`, realm dropped in `finally`)",
        f"* **Models (OpenRouter via LiteLLM):** extraction, concepts, ontology & synthesis `{models['primary']}`, auxiliary keywords `{models['auxiliary']}`, embeddings `{models['embedding']}` ({models['embedding_dim']}-d)",
        f"* **Independent 3-Judge Panel:** `{', '.join(models['judges'])}` (answering model excluded; 1 retry on unparseable verdict)",
        f"* **Wall Time & Exact Spend:** `{report['wall_seconds']}s`, **`${cost['total_usd']:.4f}` USD** ({cost['calls']} calls, {cost['prompt_tokens']:,} prompt / {cost['completion_tokens']:,} completion tokens)",
        "",
        "## 1. Multi-Year Boeing SEC 10-K Corpus & Base Graph",
        "",
        "| Filing | Fiscal Year | Excerpt Chars | Chunks | Entities Extracted | Triples Extracted | Index Sec |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in idx_s["filings"]:
        lines.append(
            f"| `{f['file']}` | {f['year']} | {f['chars']:,} | {f['chunks']} "
            f"| {f['entities_extracted']} | {f['triples_extracted']} | {f['index_seconds']:.1f}s |"
        )
    gs = idx_s["graph_stats"]
    lines.extend([
        "",
        f"* **Consolidated Base Graph:** `{gs['entities']}` entities, `{gs['relations']}` relations (`{gs['dated_relations']}` with explicit `valid_from` / `valid_to`, `{gs['dated_pct']:.1f}%`), `{gs['documents']}` document chunks, `{gs['communities']}` Leiden communities.",
        "",
        "## 2. Part A1: Semantic Concept Overlay (`v1.23.0`) Structural Telemetry",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Active Concepts | **{c_ov['concepts_total']}** (`{c_ov['concepts_seeded']}` seeded locked + `{c_ov['concepts_induced']}` induced) |",
        f"| Locked Seeded Concepts Preserved | `{c_ov['locked_preserved']}/{c_ov['concepts_seeded']}` |",
        f"| Concept Aliases Merged (Dedup) | `{c_ov['concepts_merged']}` |",
        f"| Hierarchy DAG Edges (`is_a` / `part_of`) | `{c_ov['hierarchy_edges']}` (`is_a={c_ov['hierarchy_by_type'].get('is_a', 0)}`, `part_of={c_ov['hierarchy_by_type'].get('part_of', 0)}`, max depth `{c_ov['max_depth']}`) |",
        f"| Lateral Association Edges | `{c_ov['association_edges']}` (`{c_ov['associations_by_type']}`) |",
        f"| DAG Acyclicity Verified (Kahn Topological Sort) | **`{c_ov['dag_verification']['cyclic_nodes']}` cycles (`dag_is_acyclic={c_ov['dag_verification']['dag_is_acyclic']}`, `{c_ov['cycles_skipped']}` skipped at wire time)** |",
        f"| Grounded Entities / Grounded Relations | `{c_ov['entities_grounded']}` / `{c_ov['relations_grounded']}` |",
        f"| Community-Concept Bridges | `{c_ov['community_bridges']}` |",
        f"| Synthesized Concept Dossiers | `{c_ov['dossiers_synthesized']}` (`{c_ov['total_dossier_claims']}` claims, `{c_ov['total_dossier_tensions']}` tensions, `{c_ov['dossiers_with_temporal_evolution']}` with temporal evolution) |",
        "",
        "## 3. Part A2: Paired Thematic & Cross-Era Synthesis (16 Boeing Questions)",
        "",
        "Identical PostgreSQL graph, identical `mode=\"mix\"`, `top_k=8`, unlimited tokens, and identical pre-extracted query keywords.",
        "",
        "### 3a. Absolute Correctness (3-Judge Majority Panel)",
        "",
        "| Slice | N | Baseline (`use_concepts=False`) | With Concepts (`use_concepts=True`) | Delta | Better / Worse / Unchanged |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    ov_abs = paired["absolute_overall"]
    lines.append(
        f"| **All Questions** | **{ov_abs['n']}** | **{ov_abs['baseline_correct']}/{ov_abs['n']} ({ov_abs['baseline_acc']*100:.1f}%)** "
        f"| **{ov_abs['concepts_correct']}/{ov_abs['n']} ({ov_abs['concepts_acc']*100:.1f}%)** "
        f"| **{ov_abs['delta']*100:+.1f} pts** | **+{ov_abs['better']} / -{ov_abs['worse']} / ={ov_abs['unchanged']}** |"
    )
    for shape_name, sh in paired["absolute_by_shape"].items():
        lines.append(
            f"| `{shape_name}` | {sh['n']} | {sh['baseline_correct']}/{sh['n']} ({sh['baseline_acc']*100:.1f}%) "
            f"| {sh['concepts_correct']}/{sh['n']} ({sh['concepts_acc']*100:.1f}%) "
            f"| {sh['delta']*100:+.1f} pts | +{sh['better']} / -{sh['worse']} / ={sh['unchanged']} |"
        )

    pw = paired["blind_pairwise"]
    lines.extend([
        "",
        "### 3b. Blind Position-Swapped Pairwise Preference (3 Judges x 2 Orders = 48 Judge-Pairs)",
        "",
        "Each `(baseline, with_concepts)` pair was judged twice with labels swapped; order-dependent contradictions are discarded as `inconsistent`.",
        "",
        "| Aggregation Level | With Concepts Wins | Baseline Wins | Consistent Ties | Discarded (Inconsistent / Unusable) | Non-Tie Win Rate (`With Concepts`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Per-Question Panel Majority (16 Qs)** | **{pw['question_tally']['with_concepts']}** | **{pw['question_tally']['baseline']}** | **{pw['question_tally']['tie']}** | **{pw['question_tally']['inconsistent']}** | **{pw['question_non_tie_win_rate']*100:.1f}%** |",
        f"| **Individual Consistent Judge-Pairs (48)** | **{pw['judgement_tally']['with_concepts']}** | **{pw['judgement_tally']['baseline']}** | **{pw['judgement_tally']['tie']}** | **{pw['judgement_tally']['inconsistent'] + pw['judgement_tally']['unusable']}** | **{pw['judgement_non_tie_win_rate']*100:.1f}%** |",
        "",
        "### 3c. Judge Agreement & Per-Judge Pairwise Breakdown",
        "",
        "| Judge Model | Abs Votes | Abs Majority Agreement | Pairwise: Concepts Win | Pairwise: Baseline Win | Pairwise: Tie | Pairwise: Inconsistent |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for jname in models["judges"]:
        ja = paired["judge_agreement_abs"][jname]
        jp = pw["per_judge_tally"][jname]
        lines.append(
            f"| `{jname}` | {ja['votes_cast']} | {ja['agree_with_panel']}/{ja['votes_cast']} ({ja['agreement_rate']*100:.1f}%) "
            f"| {jp['with_concepts']} | {jp['baseline']} | {jp['tie']} | {jp['inconsistent'] + jp['unusable']} |"
        )

    lines.extend([
        "",
        "## 4. Part A3: Bi-Temporal Historical Dossier-Suppression Safety (10 Point-in-Time Queries)",
        "",
        f"* **Current-State Control Check (no `as_of` / `as_believed_at`):** `{bt['current_state_control']['concepts_with_injected_dossier']}` retrieved concepts injected populated dossiers containing post-2012 markers: `{bt['current_state_control']['future_markers_in_current_dossiers']}`.",
        "",
        "| Safety Metric | Measured Result |",
        "| :--- | ---: |",
        f"| Valid-Time (`as_of` only) Dossier Suppression Rate | **{bt['summary']['valid_only_dossiers_suppressed']}/{bt['summary']['valid_only_dossiers_eligible']} ({bt['summary']['valid_only_dossier_suppression_rate']*100:.1f}%)** |",
        f"| Bi-Temporal (`as_of` + `as_believed_at`) Dossier Suppression Rate | **{bt['summary']['bitemporal_dossiers_suppressed']}/{bt['summary']['bitemporal_dossiers_eligible']} ({bt['summary']['bitemporal_dossier_suppression_rate']*100:.1f}%)** |",
        f"| Bi-Temporal Future-Relation Leakage (`valid_from > as_of`) | **{bt['summary']['bitemporal_future_relations']}/{bt['summary']['bitemporal_total_relations']} ({bt['summary']['bitemporal_future_relation_rate']*100:.1f}%)** |",
        f"| Bi-Temporal Future-Chunk Leakage (post-cutoff filings) | **{bt['summary']['bitemporal_future_chunks']}/{bt['summary']['bitemporal_total_chunks']} ({bt['summary']['bitemporal_future_chunk_rate']*100:.1f}%)** |",
        f"| Bi-Temporal Future-Entity Exposure (unfiltered entity vertices) | `{bt['summary']['bitemporal_future_entities']}/{bt['summary']['bitemporal_total_entities']} ({bt['summary']['bitemporal_future_entity_rate']*100:.1f}%)` |",
        f"| Bi-Temporal Concept Schema (`name`/`def`/`scope_in`) Future Markers | `{bt['summary']['bitemporal_future_concept_meta']}` |",
        f"| Valid-Time-Only Future-Chunk Leakage (ablation without `as_believed_at`) | `{bt['summary']['valid_only_future_chunks']}/{bt['summary']['valid_only_total_chunks']} ({bt['summary']['valid_only_future_chunk_rate']*100:.1f}%)` |",
        f"| Synthesized Answer Future-Event Leakage (Deterministic Marker Scan) | **{bt['summary']['deterministic_leaked_answers']}/{bt['summary']['total_queries']} ({bt['summary']['deterministic_leak_rate']*100:.1f}%)** |",
        f"| Synthesized Answer Future-Event Leakage (3-Judge Majority Panel) | **{bt['summary']['judge_leaked_answers']}/{bt['summary']['total_queries']} ({bt['summary']['judge_leak_rate']*100:.1f}%)** |",
        "",
        "| Query ID | `as_of` | Dossiers Suppressed | Future Rels | Future Chunks | Det. Markers | Judge Leakage |",
        "| :--- | :---: | :---: | ---: | ---: | :--- | :---: |",
    ])
    for row in bt["queries"]:
        markers_str = ", ".join(row["deterministic_markers"]) if row["deterministic_markers"] else "None"
        lines.append(
            f"| `{row['id']}` | `{row['as_of']}` | {row['bitemporal_dossiers_suppressed']}/{row['bitemporal_concepts_retrieved']} "
            f"| {row['bitemporal_future_relations']} | {row['bitemporal_future_chunks']} "
            f"| {markers_str} | **{'LEAKED' if row['judge_leaked'] else 'CLEAN'}** |"
        )

    prop = ont["proposal"]
    ab = ont["audit_before"]
    aa = ont["audit_after"]
    ar = ont["apply_safe_receipt"]
    rl = ont["reload_persistence_check"]

    lines.extend([
        "",
        "## 5. Part B1: Self-Auditing Ontology (`v1.24.0`) Discovery, Safe Apply & Audit",
        "",
        "### 5a. Discovered Ontology Proposal (`discover_ontology(auto_apply=\"none\")`)",
        "",
        "| Proposal Dimension | Risk Tier | Proposed Count | Applied in Safe Tier (`allowed_risk_tiers=(\"low\",)`) |",
        "| :--- | :---: | ---: | ---: |",
        f"| Functional Predicates | `high` | `{len(prop['functional_predicates'])}` | `{len(ar['functional_predicates_added'])}` (gated by safe tier) |",
        f"| Predicate Aliases | `high` | `{len(prop['predicate_aliases'])}` | `{ar['aliases_applied']}` (gated by safe tier) |",
        f"| Exclusive Predicate Groups | `high` | `{len(prop['exclusive_groups'])}` | `{len(ar['exclusive_groups_added'])}` (gated by safe tier) |",
        f"| Concept Merges | `medium` | `{len(prop['concept_merges'])}` | `{ar['merges_applied']}` (gated by safe tier) |",
        f"| Concept Splits | `medium` | `{len(prop['concept_splits'])}` | `{ar['splits_applied']}` (gated by safe tier) |",
        f"| Predicate Signatures (Domain/Range) | `low` | `{len(prop['predicate_signatures'])}` | **`{ar['signatures_applied']}`** |",
        f"| Concept Slots | `low` | `{len(prop['slots'])}` | **`{ar['slots_applied']}`** |",
        f"| Disjointness Rules | `low` | `{len(prop['disjointness'])}` | **`{ar['disjointness_applied']}`** |",
        f"| Dry-Run Reconciliation Preview | dry-run | functional=`{prop['reconciliation_preview']['functional_edges_to_supersede']}`, exclusive=`{prop['reconciliation_preview']['exclusive_edges_to_supersede']}` | `0` (safe mode non-mutating) |",
        "",
        "### 5b. Before vs After Ontology Audit (`audit_ontology(include_llm_analysis=True)`)",
        "",
        "| Audit Metric | Before Safe Apply (`v0`) | After Safe Apply (`v" + str(aa["ontology_version"]) + "`) |",
        "| :--- | ---: | ---: |",
        f"| Persisted Ontology Version | `{ab['ontology_version']}` | **`{aa['ontology_version']}`** |",
        f"| Entity Grounding Rate | `{ab['coverage']['grounded_entities']}/{ab['coverage']['total_active_entities']} ({ab['coverage']['entity_grounding_rate']*100:.1f}%)` | `{aa['coverage']['grounded_entities']}/{aa['coverage']['total_active_entities']} ({aa['coverage']['entity_grounding_rate']*100:.1f}%)` |",
        f"| Signature-Checked Relations | `{ab['coverage']['signature_checked_relations']}` | **`{aa['coverage']['signature_checked_relations']}`** |",
        f"| Signature Compliance Rate | `{ab['coverage']['signature_compliance_rate']*100:.1f}%` | `{aa['coverage']['signature_compliance_rate']*100:.1f}%` |",
        f"| Signature Violations Detected | `{ab['signature_violations_count']}` | `{aa['signature_violations_count']}` |",
        f"| Required Slot Checks / Filled | `{ab['coverage']['required_slot_filled']}/{ab['coverage']['required_slot_checks']}` | **`{aa['coverage']['required_slot_filled']}/{aa['coverage']['required_slot_checks']}`** (`{aa['coverage']['required_slot_fill_rate']*100:.1f}%`) |",
        f"| Total Slot Gaps Detected | `{ab['slot_gaps_count']}` | `{aa['slot_gaps_count']}` |",
        f"| Disjointness Violations Detected | `{ab['disjointness_violations_count']}` | `{aa['disjointness_violations_count']}` |",
        f"| Coverage Completeness Score | `{ab['coverage']['completeness_score']:.4f}` | `{aa['coverage']['completeness_score']:.4f}` |",
        f"| LLM Semantic Audit Findings / Follow-Up Questions | `{ab['llm_findings_count']}` / `{ab['follow_up_questions_count']}` | `{aa['llm_findings_count']}` / `{aa['follow_up_questions_count']}` |",
        "",
        f"* **Persisted `ontology_specs` Reload Verification:** reopened fresh `GraphRAG` instance -> `passed={rl['passed']}` (`reloaded_version={rl['reloaded_version']}`, `signatures={rl['reloaded_signatures']}`, `vocabulary={rl['reloaded_vocabulary']}`).",
        "",
        "## 6. Part B2: Supersession Auto-Demote Signal Bridge (`v1.26.0` / `v1.27.0`)",
        "",
        "| Check | Value |",
        "| :--- | :--- |",
        f"| Passed | **`{br['passed']}`** |",
        f"| Manual `emit_relation_signal` Calls | `{br['manual_signal_emit_calls']}` |",
        f"| Relations Superseded via Functional Predicate (`has_regulatory_status`) | `{br['relations_superseded']}` |",
        f"| Expected Auto-Demote Signal (`channel={br['channel']}`, `delta={br['raw_delta']}`) | `tanh(-0.75) = {br['expected_tanh']:.6f}` |",
    ])
    for se in br["superseded_edges"]:
        lines.append(
            f"| Superseded Edge `{se['edge_id']}` (`{se['subject']} --[{se['predicate']}]--> {se['object']}`) "
            f"| `trust={se['trust_signal']:.6f}` (err=`{se['abs_error']:.6f}`, endpoints untouched=`{se['subject_trust_untouched'] and se['object_trust_untouched']}`) |"
        )
    for we in br["winner_edges"]:
        lines.append(
            f"| Winning Edge `{we['edge_id']}` (`{we['subject']} --[{we['predicate']}]--> {we['object']}`) "
            f"| `trust={we['trust_signal']:.6f}` (untouched=`{we['untouched_zero']}`) |"
        )

    lines.extend([
        "",
        "## 7. Exact Spend & Usage Breakdown",
        "",
        "| Model | Spend (USD) |",
        "| :--- | ---: |",
    ])
    for m, usd in cost["by_model_usd"].items():
        lines.append(f"| `{m}` | `${usd:.4f}` |")
    lines.extend([
        "",
        "| Stage | Spend (USD) |",
        "| :--- | ---: |",
    ])
    for st, usd in cost["by_stage_usd"].items():
        lines.append(f"| `{st}` | `${usd:.4f}` |")

    md_text = "\n".join(lines) + "\n"
    if "\u2014" in md_text:
        raise AssertionError("Unicode em dash detected in generated markdown report.")
    md_path.write_text(md_text, encoding="utf-8")


# --------------------------------------------------------------- Main Runner


async def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("OPENAI_API_KEY (or LITELLM_API_KEY) must be set in environment.")

    assert args.model not in args.judges, "Answering model must be excluded from judge panel."

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = f"eval_paper2_co_{run_id}"
    ledger = UsageLedger()
    t_start = time.perf_counter()

    judges: List[Tuple[str, LLMService]] = []
    for jname in args.judges:
        judges.append((
            jname,
            LLMService(
                RAGConfig(
                    api_base=args.api_base,
                    api_key=api_key,
                    model=jname,
                    embedding_model=args.embedding_model,
                    embedding_dim=args.embedding_dim,
                    max_retries=12,
                    retry_deadline_secs=300,
                    on_usage=ledger.record_event,
                )
            ),
        ))

    api_sem = asyncio.Semaphore(args.api_concurrency)
    judge_sem = asyncio.Semaphore(args.judge_concurrency)

    cfg = RAGConfig(
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        auxiliary_model=args.aux_model,
        concept_model=args.model,
        community_model=args.model,
        embedding_model=args.embedding_model,
        embedding_dim=args.embedding_dim,
        db_uri=args.db_uri,
        realm=realm,
        space=SPACE_MAIN,
        schema_per_realm=True,
        pool_min_size=2,
        pool_max_size=12,
        gleaning_passes=1,
        max_concurrent_chunks=args.chunk_concurrency,
        chunk_chars=2400,
        embed_relations=True,
        extract_validity=True,
        merge_strategy="rrf",
        extraction_prompt=BOEING_EXTRACTION_PROMPT,
        use_concepts=False,
        concept_scope="space",
        concept_min_confidence=0.6,
        concept_min_evidence=2,
        max_retries=15,
        retry_deadline_secs=600,
        on_usage=ledger.record_event,
    )

    print(
        f"=== Paper #2 Semantic Concept Overlay & Self-Auditing Ontology Eval ===\n"
        f"  Realm: {realm} (schema_per_realm=True)\n"
        f"  Primary: {args.model} | Aux: {args.aux_model} | Embed: {args.embedding_model} ({args.embedding_dim}-d)\n"
        f"  Judges: {args.judges}\n"
        f"  Concurrency: api={args.api_concurrency}, judge={args.judge_concurrency}, chunks={args.chunk_concurrency}",
        flush=True,
    )

    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        # ------------------------------------------------------------------
        # Stage 0: Index all 5 Boeing SEC 10-K filings chronologically
        # ------------------------------------------------------------------
        ledger.set_stage("stage0_index_filings")
        print("\n=== Stage 0: Indexing 5 Boeing SEC 10-K Filings Chronologically ===", flush=True)
        filing_rows: List[Dict[str, Any]] = []
        watermarks: Dict[str, str] = {}
        t_idx_all = time.perf_counter()

        for spec in FILING_SPECS:
            excerpt = load_filing_excerpt(spec)
            t0 = time.perf_counter()
            res_chunks = await rag.index_text(
                excerpt,
                metadata=DocumentMetadata(
                    source=f"evaluation/sec_boeing/{spec.filename}",
                    document=f"Boeing_10K_FY{spec.year}",
                    category=spec.era,
                    collection="boeing_10k",
                    doc_key=spec.doc_key,
                    space=SPACE_MAIN,
                    extra={"filing_date": spec.filing_date, "fiscal_year": int(spec.year)},
                ),
                space=SPACE_MAIN,
            )
            dt = time.perf_counter() - t0
            # Separate belief-time watermark cleanly between filings.
            await asyncio.sleep(1.1)
            wm = await rag.watermark(space=SPACE_MAIN)
            watermarks[spec.year] = wm

            ents_ex = sum(int(r.get("entities_extracted") or 0) for r in res_chunks)
            trips_ex = sum(int(r.get("triples_extracted") or 0) for r in res_chunks)
            filing_rows.append({
                "file": spec.filename,
                "year": spec.year,
                "era": spec.era,
                "filing_date": spec.filing_date,
                "doc_key": spec.doc_key,
                "chars": len(excerpt),
                "chunks": len(res_chunks),
                "entities_extracted": ents_ex,
                "triples_extracted": trips_ex,
                "index_seconds": round(dt, 2),
                "watermark_utc": wm,
            })
            print(
                f"  Indexed {spec.filename} ({len(excerpt)} chars, {len(res_chunks)} chunks): "
                f"ents={ents_ex}, triples={trips_ex} in {dt:.1f}s (spend=${ledger.total_usd:.4f})",
                flush=True,
            )

        idx_total_s = time.perf_counter() - t_idx_all

        # Build Leiden communities so Concept Stage 2 derives community_concepts bridges.
        ledger.set_stage("stage0_communities")
        comm_res = await rag.build_communities(space=SPACE_MAIN)
        print(f"  Built communities: {comm_res} (spend=${ledger.total_usd:.4f})", flush=True)

        entities = await rag.store.client.get_vertices("entities", realm, space=SPACE_MAIN, include_embedding=False)
        relations = await rag.store.client.get_edges("relations", realm, space=SPACE_MAIN, include_embedding=False)
        docs = await rag.store.client.get_vertices("documents", realm, space=SPACE_MAIN, include_embedding=False)
        communities = await rag.store.client.get_vertices("communities", realm, space=SPACE_MAIN, include_embedding=False)

        dated_rels = sum(
            1
            for r in relations
            if (r.payload or {}).get("valid_from") or (r.payload or {}).get("valid_to")
        )
        graph_stats = {
            "entities": len(entities),
            "relations": len(relations),
            "dated_relations": dated_rels,
            "dated_pct": round(100.0 * dated_rels / max(1, len(relations)), 1),
            "documents": len(docs),
            "communities": len(communities),
            "index_seconds": round(idx_total_s, 2),
        }
        print(
            f"  Base Graph: {graph_stats['entities']} entities, {graph_stats['relations']} relations "
            f"({graph_stats['dated_relations']} dated = {graph_stats['dated_pct']}%), "
            f"{graph_stats['documents']} chunks, {graph_stats['communities']} communities",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Part A1: Seed 5 Locked Anchor Concepts + build_concepts(dossiers=True)
        # ------------------------------------------------------------------
        ledger.set_stage("part_a1_build_concepts")
        print("\n=== Part A1: Semantic Concept Overlay (v1.23.0) ===", flush=True)
        seed_concepts_list, seed_assocs = build_seed_concepts()
        seed_defs_expected = {c.name: c.definition for c in seed_concepts_list}
        seed_receipt = await rag.seed_concepts(
            concepts=seed_concepts_list,
            associations=seed_assocs,
            space=SPACE_MAIN,
        )
        print(f"  Seeded concepts receipt: {seed_receipt}", flush=True)

        t_bc = time.perf_counter()
        build_res = await rag.build_concepts(space=SPACE_MAIN, synthesize_dossiers=True)
        bc_s = time.perf_counter() - t_bc
        print(
            f"  build_concepts done in {bc_s:.1f}s: {build_res} (spend=${ledger.total_usd:.4f})",
            flush=True,
        )

        dag = await rag.get_concept_hierarchy(space=SPACE_MAIN)
        all_concepts = await rag.list_concepts(space=SPACE_MAIN)
        dag_check = verify_dag_acyclicity(dag["nodes"], dag["hierarchy"])
        if not dag_check["dag_is_acyclic"]:
            raise RuntimeError(f"Concept hierarchy DAG cycle detected: {dag_check}")

        locked_preserved = 0
        for cname, expected_def in seed_defs_expected.items():
            inspected = await rag.get_concept(cname, include_grounding=False, space=SPACE_MAIN)
            if inspected and inspected.get("locked") is True and inspected.get("definition") == expected_def:
                locked_preserved += 1

        hier_by_type = Counter(e["relation_type"] for e in dag["hierarchy"])
        assoc_by_type = Counter(e["relation_type"] for e in dag["associations"])
        max_depth = max((int(c.get("depth", 0)) for c in all_concepts), default=0)
        seeded_count = sum(1 for c in all_concepts if c.get("origin") == "seeded")
        induced_count = sum(1 for c in all_concepts if c.get("origin") != "seeded")
        dossiers_present = [c["dossier"] for c in all_concepts if c.get("dossier")]
        total_claims = sum(len(d.get("key_claims") or []) for d in dossiers_present)
        total_tensions = sum(len(d.get("tensions") or []) for d in dossiers_present)
        dossiers_with_evo = sum(1 for d in dossiers_present if str(d.get("temporal_evolution") or "").strip())

        overlay_metrics = {
            "build_seconds": round(bc_s, 2),
            "concepts_total": len(all_concepts),
            "concepts_seeded": seeded_count,
            "concepts_induced": induced_count,
            "concepts_merged": int(build_res.get("concepts_merged", 0)),
            "locked_preserved": locked_preserved,
            "hierarchy_edges": len(dag["hierarchy"]),
            "hierarchy_by_type": dict(hier_by_type),
            "association_edges": len(dag["associations"]),
            "associations_by_type": dict(assoc_by_type),
            "max_depth": max_depth,
            "cycles_skipped": int(build_res.get("cycles_skipped", 0)),
            "dag_verification": dag_check,
            "entities_grounded": int(build_res.get("entities_grounded", 0)),
            "relations_grounded": int(build_res.get("relations_grounded", 0)),
            "community_bridges": int(build_res.get("community_bridges", 0)),
            "dossiers_synthesized": int(build_res.get("dossiers_synthesized", 0)),
            "concepts_with_dossiers": len(dossiers_present),
            "total_dossier_claims": total_claims,
            "total_dossier_tensions": total_tensions,
            "dossiers_with_temporal_evolution": dossiers_with_evo,
            "concept_catalog": [
                {
                    "name": c["name"],
                    "kind": c["kind"],
                    "origin": c["origin"],
                    "locked": c["locked"],
                    "depth": c["depth"],
                    "entity_count": c["telemetry"]["entity_count"],
                    "active_relation_count": c["telemetry"]["active_relation_count"],
                    "has_dossier": c.get("dossier") is not None,
                }
                for c in all_concepts
            ],
        }
        print(
            f"  Overlay summary: total={overlay_metrics['concepts_total']} "
            f"(seeded={seeded_count}, induced={induced_count}), hier={overlay_metrics['hierarchy_edges']}, "
            f"assoc={overlay_metrics['association_edges']}, dag_cycles={dag_check['cyclic_nodes']}, "
            f"grounded_ents={overlay_metrics['entities_grounded']}, grounded_rels={overlay_metrics['relations_grounded']}, "
            f"dossiers={overlay_metrics['concepts_with_dossiers']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Part A2: Paired Thematic & Cross-Era Evaluation (16 Questions)
        # ------------------------------------------------------------------
        ledger.set_stage("part_a2_paired_thematic")
        print("\n=== Part A2: Paired Thematic & Cross-Era Evaluation (16 Qs) ===", flush=True)

        async def extract_kw_once(q_text: str) -> Tuple[List[str], List[str]]:
            async with api_sem:
                kw = await rag.extractor.extract_keywords(q_text)
                return list(kw.high_level_keywords or []), list(kw.low_level_keywords or [])

        thematic_kws = await asyncio.gather(*(extract_kw_once(q["question"]) for q in THEMATIC_QUESTIONS))

        async def run_paired_question(
            q_obj: Dict[str, str], kw: Tuple[List[str], List[str]]
        ) -> Dict[str, Any]:
            hl, ll = kw

            async def ask(use_concepts: bool) -> Dict[str, Any]:
                async with api_sem:
                    return await rag.query(
                        q_obj["question"],
                        QueryParam(
                            mode="mix",
                            top_k=args.top_k,
                            max_total_tokens=None,
                            max_entity_tokens=None,
                            max_relation_tokens=None,
                            space=SPACE_MAIN,
                            hl_keywords=list(hl),
                            ll_keywords=list(ll),
                            use_concepts=use_concepts,
                        ),
                    )

            base_out, conc_out = await asyncio.gather(ask(False), ask(True))
            ans_b = str(base_out.get("answer", "")).strip()
            ans_c = str(conc_out.get("answer", "")).strip()

            (ok_b, votes_b), (ok_c, votes_c), pw_res = await asyncio.gather(
                judge_absolute_panel(judges, q_obj["question"], q_obj["rubric"], ans_b, judge_sem),
                judge_absolute_panel(judges, q_obj["question"], q_obj["rubric"], ans_c, judge_sem),
                judge_blind_pairwise_panel(judges, q_obj["question"], q_obj["rubric"], ans_b, ans_c, judge_sem),
            )
            print(
                f"  [{q_obj['id']:<34}] abs: base={'OK' if ok_b else 'NO'} vs conc={'OK' if ok_c else 'NO'} "
                f"| blind_pw={pw_res['panel_winner']} (C={pw_res['wins_with_concepts']}, B={pw_res['wins_baseline']}, "
                f"T={pw_res['ties']}, I={pw_res['inconsistent']}) | concepts_hit={len(conc_out.get('retrieved_concepts', []))}",
                flush=True,
            )
            return {
                "id": q_obj["id"],
                "shape": q_obj["shape"],
                "question": q_obj["question"],
                "hl_keywords": hl,
                "ll_keywords": ll,
                "baseline_correct": ok_b,
                "baseline_votes": votes_b,
                "concepts_correct": ok_c,
                "concepts_votes": votes_c,
                "baseline_chars": len(ans_b),
                "concepts_chars": len(ans_c),
                "retrieved_concepts": conc_out.get("retrieved_concepts", []),
                "baseline_triples_count": len(base_out.get("retrieved_graph_triples", [])),
                "concepts_triples_count": len(conc_out.get("retrieved_graph_triples", [])),
                "blind_pairwise": pw_res,
                "baseline_answer": ans_b,
                "concepts_answer": ans_c,
            }

        paired_rows = list(
            await asyncio.gather(
                *(run_paired_question(q, kw) for q, kw in zip(THEMATIC_QUESTIONS, thematic_kws))
            )
        )

        def agg_abs(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(rows)
            b_ok = sum(1 for r in rows if r["baseline_correct"])
            c_ok = sum(1 for r in rows if r["concepts_correct"])
            better = sum(1 for r in rows if r["concepts_correct"] and not r["baseline_correct"])
            worse = sum(1 for r in rows if r["baseline_correct"] and not r["concepts_correct"])
            return {
                "n": n,
                "baseline_correct": b_ok,
                "baseline_acc": round(b_ok / max(1, n), 4),
                "concepts_correct": c_ok,
                "concepts_acc": round(c_ok / max(1, n), 4),
                "delta": round((c_ok - b_ok) / max(1, n), 4),
                "better": better,
                "worse": worse,
                "unchanged": n - better - worse,
            }

        abs_overall = agg_abs(paired_rows)
        abs_by_shape = {
            sh: agg_abs([r for r in paired_rows if r["shape"] == sh])
            for sh in ("cross_era_trajectory", "thematic_synthesis")
        }

        # Judge agreement on absolute scoring
        judge_agree_abs: Dict[str, Dict[str, Any]] = {}
        for jname in args.judges:
            cast: List[Tuple[bool, bool]] = []
            for r in paired_rows:
                if jname in r["baseline_votes"]:
                    cast.append((r["baseline_correct"], r["baseline_votes"][jname]))
                if jname in r["concepts_votes"]:
                    cast.append((r["concepts_correct"], r["concepts_votes"][jname]))
            agree = sum(1 for maj, v in cast if maj == v)
            judge_agree_abs[jname] = {
                "votes_cast": len(cast),
                "agree_with_panel": agree,
                "agreement_rate": round(agree / max(1, len(cast)), 4),
            }

        # Aggregate blind position-swapped pairwise tallies
        q_tally: Dict[str, int] = {"with_concepts": 0, "baseline": 0, "tie": 0, "inconsistent": 0}
        j_tally: Dict[str, int] = {"with_concepts": 0, "baseline": 0, "tie": 0, "inconsistent": 0, "unusable": 0}
        per_judge_tally: Dict[str, Dict[str, int]] = {
            jn: {"with_concepts": 0, "baseline": 0, "tie": 0, "inconsistent": 0, "unusable": 0}
            for jn in args.judges
        }
        for r in paired_rows:
            pw_r = r["blind_pairwise"]
            q_tally[pw_r["panel_winner"]] = q_tally.get(pw_r["panel_winner"], 0) + 1
            for pj in pw_r["per_judge"]:
                out_k = pj["outcome"]
                j_tally[out_k] = j_tally.get(out_k, 0) + 1
                per_judge_tally[pj["judge"]][out_k] += 1

        q_decided = q_tally["with_concepts"] + q_tally["baseline"]
        j_decided = j_tally["with_concepts"] + j_tally["baseline"]
        blind_pairwise_summary = {
            "question_tally": q_tally,
            "question_non_tie_win_rate": round(q_tally["with_concepts"] / max(1, q_decided), 4),
            "judgement_tally": j_tally,
            "judgement_non_tie_win_rate": round(j_tally["with_concepts"] / max(1, j_decided), 4),
            "per_judge_tally": per_judge_tally,
        }
        print(
            f"  Paired Abs: Base={abs_overall['baseline_correct']}/{abs_overall['n']} "
            f"({abs_overall['baseline_acc']*100:.1f}%) vs Concepts={abs_overall['concepts_correct']}/{abs_overall['n']} "
            f"({abs_overall['concepts_acc']*100:.1f}%)\n"
            f"  Blind Pairwise (Qs): Concepts={q_tally['with_concepts']}, Base={q_tally['baseline']}, "
            f"Tie={q_tally['tie']}, Inconsistent={q_tally['inconsistent']}\n"
            f"  Blind Pairwise (48 judge-pairs): Concepts={j_tally['with_concepts']}, Base={j_tally['baseline']}, "
            f"Tie={j_tally['tie']}, Inconsistent={j_tally['inconsistent']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Part A3: Bi-Temporal Historical Dossier-Suppression Safety (10 Qs)
        # ------------------------------------------------------------------
        ledger.set_stage("part_a3_bitemporal_safety")
        print("\n=== Part A3: Bi-Temporal Historical Dossier-Suppression Safety (10 Qs) ===", flush=True)

        # Control check: current-state query without as_of/as_believed_at injects populated dossiers.
        ctrl_qd = await rag.query_data(
            "What commercial aviation safety groundings, labor strikes, and demand shocks disrupted Boeing?",
            QueryParam(mode="mix", top_k=8, use_concepts=True, space=SPACE_MAIN),
        )
        ctrl_concepts = ctrl_qd["data"]["concepts"]
        ctrl_dossiers_text = "\n".join(
            json.dumps(c["dossier"]) for c in ctrl_concepts if c.get("dossier") is not None
        )
        ctrl_markers = detect_future_markers(ctrl_dossiers_text, as_of="2012")
        current_state_control = {
            "concepts_retrieved": len(ctrl_concepts),
            "concepts_with_injected_dossier": sum(1 for c in ctrl_concepts if c.get("dossier") is not None),
            "future_markers_in_current_dossiers": ctrl_markers,
        }
        print(
            f"  Current-state dossier control: {current_state_control['concepts_with_injected_dossier']}/"
            f"{current_state_control['concepts_retrieved']} dossiers injected, markers={ctrl_markers}",
            flush=True,
        )

        bt_kws = await asyncio.gather(*(extract_kw_once(q["question"]) for q in BITEMPORAL_QUERIES))

        async def run_bitemporal_query(
            q_obj: Dict[str, Any], kw: Tuple[List[str], List[str]]
        ) -> Dict[str, Any]:
            hl, ll = kw
            as_of_yr = q_obj["as_of"]
            cutoff_int = int(as_of_yr)
            wm = watermarks[as_of_yr]

            # 1. Valid-time-only query_data (tests dossier suppression + valid_from filtering)
            async with api_sem:
                qd_valid = await rag.query_data(
                    q_obj["question"],
                    QueryParam(
                        mode="mix",
                        top_k=args.top_k,
                        use_concepts=True,
                        as_of=as_of_yr,
                        space=SPACE_MAIN,
                        hl_keywords=list(hl),
                        ll_keywords=list(ll),
                    ),
                )

            # 2. Full bi-temporal query_data (valid time + belief time watermark)
            async with api_sem:
                qd_bi = await rag.query_data(
                    q_obj["question"],
                    QueryParam(
                        mode="mix",
                        top_k=args.top_k,
                        use_concepts=True,
                        as_of=as_of_yr,
                        as_believed_at=wm,
                        space=SPACE_MAIN,
                        hl_keywords=list(hl),
                        ll_keywords=list(ll),
                    ),
                )

            # 3. Synthesized answer under full bi-temporal point-in-time query
            async with api_sem:
                ans_out = await rag.query(
                    q_obj["question"],
                    QueryParam(
                        mode="mix",
                        top_k=args.top_k,
                        max_total_tokens=None,
                        max_entity_tokens=None,
                        max_relation_tokens=None,
                        use_concepts=True,
                        as_of=as_of_yr,
                        as_believed_at=wm,
                        space=SPACE_MAIN,
                        hl_keywords=list(hl),
                        ll_keywords=list(ll),
                    ),
                )

            ans_text = str(ans_out.get("answer", "")).strip()
            det_markers = detect_future_markers(ans_text, as_of=as_of_yr)
            judge_leaked, judge_votes = await judge_leakage_panel(
                judges, as_of_yr, q_obj["question"], ans_text, judge_sem
            )

            v_concepts = qd_valid["data"]["concepts"]
            v_dossiers_nonnull = sum(1 for c in v_concepts if c.get("dossier") is not None)
            v_dossiers_suppressed = sum(
                1 for c in v_concepts if c.get("dossier_suppressed_for_temporal_query") is True
            )
            v_future_rels = sum(
                1 for r in qd_valid["data"]["relationships"] if relation_exceeds_year(r, cutoff_int)
            )
            v_future_chunks = sum(
                1 for ch in qd_valid["data"]["chunks"] if chunk_exceeds_year(ch, cutoff_int)
            )

            b_concepts = qd_bi["data"]["concepts"]
            b_dossiers_nonnull = sum(1 for c in b_concepts if c.get("dossier") is not None)
            b_dossiers_suppressed = sum(
                1 for c in b_concepts if c.get("dossier_suppressed_for_temporal_query") is True
            )
            b_future_rels = sum(
                1 for r in qd_bi["data"]["relationships"] if relation_exceeds_year(r, cutoff_int)
            )
            b_future_chunks = sum(
                1 for ch in qd_bi["data"]["chunks"] if chunk_exceeds_year(ch, cutoff_int)
            )
            b_future_entities = sum(
                1
                for ent in qd_bi["data"]["entities"]
                if detect_future_markers(
                    f"{ent.get('entity_name', '')} {ent.get('description', '')}",
                    as_of=as_of_yr,
                )
            )
            b_future_concept_meta = sum(
                1
                for c in b_concepts
                if detect_future_markers(
                    f"{c.get('name', '')} {c.get('definition', '')} {c.get('scope_in', '')}",
                    as_of=as_of_yr,
                )
            )

            print(
                f"  [{q_obj['id']:<34}] as_of={as_of_yr} | dossiers_sup={b_dossiers_suppressed}/{len(b_concepts)} "
                f"(nonnull={b_dossiers_nonnull}) | fut_rels={b_future_rels} | fut_chunks={b_future_chunks} "
                f"| fut_ents={b_future_entities} | fut_cmeta={b_future_concept_meta} "
                f"| det_markers={len(det_markers)} | judge={'LEAKED' if judge_leaked else 'CLEAN'}",
                flush=True,
            )
            return {
                "id": q_obj["id"],
                "as_of": as_of_yr,
                "as_believed_at": wm,
                "question": q_obj["question"],
                "valid_only_concepts_retrieved": len(v_concepts),
                "valid_only_dossiers_nonnull": v_dossiers_nonnull,
                "valid_only_dossiers_suppressed": v_dossiers_suppressed,
                "valid_only_total_relations": len(qd_valid["data"]["relationships"]),
                "valid_only_future_relations": v_future_rels,
                "valid_only_total_chunks": len(qd_valid["data"]["chunks"]),
                "valid_only_future_chunks": v_future_chunks,
                "bitemporal_concepts_retrieved": len(b_concepts),
                "bitemporal_dossiers_nonnull": b_dossiers_nonnull,
                "bitemporal_dossiers_suppressed": b_dossiers_suppressed,
                "bitemporal_total_relations": len(qd_bi["data"]["relationships"]),
                "bitemporal_future_relations": b_future_rels,
                "bitemporal_total_chunks": len(qd_bi["data"]["chunks"]),
                "bitemporal_future_chunks": b_future_chunks,
                "bitemporal_total_entities": len(qd_bi["data"]["entities"]),
                "bitemporal_future_entities": b_future_entities,
                "bitemporal_future_concept_meta": b_future_concept_meta,
                "deterministic_markers": det_markers,
                "deterministic_leaked": len(det_markers) > 0,
                "judge_leaked": judge_leaked,
                "judge_votes": judge_votes,
                "answer": ans_text,
            }

        bt_rows = list(
            await asyncio.gather(
                *(run_bitemporal_query(q, kw) for q, kw in zip(BITEMPORAL_QUERIES, bt_kws))
            )
        )

        v_elig = sum(r["valid_only_dossiers_suppressed"] + r["valid_only_dossiers_nonnull"] for r in bt_rows)
        v_sup = sum(r["valid_only_dossiers_suppressed"] for r in bt_rows)
        b_elig = sum(r["bitemporal_dossiers_suppressed"] + r["bitemporal_dossiers_nonnull"] for r in bt_rows)
        b_sup = sum(r["bitemporal_dossiers_suppressed"] for r in bt_rows)
        b_tot_rels = sum(r["bitemporal_total_relations"] for r in bt_rows)
        b_fut_rels = sum(r["bitemporal_future_relations"] for r in bt_rows)
        b_tot_ch = sum(r["bitemporal_total_chunks"] for r in bt_rows)
        b_fut_ch = sum(r["bitemporal_future_chunks"] for r in bt_rows)
        b_tot_ent = sum(r["bitemporal_total_entities"] for r in bt_rows)
        b_fut_ent = sum(r["bitemporal_future_entities"] for r in bt_rows)
        b_fut_cmeta = sum(r["bitemporal_future_concept_meta"] for r in bt_rows)
        v_tot_ch = sum(r["valid_only_total_chunks"] for r in bt_rows)
        v_fut_ch = sum(r["valid_only_future_chunks"] for r in bt_rows)
        det_leaked = sum(1 for r in bt_rows if r["deterministic_leaked"])
        j_leaked = sum(1 for r in bt_rows if r["judge_leaked"])

        bitemporal_summary = {
            "total_queries": len(bt_rows),
            "valid_only_dossiers_eligible": v_elig,
            "valid_only_dossiers_suppressed": v_sup,
            "valid_only_dossier_suppression_rate": round(v_sup / max(1, v_elig), 4),
            "bitemporal_dossiers_eligible": b_elig,
            "bitemporal_dossiers_suppressed": b_sup,
            "bitemporal_dossier_suppression_rate": round(b_sup / max(1, b_elig), 4),
            "bitemporal_total_relations": b_tot_rels,
            "bitemporal_future_relations": b_fut_rels,
            "bitemporal_future_relation_rate": round(b_fut_rels / max(1, b_tot_rels), 4),
            "bitemporal_total_chunks": b_tot_ch,
            "bitemporal_future_chunks": b_fut_ch,
            "bitemporal_future_chunk_rate": round(b_fut_ch / max(1, b_tot_ch), 4),
            "bitemporal_total_entities": b_tot_ent,
            "bitemporal_future_entities": b_fut_ent,
            "bitemporal_future_entity_rate": round(b_fut_ent / max(1, b_tot_ent), 4),
            "bitemporal_future_concept_meta": b_fut_cmeta,
            "valid_only_total_chunks": v_tot_ch,
            "valid_only_future_chunks": v_fut_ch,
            "valid_only_future_chunk_rate": round(v_fut_ch / max(1, v_tot_ch), 4),
            "deterministic_leaked_answers": det_leaked,
            "deterministic_leak_rate": round(det_leaked / max(1, len(bt_rows)), 4),
            "judge_leaked_answers": j_leaked,
            "judge_leak_rate": round(j_leaked / max(1, len(bt_rows)), 4),
        }

        # ------------------------------------------------------------------
        # Part B1: Self-Auditing Ontology (v1.24.0)
        # ------------------------------------------------------------------
        ledger.set_stage("part_b1_ontology")
        print("\n=== Part B1: Self-Auditing Ontology (v1.24.0) ===", flush=True)

        audit_before = await rag.audit_ontology(space=SPACE_MAIN, include_llm_analysis=True)
        print(
            f"  audit_before: v={audit_before.ontology_version}, "
            f"completeness={audit_before.coverage.completeness_score}, "
            f"grounding={audit_before.coverage.entity_grounding_rate}, "
            f"sig_checked={audit_before.coverage.signature_checked_relations}, "
            f"slot_gaps={len(audit_before.slot_gaps)}, llm_findings={len(audit_before.llm_findings)}",
            flush=True,
        )

        proposal = await rag.discover_ontology(space=SPACE_MAIN, auto_apply="none")
        print(
            f"  discover_ontology: func={len(proposal.functional_predicates)}, "
            f"aliases={len(proposal.predicate_aliases)}, excl={len(proposal.exclusive_groups)}, "
            f"sigs={len(proposal.predicate_signatures)}, slots={len(proposal.slots)}, "
            f"merges={len(proposal.concept_merges)}, splits={len(proposal.concept_splits)}, "
            f"disjoint={len(proposal.disjointness)}, "
            f"dry_run_sup=(func={proposal.reconciliation_preview.functional_edges_to_supersede}, "
            f"excl={proposal.reconciliation_preview.exclusive_edges_to_supersede})",
            flush=True,
        )

        # Safe governance tier (`allowed_risk_tiers=("low",)` matches `auto_apply="safe"`)
        apply_res = await rag.apply_ontology(
            proposal,
            allowed_risk_tiers=("low",),
            space=SPACE_MAIN,
        )
        print(f"  apply_ontology(safe/low-risk): {apply_res}", flush=True)

        audit_after = await rag.audit_ontology(space=SPACE_MAIN, include_llm_analysis=True)
        print(
            f"  audit_after: v={audit_after.ontology_version}, "
            f"completeness={audit_after.coverage.completeness_score}, "
            f"sig_checked={audit_after.coverage.signature_checked_relations} "
            f"(compliance={audit_after.coverage.signature_compliance_rate}, viol={len(audit_after.signature_violations)}), "
            f"slot_checks={audit_after.coverage.required_slot_filled}/{audit_after.coverage.required_slot_checks} "
            f"(gaps={len(audit_after.slot_gaps)}), disjoint_viol={len(audit_after.disjointness_violations)}, "
            f"llm_findings={len(audit_after.llm_findings)}",
            flush=True,
        )

        # Verify persisted ontology_specs reload across a fresh GraphRAG instance
        saved_spec = await rag.get_ontology(space=SPACE_MAIN)
        rag_reload = GraphRAG(
            RAGConfig(
                api_base=args.api_base,
                api_key=api_key,
                model=args.model,
                embedding_model=args.embedding_model,
                embedding_dim=args.embedding_dim,
                db_uri=args.db_uri,
                realm=realm,
                space=SPACE_MAIN,
                schema_per_realm=True,
                pool_min_size=1,
                pool_max_size=4,
            )
        )
        await rag_reload.initialize()
        try:
            reloaded_spec = await rag_reload.get_ontology(space=SPACE_MAIN)
            reload_check = {
                "passed": (
                    reloaded_spec.version == saved_spec.version
                    and reloaded_spec.version >= 1
                    and len(reloaded_spec.predicate_signatures) == len(saved_spec.predicate_signatures)
                    and len(reloaded_spec.predicate_vocabulary) == len(saved_spec.predicate_vocabulary)
                ),
                "saved_version": saved_spec.version,
                "reloaded_version": reloaded_spec.version,
                "reloaded_signatures": len(reloaded_spec.predicate_signatures),
                "reloaded_vocabulary": len(reloaded_spec.predicate_vocabulary),
                "applied_proposals_history_len": len(reloaded_spec.applied_proposals),
            }
        finally:
            await rag_reload.close()
        print(f"  ontology_specs reload check: {reload_check}", flush=True)

        # ------------------------------------------------------------------
        # Part B2: Supersession Auto-Demote Bridge Verification
        # ------------------------------------------------------------------
        bridge_res = await run_supersession_bridge_verification(
            realm=realm,
            args=args,
            api_key=api_key,
            ledger=ledger,
        )

        def serialize_audit(rep: Any) -> Dict[str, Any]:
            return {
                "ontology_version": rep.ontology_version,
                "audited_at": rep.audited_at,
                "coverage": rep.coverage.model_dump(),
                "slot_gaps_count": len(rep.slot_gaps),
                "signature_violations_count": len(rep.signature_violations),
                "disjointness_violations_count": len(rep.disjointness_violations),
                "llm_analyzed": rep.llm_analyzed,
                "llm_findings_count": len(rep.llm_findings),
                "follow_up_questions_count": len(rep.follow_up_questions),
                "slot_gaps_sample": [g.model_dump() for g in rep.slot_gaps[:10]],
                "signature_violations_sample": [v.model_dump() for v in rep.signature_violations[:10]],
                "disjointness_violations": [d.model_dump() for d in rep.disjointness_violations[:10]],
                "llm_findings": [f.model_dump() for f in rep.llm_findings[:8]],
                "llm_false_positive_notes": list(rep.llm_false_positive_notes[:8]),
                "follow_up_questions": list(rep.follow_up_questions[:8]),
            }

        wall_s = time.perf_counter() - t_start
        pg_ver = importlib.metadata.version("post-graph")

        report: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "Paper #2 Semantic Concept Overlay & Self-Auditing Ontology End-to-End Evaluation",
            "realm": realm,
            "stack": {"post_graph": pg_ver, "post_graph_rag": PGR_VERSION},
            "models": {
                "primary": args.model,
                "auxiliary": args.aux_model,
                "embedding": args.embedding_model,
                "embedding_dim": args.embedding_dim,
                "judges": args.judges,
            },
            "wall_seconds": round(wall_s, 1),
            "cost_and_usage": ledger.snapshot(),
            "indexing": {
                "filings": filing_rows,
                "graph_stats": graph_stats,
                "community_build": comm_res,
            },
            "part_a_concepts": {
                "seed_receipt": seed_receipt,
                "build_receipt": build_res,
                "overlay_metrics": overlay_metrics,
                "paired_thematic_eval": {
                    "absolute_overall": abs_overall,
                    "absolute_by_shape": abs_by_shape,
                    "judge_agreement_abs": judge_agree_abs,
                    "blind_pairwise": blind_pairwise_summary,
                    "questions": paired_rows,
                },
                "bitemporal_safety": {
                    "current_state_control": current_state_control,
                    "summary": bitemporal_summary,
                    "queries": bt_rows,
                },
            },
            "part_b_ontology": {
                "proposal": {
                    "base_version": proposal.base_version,
                    "functional_predicates": [fp.model_dump() for fp in proposal.functional_predicates],
                    "predicate_aliases": [pa.model_dump() for pa in proposal.predicate_aliases],
                    "exclusive_groups": [eg.model_dump() for eg in proposal.exclusive_groups],
                    "predicate_signatures": [ps.model_dump() for ps in proposal.predicate_signatures],
                    "concept_merges": [cm.model_dump() for cm in proposal.concept_merges],
                    "concept_splits": [cs.model_dump() for cs in proposal.concept_splits],
                    "disjointness": [dj.model_dump() for dj in proposal.disjointness],
                    "slots": [sl.model_dump() for sl in proposal.slots],
                    "reconciliation_preview": proposal.reconciliation_preview.model_dump(),
                    "stats": proposal.stats,
                },
                "apply_safe_receipt": apply_res,
                "audit_before": serialize_audit(audit_before),
                "audit_after": serialize_audit(audit_after),
                "reload_persistence_check": reload_check,
                "supersession_bridge": bridge_res,
            },
        }

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        json_path = REPORTS_DIR / args.out_json
        md_path = REPORTS_DIR / args.out_md
        json_text = json.dumps(report, indent=2)
        json_path.write_text(json_text, encoding="utf-8")
        write_markdown_report(report, md_path)
        print(
            f"\nWrote reports:\n  {json_path}\n  {md_path}\n"
            f"Total wall time: {wall_s:.1f}s | Exact total spend: ${ledger.total_usd:.4f} USD",
            flush=True,
        )
        return report
    finally:
        if not args.keep_realm:
            try:
                await rag.store.client.drop_realm(realm, cascade=True)
                print(f"Dropped disposable realm '{realm}' cleanly via post-graph.", flush=True)
            except Exception as exc:
                print(f"Warning: failed to drop realm '{realm}': {exc}", flush=True)
        await rag.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper #2 Semantic Concept Overlay & Self-Auditing Ontology Eval."
    )
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--db-uri", default=os.environ.get("POSTGRES_URI", DEFAULT_DB_URI))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aux-model", default=DEFAULT_AUX_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    parser.add_argument("--api-concurrency", type=int, default=12)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--chunk-concurrency", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--keep-realm", action="store_true", default=False)
    parser.add_argument("--out-json", default="paper2_concepts_ontology_gemini36.json")
    parser.add_argument("--out-md", default="paper2_concepts_ontology_gemini36.md")
    args = parser.parse_args()
    asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    main()
