"""Unit and live-PostgreSQL tests for entity belief-time gating (Issue #24).

Covers:
1. Pure unit tests for ISO instant parsing, belief creation/update resolution,
   and append-only snapshot selection (including legacy inline fallback).
2. Multi-era Boeing-like bi-temporal integration tests proving 0.0% post-cutoff
   entity leakage and exact pre-cutoff description reconstruction (both via
   explicit historical ``t_created`` stamps and via real PostgreSQL wall-clock
   watermarks, with and without Concept bridging).
3. Pre-existing legacy graphs without ``entities_data`` snapshots (including
   automatic baseline backfill on post-patch updates and ``doc_mentions``
   provenance timestamp fallback).
4. Zero-regression fast-path guarantee: when ``as_believed_at is None``, zero
   extra history/provenance queries are issued and ``vector_search`` uses the
   exact caller ``top_k``.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from conftest import VOCAB_DIM, fake_embed
from post_graph import Vertex
from post_graph.models import DataRecord

from post_graph_rag import Concept, DocumentMetadata, QueryParam
from post_graph_rag.engine import (
    _copy_vertex_with_payload,
    _created_at_or_before,
    _parse_instant,
    _select_entity_snapshot_at,
    _vertex_belief_created_at,
)
from post_graph_rag.extractor import Entity, ExtractionResult, Triple

# ---------------------------------------------------------------------------
# 1. Pure unit tests (no database required)
# ---------------------------------------------------------------------------


def test_parse_instant_handles_iso_variants_datetime_and_invalid() -> None:
    dt_full = _parse_instant("2026-12-10T18:22:46.123456+00:00")
    assert dt_full == datetime(2026, 12, 10, 18, 22, 46, 123456, tzinfo=timezone.utc)

    dt_z = _parse_instant("2012-12-31T23:59:59Z")
    assert dt_z == datetime(2012, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

    dt_date = _parse_instant("2012-12-31")
    assert dt_date == datetime(2012, 12, 31, 0, 0, 0, tzinfo=timezone.utc)

    naive = datetime(2012, 6, 15, 12, 0, 0)
    assert _parse_instant(naive) == datetime(2012, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    assert _parse_instant("not-a-date") is None
    assert _parse_instant("") is None
    assert _parse_instant(None) is None


def test_vertex_belief_created_at_prefers_explicit_stamp_over_row_clock() -> None:
    row_ts = datetime(2026, 12, 10, 18, 0, 0, tzinfo=timezone.utc)
    v_explicit = Vertex(
        realm="r",
        id="1",
        payload={"name": "Boeing", "first_seen_at": "2006-03-01T00:00:00+00:00"},
        created_at=row_ts,
    )
    assert _vertex_belief_created_at(v_explicit) == datetime(2006, 3, 1, tzinfo=timezone.utc)
    assert _created_at_or_before(v_explicit, _parse_instant("2012-12-31")) is True

    v_tcreated = Vertex(
        realm="r",
        id="2",
        payload={"name": "IAM 751", "t_created": "2024-03-01T00:00:00+00:00"},
        created_at=datetime(2006, 1, 1, tzinfo=timezone.utc),
    )
    assert _vertex_belief_created_at(v_tcreated) == datetime(2024, 3, 1, tzinfo=timezone.utc)
    assert _created_at_or_before(v_tcreated, _parse_instant("2012-12-31")) is False

    v_row_only = Vertex(realm="r", id="3", payload={"name": "Legacy"}, created_at=row_ts)
    assert _vertex_belief_created_at(v_row_only) == row_ts

    v_unstamped = SimpleNamespace(id="4", payload={"name": "Unstamped"})
    assert _vertex_belief_created_at(v_unstamped) is None
    assert _created_at_or_before(v_unstamped, _parse_instant("2012-12-31")) is True


def test_select_entity_snapshot_at_picks_newest_pre_cutoff_record() -> None:
    rec_2006 = DataRecord(
        data_id="1",
        realm="r",
        id="10",
        payload={"name": "Boeing", "type": "Organization", "description": "2006 aircraft maker"},
        timestamp=datetime(2006, 3, 1, tzinfo=timezone.utc),
    )
    rec_2012_a = DataRecord(
        data_id="2",
        realm="r",
        id="10",
        payload={"name": "Boeing", "type": "Organization", "description": "2012 draft"},
        timestamp=datetime(2012, 2, 15, tzinfo=timezone.utc),
    )
    rec_2012_b = DataRecord(
        data_id="3",
        realm="r",
        id="10",
        payload={"name": "Boeing", "type": "Organization", "description": "2012 final 787 maker"},
        timestamp=datetime(2012, 2, 15, tzinfo=timezone.utc),
    )
    rec_2024 = DataRecord(
        data_id="4",
        realm="r",
        id="10",
        payload={"name": "Boeing", "type": "Organization", "description": "2024 IAM 751 strike"},
        timestamp=datetime(2024, 3, 1, tzinfo=timezone.utc),
    )
    # Intentionally unsorted input.
    records = [rec_2012_a, rec_2024, rec_2006, rec_2012_b]

    snap_2012 = _select_entity_snapshot_at(records, _parse_instant("2012-12-31"))
    assert snap_2012 is not None
    assert snap_2012["description"] == "2012 final 787 maker"

    snap_2007 = _select_entity_snapshot_at(records, _parse_instant("2007-01-01"))
    assert snap_2007 is not None
    assert snap_2007["description"] == "2006 aircraft maker"

    assert _select_entity_snapshot_at(records, _parse_instant("2005-01-01")) is None

    snap_2025 = _select_entity_snapshot_at(records, _parse_instant("2025-01-01"))
    assert snap_2025 is not None
    assert snap_2025["description"] == "2024 IAM 751 strike"

    # Inline payload description_history fallback when entities_data has no rows.
    inline_payload = {
        "name": "Boeing",
        "description": "2024 current",
        "description_history": [
            {"timestamp": "2006-03-01T00:00:00+00:00", "description": "2006 inline"},
            {"timestamp": "2024-03-01T00:00:00+00:00", "description": "2024 inline"},
        ],
    }
    snap_inline = _select_entity_snapshot_at([], _parse_instant("2012-12-31"), payload=inline_payload)
    assert snap_inline is not None
    assert snap_inline["description"] == "2006 inline"


def test_copy_vertex_with_payload_preserves_original_vertex() -> None:
    orig = Vertex(
        realm="r",
        id="7",
        space="s",
        payload={"name": "Boeing", "description": "2024 live"},
        created_at=datetime(2006, 3, 1, tzinfo=timezone.utc),
    )
    cloned = _copy_vertex_with_payload(orig, {"name": "Boeing", "description": "2012 historical"})
    assert orig.payload["description"] == "2024 live"
    assert cloned.payload["description"] == "2012 historical"
    assert cloned.id == orig.id and cloned.realm == orig.realm and cloned.space == orig.space


# ---------------------------------------------------------------------------
# 2. Live PostgreSQL multi-era bi-temporal tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_boeing_multi_era_explicit_timestamps_zero_entity_leakage_at_2012(rag_factory) -> None:
    """Multi-era Boeing-like corpus queried at as_believed_at='2012-12-31':

    (a) Entities introduced in 2024 are completely excluded (0.0% leakage).
    (b) Shared entity created in 2006, enriched in 2012, and further enriched
        in 2024 returns ONLY its pre-cutoff 2012 description at 2012-12-31
        and its 2006 description at 2006-12-31, while returning the full
        enriched 2024 description when as_believed_at is None.
    (c) Synthesized prompt contains zero 2024 prose markers.
    """
    rag = await rag_factory(functional_predicates={"ceo"})

    # Era 1: FY2006 filing
    await rag.index_document(
        "In 2006 Boeing manufactured 737 and 787 commercial jets after divesting Rocketdyne.",
        metadata=DocumentMetadata(
            source="sec_boeing",
            document="Boeing_10K_FY2006.txt",
            extra={"t_created": "2006-03-01T00:00:00+00:00"},
        ),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Boeing",
                    type="Organization",
                    description="Aerospace manufacturer producing 737 and 787 jets in 2006.",
                ),
                Entity(
                    name="Rocketdyne",
                    type="Organization",
                    description="Propulsion business divested by Boeing prior to 2006.",
                ),
            ],
            triples=[
                Triple(
                    subject="Boeing",
                    predicate="divested",
                    object="Rocketdyne",
                    description="Boeing completed the divestiture of Rocketdyne.",
                    valid_from="2005-08-02",
                )
            ],
        ),
    )

    # Era 2: FY2012 filing (enriches Boeing with longer 2012 description)
    await rag.index_document(
        "In 2012 Boeing delivered 737, 777, and 787 Dreamliner aircraft under CEO Jim McNerney.",
        metadata=DocumentMetadata(
            source="sec_boeing",
            document="Boeing_10K_FY2012.txt",
            extra={"t_created": "2012-02-15T00:00:00+00:00"},
        ),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Boeing",
                    type="Organization",
                    description=(
                        "Commercial aerospace and defense manufacturer delivering 737, 777, "
                        "and 787 Dreamliner aircraft in 2012."
                    ),
                ),
                Entity(
                    name="Jim McNerney",
                    type="Person",
                    description="Chairman and CEO of Boeing in 2012.",
                ),
            ],
            triples=[
                Triple(
                    subject="Boeing",
                    predicate="ceo",
                    object="Jim McNerney",
                    description="Jim McNerney led Boeing as CEO.",
                    valid_from="2005-07-01",
                    valid_to="2015-07-01",
                )
            ],
        ),
    )

    # Era 3: FY2024 filing (enriches Boeing with even longer 2024 crisis prose + new 2024 entities)
    await rag.index_document(
        "In 2024 Boeing faced the IAM 751 machinists strike, 737 MAX 9 door plug grounding, and appointed CEO Kelly Ortberg.",
        metadata=DocumentMetadata(
            source="sec_boeing",
            document="Boeing_10K_FY2024.txt",
            extra={"t_created": "2024-03-01T00:00:00+00:00"},
        ),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Boeing",
                    type="Organization",
                    description=(
                        "Aerospace manufacturer confronting the 2024 IAM 751 machinists strike, "
                        "737 MAX 9 Alaska Airlines Flight 1282 door plug grounding, and Spirit "
                        "AeroSystems acquisition under CEO Kelly Ortberg."
                    ),
                ),
                Entity(
                    name="IAM 751",
                    type="Organization",
                    description="Machinists union leading the 2024 Boeing labor strike.",
                ),
                Entity(
                    name="737 MAX 9",
                    type="Product",
                    description="Narrowbody jet grounded in January 2024 after door plug incident.",
                ),
                Entity(
                    name="Kelly Ortberg",
                    type="Person",
                    description="Boeing CEO appointed in August 2024.",
                ),
            ],
            triples=[
                Triple(
                    subject="Boeing",
                    predicate="ceo",
                    object="Kelly Ortberg",
                    description="Kelly Ortberg became Boeing CEO in 2024.",
                    valid_from="2024-08-08",
                ),
                Triple(
                    subject="IAM 751",
                    predicate="struck",
                    object="Boeing",
                    description="IAM 751 launched a 2024 strike against Boeing.",
                    valid_from="2024-09-13",
                ),
            ],
        ),
    )

    # 1. Historical query at as_believed_at="2012-12-31" (paired with as_of="2012")
    hist_2012 = await rag.query_data(
        "Boeing aircraft operations, leadership, and disruptions",
        param=QueryParam(
            mode="mix",
            top_k=10,
            as_of="2012",
            as_believed_at="2012-12-31",
            ll_keywords=["Boeing", "IAM 751", "737 MAX 9", "Kelly Ortberg"],
            hl_keywords=["Boeing"],
        ),
    )
    ent_names_2012 = {e["entity_name"] for e in hist_2012["data"]["entities"]}
    assert "Boeing" in ent_names_2012
    assert "IAM 751" not in ent_names_2012
    assert "737 MAX 9" not in ent_names_2012
    assert "Kelly Ortberg" not in ent_names_2012

    boeing_2012 = next(e for e in hist_2012["data"]["entities"] if e["entity_name"] == "Boeing")
    assert "787 Dreamliner aircraft in 2012" in (boeing_2012["description"] or "")
    for marker in ("IAM 751", "MAX 9", "door plug", "Kelly Ortberg", "Spirit AeroSystems", "2024"):
        assert marker not in (boeing_2012["description"] or ""), (
            f"Post-cutoff marker {marker!r} leaked into 2012 entity description"
        )

    # Check full synthesis prompt sent to LLM has 0.0% 2024 leakage across ALL channels.
    rag.llm.chat_calls.clear()
    await rag.query(
        "Describe Boeing commercial programs and leadership in 2012.",
        param=QueryParam(
            mode="mix",
            top_k=10,
            as_of="2012",
            as_believed_at="2012-12-31",
            ll_keywords=["Boeing", "IAM 751", "737 MAX 9"],
            hl_keywords=["Boeing"],
        ),
    )
    assert rag.llm.chat_calls, "Expected synthesis chat call"
    prompt_text = rag.llm.chat_calls[-1][0][-1]["content"]
    assert "787 Dreamliner aircraft in 2012" in prompt_text
    for marker in ("IAM 751", "MAX 9", "door plug", "Kelly Ortberg", "Spirit AeroSystems", "2024"):
        assert marker not in prompt_text, (
            f"Post-cutoff marker {marker!r} leaked into 2012 synthesis prompt"
        )

    # 2. Earlier 2006 cutoff reconstructs the 2006 description and hides 2012/2024 entities.
    hist_2006 = await rag.query_data(
        "Boeing",
        param=QueryParam(
            mode="mix",
            top_k=10,
            as_believed_at="2006-12-31",
            ll_keywords=["Boeing", "Rocketdyne", "Jim McNerney", "IAM 751"],
            hl_keywords=["Boeing"],
        ),
    )
    ent_names_2006 = {e["entity_name"] for e in hist_2006["data"]["entities"]}
    assert {"Boeing", "Rocketdyne"} <= ent_names_2006
    assert "Jim McNerney" not in ent_names_2006
    assert "IAM 751" not in ent_names_2006
    boeing_2006 = next(e for e in hist_2006["data"]["entities"] if e["entity_name"] == "Boeing")
    assert "737 and 787 jets in 2006" in (boeing_2006["description"] or "")
    assert "2012" not in (boeing_2006["description"] or "")
    assert "2024" not in (boeing_2006["description"] or "")

    # 3. Current-state query (as_believed_at=None) returns full enriched 2024 description + 2024 entities.
    current = await rag.query_data(
        "Boeing IAM 751 737 MAX 9",
        param=QueryParam(
            mode="mix",
            top_k=10,
            ll_keywords=["Boeing", "IAM 751", "737 MAX 9", "Kelly Ortberg"],
            hl_keywords=["Boeing"],
        ),
    )
    ent_names_now = {e["entity_name"] for e in current["data"]["entities"]}
    assert {"Boeing", "IAM 751", "737 MAX 9", "Kelly Ortberg"} <= ent_names_now
    boeing_now = next(e for e in current["data"]["entities"] if e["entity_name"] == "Boeing")
    assert "2024 IAM 751 machinists strike" in (boeing_now["description"] or "")


@pytest.mark.asyncio
async def test_wallclock_watermark_and_concept_bridged_entities_zero_leakage(rag_factory) -> None:
    """Real PostgreSQL wall-clock watermark + Concept bridging (Paper 2 Suite 7 Part A3 shape).

    Verifies that BOTH vector-matched entities AND concept-bridged entities are
    gated by ``as_believed_at`` and have their pre-cutoff descriptions reconstructed.
    """
    rag = await rag_factory(use_concepts=True)

    await rag.index_document(
        "Zeus aerospace division delivered 787 jets in 2012.",
        metadata=DocumentMetadata(document="filing_2012.txt"),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Zeus",
                    type="Organization",
                    description="Aerospace manufacturer delivering 787 jets in 2012.",
                ),
                Entity(
                    name="Hera",
                    type="Organization",
                    description="Pre-2012 propulsion subsidiary of Zeus.",
                ),
            ],
            triples=[
                Triple(
                    subject="Zeus",
                    predicate="owned",
                    object="Hera",
                    description="Zeus owned Hera in 2012.",
                    valid_from="2006-01-01",
                )
            ],
        ),
    )

    wm_2012 = await rag.watermark()
    await asyncio.sleep(0.05)

    await rag.index_document(
        "In 2024 Zeus faced the Poseidon union strike and 737 MAX 9 door plug crisis.",
        metadata=DocumentMetadata(document="filing_2024.txt"),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Zeus",
                    type="Organization",
                    description=(
                        "Aerospace manufacturer confronting the 2024 Poseidon union strike "
                        "and 737 MAX 9 door plug grounding crisis."
                    ),
                ),
                Entity(
                    name="Poseidon",
                    type="Organization",
                    description="Labor union that organized the 2024 strike against Zeus.",
                ),
            ],
            triples=[
                Triple(
                    subject="Poseidon",
                    predicate="struck",
                    object="Zeus",
                    description="Poseidon union struck Zeus in 2024.",
                    valid_from="2024-09-13",
                )
            ],
        ),
    )

    # Seed a domain concept and ground BOTH pre-cutoff (Zeus, Hera) and post-cutoff (Poseidon) entities to it.
    await rag.seed_concepts(
        [
            Concept(
                name="Olympian Operations",
                definition="Core industrial operations, labor, and safety programs of Zeus.",
            )
        ]
    )
    await rag.ground_entity_to_concept("Zeus", "Olympian Operations")
    await rag.ground_entity_to_concept("Hera", "Olympian Operations")
    await rag.ground_entity_to_concept("Poseidon", "Olympian Operations")

    # Bi-temporal query with concepts enabled at wm_2012.
    res_past = await rag.query_data(
        "Zeus Olympian Operations disruptions",
        param=QueryParam(
            mode="mix",
            top_k=10,
            use_concepts=True,
            as_of="2012",
            as_believed_at=wm_2012,
            ll_keywords=["Zeus", "Poseidon"],
            hl_keywords=["Olympian Operations"],
        ),
    )
    past_names = {e["entity_name"] for e in res_past["data"]["entities"]}
    assert "Zeus" in past_names
    assert "Hera" in past_names
    assert "Poseidon" not in past_names, "Post-cutoff concept-bridged entity leaked!"

    zeus_past = next(e for e in res_past["data"]["entities"] if e["entity_name"] == "Zeus")
    assert "delivering 787 jets in 2012" in (zeus_past["description"] or "")
    assert "2024" not in (zeus_past["description"] or "")
    assert "Poseidon" not in (zeus_past["description"] or "")
    assert "door plug" not in (zeus_past["description"] or "")

    # Current-state query returns both Poseidon and the enriched 2024 Zeus description.
    res_now = await rag.query_data(
        "Zeus Olympian Operations disruptions",
        param=QueryParam(
            mode="mix",
            top_k=10,
            use_concepts=True,
            ll_keywords=["Zeus", "Poseidon"],
            hl_keywords=["Olympian Operations"],
        ),
    )
    now_names = {e["entity_name"] for e in res_now["data"]["entities"]}
    assert {"Zeus", "Hera", "Poseidon"} <= now_names
    zeus_now = next(e for e in res_now["data"]["entities"] if e["entity_name"] == "Zeus")
    assert "2024 Poseidon union strike" in (zeus_now["description"] or "")


@pytest.mark.asyncio
async def test_overfetch_prevents_post_cutoff_entities_crowding_out_pre_cutoff_top_k(rag_factory) -> None:
    """When many post-cutoff entities sit closer in vector space, historical top_k must still find pre-cutoff entities."""
    rag = await rag_factory()
    emb = fake_embed("zeus olympian king")

    await rag.store.upsert_entity("Zeus", "Person", "Pre-cutoff king of gods", emb)
    wm = await rag.watermark()
    await asyncio.sleep(0.05)

    for idx in range(6):
        await rag.store.upsert_entity(
            f"FutureEntity_{idx}",
            "Person",
            f"Post-cutoff entity {idx} created after watermark",
            emb,
        )

    res = await rag.query_data(
        "zeus olympian king",
        param=QueryParam(mode="mix", top_k=2, as_believed_at=wm, ll_keywords=["zeus"], hl_keywords=["olympian"]),
    )
    names = [e["entity_name"] for e in res["data"]["entities"]]
    assert names == ["Zeus"]


@pytest.mark.asyncio
async def test_legacy_graph_without_entities_data_filters_cleanly_and_backfills(rag_factory) -> None:
    """Pre-existing realms with empty ``entities_data`` filter cleanly without crashing,
    support ``doc_mentions`` provenance timestamps, and backfill pre-update baselines."""
    rag = await rag_factory()
    emb = fake_embed("zeus king")

    # 1. Simulate pre-patch entities written directly without entities_data rows.
    legacy_old = await rag.store.client.add_vertex(
        "entities",
        realm=rag.store.realm,
        space=rag.store.space,
        payload={"name": "LegacyOld", "type": "Organization", "description": "Original pre-patch description"},
        embedding=emb,
    )
    legacy_backfill = await rag.store.client.add_vertex(
        "entities",
        realm=rag.store.realm,
        space=rag.store.space,
        payload={"name": "LegacyBackfill", "type": "Organization", "description": "Pre-patch 2006 baseline"},
        embedding=emb,
    )
    assert await rag.store.get_entity_history(legacy_old.id) == []
    assert await rag.store.get_entity_history(legacy_backfill.id) == []

    wm = await rag.watermark()
    await asyncio.sleep(0.05)

    # Post-cutoff legacy entity (also with empty entities_data).
    await rag.store.client.add_vertex(
        "entities",
        realm=rag.store.realm,
        space=rag.store.space,
        payload={"name": "LegacyNew", "type": "Organization", "description": "Created strictly after watermark"},
        embedding=emb,
    )

    # Touch LegacyOld in place via raw client upsert (still no entities_data row).
    await rag.store.client.upsert_vertex(
        "entities",
        realm=rag.store.realm,
        vertex_id=legacy_old.id,
        space=rag.store.space,
        payload={"name": "LegacyOld", "type": "Organization", "description": "Original pre-patch description"},
        embedding=emb,
    )
    assert await rag.store.get_entity_history(legacy_old.id) == []

    # Enrich LegacyBackfill via post-patch upsert_entity -> must backfill baseline snapshot first!
    await rag.store.upsert_entity(
        "LegacyBackfill",
        "Organization",
        "Post-patch 2024 enriched description mentioning IAM 751 crisis",
        emb,
    )

    res = await rag.query_data(
        "zeus king",
        param=QueryParam(mode="mix", top_k=10, as_believed_at=wm, ll_keywords=["zeus"], hl_keywords=["king"]),
    )
    by_name = {e["entity_name"]: e for e in res["data"]["entities"]}
    assert "LegacyOld" in by_name
    assert "LegacyBackfill" in by_name
    assert "LegacyNew" not in by_name
    # Backfilled pre-update baseline prevents 2024 prose leak!
    assert by_name["LegacyBackfill"]["description"] == "Pre-patch 2006 baseline"
    assert "IAM 751" not in (by_name["LegacyBackfill"]["description"] or "")


@pytest.mark.asyncio
async def test_legacy_doc_mentions_provenance_timestamp_fallback(rag_factory) -> None:
    """When a legacy entity has no payload belief stamp and its DB created_at is after cutoff,
    mentioning documents' explicit ``t_created`` stamps govern inclusion cleanly."""
    rag = await rag_factory()
    emb = fake_embed("python programming")

    doc_2006 = await rag.store.add_document(
        "2006 archive mentioning ProvOld.",
        emb,
        metadata={"document": "archive_2006.txt", "t_created": "2006-03-01T00:00:00+00:00"},
    )
    doc_2024 = await rag.store.add_document(
        "2024 archive mentioning ProvNew.",
        emb,
        metadata={"document": "archive_2024.txt", "t_created": "2024-03-01T00:00:00+00:00"},
    )
    # Create legacy entities directly (no first_seen_at in payload; DB created_at is current year).
    prov_old = await rag.store.client.add_vertex(
        "entities",
        realm=rag.store.realm,
        space=rag.store.space,
        payload={"name": "ProvOld", "type": "Organization", "description": "Mentioned in 2006 doc"},
        embedding=emb,
    )
    prov_new = await rag.store.client.add_vertex(
        "entities",
        realm=rag.store.realm,
        space=rag.store.space,
        payload={"name": "ProvNew", "type": "Organization", "description": "Mentioned only in 2024 doc"},
        embedding=emb,
    )
    await rag.store.add_doc_mention(doc_2006, prov_old)
    await rag.store.add_doc_mention(doc_2024, prov_new)

    res = await rag.query_data(
        "python programming",
        param=QueryParam(
            mode="mix",
            top_k=10,
            as_believed_at="2012-12-31",
            ll_keywords=["python"],
            hl_keywords=["programming"],
        ),
    )
    names = {e["entity_name"] for e in res["data"]["entities"]}
    assert "ProvOld" in names
    assert "ProvNew" not in names


@pytest.mark.asyncio
async def test_entity_canonical_name_upgrade_rolls_back_at_watermark(rag_factory) -> None:
    """When an entity's canonical name is upgraded after cutoff, historical queries restore its prior name."""
    rag = await rag_factory()

    await rag.index_document(
        "Zeus ruled Olympus.",
        metadata=DocumentMetadata(document="early.txt"),
        extraction=ExtractionResult(
            entities=[
                Entity(name="Zeus", type="Person", description="Ruler in early text"),
                Entity(name="Olympus", type="Location", description="Mountain peak"),
            ],
            triples=[
                Triple(subject="Zeus", predicate="ruled", object="Olympus", description="Early rule")
            ],
        ),
    )
    wm = await rag.watermark()
    await asyncio.sleep(0.05)

    await rag.index_document(
        "Zeus Olympian Sovereign 2024 Edition ruled Olympus.",
        metadata=DocumentMetadata(document="later.txt"),
        extraction=ExtractionResult(
            entities=[
                Entity(
                    name="Zeus Olympian Sovereign 2024 Edition",
                    type="Person",
                    description="Expanded 2024 edition biography of Zeus.",
                    aliases=["Zeus"],
                ),
            ],
            triples=[],
        ),
    )

    past = await rag.query_data(
        "Zeus Olympus",
        param=QueryParam(mode="mix", top_k=5, as_believed_at=wm, ll_keywords=["Zeus"], hl_keywords=["Olympus"]),
    )
    past_ent = next(e for e in past["data"]["entities"] if "Zeus" in (e["entity_name"] or ""))
    assert past_ent["entity_name"] == "Zeus"
    assert past_ent["description"] == "Ruler in early text"
    assert all(r["src_id"] == "Zeus" for r in past["data"]["relationships"])

    now = await rag.query_data(
        "Zeus Olympus",
        param=QueryParam(mode="mix", top_k=5, ll_keywords=["Zeus"], hl_keywords=["Olympus"]),
    )
    now_ent = next(e for e in now["data"]["entities"] if "Zeus" in (e["entity_name"] or ""))
    assert now_ent["entity_name"] == "Zeus Olympian Sovereign 2024 Edition"
    assert "2024 edition" in (now_ent["description"] or "")


@pytest.mark.asyncio
async def test_as_of_without_as_believed_at_preserves_valid_time_semantics(rag_factory) -> None:
    """Valid-time as_of alone (as_believed_at=None) must NOT drop entities created today."""
    rag = await rag_factory()
    await rag.index_document(
        "In 1825 Zeus served as king of Olympus.",
        metadata=DocumentMetadata(document="history.txt"),
        extraction=ExtractionResult(
            entities=[
                Entity(name="Zeus", type="Person", description="Historical ruler"),
                Entity(name="Olympus", type="Location", description="Ancient realm"),
            ],
            triples=[
                Triple(
                    subject="Zeus",
                    predicate="ruled",
                    object="Olympus",
                    valid_from="1820",
                    valid_to="1830",
                )
            ],
        ),
    )

    res = await rag.query_data(
        "Zeus Olympus",
        param=QueryParam(mode="mix", top_k=5, as_of="1825", ll_keywords=["Zeus"], hl_keywords=["Olympus"]),
    )
    names = {e["entity_name"] for e in res["data"]["entities"]}
    assert "Zeus" in names
    assert len(res["data"]["relationships"]) == 1


@pytest.mark.asyncio
async def test_zero_extra_db_queries_when_as_believed_at_is_none(rag_factory) -> None:
    """Fast-path invariant: omitting as_believed_at issues zero entity-history or mention-provenance reads
    and preserves exact top_k without over-fetching."""
    rag = await rag_factory()
    emb = [0.1] * VOCAB_DIM
    await rag.store.upsert_entity("Zeus", "Person", "Initial desc", emb)
    await rag.store.upsert_entity("Zeus", "Person", "Enriched longer description for Zeus", emb)

    orig_search = rag.store.search_similar_entities
    orig_history = rag.store.get_entity_history
    orig_mentions = rag.store.get_entity_mentioning_documents

    search_top_ks = []

    async def spy_search(query_vec, top_k=5, space=None):
        search_top_ks.append(top_k)
        return await orig_search(query_vec, top_k=top_k, space=space)

    spy_history = AsyncMock(side_effect=orig_history)
    spy_mentions = AsyncMock(side_effect=orig_mentions)

    rag.store.search_similar_entities = spy_search  # type: ignore[method-assign]
    rag.store.get_entity_history = spy_history  # type: ignore[method-assign]
    rag.store.get_entity_mentioning_documents = spy_mentions  # type: ignore[method-assign]

    res = await rag.query_data(
        "Zeus",
        param=QueryParam(mode="mix", top_k=5, ll_keywords=["Zeus"], hl_keywords=["Zeus"]),
    )
    assert res["data"]["entities"]
    assert search_top_ks == [5]
    assert spy_history.await_count == 0
    assert spy_mentions.await_count == 0

    # Unparseable as_believed_at must also avoid silently dropping entities.
    res_bad = await rag.query_data(
        "Zeus",
        param=QueryParam(
            mode="mix",
            top_k=5,
            as_believed_at="not-a-date",
            ll_keywords=["Zeus"],
            hl_keywords=["Zeus"],
        ),
    )
    assert len(res_bad["data"]["entities"]) == 1
    assert spy_history.await_count == 0
