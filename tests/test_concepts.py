"""Comprehensive live-PostgreSQL tests for the Rich Semantic Concept Overlay (#10)."""
from __future__ import annotations

import uuid
from typing import List

import pytest
from conftest import FakeLLM, _db_reachable, make_config
from post_graph import CyclicReferenceError, WireBytesEvent

import post_graph_rag
from post_graph_rag import (
    CommunityReport,
    CommunityReporter,
    Concept,
    ConceptClaim,
    ConceptDossier,
    ConceptLink,
    ConceptTension,
    DocumentMetadata,
    Entity,
    ExtractionResult,
    Finding,
    GraphRAG,
    QueryParam,
    RAGConfig,
    Triple,
    cluster_by_embedding,
)
from post_graph_rag.concepts import (
    _GroundingBatchResponse,
    _InductionBatchResponse,
    _ProposedConcept,
    _ProposedConceptLink,
    _ProposedGrounding,
)


class ScriptedConceptLLM(FakeLLM):
    """FakeLLM subclass that scripts concept induction, grounding, and dossier synthesis."""

    def __init__(
        self,
        config: RAGConfig,
        *,
        extraction=None,
        induction_responses: List[_InductionBatchResponse] | None = None,
        grounding_fn=None,
        dossier_fn=None,
        answer: str = "synthesized answer",
    ):
        super().__init__(config, extraction=extraction, answer=answer)
        self._induction_responses = list(induction_responses or [])
        self._induction_idx = 0
        self._grounding_fn = grounding_fn
        self._dossier_fn = dossier_fn
        self.concept_prompts: List[str] = []
        self.synthesis_prompts: List[str] = []
        self.dossier_calls: int = 0

    async def chat_completion(self, messages, response_format=None, role=None):
        self.chat_calls.append((messages, response_format))
        self.roles.append(role)
        if role is not None:
            self.models_used.append(self.config.model_for(role))

        user_text = messages[-1]["content"] if messages else ""
        if role == "concept":
            self.concept_prompts.append(user_text)
        if role == "synthesis":
            self.synthesis_prompts.append(user_text)

        if response_format is _InductionBatchResponse:
            if self._induction_responses:
                idx = min(self._induction_idx, len(self._induction_responses) - 1)
                self._induction_idx += 1
                return self._induction_responses[idx]
            return _InductionBatchResponse()

        if response_format is _GroundingBatchResponse:
            if self._grounding_fn is not None:
                return self._grounding_fn(user_text)
            return _GroundingBatchResponse()

        if response_format is ConceptDossier:
            self.dossier_calls += 1
            if self._dossier_fn is not None:
                return self._dossier_fn(user_text)
            return ConceptDossier(
                summary="Grounded summary from corpus evidence.",
                key_claims=[ConceptClaim(claim="Claim supported by evidence.", evidence_ids=["1"])],
                tensions=[],
                temporal_evolution="Shifted across documents.",
                attributes={"domain": "test"},
            )

        if response_format is CommunityReport:
            return CommunityReport(
                title="Mount Olympus Cluster",
                summary="Cluster covering Zeus, Hera, and Poseidon.",
                findings=[Finding(summary="Governance", explanation="Zeus leads Olympus.")],
                rating=8.5,
            )

        return await super().chat_completion(messages, response_format=response_format, role=role)


def test_concept_exports_config_and_model_role_fallback():
    for symbol in (
        "Concept",
        "ConceptClaim",
        "ConceptTension",
        "ConceptDossier",
        "ConceptTelemetry",
        "ConceptLink",
        "ConceptGrounding",
        "ConceptBuilder",
        "cluster_by_embedding",
    ):
        assert symbol in post_graph_rag.__all__

    # concept_model -> community_model -> model fallback chain
    cfg_default = make_config(model="base")
    assert cfg_default.model_for("concept") == "base"
    assert cfg_default.concept_scope == "space"
    assert cfg_default.use_concepts is False
    assert cfg_default.auto_ground_on_index is False

    cfg_comm = make_config(model="base", community_model="comm-m")
    assert cfg_comm.model_for("concept") == "comm-m"

    cfg_explicit = make_config(model="base", community_model="comm-m", concept_model="concept-m")
    assert cfg_explicit.model_for("concept") == "concept-m"

    with pytest.raises(ValueError, match="concept_scope"):
        GraphRAG(make_config(concept_scope="invalid_scope")).store.resolve_concept_space()


def test_deterministic_embedding_clustering():
    items = [
        {"id": "1", "kind": "entity", "name": "Clerk", "embedding": [1.0, 0.0, 0.0, 0.0]},
        {"id": "2", "kind": "entity", "name": "Auth0", "embedding": [0.98, 0.2, 0.0, 0.0]},
        {"id": "3", "kind": "entity", "name": "PostgreSQL", "embedding": [0.0, 0.0, 1.0, 0.0]},
        {"id": "4", "kind": "entity", "name": "NoEmb", "embedding": None},
    ]
    clusters = cluster_by_embedding(items, threshold=0.85, max_cluster_size=10)
    names = [sorted(it["name"] for it in cl) for cl in clusters]
    assert ["Auth0", "Clerk"] in names
    assert ["PostgreSQL"] in names
    assert ["NoEmb"] in names


@pytest.mark.asyncio
async def test_seed_polyhierarchy_cycles_associations_and_locked_protection(rag_factory):
    rag = await rag_factory()

    receipt = await rag.seed_concepts(
        concepts=[
            Concept(
                name="Security Architecture",
                kind="thematic",
                definition="System-wide security design and controls.",
                scope_in="Authentication, authorization, encryption, isolation.",
                scope_out="UI styling or marketing.",
                locked=True,
            ),
            Concept(
                name="Cloud Services",
                kind="taxonomic",
                definition="Managed third-party cloud infrastructure providers.",
            ),
            Concept(
                name="Authentication Provider",
                aliases=["Auth Provider", "Identity Service"],
                kind="taxonomic",
                definition="Managed service or library handling user identity and sessions.",
                scope_in="Clerk, Auth0, BetterAuth, Okta, Cognito.",
                scope_out="Relational databases or queues.",
                locked=True,
            ),
            Concept(
                name="Custom JWT Auth",
                kind="mechanism",
                definition="In-house JWT signing and session validation.",
            ),
            Concept(
                name="Row-Level Security",
                kind="mechanism",
                definition="Database-enforced per-tenant access control.",
            ),
        ],
        hierarchy=[
            # Polyhierarchy: Authentication Provider has TWO parents (Security Architecture + Cloud Services)
            ConceptLink(
                source="Authentication Provider",
                target="Security Architecture",
                relation_type="part_of",
                rationale="Auth is a core pillar of security architecture.",
            ),
            ConceptLink(
                source="Authentication Provider",
                target="Cloud Services",
                relation_type="is_a",
                rationale="Managed auth providers are cloud services.",
            ),
        ],
        associations=[
            ConceptLink(
                source="Authentication Provider",
                target="Custom JWT Auth",
                relation_type="contrasts_with",
                rationale="Managed auth vs self-rolled JWT sessions.",
            ),
            ConceptLink(
                source="Security Architecture",
                target="Row-Level Security",
                relation_type="depends_on",
                rationale="Multi-tenant security relies on database RLS.",
            ),
            ConceptLink(
                source="Row-Level Security",
                target="Security Architecture",
                relation_type="relates_to",
                rationale="Symmetric associative cross-reference is allowed in concept_associations.",
            ),
        ],
    )
    assert receipt["concepts_seeded"] == 5
    assert receipt["hierarchy_links"] == 2
    assert receipt["association_links"] == 3

    # Verify cycle is strictly blocked on concept_hierarchy (is_a / part_of)
    with pytest.raises(CyclicReferenceError):
        await rag.link_concepts("Security Architecture", "Authentication Provider", "is_a")

    # Verify bare relates_to without rationale is rejected
    with pytest.raises(ValueError, match="rationale"):
        await rag.link_concepts("Cloud Services", "Custom JWT Auth", "relates_to", rationale="")

    # Verify polyhierarchy, topological depth, and lateral associations
    tree = await rag.get_concept_hierarchy()
    depth_by_name = {n["name"]: n["depth"] for n in tree["nodes"]}
    assert depth_by_name["Security Architecture"] == 0
    assert depth_by_name["Cloud Services"] == 0
    assert depth_by_name["Authentication Provider"] == 1

    inspected = await rag.get_concept("Auth Provider")  # resolved via alias!
    assert inspected is not None
    assert inspected["name"] == "Authentication Provider"
    assert sorted(p["name"] for p in inspected["parents"]) == ["Cloud Services", "Security Architecture"]
    assert any(a["relation_type"] == "contrasts_with" and a["name"] == "Custom JWT Auth" for a in inspected["associations"])

    # Verify locked=True prevents an induced update from overwriting curated definition/scope
    induced_overwrite = Concept(
        name="Authentication Provider",
        aliases=["IDP"],
        kind="metric",
        definition="WRONG OVERWRITE",
        scope_in="WRONG SCOPE",
        origin="induced",
        locked=False,
    )
    updated = await rag.upsert_concept(induced_overwrite)
    assert updated.definition == "Managed service or library handling user identity and sessions."
    assert updated.scope_in == "Clerk, Auth0, BetterAuth, Okta, Cognito."
    assert updated.kind == "taxonomic"
    assert updated.locked is True
    assert "IDP" in updated.aliases


@pytest.mark.asyncio
async def test_three_stage_build_concepts_dedup_grounding_dossiers_and_community_bridges(rag_factory):
    extraction = ExtractionResult(
        entities=[
            Entity(name="Zeus", type="Person", description="King of the Olympian gods"),
            Entity(name="Hera", type="Person", description="Queen of the Olympian gods"),
            Entity(name="Poseidon", type="Person", description="God of the sea"),
        ],
        triples=[
            Triple(
                subject="Zeus",
                predicate="rules",
                object="Hera",
                description="Zeus governs Olympus alongside Hera",
                valid_from="0800",
            ),
            Triple(
                subject="Poseidon",
                predicate="obeys",
                object="Zeus",
                description="Poseidon disputed Zeus's authority over the sea",
                negated=True,
                valid_from="0850",
            ),
        ],
    )
    rag = await rag_factory(extraction=extraction, community_min_size=2, concept_min_evidence=1)
    await rag.index_document(
        "Zeus is king of the Olympian gods with Hera, while Poseidon does not obey Zeus at sea.",
        metadata=DocumentMetadata(document="olympus.txt"),
    )

    # Seed one concept upfront so induction tests reuse/dedup against it.
    await rag.seed_concepts([
        Concept(
            name="Olympian Deities",
            aliases=["Greek Gods"],
            kind="taxonomic",
            definition="Deities of Mount Olympus.",
            scope_in="Zeus, Hera, Poseidon, Athena.",
            locked=True,
        ),
    ])

    ent_vertices = await rag.store.client.get_vertices(
        "entities", realm=rag.config.realm, space="default", include_embedding=False
    )
    rel_edges = await rag.store.client.get_edges(
        "relations", realm=rag.config.realm, space="default", include_embedding=False
    )
    ent_by_name = {v.payload["name"]: str(v.id) for v in ent_vertices}
    rel_by_pred = {e.relation_type: str(e.id) for e in rel_edges}

    def script_grounding(prompt_text: str) -> _GroundingBatchResponse:
        if "Items to ground (allowed relation_type: instance_of" in prompt_text:
            return _GroundingBatchResponse(
                groundings=[
                    _ProposedGrounding(
                        item_id=ent_by_name["Zeus"],
                        concept_name="Olympian Deities",
                        relation_type="instance_of",
                        confidence=0.95,
                        rationale="Zeus is an Olympian deity.",
                    ),
                    _ProposedGrounding(
                        item_id=ent_by_name["Poseidon"],
                        concept_name="Olympian Deities",
                        relation_type="instance_of",
                        confidence=0.92,
                        rationale="Poseidon is an Olympian deity.",
                    ),
                    # Below concept_min_confidence (0.6) -> must be dropped
                    _ProposedGrounding(
                        item_id=ent_by_name["Hera"],
                        concept_name="Olympian Deities",
                        relation_type="instance_of",
                        confidence=0.30,
                        rationale="Weak guess.",
                    ),
                ]
            )
        return _GroundingBatchResponse(
            groundings=[
                _ProposedGrounding(
                    item_id=rel_by_pred["rules"],
                    concept_name="Divine Sovereignty",
                    relation_type="supports",
                    confidence=0.91,
                    rationale="Direct assertion of Olympic governance.",
                ),
                _ProposedGrounding(
                    item_id=rel_by_pred["obeys"],
                    concept_name="Divine Sovereignty",
                    relation_type="contradicts",
                    confidence=0.88,
                    rationale="Negated obedience creates sovereignty tension.",
                ),
            ]
        )

    induction = _InductionBatchResponse(
        concepts=[
            # Alias duplicate of seeded "Olympian Deities" -> must merge into aliases, not create duplicate!
            _ProposedConcept(
                name="Greek Gods",
                aliases=["Mount Olympus Pantheon"],
                kind="taxonomic",
                definition="Should NOT overwrite locked definition.",
            ),
            # Brand-new induced concept
            _ProposedConcept(
                name="Divine Sovereignty",
                kind="thematic",
                definition="Authority and governance among the gods.",
                scope_in="Claims of rule, obedience, or challenges to divine authority.",
            ),
        ],
        links=[
            _ProposedConceptLink(
                source="Divine Sovereignty",
                target="Olympian Deities",
                relation_type="part_of",
                confidence=0.9,
                rationale="Sovereignty is an institutional dimension of the Olympian pantheon.",
            ),
            # Reverse cycle proposal -> must be safely caught & skipped!
            _ProposedConceptLink(
                source="Olympian Deities",
                target="Divine Sovereignty",
                relation_type="is_a",
                confidence=0.9,
                rationale="Invalid cycle test.",
            ),
        ],
    )

    scripted_llm = ScriptedConceptLLM(
        rag.config,
        extraction=extraction,
        induction_responses=[induction],
        grounding_fn=script_grounding,
    )
    rag.llm = scripted_llm
    rag.reporter = CommunityReporter(scripted_llm)

    # Build communities first so build_concepts derives community_concepts bridges too.
    await rag.build_communities()

    res1 = await rag.build_concepts(synthesize_dossiers=True)
    assert res1["concepts_total"] == 2
    assert res1["concepts_induced"] == 1
    assert res1["concepts_merged"] >= 1
    assert res1["entities_grounded"] == 2  # Hera filtered out due to low confidence (0.30)
    assert res1["relations_grounded"] == 2
    assert res1["hierarchy_links"] == 1
    assert res1["cycles_skipped"] >= 1
    assert res1["community_bridges"] >= 1
    assert res1["dossiers_synthesized"] == 2
    assert "concept" in scripted_llm.roles

    # Inspect merged seeded concept: locked definition preserved, alias merged, dossier clean
    deities = await rag.get_concept("Olympian Deities")
    assert deities is not None
    assert deities["definition"] == "Deities of Mount Olympus."
    assert "Mount Olympus Pantheon" in deities["aliases"]
    assert deities["dirty"] is False
    assert deities["telemetry"]["entity_count"] == 2
    assert deities["telemetry"]["document_count"] >= 1
    assert deities["telemetry"]["community_count"] >= 1
    assert deities["dossier"] is not None

    # Inspect induced relation-grounded concept: telemetry captures active/negated + temporal span
    sov = await rag.get_concept("Divine Sovereignty")
    assert sov is not None
    assert sov["depth"] == 1
    assert sov["telemetry"]["active_relation_count"] == 2
    assert sov["telemetry"]["negated_relation_count"] == 1
    assert sov["telemetry"]["earliest_valid"] == "0800"
    assert sov["telemetry"]["latest_valid"] == "0850"

    # Dirty-only incremental check: running build_concepts again with no new data synthesizes 0 dossiers
    calls_before = scripted_llm.dossier_calls
    res2 = await rag.build_concepts(synthesize_dossiers=True)
    assert res2["dossiers_synthesized"] == 0
    assert scripted_llm.dossier_calls == calls_before

    # Rebuilding communities automatically wipes stale community_concepts and relinks fresh ones
    comm_res = await rag.build_communities()
    assert comm_res["community_concept_bridges"] >= 1


@pytest.mark.asyncio
async def test_concept_bridged_retrieval_and_strict_temporal_dossier_suppression(rag_factory):
    """Abstract query bridges down to concrete entities/relations; temporal queries suppress dossiers."""
    extraction = ExtractionResult(
        entities=[
            Entity(name="Zeus", type="Person", description="King of Olympus"),
            Entity(name="Cronus", type="Person", description="Former ruler of the Titans"),
            Entity(name="Olympus", type="Location", description="Throne of the gods"),
        ],
        triples=[
            Triple(
                subject="Cronus",
                predicate="rules",
                object="Olympus",
                description="Cronus ruled Olympus in the Golden Age",
                valid_from="0500",
                valid_to="0799",
            ),
            Triple(
                subject="Zeus",
                predicate="rules",
                object="Olympus",
                description="Zeus took over rule of Olympus in 0800",
                valid_from="0800",
            ),
        ],
    )
    rag = await rag_factory(extraction=extraction, use_concepts=False)
    scripted = ScriptedConceptLLM(rag.config, extraction=extraction, answer="Zeus rules Olympus.")
    rag.llm = scripted
    rag.extractor.llm_service = scripted

    await rag.index_document(
        "Cronus ruled Olympus from 0500 to 0799, then Zeus ruled Olympus starting in 0800.",
        metadata=DocumentMetadata(document="myth.txt"),
    )

    # Seed concept hierarchy + dossier mentioning the FUTURE (0800) Zeus takeover
    future_dossier = ConceptDossier(
        summary="SECRET_FUTURE_DOSSIER_FACT: Zeus overthrew Cronus in 0800.",
        key_claims=[ConceptClaim(claim="Zeus became ruler in 0800.", evidence_ids=["1"])],
        tensions=[ConceptTension(summary="Succession dispute between Cronus and Zeus.")],
        temporal_evolution="Power shifted from Cronus (0500-0799) to Zeus (0800+).",
    )
    await rag.seed_concepts(
        concepts=[
            Concept(
                name="Cosmic Governance",
                kind="thematic",
                definition="Sovereignty and leadership over realms.",
                dossier=future_dossier,
            ),
            Concept(
                name="Olympian Rulers",
                kind="taxonomic",
                definition="Rulers associated with Mount Olympus.",
                dossier=future_dossier,
            ),
            Concept(
                name="Titan Dynasty",
                kind="taxonomic",
                definition="Pre-Olympian Titan rulers.",
            ),
        ],
        hierarchy=[
            ConceptLink(source="Olympian Rulers", target="Cosmic Governance", relation_type="is_a"),
        ],
        associations=[
            ConceptLink(
                source="Olympian Rulers",
                target="Titan Dynasty",
                relation_type="contrasts_with",
                rationale="Olympian regime replaced Titan regime.",
            ),
        ],
    )

    await rag.ground_entity_to_concept("Zeus", "Olympian Rulers", "instance_of")
    await rag.ground_entity_to_concept("Cronus", "Olympian Rulers", "exemplifies")
    rels = await rag.store.client.get_edges(
        "relations", realm=rag.config.realm, space="default", include_embedding=False
    )
    for r in rels:
        await rag.ground_relation_to_concept(str(r.id), "Olympian Rulers", "supports")

    # 1. Default use_concepts=False leaves retrieval untouched (empty concepts)
    res_off = await rag.query_data("Cosmic Governance", param=QueryParam(mode="mix"))
    assert res_off["data"]["concepts"] == []
    assert res_off["metadata"]["processing_info"]["concepts_found"] == 0

    # 2. Current-state query with use_concepts=True bridges down AND injects dossier into prompt
    res_on = await rag.query(
        "Cosmic Governance",
        param=QueryParam(mode="mix", use_concepts=True),
    )
    assert "Cosmic Governance" in res_on["retrieved_concepts"]
    assert any("SECRET_FUTURE_DOSSIER_FACT" in p for p in scripted.synthesis_prompts)
    assert any("Retrieved Semantic Concepts:" in p for p in scripted.synthesis_prompts)

    # 3. Historical as_of="0600" query with use_concepts=True MUST suppress dossier!
    scripted.synthesis_prompts.clear()
    hist_data = await rag.query_data(
        "Cosmic Governance",
        param=QueryParam(mode="mix", use_concepts=True, as_of="0600"),
    )
    assert len(hist_data["data"]["concepts"]) >= 1
    for c in hist_data["data"]["concepts"]:
        assert c["dossier"] is None
        if c["name"] in ("Cosmic Governance", "Olympian Rulers"):
            assert c["dossier_suppressed_for_temporal_query"] is True
    # Traversed relations are strictly filtered to 0600 (Cronus valid, Zeus 0800 excluded!)
    subjects_at_600 = {r["src_id"] for r in hist_data["data"]["relationships"]}
    assert "Cronus" in subjects_at_600
    assert "Zeus" not in subjects_at_600

    await rag.query(
        "Cosmic Governance",
        param=QueryParam(mode="mix", use_concepts=True, as_of="0600"),
    )
    assert scripted.synthesis_prompts
    assert not any("SECRET_FUTURE_DOSSIER_FACT" in p for p in scripted.synthesis_prompts)


@pytest.mark.asyncio
async def test_document_deletion_dormancy_for_induced_vs_seeded_concepts(rag_factory):
    extraction = ExtractionResult(
        entities=[Entity(name="Zeus", type="Person", description="King of gods")],
        triples=[],
    )
    rag = await rag_factory(extraction=extraction)
    await rag.index_document(
        "Zeus is king of the Olympian gods.",
        metadata=DocumentMetadata(source="s1", document="doc1.txt"),
    )

    # Create one seeded concept and one induced concept, both grounded to Zeus
    await rag.upsert_concept(Concept(name="Seeded Theme", origin="seeded", definition="Always kept."))
    await rag.upsert_concept(Concept(name="Ephemeral Induced", origin="induced", definition="Retires when empty."))
    await rag.ground_entity_to_concept("Zeus", "Seeded Theme", "instance_of")
    await rag.ground_entity_to_concept("Zeus", "Ephemeral Induced", "instance_of")
    await rag.store.refresh_concept_telemetry_and_dormancy()

    # Delete the only document -> Zeus becomes dormant -> induced concept becomes dormant, seeded stays active
    await rag.store.delete_document_chunks("s1::doc1.txt", space="default")

    active_names = {c["name"] for c in await rag.list_concepts(include_dormant=False)}
    assert "Seeded Theme" in active_names
    assert "Ephemeral Induced" not in active_names

    seeded = await rag.get_concept("Seeded Theme")
    assert seeded is not None
    assert seeded["telemetry"]["entity_count"] == 0
    assert seeded["dirty"] is True

    dormant = await rag.get_concept("Ephemeral Induced", include_dormant=True)
    assert dormant is not None
    assert dormant["dormant_since"] is not None


@pytest.mark.asyncio
async def test_space_isolation_vs_realm_scope_and_auto_ground_on_index():
    if not await _db_reachable(make_config()):
        pytest.skip("PostgreSQL with pgvector not reachable")

    # 1. Default concept_scope="space": strict (realm, space) isolation
    realm_sp = f"csp_{uuid.uuid4().hex[:10]}"
    cfg_sp = make_config(realm=realm_sp, concept_scope="space")
    rag_sp = GraphRAG(cfg_sp)
    rag_sp.llm = FakeLLM(cfg_sp)
    rag_sp.extractor.llm_service = rag_sp.llm
    try:
        await rag_sp.initialize()
        await rag_sp.seed_concepts([Concept(name="Alpha Secret", definition="Only in matter_a")], space="matter_a")
        await rag_sp.seed_concepts([Concept(name="Beta Secret", definition="Only in matter_b")], space="matter_b")

        a_names = {c["name"] for c in await rag_sp.list_concepts(space="matter_a")}
        b_names = {c["name"] for c in await rag_sp.list_concepts(space="matter_b")}
        assert a_names == {"Alpha Secret"}
        assert b_names == {"Beta Secret"}
    finally:
        await rag_sp.store.client._execute(f'DROP SCHEMA IF EXISTS "{realm_sp}" CASCADE;')
        await rag_sp.close()

    # 2. concept_scope="realm" + auto_ground_on_index=True + wire-bytes observer
    realm_rw = f"crw_{uuid.uuid4().hex[:10]}"
    wire_events: List[WireBytesEvent] = []
    cfg_rw = make_config(
        realm=realm_rw,
        concept_scope="realm",
        auto_ground_on_index=True,
        on_wire_bytes=wire_events.append,
    )
    ext = ExtractionResult(
        entities=[Entity(name="Zeus", type="Person", description="King of gods")],
        triples=[],
    )
    rag_rw = GraphRAG(cfg_rw)

    def auto_ground_fn(prompt_text: str) -> _GroundingBatchResponse:
        # Extract first ID=... from prompt
        import re
        m = re.search(r"ID=(\S+)", prompt_text)
        if not m:
            return _GroundingBatchResponse()
        return _GroundingBatchResponse(
            groundings=[
                _ProposedGrounding(
                    item_id=m.group(1),
                    concept_name="Shared Realm Concept",
                    relation_type="instance_of",
                    confidence=0.95,
                    rationale="Auto-grounded on index.",
                )
            ]
        )

    rag_rw.llm = ScriptedConceptLLM(cfg_rw, extraction=ext, grounding_fn=auto_ground_fn)
    rag_rw.extractor.llm_service = rag_rw.llm
    try:
        await rag_rw.initialize()
        await rag_rw.seed_concepts(
            [Concept(name="Shared Realm Concept", definition="Visible across all spaces.")]
        )
        # Visible regardless of which space is passed
        assert {c["name"] for c in await rag_rw.list_concepts(space="docs")} == {"Shared Realm Concept"}
        assert {c["name"] for c in await rag_rw.list_concepts(space="slack")} == {"Shared Realm Concept"}

        # Indexing in space="docs" automatically grounds Zeus to the realm-wide concept!
        await rag_rw.index_document(
            "Zeus rules Olympus.",
            metadata=DocumentMetadata(document="d.txt"),
            space="docs",
        )
        inspected = await rag_rw.get_concept("Shared Realm Concept")
        assert inspected is not None
        assert any(e["name"] == "Zeus" for e in inspected["grounding"]["entities"])
        assert len(wire_events) > 0
        assert sum(ev.tx_bytes for ev in wire_events) > 0
    finally:
        await rag_rw.store.client._execute(f'DROP SCHEMA IF EXISTS "{realm_rw}" CASCADE;')
        await rag_rw.close()
