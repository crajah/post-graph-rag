"""Comprehensive live-PostgreSQL tests for Automatic Ontology Discovery, Governance & Auditing (#12)."""
from __future__ import annotations

import uuid

import pytest
from conftest import FakeLLM, _db_reachable, make_config

import post_graph_rag
from post_graph_rag import (
    AuditFinding,
    Concept,
    ConceptLink,
    ConceptMergeProposal,
    ConceptSlot,
    ConceptSplitProposal,
    DisjointnessProposal,
    DocumentMetadata,
    Entity,
    ExclusiveGroupProposal,
    ExtractionResult,
    FunctionalPredicateProposal,
    GraphRAG,
    OntologyProposal,
    PredicateAliasProposal,
    PredicateSignature,
    PredicateSignatureProposal,
    SlotProposal,
    SubConceptProposal,
    Triple,
)
from post_graph_rag.ontology import (
    _LLMAuditResponse,
    _LLMPredicateDiscoveryResponse,
    _LLMSlotDiscoveryResponse,
    _LLMTaxonomyDiscoveryResponse,
)


class ScriptedOntologyLLM(FakeLLM):
    """FakeLLM subclass scripting ontology discovery and LLM semantic audit responses."""

    def __init__(
        self,
        config,
        *,
        extraction=None,
        pred_response: _LLMPredicateDiscoveryResponse | None = None,
        tax_response: _LLMTaxonomyDiscoveryResponse | None = None,
        slot_response: _LLMSlotDiscoveryResponse | None = None,
        audit_response: _LLMAuditResponse | None = None,
    ):
        super().__init__(config, extraction=extraction)
        self._pred_response = pred_response or _LLMPredicateDiscoveryResponse()
        self._tax_response = tax_response or _LLMTaxonomyDiscoveryResponse()
        self._slot_response = slot_response or _LLMSlotDiscoveryResponse()
        self._audit_response = audit_response or _LLMAuditResponse()

    async def chat_completion(self, messages, response_format=None, role=None):
        self.chat_calls.append((messages, response_format))
        self.roles.append(role)
        if role is not None:
            self.models_used.append(self.config.model_for(role))

        if response_format is _LLMPredicateDiscoveryResponse:
            return self._pred_response
        if response_format is _LLMTaxonomyDiscoveryResponse:
            return self._tax_response
        if response_format is _LLMSlotDiscoveryResponse:
            return self._slot_response
        if response_format is _LLMAuditResponse:
            return self._audit_response
        return await super().chat_completion(messages, response_format=response_format, role=role)


def test_ontology_exports_and_defaults():
    for symbol in (
        "ConceptSlot",
        "PredicateSignature",
        "OntologySpec",
        "OntologyProposal",
        "OntologyAuditReport",
        "OntologyDiscoverer",
        "OntologyApplier",
        "OntologyAuditor",
        "SlotGap",
        "SignatureViolation",
        "DisjointnessViolation",
        "AuditFinding",
    ):
        assert symbol in post_graph_rag.__all__

    cfg = make_config()
    assert cfg.ontology_guide_extraction is False
    assert cfg.ontology_min_confidence == 0.7


@pytest.mark.asyncio
async def test_discover_governance_modes_reconciliation_merges_splits_and_restart_persistence():
    """End-to-end test across all 3 pillars, governance modes, reconciliation, and restart reload."""
    if not await _db_reachable(make_config()):
        pytest.skip("PostgreSQL with pgvector not reachable")

    realm = f"ont_{uuid.uuid4().hex[:10]}"
    cfg = make_config(realm=realm, ontology_guide_extraction=False)

    ext1 = ExtractionResult(
        entities=[
            Entity(name="AuthService", type="Service", description="Handles login"),
            Entity(name="BillingService", type="Service", description="Handles invoices"),
            Entity(name="Clerk", type="Technology", description="Managed auth"),
            Entity(name="BetterAuth", type="Technology", description="Self-hosted auth"),
            Entity(name="PostgreSQL", type="Technology", description="Relational DB"),
        ],
        triples=[
            # Two active uses_auth edges on AuthService with chronological valid_from dates
            Triple(
                subject="AuthService",
                predicate="uses_auth",
                object="Clerk",
                description="Initial auth provider in 2023",
                valid_from="2023-01-01",
            ),
            Triple(
                subject="AuthService",
                predicate="uses_auth",
                object="BetterAuth",
                description="Migrated auth provider in 2025",
                valid_from="2025-01-01",
            ),
            Triple(
                subject="AuthService",
                predicate="uses_database",
                object="PostgreSQL",
                description="Primary database",
            ),
            # BillingService has uses_database but is MISSING uses_auth -> slot gap!
            Triple(
                subject="BillingService",
                predicate="uses_database",
                object="PostgreSQL",
                description="Billing DB",
            ),
        ],
    )

    rag = GraphRAG(cfg)
    llm = ScriptedOntologyLLM(cfg, extraction=ext1)
    rag.llm = llm
    rag.extractor.llm_service = llm

    try:
        await rag.initialize()
        await rag.index_document(
            "AuthService used Clerk in 2023 and BetterAuth in 2025 on PostgreSQL; BillingService uses PostgreSQL.",
            metadata=DocumentMetadata(document="arch.txt"),
        )

        # Seed concepts including a locked canonical concept + an unlocked duplicate to merge + broad concept to split
        await rag.seed_concepts([
            Concept(
                name="Service",
                kind="taxonomic",
                definition="Backend microservice.",
                locked=True,
            ),
            Concept(
                name="Authentication Provider",
                kind="taxonomic",
                definition="Identity and session provider.",
                locked=True,
            ),
            Concept(
                name="Auth Tool Duplicate",
                kind="taxonomic",
                definition="Duplicate concept overlapping Authentication Provider.",
                locked=False,
            ),
            Concept(
                name="Infrastructure Tech",
                kind="taxonomic",
                definition="Broad umbrella of backend tech.",
                locked=False,
            ),
            Concept(
                name="Database Engine",
                kind="taxonomic",
                definition="Persistent database store.",
                locked=True,
            ),
        ])

        await rag.ground_entity_to_concept("AuthService", "Service", "instance_of")
        await rag.ground_entity_to_concept("BillingService", "Service", "instance_of")
        await rag.ground_entity_to_concept("Clerk", "Authentication Provider", "instance_of")
        await rag.ground_entity_to_concept("BetterAuth", "Authentication Provider", "instance_of")
        await rag.ground_entity_to_concept("Clerk", "Auth Tool Duplicate", "instance_of")
        await rag.ground_entity_to_concept("BetterAuth", "Auth Tool Duplicate", "instance_of")
        await rag.ground_entity_to_concept("PostgreSQL", "Database Engine", "instance_of")
        await rag.ground_entity_to_concept("Clerk", "Infrastructure Tech", "instance_of")
        await rag.ground_entity_to_concept("PostgreSQL", "Infrastructure Tech", "instance_of")

        ent_by_name = {
            v.payload["name"]: str(v.id)
            for v in await rag.store.client.get_vertices(
                "entities", realm=realm, space="default", include_embedding=False
            )
        }

        llm._pred_response = _LLMPredicateDiscoveryResponse(
            functional_predicates=[
                FunctionalPredicateProposal(
                    predicate="uses_auth",
                    confidence=0.95,
                    evidence_basis="statistical+llm",
                    rationale="A service uses one primary auth provider at a time.",
                )
            ],
            predicate_aliases=[
                PredicateAliasProposal(
                    alias="authenticates_via",
                    canonical="uses_auth",
                    confidence=0.92,
                    evidence_basis="llm_semantic",
                    rationale="Synonymous predicate.",
                )
            ],
            exclusive_groups=[
                ExclusiveGroupProposal(
                    predicates=["allied_with", "rivals_with"],
                    confidence=0.91,
                    evidence_basis="llm_semantic",
                    rationale="Mutually exclusive stances.",
                )
            ],
            predicate_signatures=[
                PredicateSignatureProposal(
                    signature=PredicateSignature(
                        predicate="uses_auth",
                        domain_concept="Service",
                        range_concept="Authentication Provider",
                        cardinality="single",
                    ),
                    confidence=0.94,
                    evidence_basis="statistical+llm",
                )
            ],
        )
        llm._tax_response = _LLMTaxonomyDiscoveryResponse(
            concept_merges=[
                # Deliberately put locked concept as source to verify automatic direction flip!
                ConceptMergeProposal(
                    source_concept="Authentication Provider",
                    target_concept="Auth Tool Duplicate",
                    jaccard_overlap=1.0,
                    confidence=0.93,
                    rationale="Identical grounded members.",
                )
            ],
            concept_splits=[
                ConceptSplitProposal(
                    concept_name="Infrastructure Tech",
                    subconcepts=[
                        SubConceptProposal(
                            name="Identity Infrastructure",
                            definition="Auth infrastructure.",
                            member_entity_ids=[ent_by_name["Clerk"]],
                        ),
                        SubConceptProposal(
                            name="Data Infrastructure",
                            definition="Storage infrastructure.",
                            member_entity_ids=[ent_by_name["PostgreSQL"]],
                        ),
                    ],
                    confidence=0.89,
                    rationale="Distinct identity vs storage clusters.",
                )
            ],
            disjointness=[
                DisjointnessProposal(
                    concept_a="Service",
                    concept_b="Database Engine",
                    confidence=0.95,
                    rationale="Application services are disjoint from database engines.",
                )
            ],
        )
        llm._slot_response = _LLMSlotDiscoveryResponse(
            slots=[
                SlotProposal(
                    concept_name="Service",
                    slot=ConceptSlot(
                        name="auth_provider",
                        predicates=["uses_auth"],
                        expected_range_concept="Authentication Provider",
                        required=True,
                        cardinality="single",
                    ),
                    fill_rate=0.5,
                    confidence=0.92,
                    rationale="Backend services declare an auth provider.",
                )
            ]
        )

        # 1. Shadow discovery (auto_apply="none"): read-only, exact reconciliation preview, locked merge direction flipped!
        proposal = await rag.discover_ontology(auto_apply="none")
        assert (await rag.get_ontology()).version == 0
        assert proposal.reconciliation_preview.functional_edges_to_supersede == 1
        assert proposal.functional_predicates[0].reconciliation_impact_count == 1
        assert proposal.concept_merges[0].source_concept == "Auth Tool Duplicate"
        assert proposal.concept_merges[0].target_concept == "Authentication Provider"

        # 2. auto_apply="safe": promotes ONLY low-risk additive items (slots, signatures, disjointness)
        safe_prop = await rag.discover_ontology(auto_apply="safe")
        safe_receipt = safe_prop.stats["auto_apply_receipt"]
        assert safe_receipt["slots_applied"] == 1
        assert safe_receipt["signatures_applied"] == 1
        assert safe_receipt["disjointness_applied"] == 1
        assert safe_receipt["functional_predicates_added"] == []
        assert safe_receipt["merges_applied"] == 0
        assert safe_receipt["splits_applied"] == 0

        # 3. Explicit apply_ontology(..., reconcile_existing=True): promotes medium+high risk & closes older Clerk edge!
        full_receipt = await rag.apply_ontology(proposal, reconcile_existing=True)
        assert full_receipt["ontology_version"] == 2
        assert "uses_auth" in full_receipt["functional_predicates_added"]
        assert full_receipt["merges_applied"] == 1
        assert full_receipt["splits_applied"] == 1
        assert full_receipt["reconciled_relations"] == 1

        # Verify merge preserved locked concept and removed duplicate
        concept_names = {c["name"] for c in await rag.list_concepts()}
        assert "Authentication Provider" in concept_names
        assert "Auth Tool Duplicate" not in concept_names
        assert {"Identity Infrastructure", "Data Infrastructure"}.issubset(concept_names)
        auth_c = await rag.get_concept("Authentication Provider")
        assert auth_c is not None
        assert "Auth Tool Duplicate" in auth_c["aliases"]

        # Verify older uses_auth -> Clerk was deterministically superseded (NOT deleted)
        all_rels = await rag.store.client.get_edges(
            "relations", realm=realm, space="default", include_embedding=False
        )
        uses_auth_rels = [r for r in all_rels if r.relation_type == "uses_auth"]
        assert len(uses_auth_rels) == 2
        superseded_count = sum(1 for r in uses_auth_rels if (r.payload or {}).get("superseded_by"))
        assert superseded_count == 1

        # 4. Restart persistence + caller precedence + ontology_guide_extraction=True
        cfg_restarted_no_steer = make_config(
            realm=realm,
            ontology_guide_extraction=False,
            predicate_aliases={"authenticates_via": "caller_override_pred"},
        )
        rag2 = GraphRAG(cfg_restarted_no_steer)
        await rag2.initialize()
        try:
            assert "uses_auth" in rag2.config.functional_predicates
            assert "uses_auth" in rag2.extractor.functional_predicates
            assert ["allied_with", "rivals_with"] in rag2.config.exclusive_predicate_groups
            # Explicit caller alias MUST win over promoted ontology alias
            assert rag2.config.predicate_aliases["authenticates_via"] == "caller_override_pred"
            # Extraction prompt steering stays off when ontology_guide_extraction=False
            assert "Service" not in (rag2.extractor.entity_types or [])
        finally:
            await rag2.close()

        cfg_steered = make_config(realm=realm, ontology_guide_extraction=True)
        rag3 = GraphRAG(cfg_steered)
        await rag3.initialize()
        try:
            assert "uses_auth" in rag3.config.predicate_vocabulary
            assert "Service" in rag3.extractor.entity_types
        finally:
            await rag3.close()
    finally:
        await rag.store.client._execute(f'DROP SCHEMA IF EXISTS "{realm}" CASCADE;')
        await rag.close()


@pytest.mark.asyncio
async def test_full_structural_and_llm_ontology_audit(rag_factory):
    """Verify slot gaps (instance + concept), signature violations, disjointness (with inheritance), and LLM audit."""
    ext = ExtractionResult(
        entities=[
            Entity(name="OrderService", type="Service", description="Handles orders"),
            Entity(name="BillingService", type="Service", description="Handles billing"),
            Entity(name="Clerk", type="Technology", description="Auth provider"),
            Entity(name="PostgreSQL", type="Technology", description="Database"),
        ],
        triples=[
            Triple(subject="OrderService", predicate="uses_auth", object="Clerk", description="Valid auth"),
            # Signature violation: BillingService uses_auth -> PostgreSQL (Database Engine, not Auth Provider!)
            Triple(subject="BillingService", predicate="uses_auth", object="PostgreSQL", description="Wrong range"),
        ],
    )
    rag = await rag_factory(extraction=ext)
    llm = ScriptedOntologyLLM(
        rag.config,
        extraction=ext,
        audit_response=_LLMAuditResponse(
            findings=[
                AuditFinding(
                    category="slot_gap",
                    severity="high",
                    summary="BillingService has no valid Authentication Provider and uses_auth points to PostgreSQL.",
                    affected_ids=["BillingService"],
                    follow_up_question="Which authentication provider actually secures BillingService?",
                    remediation="Verify BillingService auth configuration and correct the uses_auth triple.",
                )
            ],
            false_positive_notes=["Negligence Claim is a newly seeded template with no ingested filings yet."],
            follow_up_questions=["Is PostgreSQL mistakenly grounded as both a Service and a Database Engine?"],
        ),
    )
    rag.llm = llm
    rag.extractor.llm_service = llm

    await rag.index_document(
        "OrderService uses Clerk for auth; BillingService uses_auth PostgreSQL.",
        metadata=DocumentMetadata(document="audit.txt"),
    )

    # Seed concepts with required slots + hierarchy + disjoint_with
    await rag.seed_concepts(
        concepts=[
            Concept(
                name="Service",
                kind="taxonomic",
                slots=[
                    ConceptSlot(
                        name="auth_provider",
                        predicates=["uses_auth"],
                        expected_range_concept="Authentication Provider",
                        required=True,
                        origin="seeded",
                    )
                ],
            ),
            Concept(name="Web Microservice", kind="taxonomic"),
            Concept(name="Authentication Provider", kind="taxonomic"),
            Concept(name="Database Engine", kind="taxonomic"),
            Concept(
                name="Negligence Claim",
                kind="thematic",
                slots=[
                    ConceptSlot(
                        name="causation",
                        predicates=["caused_by"],
                        required=True,
                        origin="seeded",
                    )
                ],
            ),
        ],
        hierarchy=[
            ConceptLink(source="Web Microservice", target="Service", relation_type="is_a"),
        ],
        associations=[
            ConceptLink(
                source="Service",
                target="Database Engine",
                relation_type="disjoint_with",
                rationale="Services and database engines are disjoint.",
            )
        ],
    )

    await rag.ground_entity_to_concept("OrderService", "Service", "instance_of")
    await rag.ground_entity_to_concept("BillingService", "Service", "instance_of")
    await rag.ground_entity_to_concept("Clerk", "Authentication Provider", "instance_of")
    await rag.ground_entity_to_concept("PostgreSQL", "Database Engine", "instance_of")
    # Disjointness violation VIA INHERITANCE: PostgreSQL grounded to Web Microservice (is_a Service) AND Database Engine!
    await rag.ground_entity_to_concept("PostgreSQL", "Web Microservice", "instance_of")

    # Promote domain/range signature for uses_auth
    sig_prop = OntologyProposal(
        space="default",
        predicate_signatures=[
            PredicateSignatureProposal(
                signature=PredicateSignature(
                    predicate="uses_auth",
                    domain_concept="Service",
                    range_concept="Authentication Provider",
                    cardinality="single",
                ),
                confidence=0.95,
            )
        ],
    )
    await rag.apply_ontology(sig_prop)

    # 1. Structural-only audit (include_llm_analysis=False)
    struct_report = await rag.audit_ontology(include_llm_analysis=False)
    assert struct_report.llm_analyzed is False
    assert any(g.gap_kind == "instance" and g.entity_name == "BillingService" and g.slot_name == "auth_provider" for g in struct_report.slot_gaps)
    assert any(g.gap_kind == "concept" and g.concept_name == "Negligence Claim" and g.slot_name == "causation" for g in struct_report.slot_gaps)
    assert any(v.subject_name == "BillingService" and v.object_name == "PostgreSQL" for v in struct_report.signature_violations)
    assert any(d.entity_name == "PostgreSQL" and {d.concept_a, d.concept_b} == {"Service", "Database Engine"} for d in struct_report.disjointness_violations)
    assert 0.0 <= struct_report.coverage.completeness_score <= 1.0

    # 2. Full structural + LLM semantic audit (include_llm_analysis=True default)
    full_report = await rag.audit_ontology(include_llm_analysis=True)
    assert full_report.llm_analyzed is True
    assert len(full_report.llm_findings) == 1
    assert len(full_report.llm_false_positive_notes) == 1
    assert len(full_report.follow_up_questions) == 2
