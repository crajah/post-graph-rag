---
layout: default
title: "Unified Bayesian Decision Layer & Active Verification in post-graph-rag (v1.31.0)"
description: "Compose PGM posteriors, Value Learning utility, and Domain-Scoped Transferable Trust into Bayes-optimal ACT / VERIFY / ABSTAIN verdicts, EVPI/VoI active verification queues, empirical-Bayes outcome prior shrinkage, and 2 new MCP tools in post-graph-rag v1.31.0."
---

# Unified Bayesian Decision Layer & Active Verification (`v1.31.0`)

`post-graph-rag>=1.31.0` (built on `post-graph>=1.24.0`) unifies the three decision-theoretic pillars inside PostgreSQL into a single **Bayesian Decision Layer** (`rag.decide()`, `rag.plan_verifications()`, `QueryParam(use_decision_policy=True)`) plus opt-in **Empirical-Bayes outcome prior calibration** (`use_empirical_bayes_prior=True`) and 2 new MCP tools (`evaluate_decision`, `plan_verifications`, bringing `post-graph-rag-mcp v0.5.0` to **31 tools**).

All flags default to `False` (`RAG_USE_DECISION_POLICY=0`, `RAG_VALUE_EMPIRICAL_BAYES_PRIOR=0`), keeping existing retrieval paths, schemas, and latencies completely untouched until opted in.

**[Back to `post-graph-rag` Overview](index.html)** · **[MCP (`v0.5.0`, 31 tools)](mcp.html)** · **[Domain Trust](domain-trust.html)** · **[PGM](pgm.html)** · **[Value Learning](value-learning.html)** · **[GitHub](https://github.com/crajah/post-graph-rag)** · **[PyPI](https://pypi.org/project/post-graph-rag/)**

---

## How the Decision Layer Composes All Three Pillars

When you call `await rag.decide(target, kind=..., domain=..., stakes=...)`, `post-graph-rag` reads strictly through `post-graph` abstractions (zero raw SQL) and composes:

1. **Factual Epistemic State (PGM, `v1.29`):** Persisted `posterior_prob`, `entropy_bits`, and `conflict_score` separating active contradiction between credible sources from unverified ignorance.
2. **Personalized Outcome Utility (Value Learning, `v1.28` + Empirical-Bayes `v1.31`):** Expected signed utility `V_hat` and `value_uncertainty` (`sigma`), optionally shrunk toward the space/context continuous-time decayed empirical mean (`use_empirical_bayes_prior=True`).
3. **Domain-Scoped Competence & Stakes Guards (Domain Trust, `v1.30`):** Orthogonal `competence_trust`, `integrity_trust`, domain `stakes` (`low`, `medium`, `high`), and `high_stakes_unverified` guard flags.

Those signals feed the standalone pure-Python `post_graph.decision` formulas:

```text
EU(ACT) = p * V
        - lambda_false * (1 - p)
        - lambda_conflict * conflict_score
        - lambda_unverified * I[high_stakes_unverified]

EVPI    = max(0, p * E[max(0, V_true)] - max(0, EU(ACT)))
net_voi = EVPI - verify_cost
```

- **`VERIFY`** if `net_voi > 0` (active verification yields positive expected utility gain)
- **`ACT`** if `net_voi <= 0` and `EU(ACT) > 0`
- **`ABSTAIN`** if `net_voi <= 0` and `EU(ACT) <= 0`

---

## Quick Start

```python
import asyncio
from post_graph_rag import GraphRAG, QueryParam, RAGConfig

async def main():
    rag = GraphRAG(
        RAGConfig(
            db_uri="postgresql://localhost:5432/postgres",
            realm="acme",
            enable_signals=True,
            enable_value_learning=True,
            enable_pgm=True,
            enable_domain_transfer=True,
            use_empirical_bayes_prior=True,
            use_decision_policy=True,
        )
    )
    await rag.initialize()

    # 1. Single-target Bayes-optimal verdict (ACT / VERIFY / ABSTAIN)
    verdict = await rag.decide(
        "Dr_Smith",
        kind="entity",
        domain="medical",
        stakes="high",
    )
    print(verdict.action, verdict.expected_utility_act, verdict.net_voi, verdict.dominant_risk_factor)

    # 2. Budget-constrained active verification queue (highest net VoI first)
    queue = await rag.plan_verifications(budget=5)
    for item in queue:
        print(item.label, item.action, f"net_voi={item.net_voi:+.3f}", item.dominant_risk_factor)

    # 3. Decision-annotated retrieval & synthesis
    res = await rag.query(
        "Should we follow the new dosage protocol?",
        QueryParam(
            mode="mix",
            use_decision_policy=True,
            decision_domain="medical",
            decision_stakes="high",
        ),
    )
    print(res["answer"])
    await rag.close()

asyncio.run(main())
```

## Retrieval Prompt Annotations (`use_decision_policy=True`)

When `QueryParam(use_decision_policy=True)` is passed (or `RAGConfig(use_decision_policy=True)` is set), retrieved entities and relations carry compact decision policy tags formatted by `format_decision_tag()`:

```text
[decision: VERIFY | EU=-0.22 | VoI=+0.41 | risk=active_conflict]
```

This lets downstream LLM synthesis distinguish settled consensus (`ACT`), contested claims needing verification (`VERIFY`), and unsupported/high-stakes-unverified hypotheses (`ABSTAIN`) without guessing from raw cosine similarity.

## MCP Tools (`post-graph-rag-mcp v0.5.0`, 31 tools)

- **`evaluate_decision`**: Computes a Bayes-optimal `ACT` / `VERIFY` / `ABSTAIN` verdict (`expected_utility_act`, `evpi`, `net_voi`, `dominant_risk_factor`, `rationale`) for a stored entity, relation, or source document.
- **`plan_verifications`**: Returns up to `budget` active verification targets ranked by descending `net_voi`, either over an explicit candidate list or automatically over the most uncertain persisted PGM facts.
