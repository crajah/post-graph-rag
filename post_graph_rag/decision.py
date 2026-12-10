"""Unified Bayesian Decision Layer helpers and prompt formatting for post-graph-rag.

Re-exports standalone ``post_graph.decision`` primitives and provides compact
prompt-annotation formatting for ``QueryParam(use_decision_policy=True)``.
Zero direct SQL or database driver imports live here.
"""

from __future__ import annotations

from typing import Any, Mapping, Union

from post_graph.decision import (
    DEFAULT_STAKES_LOSS_MATRICES,
    VALID_DECISION_ACTIONS,
    DecisionInput,
    DecisionVerdict,
    StakesLossMatrix,
    compute_evpi,
    evaluate_decision,
    expected_utility_act,
    plan_verifications,
    rank_by_expected_utility,
)


def format_decision_tag(
    verdict: Union[DecisionVerdict, Mapping[str, Any], None],
) -> str:
    """Format a compact LLM synthesis prompt decision annotation tag.

    Example:
    ``' [decision: VERIFY | EU=-0.22 | VoI=+0.41 | risk=active_conflict]'``
    """
    if verdict is None:
        return ""
    if isinstance(verdict, DecisionVerdict):
        action = verdict.action
        eu = verdict.expected_utility_act
        voi = verdict.net_voi
        risk = verdict.dominant_risk_factor or "none"
    elif isinstance(verdict, Mapping):
        raw_action = verdict.get("action")
        if not raw_action:
            return ""
        action = str(raw_action)
        eu = float(verdict.get("expected_utility_act", 0.0))
        voi = float(verdict.get("net_voi", 0.0))
        risk = str(verdict.get("dominant_risk_factor") or "none")
    else:
        return ""

    return f" [decision: {action} | EU={eu:+.2f} | VoI={voi:+.2f} | risk={risk}]"


__all__ = [
    "DEFAULT_STAKES_LOSS_MATRICES",
    "VALID_DECISION_ACTIONS",
    "DecisionInput",
    "DecisionVerdict",
    "StakesLossMatrix",
    "compute_evpi",
    "evaluate_decision",
    "expected_utility_act",
    "format_decision_tag",
    "plan_verifications",
    "rank_by_expected_utility",
]
