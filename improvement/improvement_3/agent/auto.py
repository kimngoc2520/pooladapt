"""Experimental AUTO retrieval stopping; stability never establishes evidence."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .actions import Action
from .policy import ActionProposal
from .state import digest

POLICY_PATH = Path(__file__).resolve().parents[1]/'configs/ag5_4b_auto_policy.json'
VERSION = 'auto-top20-jaccard-stability-v1'


def jaccard_from_overlap(value: Any) -> float | None:
    """Frozen top20_overlap is I/20, NOT Jaccard: convert losslessly to I/(40-I)."""
    if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    if abs(value*20-round(value*20)) > 1e-8:
        return None
    return float(value/(2-value))


def load_policy() -> dict[str, Any]:
    """Load a frozen TRAIN-only threshold; absence fails closed for AUTO."""
    data=json.loads(POLICY_PATH.read_text(encoding='utf-8'))
    if (data.get('version') != VERSION or data.get('feature_schema')!='ct2.4-p2-a1-v1'
        or data.get('source_split')!='TRAIN' or data.get('dataset')!='scifact'
        or data.get('method')!='median_of_train_jaccard'
        or data.get('source_feature')!='top20_overlap' or data.get('initial_k')!=10 or data.get('expansion_k')!=10
        or data.get('high_stable_transitions')!=1 or data.get('low_stable_transitions')!=2
        or data.get('stability_only_transitions')!=1 or data.get('high_rule')!='>= threshold'
        or type(data.get('threshold')) not in (float,int) or not math.isfinite(data['threshold'])
        or not 0<=data['threshold']<=1 or data.get('train_count',0)<=0
        or not data.get('provenance')):
        raise ValueError('AUTO_THRESHOLD_UNAVAILABLE')
    return data


@dataclass
class AutoStoppingPolicy:
    """Observe complete rounds, choose a bounded action and retain explanations."""
    artifact: dict[str, Any]
    stability_only: bool = False
    previous: tuple[str,...] | None = None
    observed_round: int = 0
    stable_count: int = 0

    @property
    def identity(self) -> str:
        return digest(self.artifact)

    def decide(self, state: Any, budget: Any, reranker: Any) -> tuple[ActionProposal,dict[str,Any]]:
        """Use existing pool features, no labels, qrels or predicted correctness."""
        raw=state.features.query_pool.get('top20_overlap')
        overlap=jaccard_from_overlap(raw) if state.features.query_pool_schema=='ct2.4-p2-a1-v1' and not state.features.degraded else None
        required=1 if self.stability_only else (None if overlap is None else 1 if overlap>=self.artifact['threshold'] else 2)
        reasons=['AUTO_STABILITY_ONLY' if self.stability_only else 'AUTO_FEATURE_UNAVAILABLE' if overlap is None else
                 'AUTO_HIGH_OVERLAP' if required==1 else 'AUTO_LOW_OVERLAP']
        if state.selection_rounds>self.observed_round:
            # Called only after adapter success and full round publication.
            if len(state.scores)!=state.selection_rounds*10 or len(state.ranking)<10:
                raise ValueError('AUTO_INCOMPLETE_ROUND')
            current=tuple(row['id'] for row in state.ranking[:10])
            if not all(doc in state.scores for doc in current):raise ValueError('AUTO_INVALID_TOP10')
            if self.previous is not None:
                self.stable_count=self.stable_count+1 if current==self.previous else 0
                reasons.append('AUTO_STABLE_TRANSITION' if current==self.previous else 'AUTO_RANKING_CHANGED')
            self.previous=current;self.observed_round=state.selection_rounds
        eligible=[row for row in state.pool if row['id'] not in state.scores]
        # Adapter ordering changes selection only; frozen stopping rules remain.
        if getattr(state, 'selection_order', ()):
            positions = {doc: i for i, doc in enumerate(state.selection_order)}
            eligible.sort(key=lambda row: positions[row['id']])
        missing=reranker.required_attempts(state.context,eligible[:10],timeout=budget.remaining_seconds()) if len(eligible)>=10 else None
        final_reason=None
        if state.reranked and required is not None and self.stable_count>=required:
            final_reason='AUTO_STABLE_RANKING'
        elif budget.logical+10>budget.config.logical_ce_pairs:final_reason='LOGICAL_BUDGET_EXHAUSTED'
        elif len(eligible)<10:final_reason='POOL_EXHAUSTED' if state.reranked else 'SHORT_POOL'
        elif state.selection_rounds>=budget.config.selection_rounds:final_reason='SELECTION_ROUND_LIMIT'
        elif budget.actions+1>=budget.config.policy_actions:final_reason='ACTION_LIMIT'
        elif missing is not None and budget.attempts+missing>budget.config.ce_attempt_pairs:final_reason='CE_BUDGET_EXHAUSTED'
        if state.evidence.status in ('UNKNOWN','INSUFFICIENT','CONFLICTING'):
            reasons.append(state.evidence.reason)
        if final_reason:
            reasons.append(final_reason)
            proposal=ActionProposal(Action.GENERATE_ANSWER if state.evidence.status=='SUFFICIENT' and state.reranked else Action.ABSTAIN,
                'EVIDENCE_SUFFICIENT' if state.evidence.status=='SUFFICIENT' and state.reranked else final_reason)
        else:
            reasons.append('AUTO_INITIAL_RERANK' if not state.reranked else 'AUTO_EXPAND')
            proposal=ActionProposal(Action.PREFIX_RERANK,reasons[-1])
        return proposal,{'policy_version':VERSION,'policy_sha256':self.identity,
            'mode':'AUTO_STABILITY' if self.stability_only else 'AUTO',
            'feature_schema':state.features.query_pool_schema,'source_top20_overlap':raw if type(raw) in (int,float) and math.isfinite(raw) else None,
            'top20_jaccard':overlap,'threshold':self.artifact['threshold'],
            'required_stable_transitions':required,'observed_stable_transitions':self.stable_count,
            'completed_rounds':state.selection_rounds,'reranking_depth':len(state.scores),
            'top10_ids':[row['id'] for row in state.ranking[:10]],
            'reason_codes':reasons,'action':proposal.action.value,'stop_reason':final_reason,
            'logical_action_cost':10 if final_reason is None else 0,
            'expected_new_attempts':missing if final_reason is None else 0,
            'budget_before':budget.snapshot()}
