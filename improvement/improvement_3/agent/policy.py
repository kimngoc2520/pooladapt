"""Deterministic configuration-driven policy; no learned routing or tuning."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .actions import Action
from .budget import BudgetManager
from .state import AgentState, EngineConfig


class ApprovedReformulations:
    """Finite owner-approved query map; no external rewrite provider is invoked."""
    def __init__(self, mapping: Mapping[str, str]) -> None:
        self.mapping = dict(mapping)

    def next_query(self, state: AgentState) -> str | None:
        return self.mapping.get(state.context.active_query)


@dataclass(frozen=True)
class ActionProposal:
    action: Action
    reason: str
    query: str | None = None


class DeterministicPolicy:
    """S0/S1 are static; S3 optionally uses one or more capped distinct plans."""
    def __init__(self, config: EngineConfig, reformulations: ApprovedReformulations | None = None) -> None:
        self.config, self.reformulations = config, reformulations

    def decide(self, state: AgentState, strategy: str, allowance: BudgetManager) -> ActionProposal:
        if not state.pool:
            return ActionProposal(Action.ABSTAIN, 'SHORT_POOL')
        if len(state.features.candidates) != len(state.pool):
            return ActionProposal(Action.ABSTAIN, 'INVALID_SELECTION')
        if self.config.skip_enabled and strategy in ('S3', 'S4') and not state.reranked and not state.skipped and state.evidence.status == 'SUFFICIENT':
            return ActionProposal(Action.SKIP_RERANK, 'SKIP_SUPPORTED')
        if not state.reranked and not state.skipped:
            if allowance.logical >= self.config.logical_ce_pairs:
                return ActionProposal(Action.ABSTAIN, 'LOGICAL_BUDGET_EXHAUSTED')
            if strategy == 'S1':
                return ActionProposal(Action.FULL_RERANK, 'FULL_SELECTED')
            if strategy in ('S2', 'S4'):
                return ActionProposal(Action.SELECTIVE_RERANK, 'LEARNED_SELECTED')
            return ActionProposal(Action.PREFIX_RERANK, 'PREFIX_SELECTED')
        if state.evidence.status == 'SUFFICIENT':
            return ActionProposal(Action.GENERATE_ANSWER, 'EVIDENCE_SUFFICIENT')
        if self.config.incremental_enabled and strategy in ('S3', 'S4'):
            remaining = len(state.pool) - len(state.scores)
            if remaining:
                if state.selection_rounds >= self.config.selection_rounds:
                    return ActionProposal(Action.ABSTAIN, 'SELECTION_ROUND_LIMIT')
                available = self.config.logical_ce_pairs - allowance.logical
                if available <= 0:
                    return ActionProposal(Action.ABSTAIN, 'LOGICAL_BUDGET_EXHAUSTED')
                if self.config.full_fallback_enabled and len(state.pool) == 100 and available >= remaining:
                    return ActionProposal(Action.FULL_RERANK, 'FULL_FALLBACK')
                if min(remaining, available) >= 10:
                    action = Action.SELECTIVE_RERANK if strategy == 'S4' else Action.PREFIX_RERANK
                    return ActionProposal(action, 'MORE_CANDIDATES')
                return ActionProposal(Action.ABSTAIN, 'NO_ADMISSIBLE_K')
            if not (self.config.retry_enabled and self.reformulations is not None):
                return ActionProposal(Action.ABSTAIN, 'POOL_EXHAUSTED')
        if strategy in ('S3', 'S4') and self.config.retry_enabled and self.reformulations is not None:
            if allowance.iterations >= self.config.retrieval_iterations:
                return ActionProposal(Action.ABSTAIN, 'ITERATION_LIMIT')
            query = self.reformulations.next_query(state)
            if query:
                return ActionProposal(Action.RETRIEVE_AGAIN, 'RETRIEVAL_REWRITE', query)
        return ActionProposal(Action.ABSTAIN, 'ABSTAIN_NO_SUPPORT')
