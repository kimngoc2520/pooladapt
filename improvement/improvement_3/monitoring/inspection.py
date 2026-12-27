"""Bounded, text-free candidate snapshots captured during actual execution."""
from __future__ import annotations

import copy
import math
from typing import Any

FEATURES = ('bm25_rank', 'bm25_score', 'dense_rank', 'dense_score', 'rrf_rank',
            'rrf_score', 'local_rrf_margin', 'rank_displacement')


class InspectionRecorder:
    """Use the existing per-engine HMAC mapping; never persist its key or text."""

    def __init__(self, state: Any, trace: Any, namespace: str) -> None:
        self.state, self.trace, self.namespace = state, trace, namespace
        self.pools: dict[str, dict[str, Any]] = {}
        self.outcomes: dict[str, str] = {}

    def capture(self) -> None:
        """Capture initial metadata and bounded ranking snapshots, without compute."""
        event = self.trace.events[-1]
        if not event['pool_id']:
            return
        state, ref = self.state, self.trace.ref
        context = ref(event['pool_id'] + event['query_reference'] + self.namespace)
        if context not in self.pools:
            aligned = {row['doc_id']: row for row in state.features.candidates}
            candidates = []
            for row in state.pool:
                feature = aligned.get(row['id'], {})
                candidates.append({
                    'document_id': ref(row['id']), 'original_rrf_rank': row['rank'],
                    'rrf_score': row['rrf_score'],
                    **{name: row.get(name, feature.get(name)) for name in FEATURES[:4]},
                    'in_bm25': row.get('bm25_rank') is not None,
                    'in_dense': row.get('dense_rank') is not None,
                    'features': {name: feature.get(name) for name in FEATURES},
                    'selector_score': row.get('_selector_telemetry', {}).get('selector_score'),
                    'selector_identity': row.get('_selector_telemetry', {}).get('selector_identity'),
                    'anchor_similarity': row.get('_selector_telemetry', {}).get('anchor_similarity'),
                    'mandatory_anchor': row.get('_selector_telemetry', {}).get('mandatory_anchor'),
                })
            # Only the registered numerical schema can contribute values. No keys
            # from arbitrary query/pool metadata are allowed to reach persistence.
            query_features = state.features.query_pool if state.features.query_pool_schema == 'ct2.4-p2-a1-v1' else {}
            from pathlib import Path
            import json
            schema = Path(__file__).resolve().parents[2] / 'improvement_2/configs/query_level_schema.yaml'
            names = json.loads(schema.read_text(encoding='utf-8'))['feature_columns'] if query_features else []
            self.pools[context] = {
                'pool_id': event['pool_id'], 'query_reference': event['query_reference'],
                'score_context_id': context, 'retrieval_iteration': event['budget_after']['retrieval_iterations'],
                'candidate_schema_id': state.features.candidate_schema,
                'query_pool_schema_id': state.features.query_pool_schema,
                'query_pool_features': {name: query_features.get(name) if type(query_features.get(name)) in (int,float)
                                        and math.isfinite(query_features[name]) else None for name in names},
                'degraded': state.features.degraded, 'candidates': candidates, 'rounds': [],
            }
        pool = self.pools[context]
        selected = event['selected_document_ids']
        if selected and event['phase'] == 'admitted':
            pool['rounds'].append({
                'round': state.selection_rounds, 'event_sequence': event['sequence'],
                'action': event['action'], 'reason': event['reason_codes'][0],
                'selected_document_ids': selected, 'budget_before': copy.deepcopy(event['budget_before']),
                'budget_after': copy.deepcopy(event['budget_after']), 'ranking': [],
            })
        if pool['rounds'] and event['phase'] != 'admitted':
            current = pool['rounds'][-1]
            # Update the latest round through its completion/failure only. Once a
            # later retrieval begins, this context remains an immutable snapshot.
            current['budget_after'] = copy.deepcopy(event['budget_after'])
            current['ranking'] = [{
                'document_id': ref(row['id']), 'final_rank': i,
                'ce_score': state.scores.get(row['id']),
                'score_status': ('available' if row['id'] in state.scores else
                                 'unavailable' if ref(row['id']) in current['selected_document_ids'] else 'unselected'),
                'cache_status': self.outcomes.get(row['id'], 'unknown') if row['id'] in state.scores else 'not_applicable',
            } for i, row in enumerate(state.ranking, 1)]

    def finish(self, trace: dict[str, Any]) -> dict[str, Any]:
        """Return only bounded public metadata; old traces are never reconstructed."""
        return {'schema_version': 'ag4-inspection-v1', 'request_id': trace['request_id'],
                'record_kind': trace['record_kind'], 'models': trace['models'],
                'config_sha256': trace['config_sha256'], 'corpus_sha256': trace['corpus_sha256'],
                'ranking_rule_id': trace['ranking_rule_id'], 'id_encoding': 'hmac_sha256',
                'availability_reasons': [], 'pools': list(self.pools.values())}
