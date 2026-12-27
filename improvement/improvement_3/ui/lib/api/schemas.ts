import { z } from 'zod';
const finite = z.number().finite();
const count = z.number().int().nonnegative();
export const strategyId = z.enum(['S0','S1','S2','S3','S4','AUTO','AUTO_STABILITY','ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC']);
const kind = z.enum(['measured','mock','illustrative']);
const status = z.enum(['evidence_only','answered','abstained','failed','timed_out']);
const nullable = finite.nullable();
const counters = z.object({logical_spent:count,unique_pairs:count,ce_attempts_dispatched:count,
  successful_pairs:count,uncertain_pairs:count,cache_hits:count,selection_rounds:count,retrieval_iterations:count,llm_calls:count});
export const budget = z.object({logical_limit:count,logical_spent:count,logical_remaining:count,
  ce_attempt_limit:count,ce_attempts_dispatched:count,ce_attempts_remaining:count,unique_pairs:count,
  successful_pairs:count,uncertain_pairs:count,retrieval_iterations:count,policy_actions:count,
  remaining_duration_ms:finite}).passthrough();
const timings = z.object({retrieval:nullable,selector:nullable,reranker:nullable,generation:nullable,end_to_end:nullable,initialization:nullable.optional(),query_embedding:nullable.optional(),bm25:nullable.optional(),dense:nullable.optional(),fusion:nullable.optional(),policy:nullable.optional(),evidence:nullable.optional()});
const metric = z.object({value:nullable,status:z.string(),unit:z.string(),source:z.string()});
const generationAccounting=z.object({input_tokens:count.nullable(),output_tokens:count.nullable(),
  total_tokens:count.nullable(),thinking_tokens:count.nullable().optional(),answer_output_tokens:count.nullable().optional(),
  monetary_cost:z.string().regex(/^\d+(\.\d+)?$/).nullable(),cost_status:z.string(),
  provider:z.string().nullable().optional(),citation_status:z.string().optional(),model_version:z.string().nullable().optional(),pricing:z.object({currency:z.string()}).nullable(),
  latency_ms:nullable.optional(),evidence_policy:z.string().nullable().optional(),evidence_verdict:z.string().nullable().optional(),generation_eligible:z.boolean().nullable().optional(),
  lexical_coverage:nullable.optional(),supporting_documents:count.nullable().optional(),max_ce_logit:nullable.optional(),max_dense_cosine:nullable.optional(),
  evidence_reason:z.string().nullable().optional(),answer_support_status:z.string().optional(),answer_form:z.enum(['generated','extractive']).optional(),claim_count:count.nullable().optional(),synthetic:z.boolean()}).optional();
const models = z.record(z.string(),z.object({model_id:z.string(),revision:z.string().nullable(),
  weights_sha256:z.string().nullable(),identity_status:z.string(),feature_schema_id:z.string().nullable()}).nullable());
export const autoDecision=z.object({policy_version:z.string(),policy_sha256:z.string(),mode:z.enum(['AUTO','AUTO_STABILITY','PREFIX_AGENTIC','POOLADAPT_AGENTIC']),
  feature_schema:z.string().nullable(),source_top20_overlap:nullable,top20_jaccard:nullable,threshold:finite,
  required_stable_transitions:count.nullable(),observed_stable_transitions:count,completed_rounds:count,reranking_depth:count,
  top10_ids:z.array(z.string()),reason_codes:z.array(z.string()),action:z.string(),stop_reason:z.string().nullable(),
  logical_action_cost:count,expected_new_attempts:count.nullable(),budget_before:budget});
export const queryRequest = z.object({query:z.string().min(1).max(4096).refine(x=>x.trim().length>0),
  corpus_id:z.string().min(1).max(64).regex(/^[A-Za-z0-9_-]+$/),strategy_id:strategyId,
  fixed_k:z.union([z.literal(10),z.literal(20),z.literal(50)]).optional(),
  limits:z.object({logical_ce_pairs:count.max(1000),ce_attempt_pairs:count.max(1000),retrieval_iterations:count.min(1).max(10),
    selection_rounds:count.min(1).max(20),duration_ms:count.min(1).max(120000)}).strict(),
  client_request_id:z.string().regex(/^[a-f0-9]{32}$/).optional(),
  generation_mode:z.enum(['evidence_only','answer']),allow_fallback:z.boolean()}).strict().refine(x=>x.fixed_k===undefined||x.strategy_id==='S0'||x.strategy_id==='ANCHOR',{message:'fixed_k requires a fixed selector'});
export const execution = z.object({candidate_previews:z.array(z.object({document_id:z.string(),source_id:z.string(),title:z.string(),text:z.string()})).default([]),request_id:z.string().regex(/^[a-f0-9]{32}$/),trace_id:z.string().nullable(),status,
  answer:z.string().nullable(),citations:z.array(z.string()),
  evidence:z.array(z.object({id:z.string(),title:z.string().optional(),text:z.string().optional(),reranker_score:finite.optional()}).passthrough()),
  candidates:z.array(z.object({id:z.string(),rank:count.min(1),rrf_score:finite,reranker_score:finite.optional()})),
  selection_rounds:z.array(z.object({round:count,action:z.string(),reason:z.string(),document_ids:z.array(z.string())})),
  requested_strategy_id:strategyId,effective_strategy_id:strategyId.nullable(),actions:z.array(z.object({action:z.string().nullable(),reason_codes:z.array(z.string())})),
  auto_decisions:z.array(autoDecision).default([]),
  compute_accounting:z.object({status:z.string(),estimated_usd:nullable,actual_billed_usd:z.null(),
    rate_version:z.string().optional(),scope:z.string().optional(),hardware:z.string().optional(),duration_ms:finite.optional(),
    components_usd:z.record(z.string(),finite).optional()}).optional(),
  usage:budget.extend({cache_hits:count,selection_rounds:count,input_tokens:count.nullable(),output_tokens:count.nullable(),monetary_cost:z.null()}),
  latency_ms:timings,evidence_assessment:z.object({status:z.string(),reason:z.string(),assessor_version:z.string().nullable(),document_ids:z.array(z.string()),signals:z.record(z.string(),z.union([finite,z.string(),z.boolean(),z.null()])).default({})}),
  termination_reason:z.string(),fallback_used:z.boolean(),generation:z.object({status:z.string(),provider:z.string().nullable(),model_id:z.string().nullable(),
    input_tokens:count.nullable(),output_tokens:count.nullable(),error_code:z.string().nullable(),citation_validation:z.string().optional(),citation_spans:z.array(z.object({document_id:z.string(),quote:z.string(),start:count,end:count}).passthrough()).default([]),accounting:generationAccounting}),models,config_sha256:z.string(),record_kind:kind});
export const health = z.object({execution_environment:z.string().optional(),snapshot_only:z.boolean().optional(),cloud_initialization_authorized:z.boolean().optional(),liveness:z.boolean(),readiness:z.boolean(),registered_corpora:z.array(z.string()),reason_codes:z.array(z.string()),
  resource_readiness:z.record(z.string(),z.object({registered:z.boolean(),initialized:z.boolean(),operational:z.boolean(),state:z.string(),reason_codes:z.array(z.string())})).optional(),
  worker_status:z.string(),dependency_status:z.string(),resource_identity_status:z.string(),
  corpus_capabilities:z.record(z.string(),z.object({generation_ready:z.boolean(),retry_ready:z.boolean(),record_kind:kind.optional(),anchor_ready:z.boolean().optional(),reason_codes:z.array(z.string())})).optional()});
const strategyMetadata={display_name:z.string().optional(),strategy_id:z.string().optional(),selection_mechanism:z.string().optional(),
  budget_mechanism:z.string().optional(),supported_budgets:z.array(count).optional(),supported_datasets:z.array(z.string()).optional(),
  required_resources:z.array(z.string()).optional(),available:z.boolean().optional(),live_executable:z.boolean().optional(),
  offline_results_available:z.boolean().optional(),experimental_status:z.string().optional(),unavailable_reason:z.string().nullable().optional(),
  availability:z.object({live:z.boolean(),offline_benchmark:z.boolean(),fixture_adapter:z.boolean()}).optional()};
export const strategies = z.object({schema_version:z.literal('ag3-strategies-v1'),server_limits:z.object({fixed_k:count,logical_ce_pairs:count,
  ce_attempt_pairs:count,retrieval_iterations:count,selection_rounds:count,duration_ms:count,policy_actions:count,full_fallback_enabled:z.boolean(),external_generation_authorized:z.boolean()}),
  surfaces:z.object({playground:z.array(z.string()),research_dashboard:z.array(z.string())}).optional(),
  research_baselines:z.array(z.object({...strategyMetadata,id:z.string(),available:z.boolean(),experimental:z.boolean(),research_only:z.boolean(),historical:z.boolean(),unavailable:z.boolean(),unavailable_reason:z.string().nullable()})).default([]),
  entries:z.array(z.object({...strategyMetadata,id:strategyId,active:z.boolean(),budget_mode:z.string(),selector_id:z.string(),experimental:z.boolean(),unavailable_reasons:z.array(z.string()),conditions:z.array(z.string())}))});

const event = z.object({event_id:z.string(),sequence:count,elapsed_ms:finite,phase:z.enum(['admitted','dispatched','completed','failed','internal','terminal']),
  state_before:z.string(),state_after:z.string(),action:z.string().nullable(),reason_codes:z.array(z.string()),pool_id:z.string().nullable(),
  pool_document_ids:z.array(z.string()),query_reference:z.string(),selected_document_ids:z.array(z.string()),requested_k:count.nullable(),
  budget_before:budget,budget_after:budget,stage_latency:metric,
  evidence:z.object({status:z.string(),assessor_version:z.string().nullable(),reason_codes:z.array(z.string()),document_ids:z.array(z.string()),indicator_provenance:z.string()}),
  error:z.object({safe_code:z.string(),stage:z.string(),retryable:z.boolean()}).nullable()});
const service = z.object({record_kind:kind,status,strategy:strategyId,retry:z.boolean(),fallback:z.boolean(),usage:counters,latency_ms:timings,
  budget_utilization:nullable,input_tokens:count.nullable(),output_tokens:count.nullable(),generation_status:z.string()});
export const trace = z.object({schema_version:z.literal('ag3-service-v1'),engine_trace:z.object({schema_version:z.enum(['ag1-trace-v1','ag3-trace-v1','ag5.4b-trace-v1']),
  request_id:z.string(),record_kind:kind,id_encoding:z.string(),source_commit:z.string(),config_sha256:z.string(),corpus_sha256:z.string(),
  requested_strategy_id:strategyId,effective_strategy_id:strategyId.nullable(),models,state:z.string(),outcome:z.string(),termination_reason:z.string().nullable(),
  events:z.array(event),final_budget:budget,metrics:z.record(z.string(),metric),trace_complete:z.boolean(),auto_decisions:z.array(autoDecision).default([])}),service:service.nullable(),generation_accounting:generationAccounting.nullable()});
export const ranking = z.object({document_id:z.string(),final_rank:count.min(1),ce_score:nullable,
  score_status:z.enum(['available','unavailable','unselected']),cache_status:z.enum(['hit','miss','unknown','not_applicable'])});
export const candidate = z.object({document_id:z.string(),original_rrf_rank:count.min(1),rrf_score:finite,bm25_rank:count.nullable(),dense_rank:count.nullable(),
  bm25_score:nullable,dense_score:nullable,in_bm25:z.boolean().nullable(),in_dense:z.boolean().nullable(),features:z.record(z.string(),nullable),selector_score:nullable,selector_identity:z.string().nullable(),anchor_similarity:nullable.optional(),mandatory_anchor:z.boolean().nullable().optional()});
export const inspection = z.object({schema_version:z.literal('ag4-inspection-v1'),request_id:z.string(),availability_reasons:z.array(z.string()),
  pools:z.array(z.object({pool_id:z.string(),query_reference:z.string(),score_context_id:z.string(),retrieval_iteration:count,
    candidate_schema_id:z.string(),query_pool_schema_id:z.string().nullable(),query_pool_features:z.record(z.string(),nullable),degraded:z.boolean(),
    candidates:z.array(candidate).max(100),rounds:z.array(z.object({round:count,event_sequence:count,action:z.string(),reason:z.string(),
      selected_document_ids:z.array(z.string()),budget_before:budget,budget_after:budget,ranking:z.array(ranking)})).max(20)})).max(10),
  models:models.optional(),config_sha256:z.string().optional()});
const rate = z.object({numerator:count,denominator:count,value:nullable});
const quantiles=z.object({n:count,missing:count,p50:nullable,p95:nullable,mean:nullable.optional()});
const baseMetrics = z.object({population:z.object({n:count,record_kind:kind,strategy_id:strategyId.nullable(),window:z.string()}),
  strategy_distribution:z.record(z.string(),count),status_counts:z.record(z.string(),count),usage_totals:counters,
  latency_ms:z.record(z.string(),quantiles),rates:z.object({retry:rate,fallback:rate,error:rate,abstention:rate}),
  budget_utilization:z.object({n:count,mean:nullable}),retrieval_quality:z.object({status:z.literal('unavailable'),reason:z.string()}),
  monetary_cost:z.null(),latency_scope:z.string()});
export const metrics=baseMetrics.extend({admission_and_validation_rejections:z.record(z.string(),count),extensions:z.object({
  schema_version:z.literal('ag4-metrics-v1'),action_counts:z.record(z.string(),count),action_definition:z.string(),action_denominator:count,
  metadata_n:count,missing_metadata:count,budget_violations:z.object({n:count,count:count.nullable(),missing:count}),
  regime_definition:z.string(),execution_regime:z.string(),regimes:z.array(baseMetrics.extend({regime:z.string()})),
  time_buckets:z.array(z.object({start_utc:z.string(),n:count,status_counts:z.record(z.string(),count),retry_count:count}))}).optional()});
export const requestSummary=z.object({request_id:z.string(),trace_id:z.string(),created_at:z.string().nullable(),requested_strategy_id:strategyId,
  auto_policy_sha256:z.string().optional(),auto_policy_version:z.string().optional(),
  effective_strategy_id:strategyId.nullable(),status,logical_limit:count.nullable(),ce_attempt_limit:count.nullable(),logical_spent:count,
  ce_attempts_dispatched:count,cache_hits:count,latency_ms:nullable,termination_reason:z.string().nullable(),record_kind:kind});
export const history=z.object({schema_version:z.literal('ag4-requests-v1'),items:z.array(requestSummary),next_cursor:z.string().nullable(),coverage:z.string()});
export const benchmark=z.object({id:z.string(),dataset:z.string(),split:z.string(),sample_count:count.min(1),method:z.string(),display_name:z.string().optional(),strategy_id:z.string().optional(),budget:count,
  comparison_cohort_id:z.string(),hardware:z.string(),execution_regime:z.string(),cost_unit:z.string(),cost_definition:z.string(),
  models,quality:z.record(z.string(),nullable),cost:z.record(z.string(),nullable),budget_utilization:nullable,
  provenance:z.object({artifact_id:z.string(),sha256:z.string(),source_commit:z.string(),approval_status:z.enum(['approved','exploratory_authorized'])}),
  frontier:z.record(z.string(),z.boolean())});
export const statistic=z.object({protocol:z.string(),dataset:z.string(),split:z.string(),family:z.string(),method:z.string(),baseline:z.string(),metric:z.string(),n:count,
  difference:finite,ci95_low:finite,ci95_high:finite,holm_p:finite.min(0).max(1),family_size:count,artifact_id:z.string(),sha256:z.string()});
const timingSummary=z.object({n:count,mean:finite,p50:finite,p90:finite,p95:finite,p99:nullable,std:nullable});
const calibration=z.object({status:z.enum(['Pending Calibration','Calibrated — Experimental','Pilot Validated','Insufficient Validation','Incompatible Runtime']),
 datasets:z.record(z.string(),z.object({identity:z.record(z.string(),z.string()),status:z.string(),reason:z.string(),
  points:z.record(z.string(),z.object({calibration:timingSummary.nullable(),physical_predict:timingSummary.nullable(),held_out:timingSummary.nullable()})),
    scenarios:z.record(z.string(),z.object({feasibility_ceiling_k:count,held_out_n:count,attainment:nullable,prediction_mae_ms:nullable,decision_reason:z.string(),selected_k_distribution:z.record(z.string(),count).optional(),fallback_rate:nullable.optional()}))})),
 runtime_compatibility:z.string().optional(),current_source_revision:z.string().nullable().optional(),slo_scope:z.string().optional(),reserve_ms:finite.optional(),primary_slo_ms:finite.optional()});
export const experiments=z.object({schema_version:z.literal('ag4-experiments-v1'),items:z.array(benchmark),statistics:z.array(statistic).default([]),sage_calibration:calibration.optional(),availability_reasons:z.array(z.string())});
export type Execution=z.infer<typeof execution>;
export type Inspection=z.infer<typeof inspection>;
export type Trace=z.infer<typeof trace>;
export type Metrics=z.infer<typeof metrics>;
export type Candidate=z.infer<typeof candidate>;
export type Ranking=z.infer<typeof ranking>;
export type Benchmark=z.infer<typeof benchmark>;
