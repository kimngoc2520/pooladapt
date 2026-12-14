"""Fit exactly four frozen configurations in grouped TRAIN CV; no final refit."""
from __future__ import annotations
import importlib.metadata
import json
import time
from typing import Any
from pilot_core import *
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


def main() -> int:
    """Produce exactly one OOF prediction per candidate/model and label-free choices."""
    telemetry=Telemetry()
    check_freeze()
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError('LightGBM unavailable; no substitution or installation is automatic') from exc
    require(lgb.__version__==CONFIG['lightgbm_version'],'LightGBM version differs from freeze')
    directory=OUT/'2c_3'
    require(not (directory/'oof_predictions.csv').exists(),'OOF output already exists; refusing an unregistered repeat fit')
    X,metadata,pools,feature_ms,audit=load_features()
    write_json(directory/'feature_schema_leakage_audit.json',audit)
    # The complete predictor audit is persisted before training targets are opened.
    y=load_targets(metadata)
    require(np.count_nonzero(y>1e-12)==965 and np.count_nonzero(y<-1e-12)==576 and np.count_nonzero(abs(y)<=1e-12)==50219,'Signed-target scope changed')
    qorder=train_ids(); folds=group_folds(qorder)
    write_csv(directory/'fold_assignments.csv',[dict(query_id=q,fold=folds[q],eligible_candidates=80) for q in qorder])
    row_queries=np.asarray([r['query_id'] for r in metadata]); row_folds=np.asarray([folds[q] for q in row_queries])
    predictions={m:np.full(len(y),np.nan) for m in SCHEMAS}
    seen={m:np.zeros(len(y),dtype=int) for m in SCHEMAS}
    selections=[]; timings=[]; training=[]; preprocess_audit=[]
    with threadpool_limits(limits=2):
        for model_name,schema in SCHEMAS.items():
            columns=[FULL.index(f) for f in schema]
            raw=X[:,columns]
            for fold in range(CONFIG['folds']):
                train=row_folds!=fold; held=row_folds==fold
                train_queries=set(row_queries[train]); held_queries=set(row_queries[held])
                require(not(train_queries&held_queries) and train_queries|held_queries==set(qorder),'Query leakage across folds')
                pre=FoldPreprocessor(scale=model_name=='M1',indicators=model_name!='M0')
                start=time.perf_counter()
                pre.fit(raw[train])
                transformed=pre.transform(raw[train])
                model=Ridge(**CONFIG['ridge']) if model_name=='M1' else lgb.LGBMRegressor(**CONFIG['lightgbm'])
                model.fit(transformed,y[train])
                fit_seconds=time.perf_counter()-start
                predict=model.predict if model_name=='M1' else lambda values:model.booster_.predict(values,num_threads=2)
                # Warm only on a training-fold query, never on a held-out query.
                warm=np.flatnonzero(train)[:80]
                predict(pre.transform(raw[warm]))
                destination=directory/'fold_models'; destination.mkdir(exist_ok=True)
                state=dict(model=model_name,fold=fold,raw_schema=schema,preprocessor=pre.state(),
                    train_query_count=len(train_queries),heldout_query_count=len(held_queries))
                if model_name=='M1': state['ridge']={'coef':model.coef_.tolist(),'intercept':float(model.intercept_)}
                else: model.booster_.save_model(str(destination/f'{model_name}_fold{fold}.txt'))
                write_json(destination/f'{model_name}_fold{fold}.json',state)
                training.append(dict(model=model_name,fold=fold,train_queries=len(train_queries),heldout_queries=len(held_queries),
                    train_candidates=int(train.sum()),heldout_candidates=int(held.sum()),fit_preprocess_seconds=fit_seconds,
                    raw_features=len(schema),transformed_features=transformed.shape[1]))
                preprocess_audit.append(dict(model=model_name,fold=fold,query_overlap=0,fit_candidates=int(train.sum()),
                    target_weighting='none',early_stopping=False,preprocessor_fit_on='training-fold candidates only'))
                for q in sorted(held_queries,key=int):
                    indices=np.flatnonzero(row_queries==q)
                    candidate_ids=[metadata[i]['candidate_id'] for i in indices]
                    ranks=[metadata[i]['original_rrf_rank'] for i in indices]
                    start=time.perf_counter()
                    pred=np.asarray(predict(pre.transform(raw[indices])),dtype=float)
                    choice=choose_candidate(candidate_ids,ranks,pred)
                    elapsed=(time.perf_counter()-start)*1000
                    require(len(pred)==80 and np.isfinite(pred).all(),'Invalid held-out predictions')
                    predictions[model_name][indices]=pred; seen[model_name][indices]+=1
                    selections.append(dict(model=model_name,query_id=q,fold=fold,
                        selected_candidate_id=choice or '',maximum_predicted_utility=float(pred.max()),
                        swapped=choice is not None,logical_ce_pairs=20))
                    timings.append(dict(model=model_name,query_id=q,fold=fold,selector_transform_predict_decide_ms=elapsed,
                        query_feature_construction_ms=feature_ms[q],combined_selector_ms=elapsed+feature_ms[q]))
                print(f'{model_name} fold {fold}: fit {fit_seconds:.3f}s, held-out queries={len(held_queries)}',flush=True)
    for name in SCHEMAS:
        require(np.all(seen[name]==1) and np.isfinite(predictions[name]).all(),'OOF count/finite failure: '+name)
    output=[]
    for i,meta in enumerate(metadata):
        output.append(dict(**meta,fold=folds[meta['query_id']],utility_target=float(y[i]),
            **{name+'_prediction':float(predictions[name][i]) for name in SCHEMAS}))
    write_csv(directory/'oof_predictions.csv',output)
    write_csv(directory/'selection_decisions.csv',selections)
    write_csv(directory/'selector_timings.csv',timings)
    write_csv(directory/'training_runtime.csv',training)
    write_csv(directory/'query_feature_runtime.csv',[dict(query_id=q,feature_construction_ms=feature_ms[q]) for q in qorder])
    write_json(directory/'fold_leakage_audit.json',{'status':'PASSED','folds':5,'configurations':4,
        'eligible_candidates':51760,'oof_predictions_per_candidate_per_model':1,'heldout_query_overlap':0,
        'all_signed_targets_retained':True,'predictor_whitelist':SCHEMAS,'preprocessors':preprocess_audit,
        'policy_inputs':['original candidate IDs for alignment','original RRF ranks','predicted utilities'],
        'CE_or_true_utility_used_in_selection':False,'validation_outcomes_accessed':False,'full_train_refit':False})
    versions={name:importlib.metadata.version(name) for name in ('numpy','scipy','scikit-learn','lightgbm','matplotlib')}
    write_json(directory/'environment.json',{'python':sys.version,'executable':sys.executable,'versions':versions,
        'lightgbm_source':lgb.__file__,'numpy_source':np.__file__,'isolated_install_approved':True,
        'reused_shared_site_packages_read_only':str(SHARED_LIBS),'LightGBM_CPU_threads':2,
        'model_settings':CONFIG['lightgbm'],'lightgbm_binary':fingerprint(DEPS/'lightgbm/bin/lib_lightgbm.dll')})
    source_manifest('2c_3',telemetry.finish(),[FEATURE_PATH,POOL_PATH,IDS_PATH,LABEL_PATH,OUT/'2c_3/pilot_protocol_freeze.json'])
    print('TRAIN grouped OOF complete: 51,760 rows x 4 model predictions; no VALIDATION evaluation',flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
