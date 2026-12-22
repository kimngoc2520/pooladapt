"""Offline synthetic and actual-cache checks for completed F5; no model calls."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from improvement.pooladapt_router.fiqa import f5 as c, f5_analysis as a, f5_complete as f
from improvement.pooladapt_router.fiqa.common import csv_rows, read, sha


def saved() -> dict:
    with np.load(f.FINAL/'per_query_results.npz',allow_pickle=False) as z:return {key:z[key] for key in z.files}


def test_frozen_protocol_and_completed_cohorts() -> None:
    m=c.check_freeze();data=saved()
    assert m['protocol']['primary'][0]=='C1 fiqa anchor_10-prefix_10'
    assert m['protocol']['primary'][2]=='C3 scifact anchor_10-prefix_10'
    for dataset,n in [('scifact',162),('fiqa',500)]:
        ids=data[dataset+'__query_ids'].tolist()
        assert ids==m['protocol']['cohorts'][dataset] and len(set(ids))==n
        assert data[dataset+'__metrics'].shape==(n,35,3)


def test_bootstrap_and_randomization_against_independent_reference() -> None:
    differences=np.array([.2,-.1,0.,.1]);r=a.paired(differences)
    rng=np.random.default_rng(5401);ix=rng.integers(0,4,size=(10000,4));means=differences[ix].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975]);rng=np.random.default_rng(5401)
    null=(rng.choice([-1.,1.],size=(10000,4))*differences).mean(axis=1)
    p=(np.sum(abs(null)>=abs(differences.mean())-1e-15)+1)/10001
    assert [r['ci95_low'],r['ci95_high']]==pytest.approx([lo,hi],abs=1e-14)
    assert r['raw_p']==p and r['wins']==2 and r['losses']==1 and r['ties']==1
    assert f.holm([.01,.04,.03,.002])==pytest.approx([.03,.06,.06,.008])


def test_complete_holm_family_uses_real_both_dataset_pvalues(monkeypatch: pytest.MonkeyPatch) -> None:
    names=['skip','full_100']+[f'{policy}_{k}' for policy in ('prefix','anchor','coverage','pace','random',*c.ABLATIONS) for k in (10,20,50)]
    values=np.full((8,len(names),3),.2)
    for k in (10,20,50):values[:,names.index(f'anchor_{k}'),0]+=.01
    def paired(x):
        return dict(difference=float(x.mean()),paired_sd=float(x.std(ddof=1)),ci95_low=float(x.mean()-.002),ci95_high=float(x.mean()+.002),raw_p=.01,wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()))
    monkeypatch.setattr(a,'paired',paired)
    data={dataset:dict(methods=np.array(names),metrics=values) for dataset in ('scifact','fiqa')}
    rows=f.statistics(data);primary=[r for r in rows if r['family']=='primary']
    assert {r['comparison'] for r in primary}=={'C1','C2','C3','C4'}
    assert all(r['holm_p']==pytest.approx(.04) and r['family_status']=='COMPLETE_BOTH_DATASETS' for r in primary)
    assert all(r['positive_evidence_at_practical_reference'] for r in primary)
    assert sum(r['family']=='ablation' for r in rows)==36


def test_observed_pareto_never_assumes_full_is_oracle() -> None:
    data=dict(query_ids=np.array(['a','b']),methods=np.array(['skip','prefix_10','anchor_10','full_100']),
        metrics=np.tile(np.array([.2,.5,.6,.55])[None,:,None],(2,1,3)),selection_diagnostics=np.zeros((2,4,6)),pool_recall_at_100=np.ones(2))
    rows={r['method']:r for r in f.summarize('fiqa',data)}
    assert rows['skip']['pareto_efficient'] and rows['anchor_10']['pareto_efficient']
    assert not rows['prefix_10']['pareto_efficient'] and not rows['full_100']['pareto_efficient']
    assert rows['anchor_10']['ce_pair_reduction']==.9


def test_fiqa_all_metric_rankings_reconstruct_from_original_cache() -> None:
    data=saved();ids=data['fiqa__query_ids'].tolist();names=data['fiqa__methods'].tolist()
    cache={r['query_id']:r for r in f.records(c.OUT/'kaggle_output/f5_dev_output.zip')};qrels=a.judgments('fiqa',ids)
    for i,q in enumerate(ids):
        docs=[x['id'] for x in cache[q]['pool']];scores=dict(zip(docs,cache[q]['scores']))
        assert data['fiqa__pool_doc_ids'][i].tolist()==docs
        for j,name in enumerate(names):
            outcomes=[]
            for indices in data['fiqa__selected_rrf_indices'][i,j]:
                selected=[docs[x] for x in indices if x>=0]
                if not selected:continue
                assert len(selected)==len(set(selected))
                if name not in ('skip','full_100'):assert len(selected)==int(name.rsplit('_',1)[1])
                ranked=docs if name=='skip' else c.reconstruct(docs,selected,scores)
                outcomes.append(c.metrics(ranked,qrels[q]))
            np.testing.assert_allclose(np.mean(outcomes,axis=0),data['fiqa__metrics'][i,j],rtol=0,atol=1e-14)


def test_scifact_final_is_identical_to_preserved_prior_f5() -> None:
    final=saved()
    with np.load(c.OUT/'per_query_outcomes.npz',allow_pickle=False) as old:
        for name in ['query_ids','methods','metrics','selected_rrf_indices','selection_diagnostics','pool_recall_at_100','pool_doc_ids']:
            np.testing.assert_array_equal(final['scifact__'+name],old[name])


def test_reports_csv_npz_and_primary_statistics_agree() -> None:
    data=saved();metrics=list(csv_rows(f.FINAL/'metrics.csv'));stats=list(csv_rows(f.FINAL/'statistical_results.csv'))
    for dataset in ('scifact','fiqa'):
        names=data[dataset+'__methods'].tolist()
        for row in [r for r in metrics if r['dataset']==dataset and r['scope']!='HISTORICAL_EXPLORATORY']:
            j=names.index(row['method']);assert float(row['ndcg_at_10'])==pytest.approx(data[dataset+'__metrics'][:,j,0].mean(),abs=1e-14)
        for row in [r for r in stats if r['dataset']==dataset]:
            delta=data[dataset+'__metrics'][:,names.index(row['method']),0]-data[dataset+'__metrics'][:,names.index(row['baseline']),0]
            assert float(row['difference'])==pytest.approx(delta.mean(),abs=1e-14)
            assert int(row['wins'])+int(row['losses'])+int(row['ties'])==len(delta)
    primary=[r for r in stats if r['family']=='primary']
    expected=f.holm([float(r['raw_p']) for r in primary]);assert [float(r['holm_p']) for r in primary]==pytest.approx(expected)
    for name in ['report_vi.md','report_en.md']:
        text=(f.FINAL/name).read_text(encoding='utf-8')
        for row in primary:assert f'{float(row["difference"]):.6f}' in text


def test_preserved_old_f5_output_hashes_and_downloads() -> None:
    m=c.check_freeze()
    for name,row in m['outputs'].items():assert sha(c.ROOT/name)==row['sha256']
    checksum=read(c.OUT/'kaggle_output/f5_dev_output.sha256.json')
    assert sha(c.OUT/'kaggle_output/f5_dev_output.zip')==checksum['archive_sha256']


def test_six_final_figures_are_valid_png() -> None:
    from PIL import Image
    files=list((f.FINAL/'figures').glob('*.png'));assert len(files)==6
    for path in files:
        with Image.open(path) as image:
            assert image.width>=1000 and image.height>=600 and image.format=='PNG';image.verify()
