"""Offline regression tests for independent F2/F3 calculations."""
from __future__ import annotations

import numpy as np
import pytest
import zipfile
import hashlib
from pathlib import Path
from improvement.pooladapt_router.fiqa.f2_f3 import independent_metrics, tie_weights, diagnostics
from improvement.pooladapt_router.fiqa import frozen_core as f
from improvement.pooladapt_router.src.oracle import winners, bootstrap


def test_independent_metric_linear_gain_and_unjudged() -> None:
    """Distinguish linear gain and recall denominator from common alternatives."""
    actual=independent_metrics(['unjudged','b','a'],{'a':3.,'b':1.})
    expected=(1/np.log2(3)+3/np.log2(4))/(3+1/np.log2(3))
    assert actual == pytest.approx((expected,1.,.5))
    assert independent_metrics(['unknown'],{'a':1.}) == (0.,0.,0.)


def test_ties_and_cost_mask_are_separate() -> None:
    """Fair tie shares do not pretend deterministic lower-cost choices are unique."""
    q=np.array([[.5,.5,.1],[0.,0.,0.]])
    costs=np.array([.2,.1,.5]); mask=np.array([True,True,False])
    assert np.allclose(tie_weights(q,mask),[[.5,.5,0],[.5,.5,0]])
    assert np.array_equal(winners(q,costs,mask),[1,1])
    assert np.array_equal(f.winners(q,costs,mask),winners(q,costs,mask))


def test_reward_and_uniform_targets_do_not_create_quality_signal() -> None:
    """Cost penalties change rewards while quality remains tied."""
    q=np.full((4,10),.3); costs=np.array([a.k/100 for a in f.ACTIONS]); mask=costs<=.2
    targets=f.soft_targets(q,mask,.1)
    assert np.allclose(targets[:,mask],1/mask.sum())
    assert np.all(targets[:,~mask]==0)
    assert np.ptp(f.reward(q,costs,.05),axis=1).min()>0
    rows=diagnostics(q,'fixture')
    assert next(r['value'] for r in rows if r['metric']=='informative_count')==0


def test_frozen_and_historical_bootstrap_agree() -> None:
    """Test refitted static baseline with changing per-resample static winners."""
    rng=np.random.default_rng(12); q=rng.random((13,10)); costs=np.array([a.k/100 for a in f.ACTIONS])
    config=dict(bootstrap=dict(seed=5401,resamples=1000),budget_caps=[10,20,50],lambda_grid=[0,.05])
    assert f.bootstrap(q,costs,config)==bootstrap(q,costs,config)
    rows=f.bootstrap(np.full((8,10),.4),costs,config)
    assert all(abs(r['point'])<1e-12 for r in rows if r['comparison']=='same_budget')


def test_zip_path_preserves_text_bytes_and_member_glob(tmp_path: Path) -> None:
    """The unchanged verifier's JSON, hash and CSV helpers read identical bytes."""
    from improvement.pooladapt_router.fiqa.f2_f3_zip_verify import ZipReadPath
    from improvement.pooladapt_router.fiqa.common import read,sha,csv_rows
    path=tmp_path/'fixture.zip'; payload=b'{"value":1}\n'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('stage/q00000.json',payload)
        z.writestr('analysis/table.csv','query_id,value\nq0,2\n')
    with zipfile.ZipFile(path) as z:
        root=ZipReadPath(z); member=root/'stage'/'q00000.json'
        assert read(member)=={'value':1}
        assert sha(member)==hashlib.sha256(payload).hexdigest()
        assert list(csv_rows(root/'analysis'/'table.csv'))==[{'query_id':'q0','value':'2'}]
        assert [p.stem for p in (root/'stage').glob('*.json')]==['q00000']
        assert member.exists() and not (root/'absent').exists()


def test_zip_path_rejects_mutation(tmp_path: Path) -> None:
    """No adapter operation can modify the verified input archive."""
    from improvement.pooladapt_router.fiqa.f2_f3_zip_verify import ZipReadPath
    path=tmp_path/'fixture.zip'
    with zipfile.ZipFile(path,'w') as z: z.writestr('file','preserve')
    before=path.read_bytes()
    with zipfile.ZipFile(path) as z:
        with pytest.raises(ValueError,match='read-only'): (ZipReadPath(z)/'file').open('wb')
    assert path.read_bytes()==before
