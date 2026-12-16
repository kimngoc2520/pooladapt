# CE parity against the historical cache that is committed in the repo
# (score delta <= 1e-4 and exact top-10 per query). Does not recompute anything.
HIST=REPO/'improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv'
assert HIST.is_file(), HIST
read=lambda p: pd.read_csv(p,dtype={'query_id':str,'doc_id':str})
new=read(OUT/'cross_encoder_cache'/'cross_encoder_scores.csv')[['query_id','doc_id','rrf_rank','ce_score']]
old=read(HIST)
need={'query_id','doc_id','ce_score'}; assert need<=set(old.columns), old.columns.tolist()
new['s']=new.ce_score.astype(float)
old=old.drop(columns=['rrf_rank'],errors='ignore').merge(new[['query_id','doc_id','rrf_rank']],on=['query_id','doc_id'],how='left')
old['s']=old.ce_score.astype(float)
x=old.set_index(['query_id','doc_id']).sort_index(); y=new.set_index(['query_id','doc_id']).sort_index()
exact=bool(x.index.equals(y.index))
rep={'reference':str(HIST.relative_to(REPO)),'reference_sha256':sha256_file(HIST),'pairs_old':len(x),'pairs_new':len(y),'pair_set_exact':exact}
ok=exact
if exact:
    d=np.abs(x.s.to_numpy()-y.s.to_numpy())
    def top10(df):
        df=df.sort_values(['query_id','s','rrf_rank','doc_id'],ascending=[True,False,True,True])
        return df.groupby('query_id').doc_id.apply(lambda g:tuple(g.head(10)))
    a,b=top10(old),top10(new)
    mm=int((a!=b.reindex(a.index)).sum())
    rep.update({'max_abs_delta':float(d.max()),'mean_abs_delta':float(d.mean()),'pairs_over_1e-4':int((d>1e-4).sum()),
                'queries_compared':int(len(a)),'top10_mismatched_queries':mm})
    ok=rep['max_abs_delta']<=1e-4 and mm==0
rep['status']='BEHAVIORALLY_EQUIVALENT' if ok else 'PARITY_FAIL'
(OUT/'cross_encoder_reference_parity.json').write_text(json.dumps(rep,indent=2)+'\n')
print(json.dumps(rep,indent=2))
