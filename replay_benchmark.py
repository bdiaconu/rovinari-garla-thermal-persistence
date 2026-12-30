import pandas as pd,numpy as np,io,json,math
from contextlib import contextmanager
from pathlib import Path
root=Path(__file__).resolve().parent
data=root/'benchmark'
out=root/'results'/'benchmark'
out.mkdir(parents=True,exist_ok=True)
CFG=json.loads((data/'configuration.json').read_text())
verified=[]
@contextmanager
def progress(i,label,n):
    def update(j):
        print("\r"+label+" ["+"#"*(20*j//n)+"-"*(20-20*j//n)+f"] {j}/{n}",end="\n" if j==n else "",flush=True)
    update(0)
    yield update
def display(*a):pass
def read(n):return pd.read_csv(data/(n+'.csv'),float_precision='round_trip')
patches=read('same_model_patch_residuals');foldskills=read('fold_skill_and_independent_quality_gate')
def emit(d,n):
 a=pd.read_csv(io.BytesIO(d.to_csv(index=False).encode()))
 d.to_csv(out/(n+'.csv'),index=False)
 b=pd.read_csv(data/'expected'/(n+'.csv'),float_precision='round_trip')
 verified.append(n)
 pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-8,rtol=0)
 print(n,len(a))
geom=read("fixed_pseudo_patch_geometry");fold=np.zeros((36,44),int);fold[geom.row,geom.col]=geom.fold;patch_cells={p:d[["row","col"]].values for p,d in geom.groupby("patch_id") if p!="R2"}
CONFIGS=[
    ('Primary HGB ≤72 h; 3/4 cells','HGB',72,3,True),
    ('Ridge sensitivity ≤72 h; 3/4 cells','Ridge',72,3,True),
    ('All cells HGB ≤72 h; 4/4 cells','HGB',72,4,True),
    ('Optical gap HGB ≤8 days; 3/4 cells','HGB',192,3,True),
    ('No positive-skill gate HGB ≤72 h; 3/4 cells','HGB',72,3,False),
]
PERIODS=['2022–26 overall','2022–23','2024–26']
def date_gate(patches,foldskills,config):
    label,name,gap,minimum,skill=config
    field='residual_min3_K' if minimum==3 else 'residual_all4_K'
    x=patches[(patches.model==name)&(patches.gap_hours<=gap)].copy()
    x['residual_K']=x[field]
    keys=['scene_id','fold']
    r=x[x.patch_id=='R2'][keys+['datetime_utc','year','month','period','illumination','gap_hours','n_supported_cells','residual_K']].rename(columns={'n_supported_cells':'R2_cells','residual_K':'R2_residual_K'})
    p=x[x.patch_id!='R2'].copy()
    n=p.groupby(keys,as_index=False).residual_K.count().rename(columns={'residual_K':'n_applicable_placebos'})
    s=foldskills[foldskills.model==name][keys+['independent_n','independent_MAE_K','independent_baseline_MAE_K','independent_skill_vs_median','independent_skill_gate']]
    q=r.merge(n,on=keys,how='left',validate='one_to_one').merge(s,on=keys,how='left',validate='one_to_one')
    q['day']=pd.to_datetime(q.datetime_utc,utc=True).dt.strftime('%Y-%m-%d')
    q['model_available']=q.independent_n.notna()
    q['gate_independent_count']=q.independent_n.fillna(0)>=CFG['min_independent_skill_cells']
    q['gate_skill']=q.independent_skill_gate.eq(True) if skill else True
    q['gate_placebos']=q.n_applicable_placebos.fillna(0)>=CFG['min_benchmark_patches']
    q['gate_R2']=q.R2_residual_K.notna()
    q['date_eligible']=q.model_available&q.gate_independent_count&q.gate_skill&q.gate_placebos&q.gate_R2
    q.insert(0,'analysis',label);q['model']=name;q['minimum_cells']=minimum
    return q,p
def temporal_support(d,period):
    n=len(d);nd=d.day.nunique();months=d.month.nunique();years=d.year.nunique()
    if period=='2022–26 overall':
        sub=d.groupby('period').day.nunique()
        ok=(nd>=CFG['overall_min_dates'] and months>=CFG['overall_min_months'] and years>=CFG['overall_min_years'] and all(sub.get(k,0)>=CFG['overall_min_dates_each_period'] for k in ['2022–23','2024–26']))
    else:
        ok=(nd>=CFG['subperiod_min_dates'] and months>=CFG['subperiod_min_months'] and years>=CFG['subperiod_min_years'])
    return bool(ok),n,int(nd),int(months),int(years)
def mids_rank(x,y):
    # empirical descriptive midrank, with no hypothesis-test interpretation
    a=np.asarray(y,dtype=float);a=a[np.isfinite(a)]
    return float((np.sum(a<x)+.5*np.sum(a==x))/len(a)*100) if len(a) and np.isfinite(x) else np.nan
def bench_pairs(q,p,analysis,ill,period,k):
    datekeys=['scene_id','day','month','year','period']
    rg=q[(q.fold==k)&(q.illumination==ill)&q.date_eligible].copy()
    if period!='2022–26 overall':rg=rg[rg.period==period]
    assert rg.scene_id.is_unique
    rg=rg.sort_values('datetime_utc')
    ok,n,nd,nm,ny=temporal_support(rg,period)
    fixed_ids=sorted(pid for pid,c in patch_cells.items() if fold[c[0,0],c[0,1]]==k)
    p0=p[(p.fold==k)&p.scene_id.isin(rg.scene_id)&p.residual_K.notna()][['scene_id','patch_id','residual_K']]
    assert not p0.duplicated(['scene_id','patch_id']).any()
    prs=[];mrs=[];panel=[]
    for pid in fixed_ids:
        z=rg[datekeys+['R2_residual_K']].merge(p0[p0.patch_id==pid][['scene_id','residual_K']],on='scene_id',validate='one_to_one')
        fine,ns,nds,nms,nys=temporal_support(z,period)
        frac=ns/n if n else 0.
        eligible=ok and fine and frac>=CFG['min_shared_fraction']
        rec=dict(analysis=analysis,illumination=ill,period_group=period,fold=k,patch_id=pid,n_R2_eligible_acquisitions=n,n_R2_unique_days=nd,n_common_acquisitions=ns,n_common_unique_days=nds,n_common_year_months=nms,n_common_years=nys,shared_fraction=frac,eligible=eligible,complete_panel_member=bool(eligible and ns==n),median_month_R2_minus_placebo_K=np.nan,fraction_positive_months=np.nan,n_positive_months=0)
        if eligible:
            z['delta_K']=z.R2_residual_K-z.residual_K
            daily=z.groupby(['month','day'],as_index=False).agg(R2_K=('R2_residual_K','median'),placebo_K=('residual_K','median'),paired_delta_K=('delta_K','median'))
            m=daily.groupby('month',as_index=False).agg(n_dates=('day','size'),median_R2_K=('R2_K','median'),median_placebo_K=('placebo_K','median'),median_paired_delta_K=('paired_delta_K','median'))
            rec.update(median_month_R2_minus_placebo_K=float(m.median_paired_delta_K.median()),fraction_positive_months=float((m.median_paired_delta_K>0).mean()),n_positive_months=int((m.median_paired_delta_K>0).sum()))
            for row in m.to_dict('records'):mrs.append(dict(analysis=analysis,illumination=ill,period_group=period,fold=k,patch_id=pid,**row))
            if ns==n:panel.append(pid)
        prs.append(rec)
    pair=pd.DataFrame(prs);eligible=pair[pair.eligible]
    sufficient=ok and len(eligible)>=CFG['min_longitudinal_placebos']
    summary=dict(analysis=analysis,illumination=ill,period_group=period,fold=k,n_R2_eligible_acquisitions=n,n_R2_unique_days=nd,n_R2_year_months=nm,n_R2_years=ny,n_fixed_placebos=len(fixed_ids),n_eligible_placebos=len(eligible),n_complete_panel_placebos=len(panel),paired_benchmark_supported=bool(sufficient),complete_panel_supported=bool(ok and len(panel)>=CFG['min_longitudinal_placebos']))
    summary.update(median_paired_longitudinal_delta_K=float(eligible.median_month_R2_minus_placebo_K.median()) if sufficient else np.nan,
        fraction_placebos_R2_warmer=float((eligible.median_month_R2_minus_placebo_K>0).mean()) if sufficient else np.nan,
        median_fraction_positive_paired_months=float(eligible.fraction_positive_months.median()) if sufficient else np.nan,
        median_shared_dates=float(eligible.n_common_unique_days.median()) if sufficient else np.nan,
        median_shared_fraction=float(eligible.shared_fraction.median()) if sufficient else np.nan)
    scores=[];panel_months=[]
    summary.update(panel_R2_centered_median_K=np.nan,panel_R2_positive_month_fraction=np.nan,panel_R2_centered_rank_percentile=np.nan,panel_R2_persistence_rank_percentile=np.nan)
    if summary['complete_panel_supported']:
        wide=p0[p0.patch_id.isin(panel)].pivot(index='scene_id',columns='patch_id',values='residual_K').reindex(index=rg.scene_id,columns=panel)
        assert np.isfinite(wide.to_numpy()).all()
        R=rg.set_index('scene_id').loc[wide.index]
        for pid in ['R2']+panel:
            if pid=='R2':
                raw=R.R2_residual_K.to_numpy(float);center=np.median(wide.to_numpy(),axis=1)
            else:
                raw=wide[pid].to_numpy(float);center=np.median(wide.drop(columns=pid).to_numpy(),axis=1)
            vv=pd.DataFrame(dict(month=R.month.to_numpy(),day=R.day.to_numpy(),raw_K=raw,centered_K=raw-center))
            dd=vv.groupby(['month','day'],as_index=False).agg(raw_K=('raw_K','median'),centered_K=('centered_K','median'))
            m=dd.groupby('month',as_index=False).agg(median_raw_K=('raw_K','median'),median_centered_K=('centered_K','median'),n_dates=('day','size'))
            sco=dict(analysis=analysis,illumination=ill,period_group=period,fold=k,patch_id=pid,n_dates=nd,n_months=nm,median_month_centered_K=float(m.median_centered_K.median()),fraction_positive_months=float((m.median_centered_K>0).mean()),median_month_raw_K=float(m.median_raw_K.median()))
            scores.append(sco)
            for row in m.to_dict('records'):panel_months.append(dict(analysis=analysis,illumination=ill,period_group=period,fold=k,patch_id=pid,**row))
        rr=scores[0];summary.update(panel_R2_centered_median_K=rr['median_month_centered_K'],panel_R2_positive_month_fraction=rr['fraction_positive_months'],
            panel_R2_centered_rank_percentile=mids_rank(rr['median_month_centered_K'],[v['median_month_centered_K'] for v in scores[1:]]),
            panel_R2_persistence_rank_percentile=mids_rank(rr['fraction_positive_months'],[v['fraction_positive_months'] for v in scores[1:]]))
    return summary,prs,mrs,scores,panel_months
with progress(5,'Frozen acquisition support, longitudinal pairs and complete panels',len(CONFIGS)) as tick:
    gates=[];sums=[];pairs_all=[];months_all=[];scores_all=[];panel_months_all=[]
    for j,c in enumerate(CONFIGS,1):
        q,p=date_gate(patches,foldskills,c);gates.append(q)
        for ill in ['Day','Night']:
            for period in PERIODS:
                for k in range(4):
                    summary,pp,mm,ss,pm=bench_pairs(q,p,c[0],ill,period,k)
                    sums.append(summary);pairs_all.extend(pp);months_all.extend(mm);scores_all.extend(ss);panel_months_all.extend(pm)
        tick(j)
    gates=pd.concat(gates,ignore_index=True);fold_summary=pd.DataFrame(sums);pair_summary=pd.DataFrame(pairs_all)
    month_summary=pd.DataFrame(months_all,columns=['analysis','illumination','period_group','fold','patch_id','month','n_dates','median_R2_K','median_placebo_K','median_paired_delta_K'])
    panel_scores=pd.DataFrame(scores_all,columns=['analysis','illumination','period_group','fold','patch_id','n_dates','n_months','median_month_centered_K','fraction_positive_months','median_month_raw_K'])
    panel_monthly=pd.DataFrame(panel_months_all,columns=['analysis','illumination','period_group','fold','patch_id','month','median_raw_K','median_centered_K','n_dates'])
    emit(gates,'fold_date_eligibility_audit');emit(fold_summary,'fold_longitudinal_benchmark');emit(pair_summary,'paired_placebo_longitudinal_summary');emit(month_summary,'paired_placebo_monthly_differences');emit(panel_scores,'complete_panel_persistence_scores');emit(panel_monthly,'complete_panel_monthly_scores')
    display(fold_summary[(fold_summary.analysis==CONFIGS[0][0])&(fold_summary.period_group=='2022–26 overall')])

def aggregate_folds(fold_summary):
    rows=[]
    for group,g in fold_summary.groupby(['analysis','illumination','period_group'],sort=False):
        a=g[g.paired_benchmark_supported];b=g[g.complete_panel_supported]
        ok=len(a)>=CFG['min_summary_folds'];okb=len(b)>=CFG['min_summary_folds']
        rows.append(dict(zip(['analysis','illumination','period_group'],group),
            n_supported_paired_folds=len(a),n_supported_complete_folds=len(b),n_unique_pairwise_placebos=int(a.n_eligible_placebos.sum()),n_unique_complete_placebos=int(b.n_complete_panel_placebos.sum()),
            paired_summary_supported=ok,complete_summary_supported=okb,
            median_fold_paired_delta_K=float(a.median_paired_longitudinal_delta_K.median()) if ok else np.nan,
            median_fold_fraction_placebos_R2_warmer=float(a.fraction_placebos_R2_warmer.median()) if ok else np.nan,
            median_fold_fraction_positive_paired_months=float(a.median_fraction_positive_paired_months.median()) if ok else np.nan,
            median_fold_R2_eligible_dates=float(a.n_R2_unique_days.median()) if ok else np.nan,
            median_fold_shared_dates=float(a.median_shared_dates.median()) if ok else np.nan,
            min_fold_paired_delta_K=float(a.median_paired_longitudinal_delta_K.min()) if ok else np.nan,
            max_fold_paired_delta_K=float(a.median_paired_longitudinal_delta_K.max()) if ok else np.nan,
            median_fold_panel_R2_centered_K=float(b.panel_R2_centered_median_K.median()) if okb else np.nan,
            median_fold_panel_R2_positive_month_fraction=float(b.panel_R2_positive_month_fraction.median()) if okb else np.nan,
            median_fold_panel_R2_centered_rank_percentile=float(b.panel_R2_centered_rank_percentile.median()) if okb else np.nan,
            median_fold_panel_R2_persistence_rank_percentile=float(b.panel_R2_persistence_rank_percentile.median()) if okb else np.nan))
    return pd.DataFrame(rows)
with progress(6,'Equal-weight fold aggregation and support waterfall',4) as tick:
    aggregate=aggregate_folds(fold_summary)
    emit(aggregate,'longitudinal_benchmark_summary')
    # Gate totals count scene-fold combinations, not independent observations.
    waterfall=[]
    for group,g in gates.groupby(['analysis','illumination','period'],sort=False):
        a=g.model_available;b=a&g.gate_independent_count;c=b&g.gate_skill;d=c&g.gate_placebos;e=d&g.gate_R2
        waterfall.append(dict(zip(['analysis','illumination','period'],group),n_scene_fold_combinations=len(g),n_distinct_scenes=g.scene_id.nunique(),after_model_fit=int(a.sum()),after_independent_count=int(b.sum()),after_quality_gate=int(c.sum()),after_placebo_support=int(d.sum()),after_R2_support=int(e.sum()),eligible_distinct_scenes=g[e].scene_id.nunique()))
    gate_summary=pd.DataFrame(waterfall);emit(gate_summary,'support_waterfall')
    tick(2)
    # Compare exact same placebo/date pairs that meet both model eligibility
    # rules. Recompute monthly differences on intersected dates, not on unmatched
    # separately gated longitudinal samples.
    common_model=[]
    gh=gates[gates.analysis==CONFIGS[0][0]]
    gr=gates[gates.analysis==CONFIGS[1][0]]
    intersect=gh[gh.date_eligible][['scene_id','fold']].merge(gr[gr.date_eligible][['scene_id','fold']],on=['scene_id','fold'],validate='one_to_one')
    for config in CONFIGS[:2]:
        q,p=date_gate(patches,foldskills,config)
        keep=pd.MultiIndex.from_frame(q[['scene_id','fold']]).isin(pd.MultiIndex.from_frame(intersect[['scene_id','fold']]))
        q['date_eligible']=q.date_eligible&keep
        for ill in ['Day','Night']:
            for period in PERIODS:
                for k in range(4):
                    summary,*_=bench_pairs(q,p,'Common-gated '+config[1],ill,period,k)
                    common_model.append(summary)
    common_fold=pd.DataFrame(common_model)
    emit(common_fold,'common_gated_Ridge_HGB_fold_summary')
    emit(aggregate_folds(common_fold),'common_gated_Ridge_HGB_aggregate')
    tick(3)
    print('Primary longitudinal benchmark (fold aggregates):')
    display(aggregate[aggregate.analysis==CONFIGS[0][0]])
    tick(4)

if len(set(verified))!=10:raise RuntimeError('Incomplete replay')
print('PASS | 10 benchmark tables')
