"""Portable execution of the archived scientific code. Paths and progress reporting adapted."""
import matplotlib
matplotlib.use('Agg')
from contextlib import contextmanager
from tqdm import tqdm
def display(*args):pass
@contextmanager
def progress(i,label,n):
    with tqdm(total=n,desc=f'{i} | {label}',leave=True) as bar:
        yield lambda j:bar.update(j-bar.n)
        bar.update(n-bar.n)
with progress(1,'Verify archived input members',2) as tick:
    import sys,subprocess,importlib.util,os,json,time,math,hashlib,zipfile,io,re,tempfile,warnings
    from pathlib import Path
    from datetime import datetime,timezone
    from uuid import uuid4
    from urllib.parse import urlparse,unquote
    from importlib.metadata import version
    import numpy as np,pandas as pd,matplotlib.pyplot as plt,matplotlib as mpl,rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.windows import Window,from_bounds
    from rasterio.warp import reproject,transform_bounds
    from rasterio.io import MemoryFile
    from scipy.ndimage import distance_transform_edt
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import NearestNeighbors
    from threadpoolctl import threadpool_limits

    experiment='18'
    base=Path(__file__).resolve().parent
    root=base/'inputs'
    work=Path(sys.argv[1]).resolve()/experiment
    config=json.loads((base/'reference'/experiment/'configuration.json').read_text())
    provenance=config['source_provenance']
    evidence={}
    sha=lambda b:hashlib.sha256(b).hexdigest()
    for upstream,record in provenance.items():
        evidence[upstream]={}
        for n,h in record['members_sha256'].items():
            path=root/upstream/n
            if upstream=='17':
                path=work.parent/'17'/n
                if n=='software_versions.json':path=base/'reference'/'17'/n
            data=path.read_bytes()
            if upstream!='17' or n in ['configuration.json','software_versions.json','fixed_pseudo_patch_geometry.csv']:
                assert sha(data)==h,str(path)
            evidence[upstream][n]=data
    tick(2)
    def tab(k,n,**kw):return pd.read_csv(io.BytesIO(evidence[k][n]),**kw)
    c4,c13,c06,c15=[json.loads(evidence[k]['configuration.json']) for k in ['04','13','06','15']]
    assert all(c15['source_provenance'][k]['archive_sha256']==provenance[k]['archive_sha256'] for k in ['04','05','06','13'])
    CFG=dict(version='1.0',source_provenance=provenance,primary_max_gap_hours=72.,sensitivity_max_gap_hours=192.,block_cells=5,fold_count=4,buffer_m=180.,candidate_buffer_m=270.,min_train_cells=120,min_test_cells=25,min_applicable_folds=3,patch_min_cells=3,min_benchmark_patches=10,knn_k=5,support_quantile=.95,min_pooled_training_dates=8,min_pooled_training_years=2,ridge_alpha=10.,hgb=dict(max_iter=80,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,learning_rate=.08,early_stopping=False,random_state=42),seed=20261220)
    old_cfg=json.loads(evidence['17']['configuration.json'])
    for k in ['04','05','06','13','15']:assert old_cfg['source_provenance'][k]['archive_sha256']==provenance[k]['archive_sha256']
    for k in ['primary_max_gap_hours','sensitivity_max_gap_hours','block_cells','fold_count','buffer_m','candidate_buffer_m','min_train_cells','min_test_cells','min_applicable_folds','patch_min_cells','min_benchmark_patches','knn_k','support_quantile','ridge_alpha','hgb']:assert old_cfg[k]==CFG[k],f'Original model parameter mismatch: {k}'
    CFG.update(min_independent_skill_cells=25,min_shared_fraction=.75,min_longitudinal_placebos=10,min_summary_folds=2,
        overall_min_dates=6,overall_min_months=4,overall_min_years=2,overall_min_dates_each_period=2,
        subperiod_min_dates=3,subperiod_min_months=2,subperiod_min_years=2,replay_abs_temperature_tolerance_K=.02)

    assert CFG==config
    for sub in ['figures','rasters']:(work/sub).mkdir(parents=True,exist_ok=True)
    original_versions=json.loads(evidence['17']['software_versions.json'])
    versions_now={p:version(p) for p in ['numpy','pandas','matplotlib','rasterio','scipy','scikit-learn']}
    version_audit=pd.DataFrame([dict(package=p,experiment17=original_versions.get(p,''),current=v,identical=(v==original_versions.get(p))) for p,v in versions_now.items()])
    version_audit.to_csv(work/'software_version_replay_audit.csv',index=False)
    if not version_audit.identical.all():print('Software version differences recorded; exact numerical replay will still be required.')
    (work/'configuration.json').write_text(json.dumps(CFG,indent=2))
    def retry(fn,attempts=3):
        for j in range(attempts):
            try:return fn()
            except Exception:
                if j==attempts-1:raise
                time.sleep(2**(j+1))
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':300,'pdf.fonttype':42})
    def savefig(fig,name):
        for ext in ('png','pdf'):fig.savefig(work/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    def emit(df,name):df.to_csv(work/(name+'.csv'),index=False)
    print('Source archive members verified:',list(provenance),'Output:',work)
def raster(k,n):
    with MemoryFile(evidence[k][n]) as mf:
        with mf.open() as ds:
            return ds.read(masked=True).astype('float32').filled(np.nan),ds.transform,ds.crs,ds.descriptions
def build_folds(reference,block_cells=5):
    yy,xx=np.indices(reference.shape);f=((yy//block_cells)+2*(xx//block_cells))%4
    held=[reference&(f==k) for k in range(4)]
    train=[reference&(f!=k)&(distance_transform_edt(f!=k)*90>CFG['buffer_m']) for k in range(4)]
    for k in range(4):assert not np.any(held[k]&train[k])
    return f,train,held
def build_patches(reference,fold,r2_coords):
    shape0=r2_coords-r2_coords.min(axis=0);h,w=reference.shape;used=np.zeros_like(reference);patches={}
    for y in range(h-int(shape0[:,0].max())):
        for x in range(w-int(shape0[:,1].max())):
            cells=shape0+[y,x];yy,xx=cells.T
            if reference[yy,xx].all() and not used[yy,xx].any() and np.unique(fold[yy,xx]).size==1:
                pid=f'P_{y:02d}_{x:02d}';patches[pid]=cells;used[yy,xx]=True
    return patches
with progress(2,'Fixed spatial exclusion, buffered folds and pseudo-target patches',5) as tick:
    raw,T,crs,desc=raster('04','rasters/model_reference_masks.tif')
    assert desc[:4]==('target','candidate_region_id','fit_reference','plant_exclusion') and crs.to_epsg()==32634 and T.a==90
    fullshape=raw.shape[1:];fullreg=raw[1].astype(int);fullplant=raw[3]>.5;CM={r:fullreg==r for r in range(1,9)}
    RM={r:raw[desc.index(f'local_control_{r}') ]>.5 for r in range(1,9)}
    assert fullshape==(96,96) and CM[2].sum()==4
    ds0,Td,cd,_=raster('04','rasters/static_DSM_and_slope.tif');assert Td==T and cd==crs
    dem0,slope0=ds0[:2];gy,gx=np.gradient(dem0,90.,90.);east0=np.degrees(np.arctan(gx));north0=np.degrees(np.arctan(-gy))
    optical,Topt,crso,_=raster('13','rasters/frozen_analysis_masks.tif');assert crso==crs
    H,W=optical.shape[1:];co,ro=(~T)*(Topt.c,Topt.f);assert np.allclose([co,ro],[round(co),round(ro)])
    co,ro=int(round(co)),int(round(ro));sl=(slice(ro,ro+H),slice(co,co+W))
    def crop(a):return a[...,sl[0],sl[1]]
    regions=crop(fullreg);r2mask=regions==2;r2_coords=np.argwhere(r2mask)
    assert np.array_equal(regions,optical[0].astype(int)) and r2mask.sum()==4 and (H,W)==(36,44)
    for r in RM:assert np.array_equal(crop(RM[r]),optical[r]>.5)
    topo=np.stack([crop(a) for a in [dem0,slope0,east0,north0]])
    refmask=crop((raw[2]>.5)&~fullplant&(distance_transform_edt(fullreg==0)*90>=CFG['candidate_buffer_m']))&np.isfinite(topo).all(0)
    assert not (refmask&r2mask).any()
    fold,train_masks,test_masks=build_folds(refmask,CFG['block_cells'])
    patch_cells=build_patches(refmask,fold,r2_coords)
    assert len(patch_cells)>=CFG['min_benchmark_patches']
    tick(2)
    geometry=[]
    for p,cells in {'R2':r2_coords,**patch_cells}.items():
        for i,(y,x) in enumerate(cells):geometry.append(dict(patch_id=p,cell=i,row=int(y),col=int(x),fold=int(fold[y,x]),easting_m=Topt.c+(x+.5)*90,northing_m=Topt.f-(y+.5)*90))
    geom=pd.DataFrame(geometry)
    old_geom=tab('17','fixed_pseudo_patch_geometry.csv')
    gcols=['patch_id','cell','row','col','fold','easting_m','northing_m']
    pd.testing.assert_frame_equal(geom[gcols].sort_values(['patch_id','cell']).reset_index(drop=True),old_geom[gcols].sort_values(['patch_id','cell']).reset_index(drop=True),check_dtype=False)
    assert len(patch_cells)==176
    placebo_union=np.zeros((H,W),bool)
    for pid,cells in patch_cells.items():
        yy,xx=cells.T;assert not placebo_union[yy,xx].any();placebo_union[yy,xx]=True
        assert np.unique(fold[yy,xx]).size==1
    gate_masks=[t&~placebo_union for t in test_masks]
    assert all(not (q&placebo_union).any() for q in gate_masks)
    emit(geom,'fixed_pseudo_patch_geometry')
    emit(pd.DataFrame([dict(fold=k,n_independent_skill_geometry=int(gate_masks[k].sum()),n_fixed_placebos=sum(fold[c[0,0],c[0,1]]==k for c in patch_cells.values())) for k in range(4)]),'independent_skill_geometry')
    emit(pd.DataFrame([dict(fold=k,n_reference_train=int(train_masks[k].sum()),n_reference_test=int(test_masks[k].sum()),n_fixed_patches=sum(fold[c[0,0],c[0,1]]==k for c in patch_cells.values())) for k in range(4)]),'spatial_fold_geometry')
    with rasterio.open(work/'rasters'/'frozen_spatial_model_geometry.tif','w',driver='GTiff',width=W,height=H,count=11,dtype='float32',crs=crs,transform=Topt,compress='deflate') as ds:
        fields=[regions,refmask,fold,*train_masks,*test_masks];labels=['prior_candidates','training_reference','spatial_fold']+[f'train_fold_{k}' for k in range(4)]+[f'test_fold_{k}' for k in range(4)]
        for i,(a,n) in enumerate(zip(fields,labels),1):ds.write(a.astype('float32'),i);ds.set_band_description(i,n)
    tick(5)
    print('Reference cells:',int(refmask.sum()),'fixed pseudo-patches:',len(patch_cells),'R2:',r2_coords.tolist())
    display(pd.read_csv(work/'spatial_fold_geometry.csv'))

def close_num(a,b,tol=1e-5):
    return bool((pd.isna(a) and pd.isna(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a-b)<tol))
def read_npz(p,sig,field,shape):
    with np.load(p,allow_pickle=False) as z:
        assert str(z['signature'].item())==sig and z[field].shape==shape,'cache signature or shape mismatch'
        return z[field].copy()
def thermal_replay(gids,cache,sig):
    A=np.full((5,*fullshape),np.nan,dtype='float32');score=np.full(fullshape,-1.,dtype='float32')
    for g in gids:
        arr=read_npz(cache/(g+'.npz'),sig,'fields',(5,*fullshape))
        choose=np.isfinite(arr[0])&np.isfinite(arr[4])&(arr[4]>score);A[:,choose]=arr[:,choose];score[choose]=arr[4,choose]
    return A
def thermal_contrast(A):
    L=A[0];m=CM[2]&np.isfinite(L);ctl=RM[2]&np.isfinite(L)
    if m.sum()<math.ceil(CM[2].sum()*c06['min_candidate_fraction']) or ctl.sum()<c06['min_local_controls']:return np.nan
    return float(np.median(L[m])-np.median(L[ctl]))
def optical_contrasts(O):
    out=[]
    for j in [0,1,3]:
        a=O[j];m=r2mask&np.isfinite(a);ctl=crop(RM[2])&np.isfinite(a)
        frac=c13['min_region_cell_fraction']
        out.append(float(np.median(a[m])-np.median(a[ctl])) if m.sum()/r2mask.sum()>=frac and ctl.sum()/crop(RM[2]).sum()>=frac else np.nan)
    return out
FEATURES=['NDVI','NDMI','BSI','brightness','SWIR1','DSM_elevation_m','slope_deg','signed_east_gradient_deg','signed_north_gradient_deg','emissivity','cos_direct_solar_incidence']
WEATHER=['air_temperature_C','mean_air_24h_C','solar_3h_MJ_m2','solar_24h_MJ_m2','precip_24h_mm','log_precip_72h','wind_10m_m_s','soil_moisture_m3_m3','solar_elevation_deg','season_sin','season_cos']
def prepare_features(O,A,elev,az):
    er,ar=np.radians([elev,az]);dx=np.tan(np.radians(topo[2]));dy=np.tan(np.radians(topo[3]))
    # upward normal = (-east gradient, -north gradient, 1)
    incidence=np.maximum(0,(np.sin(er)-dx*np.cos(er)*np.sin(ar)-dy*np.cos(er)*np.cos(ar))/np.sqrt(1+dx**2+dy**2)) if elev>0 else np.zeros((H,W))
    return np.moveaxis(np.stack([O[0],O[1],O[3],O[5],O[6],*topo,crop(A[2]),incidence]),0,-1).astype('float32')
with progress(3,'Frozen near-date HLS / ECOSTRESS cache replay and feature generation',4) as tick:
    T10=from_origin(Topt.c,Topt.f,10,10)
    optsig=sha(evidence['04']['rasters/model_reference_masks.tif']+str(T10).encode()+json.dumps({key:c13[key] for key in ['grid_m','cloud_buffer_m','bands','calibration_algorithm','min_valid_fine_fraction']},sort_keys=True).encode()+b'13_scl_hls_c1_v1')[:16]
    optcache=root/'02_data'/'13_dark_surface_compact_cache'/optsig
    thsig=sha(evidence['04']['rasters/model_reference_masks.tif']+json.dumps({k:c06[k] for k in ['max_LST_error_K','max_view_zenith_deg','cloud_buffer_m','min_area_fraction']},sort_keys=True).encode()+b'paired_cog_v1')[:16]
    thcache=root/'02_data'/'05_ECOSTRESS_tile_crops'/thsig
    obs=tab('15','thermal_optical_weather_matches.csv',dtype={'scene_id':str});obs=obs[(obs.candidate_id==2)&obs.expanded_selected].copy()
    assert obs.scene_id.is_unique
    obs['datetime_utc']=pd.to_datetime(obs.datetime_utc,utc=True);obs['optical_datetime_utc']=pd.to_datetime(obs.optical_datetime_utc,utc=True)
    qa=tab('15','all_overpass_quality_and_selection.csv',dtype={'scene_id':str});qsel=qa[qa.expanded_selected]
    assert set(obs.scene_id)==set(qsel.scene_id) and qsel.complete_QA.all()
    tiles=pd.concat([tab('05','tile_processing_audit.csv',dtype={'scene_id':str}),tab('06','tile_processing_audit.csv',dtype={'scene_id':str}),tab('15','new_tile_processing_audit.csv',dtype={'scene_id':str})],ignore_index=True)
    tiles=tiles[tiles.scene_id.isin(obs.scene_id)].copy()
    assert not tiles.duplicated(['scene_id','granule']).any() and (tiles.status=='ok').all()
    plan=obs[obs.optically_matched&(obs.gap_hours<=CFG['sensitivity_max_gap_hours'])].copy()
    assert np.allclose((plan.datetime_utc-plan.optical_datetime_utc).dt.total_seconds().abs()/3600,plan.gap_hours)
    optaudit=tab('15','HLS_processing_audit.csv')
    assert set(plan.hls_scene)<=set(optaudit.loc[optaudit.status=='ok','hls_scene'])
    original_plan=tab('17','frozen_scene_design.csv',dtype={'scene_id':str})
    assert original_plan.scene_id.is_unique and set(original_plan.scene_id)==set(plan.scene_id)
    archived=original_plan.set_index('scene_id').loc[plan.scene_id]
    assert np.array_equal(archived.hls_scene.to_numpy(),plan.hls_scene.to_numpy())
    assert np.allclose(archived.gap_hours.to_numpy(),plan.gap_hours.to_numpy())
    assert np.array_equal(pd.to_datetime(archived.datetime_utc,utc=True).to_numpy(),plan.datetime_utc.to_numpy())
    plan['solar_azimuth_deg']=archived.solar_azimuth_deg.to_numpy()
    plan['solar_elevation_calculated_deg']=archived.solar_elevation_calculated_deg.to_numpy()
    plan['primary_gap']=plan.gap_hours<=CFG['primary_max_gap_hours']
    plan['season_sin']=np.sin(2*np.pi*plan.datetime_utc.dt.dayofyear/365.25);plan['season_cos']=np.cos(2*np.pi*plan.datetime_utc.dt.dayofyear/365.25)
    plan['period']=np.where(plan.year<=2023,'2022–23','2024–26')
    # No LST contrasts in frozen design file; original measurements are used only for identity checks.
    emit(plan[['scene_id','datetime_utc','year','month','period','illumination','hls_scene','optical_datetime_utc','gap_hours','primary_gap','weather_complete','solar_azimuth_deg','solar_elevation_calculated_deg']],'frozen_scene_design')
    emit(obs[['scene_id','sample_date','year','illumination','optically_matched','gap_hours','weather_complete']],'all_thermal_sample_support')
    tick(2)
    print('Thermal selected:',len(obs),'optically matched:',len(plan),'primary ≤72 h:',int(plan.primary_gap.sum()))
    frames={};audit=[]
    with progress(3,'Verify exact archived optical and thermal cache pairs',len(plan)) as tscene:
        for j,row in enumerate(plan.sort_values('datetime_utc').itertuples(index=False),1):
            info=dict(scene_id=row.scene_id,hls_scene=row.hls_scene,year=int(row.year),illumination=row.illumination,gap_hours=float(row.gap_hours),primary_gap=bool(row.primary_gap),status='not_processed',error='')
            try:
                gids=tiles.loc[tiles.scene_id==row.scene_id,'granule'].sort_values().tolist();assert len(gids)==row.n_tiles
                A=thermal_replay(gids,thcache,thsig)
                assert close_num(thermal_contrast(A),row.local_contrast_K),'thermal original R2 local contrast disagreement'
                O=read_npz(optcache/('HLS_metrics_'+re.sub(r'[^A-Za-z0-9._-]','_',row.hls_scene)+'.npz'),optsig,'A',(8,H,W))
                assert all(close_num(a,b) for a,b in zip(optical_contrasts(O),[row.NDVI,row.NDMI,row.BSI])),'optical original R2-control contrast disagreement'
                F=prepare_features(O,A,row.solar_elevation_calculated_deg,row.solar_azimuth_deg);L=crop(A[0])
                assert F.shape==(H,W,len(FEATURES))
                valid=np.isfinite(F).all(-1)&np.isfinite(L)
                info.update(status='verified',n_reference_complete=int((refmask&valid).sum()),n_R2_complete=int((r2mask&valid).sum()))
                meta={k:getattr(row,k) for k in ['scene_id','datetime_utc','sample_date','year','month','period','illumination','hls_scene','gap_hours','primary_gap','weather_complete','new_date_selected']}
                weather=np.array([getattr(row,k) for k in WEATHER],float)
                frames[row.scene_id]=dict(F=F,L=L,valid=valid,meta=meta,weather=weather)
            except Exception as e:
                info.update(status='cache_or_replay_failure',error=type(e).__name__+': '+str(e)[:250])
            audit.append(info)
            if j%5==0 or j==len(plan):emit(pd.DataFrame(audit),'cache_replay_audit')
            tscene(j)
    tick(3)
    audit=pd.DataFrame(audit);emit(audit,'cache_replay_audit')
    print('Cache replay:');display(audit.status.value_counts())
    old_cache=tab('17','cache_replay_audit.csv',dtype={'scene_id':str})
    cc=audit.merge(old_cache,on='scene_id',suffixes=('_new','_old'),validate='one_to_one')
    assert len(cc)==len(old_cache)==82 and (cc.status_old=='verified').all()
    assert len(frames)==82 and (cc.status_new=='verified').all(),'Exact experiment 17 caches are required; inspect cache_replay_audit, no changed cohort.'
    assert (cc.n_reference_complete_new==cc.n_reference_complete_old).all() and (cc.n_R2_complete_new==cc.n_R2_complete_old).all()
    print('Exact cache support matches all 82 experiment-17 scenes.')
    tick(4)

def scaler_and_support(X):
    mu=X.mean(0,dtype='float64');sd=X.std(0,dtype='float64')
    active=sd>1e-7;sd=np.where(active,sd,1.)
    lo=X.min(0);hi=X.max(0);Z=((X-mu)/sd)[:,active]
    # constant predictors enforced by range test, not distance.
    if not active.any():Z=np.zeros((len(X),1))
    nn=NearestNeighbors(n_neighbors=CFG['knn_k'],algorithm='auto',n_jobs=1).fit(Z)
    def transform(A):return (A-mu)/sd
    def distance(A):
        z=transform(A)[:,active] if active.any() else np.zeros((len(A),1))
        if not len(A):return np.array([],float)
        return nn.kneighbors(z,return_distance=True)[0][:,-1]
    def inrange(A):
        tol=1e-6*np.maximum(1.,np.maximum(abs(lo),abs(hi)))
        return ((A>=lo-tol)&(A<=hi+tol)).all(1)
    return transform,distance,inrange
def metrics(obs,pred,base):
    if not len(obs):return dict(n=0,bias_K=np.nan,MAE_K=np.nan,RMSE_K=np.nan,median_abs_error_K=np.nan,baseline_MAE_K=np.nan,skill_vs_median=np.nan)
    err=obs-pred;mae=float(np.mean(abs(err)));bmae=float(np.mean(abs(obs-base)))
    return dict(n=len(obs),bias_K=float(np.mean(err)),MAE_K=mae,RMSE_K=float(np.sqrt(np.mean(err**2))),median_abs_error_K=float(np.median(abs(err))),baseline_MAE_K=bmae,skill_vs_median=1-mae/bmae if bmae>1e-9 else np.nan)
def fit_models(X,y,models,weights=None):
    standard,distance,inrange=scaler_and_support(X)
    trained={}
    for name in models:
        if name=='Ridge':
            m=Ridge(alpha=CFG['ridge_alpha']);m.fit(standard(X),y,sample_weight=weights);trained[name]=lambda A,m=m:m.predict(standard(A))
        elif name=='HGB':
            m=HistGradientBoostingRegressor(**CFG['hgb']);m.fit(X,y,sample_weight=weights);trained[name]=lambda A,m=m:m.predict(A)
        else:raise ValueError(name)
    if weights is None:baseline=float(np.median(y))
    else:
        z=np.argsort(y);baseline=float(y[z[np.searchsorted(np.cumsum(weights[z]),weights.sum()/2)]])
    return trained,distance,inrange,baseline
def predict_fold(fitted,F,L,valid,fold_id,offset=0):
    trained,distance,inrange,baseline=fitted
    test=test_masks[fold_id]&valid;target=r2mask&valid
    if test.sum()<CFG['min_test_cells']:return {}
    Xt=F[test];Xr=F[target];dtest=distance(Xt);rt=inrange(Xt);dr=distance(Xr);rr=inrange(Xr)
    cut=float(np.quantile(dtest,CFG['support_quantile']))
    supported_test=(dtest<=cut+1e-9)&rt;supported_R2=(dr<=cut+1e-9)&rr
    output={}
    for name,predict in trained.items():
        pt=predict(Xt)+offset;pr=predict(Xr)+offset if len(Xr) else np.array([])
        supp=metrics(L[test][supported_test],pt[supported_test],np.full(supported_test.sum(),baseline+offset))
        all_metrics=metrics(L[test],pt,np.full(len(pt),baseline+offset))
        cv=np.full((H,W),np.nan);cb=cv.copy();cp=cv.copy()
        cv[test]=np.where(supported_test,L[test]-pt,np.nan);cb[test]=np.where(supported_test,baseline+offset,np.nan);cp[test]=np.where(supported_test,pt,np.nan)
        predR=np.full((H,W),np.nan);predR[target]=np.where(supported_R2,pr,np.nan)
        distR=np.full((H,W),np.nan);distR[target]=dr
        rngR=np.full((H,W),np.nan);rngR[target]=rr.astype(float)
        output[name]=dict(oof_residual=cv,oof_prediction=cp,oof_baseline=cb,R2_prediction=predR,R2_distance=distR,R2_range=rngR,
            fold_info=dict(fold=fold_id,n_reference_test=int(test.sum()),n_target_complete=int(target.sum()),n_target_applicable=int(supported_R2.sum()),distance_q95=cut,**{'all_'+k:v for k,v in all_metrics.items()},**{'applicable_'+k:v for k,v in supp.items()}))
    return output
def patch_value(arr,cells):
    yy,xx=cells.T;v=arr[yy,xx];n=int(np.isfinite(v).sum())
    return n,float(np.nanmedian(v)) if n>=3 else np.nan,float(np.nanmedian(v)) if n==4 else np.nan
def fold_metrics(v,L,k):
    independent=gate_masks[k]&np.isfinite(v['oof_residual'])
    score=metrics(L[independent],v['oof_prediction'][independent],v['oof_baseline'][independent])
    eligible=score['n']>=CFG['min_independent_skill_cells'] and np.isfinite(score['skill_vs_median']) and score['skill_vs_median']>0
    return dict(**{'independent_'+k:v for k,v in score.items()},independent_skill_gate=bool(eligible))
def model_replay(frames):
    logs=[];foldrows=[];patchrows=[];r2replay=[]
    with progress(4,'Identical-model R2 and held-out placebo residuals',len(frames)) as tick,threadpool_limits(limits=2):
        for j,(sid,fr) in enumerate(frames.items(),1):
            F,L,valid,meta=[fr[k] for k in ['F','L','valid','meta']]
            results={'Ridge':{},'HGB':{}}
            for k in range(4):
                train=train_masks[k]&valid;test=test_masks[k]&valid
                log=dict(scene_id=sid,fold=k,n_train=int(train.sum()),n_test=int(test.sum()),status='insufficient')
                if train.sum()>=CFG['min_train_cells'] and test.sum()>=CFG['min_test_cells']:
                    assert not (train&r2mask).any() and not (train&test_masks[k]).any()
                    fitted=fit_models(F[train],L[train],list(results));out=predict_fold(fitted,F,L,valid,k)
                    for name,v in out.items():results[name][k]=v
                    log['status']='fitted'
                logs.append(log)
            for name,res in results.items():
                # Reconstruct the original experiment-17 R2 ensemble only as a numerical replay check.
                R=np.full((H,W),np.nan);count=np.zeros((H,W),int)
                if res:
                    stack=np.stack([x['R2_prediction'] for x in res.values()]);count=np.isfinite(stack).sum(0)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning);R=np.nanmedian(stack,axis=0)
                    R[count<CFG['min_applicable_folds']]=np.nan
                for yy,xx in r2_coords:r2replay.append(dict(scene_id=sid,model=name,row=int(yy),col=int(xx),n_applicable_folds=int(count[yy,xx]),predicted_LST_C=float(R[yy,xx])))
                for k in range(4):
                    v=res.get(k);refarr=v['oof_residual'] if v is not None else np.full((H,W),np.nan)
                    rarr=L-v['R2_prediction'] if v is not None else np.full((H,W),np.nan)
                    if v is not None:foldrows.append(dict(**meta,model=name,**v['fold_info'],**fold_metrics(v,L,k)))
                    # same model predicts R2 and every placebo in its own held-out fold
                    for pid,cells in [('R2',r2_coords)]+[(pid,c) for pid,c in patch_cells.items() if fold[c[0,0],c[0,1]]==k]:
                        n,res3,res4=patch_value(rarr if pid=='R2' else refarr,cells)
                        patchrows.append(dict(**meta,model=name,fold=k,patch_id=pid,n_supported_cells=n,residual_min3_K=res3,residual_all4_K=res4))
            if j%10==0 or j==len(frames):emit(pd.DataFrame(logs),'model_fit_audit')
            tick(j)
    return pd.DataFrame(logs),pd.DataFrame(foldrows),pd.DataFrame(patchrows),pd.DataFrame(r2replay)
def compare_replay(new,old,key,numeric,counts,label):
    a=new.merge(old,on=key,suffixes=('_new','_old'),validate='one_to_one')
    rows=[]
    for col in counts+numeric:
        x=a[col+'_new'].to_numpy(float);y=a[col+'_old'].to_numpy(float)
        valid=np.isfinite(x)&np.isfinite(y);support=int(np.sum(np.isfinite(x)!=np.isfinite(y)))
        mx=float(np.max(abs(x[valid]-y[valid]))) if valid.any() else 0.
        tol=0. if col in counts else CFG['replay_abs_temperature_tolerance_K']
        rows.append(dict(component=label,metric=col,n_new=len(new),n_old=len(old),n_common=len(a),n_support_mismatches=support,max_absolute_difference=mx,tolerance=tol,status='verified' if len(a)==len(new)==len(old) and support==0 and mx<=tol else 'mismatch'))
    return rows
with progress(4,'Replay archived fold models, then verify numerical identity',4) as tick:
    fitlogs,foldskills,patches,r2_replay=model_replay(frames);tick(1)
    emit(fitlogs,'model_fit_audit');emit(foldskills,'fold_skill_and_independent_quality_gate');emit(patches,'same_model_patch_residuals');emit(r2_replay,'experiment17_R2_ensemble_replay')
    old_folds=tab('17','spatial_fold_predictive_skill.csv',dtype={'scene_id':str});old_folds=old_folds[old_folds.method=='Same overpass']
    old_patches=tab('17','pseudo_patch_residuals.csv',dtype={'scene_id':str});old_patches=old_patches[old_patches.method=='Same overpass']
    old_r2=tab('17','R2_cell_predictions.csv',dtype={'scene_id':str});old_r2=old_r2[old_r2.method=='Same overpass']
    checks=compare_replay(foldskills,old_folds,['scene_id','model','fold'],['all_MAE_K','applicable_MAE_K','distance_q95'],['n_reference_test','n_target_complete','n_target_applicable','applicable_n'],'original fold')
    pp=patches[patches.patch_id!='R2'].rename(columns={'residual_min3_K':'residual_K'})
    checks+=compare_replay(pp,old_patches,['scene_id','model','fold','patch_id'],['residual_K'],['n_supported_cells'],'original placebo')
    checks+=compare_replay(r2_replay,old_r2,['scene_id','model','row','col'],['predicted_LST_C'],['n_applicable_folds'],'original R2 ensemble')
    replay=pd.DataFrame(checks);emit(replay,'experiment17_numerical_replay_audit');display(replay)
    assert (replay.status=='verified').all(),'Numerical replay mismatch with 17; review software versions/cache or rerun environment. Do not interpret a different model.'
    tick(4)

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

with progress(7,'Publication-quality support and paired persistence figures',5) as tick:
    primary=CONFIGS[0][0];colors={'Day':'#b24836','Night':'#345d8b'}
    # 1. Fixed geometry and independent quality-gate subset.
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
    im=ax.imshow(np.where(refmask,fold,np.nan),cmap=mpl.colors.ListedColormap(['#4477aa','#66aa99','#ddaa33','#aa6677']),vmin=0,vmax=3,interpolation='nearest')
    yy,xx=np.where(placebo_union);ax.scatter(xx,yy,s=7,color='black',alpha=.6,label='Fixed placebo cells')
    yy,xx=np.where(np.logical_or.reduce(gate_masks));ax.scatter(xx,yy,s=8,facecolors='none',edgecolors='white',linewidths=.55,label='Independent skill cells')
    ax.scatter(r2_coords[:,1],r2_coords[:,0],marker='s',s=90,facecolors='none',edgecolors='#cc3311',linewidths=2,label='R2')
    ax.set(title='Geometry frozen from experiment 17',xlabel='90 m column',ylabel='90 m row');ax.legend(loc='upper left',fontsize=8)
    fig.colorbar(im,ax=ax,ticks=range(4),shrink=.8,label='Spatial fold');savefig(fig,'Fig18_01_placebo_and_independent_skill_geometry');tick(1)
    # 2. Eligible scene-fold counts and matched longitudinal placebos.
    z=gate_summary[gate_summary.analysis==primary]
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
    stages=['n_scene_fold_combinations','after_model_fit','after_independent_count','after_quality_gate','after_placebo_support','after_R2_support']
    labs=['Planned','Fit','Independent\ncount','Positive\nskill','Placebo\nsupport','R2\nsupport']
    for ax,ill in zip(axes,['Day','Night']):
        for _,r in z[z.illumination==ill].iterrows():
            ax.plot(range(len(stages)),[r[c] for c in stages],marker='o',label=r.period)
        ax.set_xticks(range(len(stages)),labs,rotation=12,ha='right');ax.set_ylabel('Scene-fold combinations');ax.set_title(ill);ax.legend(fontsize=8)
    fig.suptitle('Primary quality and applicability gates (folds are not independent replicates)');savefig(fig,'Fig18_02_support_waterfall');tick(2)
    # 3. Longitudinal paired contrasts per placebo; one score per patch on its common dates.
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharey=True,layout='constrained')
    for i,ill in enumerate(['Day','Night']):
        for j,pg in enumerate(PERIODS):
            ax=axes[i,j];u=pair_summary[(pair_summary.analysis==primary)&(pair_summary.illumination==ill)&(pair_summary.period_group==pg)&pair_summary.eligible]
            fs=fold_summary[(fold_summary.analysis==primary)&(fold_summary.illumination==ill)&(fold_summary.period_group==pg)]
            for k in range(4):
                v=u[u.fold==k].median_month_R2_minus_placebo_K.to_numpy(float)
                ok=bool(fs.loc[fs.fold==k,'paired_benchmark_supported'].iloc[0])
                if len(v):
                    jitter=np.linspace(-.15,.15,len(v));ax.scatter(k+jitter,np.sort(v),s=13,alpha=.55,color=colors[ill] if ok else '.65')
                    if ok:ax.scatter(k,np.median(v),marker='D',s=44,color='black',zorder=4)
                ax.text(k,.02,f'n={len(v)}',ha='center',va='bottom',transform=ax.get_xaxis_transform(),fontsize=8)
            ax.axhline(0,color='.45',lw=.8);ax.set(xticks=range(4),xlabel='Spatial fold',title=f'{ill} | {pg}')
            if j==0:ax.set_ylabel('Median monthly paired R2 − placebo (K)')
    fig.suptitle('Longitudinal placebo contrasts on each pair’s exact shared acquisition dates');savefig(fig,'Fig18_03_matched_longitudinal_placebo_contrasts');tick(3)
    # 4. Complete-panel persistence distributions; skip unsupported panels explicitly.
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharey=True,layout='constrained')
    for i,ill in enumerate(['Day','Night']):
        for j,pg in enumerate(PERIODS):
            ax=axes[i,j];u=panel_scores[(panel_scores.analysis==primary)&(panel_scores.illumination==ill)&(panel_scores.period_group==pg)]
            for k in range(4):
                v=u[u.fold==k];p=v[v.patch_id!='R2'];r=v[v.patch_id=='R2']
                if len(p):
                    ax.scatter(k+np.linspace(-.15,.15,len(p)),np.sort(p.fraction_positive_months),color='.5',alpha=.6,s=14)
                    ax.scatter(k,r.fraction_positive_months,marker='D',color=colors[ill],s=54,zorder=4)
            if not len(u):ax.text(.5,.5,'No complete panel meets support',transform=ax.transAxes,ha='center',fontsize=9)
            ax.set(ylim=(-.05,1.05),xticks=range(4),xlabel='Spatial fold',title=f'{ill} | {pg}')
            if j==0:ax.set_ylabel('Fraction of positive centered months')
    fig.suptitle('Complete common-date panels: R2 (diamonds) and placebo persistence');savefig(fig,'Fig18_04_complete_panel_persistence');tick(4)
    # 5. Sensitivity, all supported fold medians (no combined p-values).
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),layout='constrained')
    for ax,ill in zip(axes,['Day','Night']):
        u=aggregate[(aggregate.illumination==ill)&(aggregate.period_group=='2022–26 overall')]
        for j,c in enumerate(CONFIGS):
            r=u[u.analysis==c[0]]
            if len(r) and bool(r.paired_summary_supported.iloc[0]):
                v=r.iloc[0];ax.plot([v.min_fold_paired_delta_K,v.max_fold_paired_delta_K],[j,j],color='.5',lw=2);ax.scatter(v.median_fold_paired_delta_K,j,color=colors[ill],s=60)
                ax.annotate(f'{int(v.n_supported_paired_folds)} folds',(v.median_fold_paired_delta_K,j),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
            else:ax.text(.5,j,'Insufficient fold support',transform=ax.get_yaxis_transform(),ha='center',color='.45',fontsize=8)
        ax.set_yticks(range(len(CONFIGS)),[x[0] for x in CONFIGS],fontsize=8);ax.invert_yaxis();ax.axvline(0,color='.5',ls='--');ax.set_xlabel('Equal-weight fold median paired contrast (K)');ax.set_title(ill)
    fig.suptitle('Sensitivity of 2022–26 conditional thermal persistence');savefig(fig,'Fig18_05_longitudinal_sensitivity');tick(5)

def records(df):return json.loads(df.to_json(orient='records',date_format='iso'))
with progress(8,'Final support audit and checksummed archive',5) as tick:
    assert not (refmask&r2mask).any() and not (placebo_union&r2mask).any()
    assert all(not (q&placebo_union).any() for q in gate_masks)
    assert (replay.status=='verified').all()
    primary_summary=aggregate[aggregate.analysis==CONFIGS[0][0]]
    summary=dict(protocol=CFG,verified_pairs=len(frames),verified_primary_pairs=sum(f['meta']['primary_gap'] for f in frames.values()),n_fixed_placebos=len(patch_cells),n_independent_skill_cells=int(np.logical_or.reduce(gate_masks).sum()),
        numerical_replay=records(replay),primary_fold_results=records(fold_summary[fold_summary.analysis==CONFIGS[0][0]]),primary_aggregate=records(primary_summary),all_sensitivities=records(aggregate),support_waterfall=records(gate_summary),common_gated_model_aggregate=records(aggregate_folds(common_fold)),
        interpretation='Same fitted fold/acquisition model predicts R2 and fixed placebo, independent non-placebo skill gate, exact common eligible dates per pair, daily then equal year-month medians. Fold-level and complete-panel descriptive summaries only; folds and patches not independent. Missing support is not absence of residual. Only 2022–26 HLS-near-date sample, no pre-disturbance prediction or combustion attribution. Placebo patches are not verified combustion-free.')
    (work/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (work/'software_versions.json').write_text(json.dumps({p:version(p) for p in ['numpy','pandas','matplotlib','rasterio','scipy','scikit-learn']},indent=2));tick(1)

assert len(frames)==82 and audit.status.eq('verified').all()
assert len(patch_cells)==176 and len(plan)==82 and plan.primary_gap.sum()==68
