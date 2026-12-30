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
    import pvlib

    experiment='17'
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

    assert CFG==config
    for sub in ['figures','rasters']:(work/sub).mkdir(parents=True,exist_ok=True)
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
    emit(pd.DataFrame(geometry),'fixed_pseudo_patch_geometry')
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
    lon,lat=c4['garla_lonlat'];pos=pvlib.solarposition.get_solarposition(pd.DatetimeIndex(plan.datetime_utc),lat,lon)
    plan['solar_azimuth_deg']=pos.azimuth.to_numpy();plan['solar_elevation_calculated_deg']=pos.elevation.to_numpy()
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
    if not frames:raise RuntimeError('No verified optical/thermal cache pairs. Verify original cache location; do not interpret as zero anomaly.')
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
def aggregate_scene(meta,method,name,L,valid,res,foldrows,cellrows,patchrows):
    # reference controls use exactly one held-out model per cell; R2 uses the median
    # of at least three eligible fold predictions. No choice depends on R2 temperature.
    nfold=len(res);R=np.full((H,W),np.nan);count=np.zeros((H,W),int);oof=np.full((H,W),np.nan);pred=oof.copy();base=oof.copy()
    if res:
        stack=np.stack([x['R2_prediction'] for x in res]);count=np.isfinite(stack).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);R=np.nanmedian(stack,axis=0)
        R[count<CFG['min_applicable_folds']]=np.nan
        for x in res:
            v=np.isfinite(x['oof_residual']);assert not np.isfinite(oof[v]).any();oof[v]=x['oof_residual'][v];pred[v]=x['oof_prediction'][v];base[v]=x['oof_baseline'][v]
            foldrows.append(dict(**meta,method=method,model=name,n_fitted_folds=nfold,**x['fold_info']))
    vr=np.isfinite(R)&r2mask&valid;v=np.isfinite(oof)
    refskill=metrics(L[v],pred[v],base[v]);ref_n=int((refmask&valid).sum())
    for y,x in r2_coords:
        cellrows.append(dict(**meta,method=method,model=name,row=int(y),col=int(x),valid_features_and_LST=bool(valid[y,x]),n_applicable_folds=int(count[y,x]),observed_LST_C=float(L[y,x]) if valid[y,x] else np.nan,predicted_LST_C=float(R[y,x]),residual_K=float(L[y,x]-R[y,x]) if vr[y,x] else np.nan))
    bench=[]
    for pid,cells in patch_cells.items():
        yy,xx=cells.T;values=oof[yy,xx];k=int(np.isfinite(values).sum())
        residual=float(np.nanmedian(values)) if k>=CFG['patch_min_cells'] else np.nan
        if np.isfinite(residual):bench.append(residual)
        patchrows.append(dict(**meta,method=method,model=name,patch_id=pid,fold=int(fold[yy[0],xx[0]]),n_supported_cells=k,residual_K=residual))
    r=float(np.median((L-R)[vr])) if vr.sum()>=CFG['patch_min_cells'] else np.nan
    okbench=len(bench)>=CFG['min_benchmark_patches']
    median=float(np.median(bench)) if okbench else np.nan
    percentile=float((np.sum(np.array(bench)<r)+.5*np.sum(np.array(bench)==r))/len(bench)*100) if okbench and np.isfinite(r) else np.nan
    skill_ok=bool(np.isfinite(refskill['skill_vs_median']) and refskill['skill_vs_median']>0)
    supported=bool(np.isfinite(r) and okbench and skill_ok and nfold>=CFG['min_applicable_folds'])
    return dict(**meta,method=method,model=name,n_fitted_folds=nfold,n_R2_complete=int((r2mask&valid).sum()),n_R2_applicable=int(vr.sum()),n_reference_complete=ref_n,n_reference_applicable=int(v.sum()),n_applicable_pseudo_patches=len(bench),R2_residual_K=r,
        R2_observed_paired_median_C=float(np.median(L[vr])) if vr.any() else np.nan,R2_predicted_paired_median_C=float(np.median(R[vr])) if vr.any() else np.nan,reference_patch_median_residual_K=median,R2_minus_reference_patch_median_K=r-median if np.isfinite(r) and okbench else np.nan,
        R2_patch_percentile=percentile,reference_patch_q05_K=float(np.quantile(bench,.05)) if okbench else np.nan,reference_patch_q95_K=float(np.quantile(bench,.95)) if okbench else np.nan,
        **{'reference_'+k:v for k,v in refskill.items()},positive_reference_skill=skill_ok,interpretation_supported=supported)
with progress(4,'Buffered spatial cross-validation: same-acquisition Ridge and HGB',len(frames)) as tick:
    scene_rows=[];fold_rows=[];cell_rows=[];patch_rows=[];fit_audit=[]
    with threadpool_limits(limits=2):
        for j,(sid,fr) in enumerate(frames.items(),1):
            F,L,valid,meta=[fr[k] for k in ['F','L','valid','meta']]
            results={'Ridge':[],'HGB':[]}
            for k in range(4):
                train=train_masks[k]&valid;test=test_masks[k]&valid
                log=dict(scene_id=sid,method='Same overpass',fold=k,n_train=int(train.sum()),n_test=int(test.sum()),status='insufficient')
                if train.sum()>=CFG['min_train_cells'] and test.sum()>=CFG['min_test_cells']:
                    assert not (train&r2mask).any()
                    fitted=fit_models(F[train],L[train],list(results))
                    out=predict_fold(fitted,F,L,valid,k)
                    for name,vv in out.items():results[name].append(vv)
                    log['status']='fitted'
                fit_audit.append(log)
            for name,res in results.items():scene_rows.append(aggregate_scene(meta,'Same overpass',name,L,valid,res,fold_rows,cell_rows,patch_rows))
            if j%5==0 or j==len(frames):emit(pd.DataFrame(scene_rows),'scene_residual_summary_partial');emit(pd.DataFrame(fit_audit),'model_fit_audit')
            tick(j)
    print('Same-overpass models completed for',len(frames),'cache-verified scenes.')

def pooled_features(fr):
    F=fr['F'];w=fr['weather']
    return np.concatenate([F,np.broadcast_to(w,(H,W,len(w)))],axis=-1).astype('float32')
with progress(5,'Independent leave-year-and-spatial-block-out HGB with weather',4) as tick:
    eligible={s:f for s,f in frames.items() if f['meta']['primary_gap'] and f['meta']['weather_complete'] and np.isfinite(f['weather']).all()}
    groups=sorted(set((int(f['meta']['year']),f['meta']['illumination']) for f in eligible.values()))
    print('Weather-complete primary observations:',len(eligible),'year/illumination groups:',len(groups))
    tick(1)
    with progress(5,'Pooled held-out-year and spatial-fold model fits',max(1,len(groups)*4)) as tfold,threadpool_limits(limits=2):
        j=0
        for held_year,illum in groups:
            held={s:f for s,f in eligible.items() if int(f['meta']['year'])==held_year and f['meta']['illumination']==illum}
            other={s:f for s,f in eligible.items() if int(f['meta']['year'])!=held_year and f['meta']['illumination']==illum}
            pred_by_scene={s:[] for s in held}
            for k in range(4):
                XX=[];YY=[];WW=[];train_dates=[];train_years=set()
                for sid,fr in other.items():
                    mask=train_masks[k]&fr['valid']
                    if mask.sum()<CFG['min_train_cells']:continue
                    assert not (mask&r2mask).any() and int(fr['meta']['year'])!=held_year
                    n=int(mask.sum());XX.append(pooled_features(fr)[mask]);YY.append(fr['L'][mask]-fr['weather'][0]);WW.append(np.full(n,1./n));train_dates.append(sid);train_years.add(int(fr['meta']['year']))
                info=dict(method='Year and spatial holdout',fold=k,held_year=held_year,illumination=illum,n_train_dates=len(train_dates),n_train_years=len(train_years),n_train=sum(len(x) for x in YY),status='insufficient')
                if len(train_dates)>=CFG['min_pooled_training_dates'] and len(train_years)>=CFG['min_pooled_training_years']:
                    X=np.concatenate(XX);y=np.concatenate(YY);weights=np.concatenate(WW);weights*=len(weights)/weights.sum()
                    fitted=fit_models(X,y,['HGB'],weights)
                    for sid,fr in held.items():
                        out=predict_fold(fitted,pooled_features(fr),fr['L'],fr['valid'],k,offset=fr['weather'][0])
                        if 'HGB' in out:pred_by_scene[sid].append(out['HGB'])
                    info['status']='fitted'
                fit_audit.append(info);j+=1;tfold(j)
            for sid,fr in held.items():scene_rows.append(aggregate_scene(fr['meta'],'Year and spatial holdout','HGB',fr['L'],fr['valid'],pred_by_scene[sid],fold_rows,cell_rows,patch_rows))
            emit(pd.DataFrame(scene_rows),'scene_residual_summary_partial');emit(pd.DataFrame(fit_audit),'model_fit_audit')
    tick(3)
    scenes=pd.DataFrame(scene_rows);foldskills=pd.DataFrame(fold_rows);cells=pd.DataFrame(cell_rows);patches=pd.DataFrame(patch_rows)
    emit(scenes,'scene_residual_summary');emit(foldskills,'spatial_fold_predictive_skill');emit(cells,'R2_cell_predictions');emit(patches,'pseudo_patch_residuals');emit(pd.DataFrame(fit_audit),'model_fit_audit')
    tick(4)

def make_summaries(scenes):
    # Identical matches in both cutoff summaries; not independent samples.
    subsets={'Primary ≤72 h':scenes[scenes.primary_gap], 'Sensitivity ≤8 days':scenes[scenes.method=='Same overpass']}
    counts=[];monthly=[]
    for sample,z in subsets.items():
        keys=['method','model','illumination','period']
        for group,g in z.groupby(keys,sort=True):
            good=g[g.interpretation_supported];app=g[g.R2_residual_K.notna()]
            counts.append(dict(sample=sample,**dict(zip(keys,group)),n_verified_scenes=len(g),n_R2_applicable=len(app),n_with_10_pseudo_patches=int((g.n_applicable_pseudo_patches>=CFG['min_benchmark_patches']).sum()),n_positive_reference_skill=int(g.positive_reference_skill.sum()),n_interpretation_supported=len(good),n_supported_months=good.month.nunique(),median_reference_MAE_K=g.reference_MAE_K.median(),median_reference_skill=g.reference_skill_vs_median.median(),median_reference_applicable_fraction=(g.n_reference_applicable/g.n_reference_complete.replace(0,np.nan)).median(),median_R2_applicable_cells=g.n_R2_applicable.median()))
            for month,m in good.groupby('month'):
                monthly.append(dict(sample=sample,**dict(zip(keys,group)),month=month,year=int(m.year.iloc[0]),n_dates=len(m),median_R2_residual_K=m.R2_residual_K.median(),median_reference_centered_residual_K=m.R2_minus_reference_patch_median_K.median(),median_R2_patch_percentile=m.R2_patch_percentile.median(),median_reference_MAE_K=m.reference_MAE_K.median(),fraction_dates_above_patch_q95=(m.R2_residual_K>m.reference_patch_q95_K).mean()))
    M=pd.DataFrame(monthly,columns=['sample','method','model','illumination','period','month','year','n_dates','median_R2_residual_K','median_reference_centered_residual_K','median_R2_patch_percentile','median_reference_MAE_K','fraction_dates_above_patch_q95'])
    keys=['sample','method','model','illumination','period']
    pcols=keys+['n_months','n_years','n_dates','median_month_R2_residual_K','median_month_reference_centered_K','median_month_patch_percentile','median_month_reference_MAE_K','n_positive_centered_months','median_month_fraction_above_patch_q95']
    P=[]
    for key,g in M.groupby(keys):
        P.append(dict(zip(keys,key),n_months=len(g),n_years=g.year.nunique(),n_dates=int(g.n_dates.sum()),median_month_R2_residual_K=g.median_R2_residual_K.median(),median_month_reference_centered_K=g.median_reference_centered_residual_K.median(),median_month_patch_percentile=g.median_R2_patch_percentile.median(),median_month_reference_MAE_K=g.median_reference_MAE_K.median(),n_positive_centered_months=int((g.median_reference_centered_residual_K>0).sum()),median_month_fraction_above_patch_q95=g.fraction_dates_above_patch_q95.median()))
    return pd.DataFrame(counts),M,pd.DataFrame(P,columns=pcols)
with progress(6,'Support-first summaries: equal calendar-month weight and paired sensitivities',5) as tick:
    coverage,monthly,period=make_summaries(scenes)
    emit(coverage,'support_and_skill_summary');emit(monthly,'supported_monthly_residuals');emit(period,'supported_period_residuals')
    # Calendar-month overlap: equal weight to month-of-year within each period,
    # after equal weighting of supported year-months. No extrapolation across seasons.
    mm=monthly.copy();mm['calendar_month']=pd.to_datetime(mm.month,format='%Y-%m',errors='raise').dt.month if len(mm) else pd.Series(dtype=int)
    mkeys=['sample','method','model','illumination','calendar_month']
    if len(mm):
        cal=mm.groupby(mkeys+['period'],as_index=False).agg(centered_K=('median_reference_centered_residual_K','median'),raw_K=('median_R2_residual_K','median'),n_year_months=('month','size'),n_dates=('n_dates','sum'))
        a=cal[cal.period=='2022–23'].drop(columns='period');b=cal[cal.period=='2024–26'].drop(columns='period')
        compare=a.merge(b,on=mkeys,suffixes=('_2022_23','_2024_26'),validate='one_to_one')
        compare['later_minus_earlier_centered_K']=compare.centered_K_2024_26-compare.centered_K_2022_23
        compare['later_minus_earlier_raw_K']=compare.raw_K_2024_26-compare.raw_K_2022_23
    else:compare=pd.DataFrame(columns=mkeys+['centered_K_2022_23','centered_K_2024_26','raw_K_2022_23','raw_K_2024_26','n_year_months_2022_23','n_year_months_2024_26','later_minus_earlier_centered_K','later_minus_earlier_raw_K'])
    emit(compare,'common_calendar_month_period_comparison')
    cc=compare.groupby(mkeys[:-1],as_index=False).agg(n_common_calendar_months=('calendar_month','nunique'),median_later_minus_earlier_centered_K=('later_minus_earlier_centered_K','median'),median_later_minus_earlier_raw_K=('later_minus_earlier_raw_K','median'))
    emit(cc,'common_calendar_month_period_summary')
    tick(2)
    # Strict common support across Ridge and HGB. Compare exactly the same dates.
    z=scenes[(scenes.method=='Same overpass')&scenes.primary_gap&scenes.interpretation_supported]
    cols=['scene_id','illumination','period','month','R2_residual_K','R2_minus_reference_patch_median_K','R2_patch_percentile','reference_MAE_K']
    a=z[z.model=='Ridge'][cols];b=z[z.model=='HGB'][cols]
    common=a.merge(b,on=cols[:4],suffixes=('_ridge','_hgb'),validate='one_to_one')
    emit(common,'same_overpass_common_model_support')
    # Held-out-year versus same-overpass HGB: same dates and support, no model selection.
    b=scenes[(scenes.method=='Year and spatial holdout')&scenes.interpretation_supported][cols]
    a=scenes[(scenes.method=='Same overpass')&(scenes.model=='HGB')&scenes.primary_gap&scenes.interpretation_supported][cols]
    emit(a.merge(b,on=cols[:4],suffixes=('_same_overpass','_year_holdout'),validate='one_to_one'),'common_temporal_transfer_support')
    tick(4)
    display(coverage[coverage['sample']=='Primary ≤72 h'])
    display(period[period['sample']=='Primary ≤72 h'])
    tick(5)

with progress(7,'Publication-quality spatial exclusion, support and residual diagnostics',5) as tick:
    from matplotlib.colors import ListedColormap
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
    im=ax.imshow(np.where(refmask,fold,np.nan),cmap=ListedColormap(['#4477aa','#66aa99','#ddaa33','#aa6677']),vmin=0,vmax=3,interpolation='nearest')
    for pid,xy in patch_cells.items():
        yy,xx=xy.T;ax.scatter(xx,yy,s=6,color='black',alpha=.48)
    ax.scatter(r2_coords[:,1],r2_coords[:,0],marker='s',s=75,facecolors='none',edgecolors='#cc3311',linewidths=2,label='R2 (never fit)')
    yy,xx=np.where((regions>0)&~r2mask);ax.scatter(xx,yy,marker='x',s=15,color='#555555',label='Other prior regions')
    ax.set(title='Frozen spatial blocks and translated four-cell pseudo-targets',xlabel='90 m column',ylabel='90 m row');ax.legend(loc='upper left',fontsize=8)
    cb=fig.colorbar(im,ax=ax,ticks=range(4),shrink=.8);cb.set_label('Held-out fold');savefig(fig,'Fig17_01_spatial_folds_and_pseudo_targets');tick(1)
    z=coverage[coverage['sample']=='Primary ≤72 h'].copy()
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,ill in zip(axes,['Day','Night']):
        q=z[z.illumination==ill].copy();q['label']=q.method.str.replace('Year and spatial holdout','Year+space',regex=False).str.replace('Same overpass','Same pass',regex=False)+' '+q.model+'\n'+q.period
        x=np.arange(len(q));ax.bar(x,q.n_verified_scenes,color='#d1d5db',label='Verified pairs');ax.bar(x,q.n_R2_applicable,color='#81a9c5',label='R2 in domain');ax.bar(x,q.n_interpretation_supported,color='#236b57',label='Skill + patch benchmark')
        ax.set_xticks(x,q.label,rotation=35,ha='right',fontsize=8);ax.set(title=ill,ylabel='Acquisition count');ax.legend(fontsize=8)
    fig.suptitle('Applicability and predictive-skill gates (primary optical-gap sample)');savefig(fig,'Fig17_02_support_and_predictive_skill');tick(2)
    q=scenes[(scenes.method=='Same overpass')&(scenes.model=='HGB')&scenes.primary_gap].copy()
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    for ax,ill in zip(axes,['Day','Night']):
        u=q[q.illumination==ill].sort_values('datetime_utc');x=pd.to_datetime(u.datetime_utc,utc=True)
        a=u.interpretation_supported.to_numpy(bool)
        if a.any():
            ax.vlines(x[a],u.reference_patch_q05_K.to_numpy()[a],u.reference_patch_q95_K.to_numpy()[a],color='#9aa5b1',alpha=.65,label='Reference pseudo-patch 5–95%')
            ax.scatter(x[a],u.R2_residual_K.to_numpy()[a],s=28,c='#b24836',label='Supported R2 residual',zorder=3)
        b=(~a)&u.R2_residual_K.notna().to_numpy()
        if b.any():ax.scatter(x[b],u.R2_residual_K.to_numpy()[b],marker='x',color='.45',label='Residual with insufficient skill/benchmark')
        if not len(u):ax.text(.5,.5,'No verified scenes',transform=ax.transAxes,ha='center')
        elif not a.any():ax.text(.02,.9,'No scenes meet all interpretation gates',transform=ax.transAxes,ha='left',fontsize=9)
        ax.axhline(0,color='.45',lw=.8);ax.set(title=ill,ylabel='Observed − predicted LST (K)')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,loc='best')
    fig.suptitle('Same-overpass HGB residuals relative to spatially held-out pseudo-targets');savefig(fig,'Fig17_03_R2_temporal_residuals_and_reference_patch_distribution');tick(3)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    p=period[period['sample']=='Primary ≤72 h'];models=[('Same overpass','Ridge'),('Same overpass','HGB'),('Year and spatial holdout','HGB')]
    for ax,ill in zip(axes,['Day','Night']):
        for i,(meth,mod) in enumerate(models):
            u=p[(p.illumination==ill)&(p.method==meth)&(p.model==mod)]
            x=np.array([0 if v=='2022–23' else 1 for v in u.period],float)+(i-1)*.15
            ax.scatter(x,u.median_month_reference_centered_K,s=60,label=meth+' '+mod)
            for xx,v,n in zip(x,u.median_month_reference_centered_K,u.n_months):ax.annotate(f'{n} mo',(xx,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
        ax.axhline(0,color='.4',lw=.8);ax.set(xlim=(-.5,1.5),xticks=[0,1],xticklabels=['2022–23','2024–26'],title=ill,ylabel='Median monthly R2 − reference residual (K)')
        if not len(p[p.illumination==ill]):ax.text(.5,.5,'No interpretation-supported months',transform=ax.transAxes,ha='center')
        ax.legend(fontsize=8)
    fig.suptitle('Period residuals: same-pass and independent year-holdout models');savefig(fig,'Fig17_04_supported_period_residuals');tick(4)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    for ax,ill in zip(axes,['Day','Night']):
        u=q[q.illumination==ill]
        if len(u):
            x=u.reference_MAE_K;y=u.reference_baseline_MAE_K;good=u.interpretation_supported
            ax.scatter(x[~good],y[~good],c='.55',alpha=.7,label='Not interpretation-supported')
            ax.scatter(x[good],y[good],c='#236b57',alpha=.85,label='Supported')
            finite=np.asarray(pd.concat([x,y]).dropna(),float);lim=max(1.,np.max(finite)) if len(finite) else 1.
            ax.plot([0,lim],[0,lim],ls='--',c='.5',label='Equal MAE');ax.set(xlim=(0,lim*1.05),ylim=(0,lim*1.05))
        ax.set(title=ill,xlabel='Spatial out-of-fold HGB MAE (K)',ylabel='Training-median baseline MAE (K)')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig.suptitle('Predictive skill on the same applicable held-out reference pixels');savefig(fig,'Fig17_05_reference_predictive_skill');tick(5)

def records(df):return json.loads(df.to_json(orient='records',date_format='iso'))
with progress(8,'Final support audit and checksummed archive',5) as tick:
    assert not (refmask&r2mask).any() and all(not (q&r2mask).any() for q in train_masks)
    primary=coverage[coverage['sample']=='Primary ≤72 h'];period_primary=period[period['sample']=='Primary ≤72 h']
    summary=dict(protocol=CFG,full_thermal_sample=len(obs),optically_matched_sample=len(plan),primary_max_72h_dates=int(plan.primary_gap.sum()),verified_cache_pairs=len(frames),verified_primary_pairs=sum(f['meta']['primary_gap'] for f in frames.values()),weather_complete_primary_pairs=len(eligible),cache_status=records(audit.groupby('status').size().reset_index(name='n')),n_reference_cells=int(refmask.sum()),n_fixed_pseudo_patches=len(patch_cells),features=FEATURES,pooled_weather_features=WEATHER,
         primary_support=records(primary),primary_supported_periods=records(period_primary),common_calendar_month_period_summary=records(cc),sensitivity_support=records(coverage[coverage['sample']=='Sensitivity ≤8 days']),sensitivity_periods=records(period[period['sample']=='Sensitivity ≤8 days']),
         interpretation='Only 2022–26 near-date HLS matches; not a pre-disturbance comparison. Same-overpass models condition on scene-wide weather implicitly. Pooled model leaves out year and spatial fold and includes explicit weather. Residuals are descriptive and only interpretation-supported with adequate R2 applicability, ≥10 reference pseudo-patches and positive reference MAE skill. No combustion attribution. Lack of support is not absence of anomaly.')
    (work/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (work/'software_versions.json').write_text(json.dumps({p:version(p) for p in ['numpy','pandas','matplotlib','rasterio','scipy','scikit-learn','pvlib']},indent=2))
    partial=work/'scene_residual_summary_partial.csv'
    if partial.exists():partial.unlink()
    tick(1)

assert len(frames)==82 and audit.status.eq('verified').all()
assert len(patch_cells)==176 and len(plan)==82 and plan.primary_gap.sum()==68
