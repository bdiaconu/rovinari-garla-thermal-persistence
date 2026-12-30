"""Recheck the manuscript's rounded values against preserved archived CSV/JSON.
Run from the package directory: python verify_claims.py
Python 3 standard library only. Does not execute experiments or modify evidence.
"""
import csv,json,hashlib,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence'
checks=[]
def read(e,f):
    return list(csv.DictReader((E/e/f).open(encoding='utf-8-sig',newline='')))
def num(x):
    try:return float(x)
    except (TypeError,ValueError):return None
def check(loc,e,f,selector,field,expected,actual,tol=0):
    if expected is None:ok=actual is None or actual==''
    elif isinstance(expected,bool):ok=str(actual).lower()==str(expected).lower()
    elif isinstance(expected,(int,float)):ok=num(actual) is not None and abs(num(actual)-expected)<=tol+max(abs(expected),abs(num(actual)),1e-300)*1e-12
    else:ok=str(expected)==str(actual)
    checks.append(dict(location=loc,experiment=e,member=f,selector=json.dumps(selector,ensure_ascii=False),field=field,reported=expected,archived=actual,tolerance=tol,status='PASS' if ok else 'REVIEW'))
def row(loc,e,f,s,fields):
    rows=[r for r in read(e,f) if all(str(r[k])==str(v) for k,v in s.items())]
    if len(rows)!=1:
        checks.append(dict(location=loc,experiment=e,member=f,selector=json.dumps(s,ensure_ascii=False),field='row identification',reported=1,archived=len(rows),tolerance=0,status='REVIEW'));return
    for field,v in fields.items():
        value,tol=v if isinstance(v,tuple) else (v,0)
        check(loc,e,f,s,field,value,rows[0][field],tol)
def summary(loc,e,fields):
    d=json.loads((E/e/'summary.json').read_text())
    for k,v in fields.items():
        value,tol=v if isinstance(v,tuple) else (v,0)
        check(loc,e,'summary.json',{},k,value,d[k],tol)
def calc(loc,e,f,s,field,expected,actual,tol=0):
    check(loc,e,f,s,field,expected,actual,tol)
def round2(v):return (v,.005)
def round3(v):return (v,.0005)
def pct1(v):return (v/100,.0005)
# Main §3.1
summary('M3.1 discovery','01',dict(qualified_dates=15,candidate_regions=8,candidate_cells=37))
row('M3.1 discovery','01','garla_candidate_regions.csv',dict(candidate_id=2),dict(n_grid_cells=4,median_score_K=round2(5.14),mean_recurrence_gt_5K=pct1(56.7)))
for period,season,years,dates,med in [('Post','Winter',3,12,3.33),('Pre','Winter',0,0,None),('Pre','Summer',4,23,.71),('Post','Summer',4,57,3.59)]:
    row('M3.1 seasonal persistence','02','period_season_summary.csv',dict(candidate_id=2,period=period,season=season),dict(n_supported_years=years,n_valid_dates=dates,median_of_year_medians_K=None if med is None else round2(med)))
for model,v in [('NDVI',3.42),('Optical',3.22),('Optical+DSM',3.35)]:
    row('M3.1 adjusted winter persistence','04','model_period_season_summary.csv',dict(candidate_id=2,model=model,scope='Common-all-three',period='Post',season='Winter'),dict(median_year_medians_K=round2(v)))
for source,scope,n,step,bic in [('Landsat','Optical+DSM',87,3.35,None),('ECOSTRESS','Near',52,1.07,-1.80)]:
    fields=dict(n=n,step_K=round2(step))
    if bic is not None:fields['bic_gain_vs_no_break']=round2(bic)
    row('M3.1 / S2 exploratory scan','09','change_point_scan_summary.csv',dict(source=source,scope=scope,candidate_id=2,illumination='Day',series_kind='Frozen',model='Primary'),fields)
summary('M3.1 disjoint date holdout','10',dict(prior_excluded_dates=312,eligible_new_dates=170,planned_probe_dates=159,qualified_new_dates=63,new_R2_supported_dates=51,validated_disjoint_dates=True))
row('M3.1 new-only step','10','change_point_scan_summary.csv',dict(dataset='New only',candidate_id=2,model='Primary'),dict(n=51,n_before=22,n_after=29,step_K=round2(2.56),bic_gain_vs_no_break=round2(69.42),bic_gain_vs_continuous_trend=round2(13.68),rmse_null_K=round3(1.329),rmse_step_K=round3(.623),last_before_date='2020-10-17',first_after_date='2021-04-11',bracket_days=176))
for ds,n,step in [('Old only',34,3.27),('Combined',85,2.84)]:
    row('S2 old / combined dates','10','change_point_scan_summary.csv',dict(dataset=ds,candidate_id=2,model='Primary'),dict(n=n,step_K=round2(step)))
# Complete Table S1 (including all missing entries and the distinct timing convention).
for model,amp,bic,fit,cv,interior,a,b in [
    ('No change',None,71.20,1.329,1.817,None,None,None),
    ('Trend',None,15.46,.740,.956,None,None,None),
    ('Step',2.563,1.78,.623,1.104,0,'2020-10-17','2021-04-11'),
    ('Linear ramp',2.716,0,.589,.712,4,'2020-08-24','2021-09-20'),
    ('Accelerating ramp',2.728,0,.589,.641,5,'2020-04-20','2021-08-09')]:
    loc='Table S1 / M3.1 '+model
    fields=dict(n=51,amplitude_K=None if amp is None else round3(amp),delta_bic_from_best=round2(bic),rmse_K=round3(fit),n_during=interior)
    fields.update(dict(last_before_date=a,first_after_date=b) if model=='Step' else dict(a_date=a,b_date=b))
    row(loc,'11','shape_model_comparison.csv',dict(dataset='Landsat new',candidate_id=2,sensitivity='Primary',model=model),fields)
    row(loc,'11','cv_common_year_summary.csv',dict(dataset='Landsat new',candidate_id=2,model=model),dict(n_common_years=6,n_test_total=51,mean_year_RMSE_K=round3(cv)))
for model,lo,hi in [('Linear ramp',252,546),('Accelerating ramp',224,714)]:
    row('M3.1 near-optimal duration','11','profile_near_optimal_envelopes.csv',dict(dataset='Landsat new',candidate_id=2,sensitivity='Primary',model=model),dict(min_duration_days=lo,max_duration_days=hi))
for model,dur,v in [('Linear ramp',182,6.9),('Accelerating ramp',182,8.1),('Linear ramp',364,34.4),('Accelerating ramp',364,23.8),('Step',0,82.5)]:
    row('M3.1 / S2 simulation recovery','11','sampling_simulation_confusion.csv',dict(dataset='Landsat new',true_model=model,true_duration_days=dur,selected_model=model),dict(fraction=pct1(v),n_replicates=160))
# M3.2 optical/radar (early 2018–21 and late 2022–23)
coverage=read('13','yearly_coverage_comparison.csv')
for name,years,expected in [('original_strict_windows',range(2018,2022),5),('original_strict_windows',range(2022,2024),43),('original_potential_windows',range(2018,2022),74),('original_probes',range(2018,2024),713),('HLS_selected_windows',range(2018,2024),74),('C1_selected_windows',range(2018,2022),68),('C1_selected_windows',range(2022,2024),2),('S2_matched_v0_eligible',range(2018,2024),36),('S2_matched_v2_eligible',range(2018,2024),66)]:
    calc('M3.2 optical coverage','13','yearly_coverage_comparison.csv',{'year':list(years)},'sum '+name,expected,sum(int(r[name]) for r in coverage if int(r['year']) in years))
for track,vv,vh,bic,fxvv,fxvh in [('Ascending orbit 29',1.68,-1.93,21.85,1.38,-1.46),('Descending orbit 7',1.74,-1.63,25.25,.88,-1.24)]:
    row('M3.2 radar scan','12','unknown_surface_breaks.csv',dict(sensor='S1',candidate_id=2,scope='All',track=track,metric='VV_dB'),dict(n=72,step=round2(vv),bic_gain_vs_no_break=round2(bic),last_before_month='2020-04',first_after_month='2020-05'))
    row('M3.2 radar scan','12','unknown_surface_breaks.csv',dict(sensor='S1',candidate_id=2,scope='All',track=track,metric='VH_minus_VV_dB'),dict(n=72,step=round2(vh)))
    for metric,v in [('VV_dB',fxvv),('VH_minus_VV_dB',fxvh)]:
        row('M3.2 fixed thermal gap','12','fixed_window_surface_effects.csv',dict(sensor='S1',candidate_id=2,scope='All',track=track,metric=metric,window='Thermal step gap'),dict(n_before=33,n_after=32,effect=round2(v)))
for metric,step,fixed,trend in [('NDVI',-.300,-.205,.029),('NDMI',-.187,-.127,-.023),('BSI',.129,.086,.008)]:
    row('M3.2 C1 optical scan','13','unknown_break_scan.csv',dict(sensor='Collection 1 strict',candidate_id=2,metric=metric),dict(n=41,step=round3(step)))
    row('M3.2 C1 thermal gap','13','fixed_window_surface_effects.csv',dict(sensor='Collection 1 strict',candidate_id=2,metric=metric,window='Thermal step gap'),dict(effect=round3(fixed),trend_adjusted_effect=round3(trend)))
for mapid,metric,v,n in [('C1_disturbance','NDVI',-.367,351),('C1_disturbance','NDMI',-.254,351),('C1_disturbance','BSI',.193,352),('S2_recovery','NDVI',.199,None),('S2_recovery','NDMI',.143,None),('S2_recovery','BSI',-.114,None)]:
    fields=dict(difference=round3(v),candidate_cells=4)
    if n:fields['control_cells']=n
    row('M3.2 Figure 4 map contrasts','14','season_matched_optical_map_region_summary.csv',dict(map_id=mapid,metric=metric,candidate_id=2),fields)
for area,n,opt,thermal in [('candidate',4,-.392,3.635),('local_control',320,-.022,.085)]:
    row('M3.2 map co-location','14','spatial_90m_descriptive_associations.csv',dict(map_id='C1_disturbance',metric='NDVI',candidate_id=2,area=area),dict(n_common_cells=n,median_optical_change=round3(opt),median_winter_raw_residual_K=round3(thermal)))
nested=read('14','thermal_optical_nested_models.csv')
calc('M3.2 unsupported optical attribution','14','thermal_optical_nested_models.csv',{},'total specifications',150,len(nested))
calc('M3.2 unsupported optical attribution','14','thermal_optical_nested_models.csv',{},'supported specifications (status ok)',0,sum(r['status']=='ok' for r in nested))
summary('S3 fine map replay','14',dict(n_planned_fine_scenes=45,n_processed_fine_scenes=45))
# M3.3 day/night, strict parity and negative evidence
row('M3.3 common shoulder years','06','common_year_period_day_night_summary.csv',dict(candidate_id=2,period='Post-report',season='Shoulder',scope='Common-both',metric='matched_contrast_K'),dict(n_common_years=3,n_day_common=14,n_night_common=8,median_day_year_medians_K=round2(1.56),median_night_year_medians_K=round2(.25),median_annual_difference_K=round2(1.37)))
summary('S4 weather context','07',dict(n_primary_model_groups=14,n_weather_improved_groups=3))
for scope,illum,n,v in [('Near','Day',53,1.783),('Wide','Day',60,1.454),('Near','Night',53,.159),('Wide','Night',60,.068)]:
    row('M3.3 / S4 static placebo','08','spatial_placebo_summary.csv',dict(candidate_id=2,scope=scope,illumination=illum,period='Post-report'),dict(n_supported_placebos=n,median_paired_difference_K=round3(v)))
summary('S4 new ECOSTRESS QA','15',dict(new_day_planned=52,new_night_planned=44,new_day_QA_ok=20,new_night_QA_ok=18))
phases=['2018–19 baseline','2020–21 disturbance','2022–23 later','2024–26 extension']
for phase,d,n,dm,nm in zip(phases,[.72,1.48,1.38,1.51],[.30,.25,.14,.34],[7,15,13,17],[4,6,8,14]):
    for illum,v,m in [('Day',d,dm),('Night',n,nm)]:
        row('M3.3 / Fig S1 phase medians','15','phase_persistence_summary.csv',dict(sample='Expanded',endpoint='matched_contrast_K',rule='All thermal',candidate_id=2,illumination=illum,phase=phase),dict(median_month_K=round2(v),n_months=m))
for sample,rule,phase,illum,months,dates,v in [
    ('New date holdout','All thermal',phases[3],'Day',5,5,.43),('New date holdout','All thermal',phases[3],'Night',5,5,.32),
    ('Expanded','Three-index parity',phases[2],'Day',3,5,1.30),('Expanded','Three-index parity',phases[2],'Night',2,4,.14),
    ('Expanded','Three-index parity ≤3 days',phases[2],'Day',3,5,1.30),('Expanded','Three-index parity ≤3 days',phases[2],'Night',2,3,.18),
    ('Expanded','Three-index parity',phases[3],'Day',1,1,-.69),('Expanded','Three-index parity',phases[3],'Night',1,1,.49)]:
    row('M3.3 / Fig S1 strict optical support','15','phase_persistence_summary.csv',dict(sample=sample,endpoint='matched_contrast_K',rule=rule,candidate_id=2,illumination=illum,phase=phase),dict(n_months=months,n_dates=dates,median_month_K=round2(v)))
for rule,phase,expected in [('HLS matched',phases[2],0),('HLS matched',phases[3],1),('Three-index parity',phases[2],0),('Three-index parity',phases[3],0)]:
    fields=dict(n_pairs=expected)
    if expected:fields['median_day_minus_night_K']=round2(.44)
    row('M3.3 same-HLS pair ≤72 h','15','R2_time_pair_support_summary.csv',dict(sample='Expanded',endpoint='matched_contrast_K',rule=rule,phase=phase,window_hours=72,weather_screened='False'),fields)
summary('M3.3/S4 disturbance analog eligibility','16',dict(n_geometric_candidate_footprints=23328,n_optical_direction_topography_eligible=14,n_thermal_scenes_planned=180,n_thermal_scenes_verified=180,n_missing_cache_scenes=0))
for name,p,sel in [('Historical strict','historical',0),('Historical relaxed','historical',1),('Extended strict','extended',0),('Extended relaxed','extended',1)]:
    row('M3.3 insufficient analog count','16','optical_analog_selection_summary.csv',dict(analog_set=name,matching_period=p),dict(n_spatially_separated_selected=sel,status='insufficient_analog_count'))
for ph,day,night in [(phases[2],-.13,-.50),(phases[3],1.40,.06)]:
    for illum,v in [('Day',day),('Night',night)]:
        row('M3.3 Fig S1e relaxed analog','16','individual_analog_phase_summary.csv',dict(analog_set='Historical relaxed',patch_id='A_054_059_r180',illumination=illum,phase=ph),dict(median_R2_minus_analog_K=round2(v)))
# M3.4 conditional held-out predictions
summary('M3.4 sample and geometry','17',dict(full_thermal_sample=180,optically_matched_sample=82,primary_max_72h_dates=68,n_reference_cells=1287,n_fixed_pseudo_patches=176))
for illum,period,verified,fully,mae,skill,months,center,positive,applicable in [('Day','2022–23',19,11,.89,27.2,8,1.42,8,89.0),('Day','2024–26',21,7,1.23,24.3,7,1.17,7,87.1),('Night','2022–23',15,9,.56,21.0,5,-.12,2,89.6),('Night','2024–26',13,3,.77,4.4,2,.37,1,85.3)]:
    s=dict(sample='Primary ≤72 h',method='Same overpass',model='HGB',illumination=illum,period=period)
    row('M3.4 / Fig S2 skill/support','17','support_and_skill_summary.csv',s,dict(n_verified_scenes=verified,n_interpretation_supported=fully,median_reference_MAE_K=round2(mae),median_reference_skill=pct1(skill),median_reference_applicable_fraction=pct1(applicable)))
    row('M3.4 / Fig S2 monthly residual','17','supported_period_residuals.csv',s,dict(n_months=months,median_month_reference_centered_K=round2(center),n_positive_centered_months=positive))
for period,center in [('2022–23',.90),('2024–26',.75)]:
    row('M3.4 Ridge sensitivity','17','supported_period_residuals.csv',dict(sample='Primary ≤72 h',method='Same overpass',model='Ridge',illumination='Day',period=period),dict(median_month_reference_centered_K=round2(center)))
row('M3.4 recent Ridge skill','17','support_and_skill_summary.csv',dict(sample='Primary ≤72 h',method='Same overpass',model='Ridge',illumination='Night',period='2024–26'),dict(median_reference_skill=pct1(-.8)))
# M3.5 / Table S2: every printed cell, including missing estimates.
primary='Primary HGB ≤72 h; 3/4 cells'
ridge='Ridge sensitivity ≤72 h; 3/4 cells'
allcells='All cells HGB ≤72 h; 4/4 cells'
gap='Optical gap HGB ≤8 days; 3/4 cells'
nogate='No positive-skill gate HGB ≤72 h; 3/4 cells'
for a,il,f,p,d,shared,warmer,pf,pp,pd in [
    (primary,'Day',4,113,1.374,16,95.0,0,0,None),(primary,'Night',3,77,.117,10,58.1,0,0,None),
    (ridge,'Day',4,113,1.070,15.5,86.8,0,0,None),(ridge,'Night',3,68,-.026,10,48.4,1,12,None),
    (allcells,'Day',4,87,1.240,8.5,92.6,2,30,.870),(allcells,'Night',1,13,None,None,None,0,0,None),
    (gap,'Day',4,109,1.327,19,93.5,0,0,None),(gap,'Night',3,73,.004,11,53.3,0,0,None),
    (nogate,'Day',4,124,1.312,17,95.4,0,0,None),(nogate,'Night',4,104,.076,11.5,58.5,0,0,None)]:
    row('Table S2 / M3.5 '+il,'18','longitudinal_benchmark_summary.csv',dict(analysis=a,illumination=il,period_group='2022–26 overall'),dict(n_supported_paired_folds=f,n_unique_pairwise_placebos=p,median_fold_paired_delta_K=None if d is None else round3(d),median_fold_shared_dates=shared,median_fold_fraction_placebos_R2_warmer=None if warmer is None else pct1(warmer),n_supported_complete_folds=pf,n_unique_complete_placebos=pp,median_fold_panel_R2_centered_K=None if pd is None else round3(pd)))
for period,il,f,d in [('2022–23','Day',4,1.294),('2024–26','Day',4,1.628),('2022–23','Night',4,.051),('2024–26','Night',2,.117)]:
    row('M3.5 subperiods','18','longitudinal_benchmark_summary.csv',dict(analysis=primary,illumination=il,period_group=period),dict(n_supported_paired_folds=f,median_fold_paired_delta_K=round3(d)))
for fold,v in enumerate([1.498,.985,1.250,1.515]):
    row('M3.5 Fig 5 fold estimates','18','fold_longitudinal_benchmark.csv',dict(analysis=primary,illumination='Day',period_group='2022–26 overall',fold=fold),dict(median_paired_longitudinal_delta_K=round3(v)))
for il,period,allc,final,days in [('Day','2022–23',76,43,12),('Day','2024–26',84,31,9),('Night','2022–23',60,34,9),('Night','2024–26',52,12,5)]:
    row('M3.5 Fig 5a eligibility','18','support_waterfall.csv',dict(analysis=primary,illumination=il,period=period),dict(n_scene_fold_combinations=allc,after_R2_support=final,eligible_distinct_scenes=days))
row('M3.5 complete four-cell panel','18','longitudinal_benchmark_summary.csv',dict(analysis=allcells,illumination='Day',period_group='2022–26 overall'),dict(median_fold_panel_R2_positive_month_fraction=pct1(75.0),median_fold_panel_R2_centered_rank_percentile=(83.5,.05)))
row('M3.5 early night complete panel','18','longitudinal_benchmark_summary.csv',dict(analysis=primary,illumination='Night',period_group='2022–23'),dict(n_supported_complete_folds=4,n_unique_complete_placebos=62,median_fold_panel_R2_centered_K=round3(-.221)))
row('M3.5 primary daytime recurrence','18','longitudinal_benchmark_summary.csv',dict(analysis=primary,illumination='Day',period_group='2022–26 overall'),dict(median_fold_fraction_positive_paired_months=pct1(83.3)))
row('M3.5 primary nighttime range','18','longitudinal_benchmark_summary.csv',dict(analysis=primary,illumination='Night',period_group='2022–26 overall'),dict(min_fold_paired_delta_K=round3(-.685),max_fold_paired_delta_K=round3(.119)))
summary('S6 independent reference geometry','18',dict(n_independent_skill_cells=583,n_fixed_placebos=176))
replay=read('18','experiment17_numerical_replay_audit.csv')
for component,n in [('original fold',504),('original placebo',28864),('original R2 ensemble',656)]:
    calc('M3.5 / S6 replay','18','experiment17_numerical_replay_audit.csv',{'component':component},'distinct n_common per component',str([n]),str(sorted(set(int(r['n_common']) for r in replay if r['component']==component))))
calc('S6 maximum replay numerical error','18','experiment17_numerical_replay_audit.csv',{},'max(max_absolute_difference)',7.11e-15,max(float(r['max_absolute_difference']) for r in replay),.005e-15)
calc('S6 replay support mismatches','18','experiment17_numerical_replay_audit.csv',{},'sum(n_support_mismatches)',0,sum(int(r['n_support_mismatches']) for r in replay))
# Additional exact selectors and supplementary diagnostics
loyo=[float(r['step_K']) for r in read('10','leave_one_year_out.csv') if r['candidate_id']=='2' and r['dataset']=='New only' and r['status']=='ok']
calc('M3.1 leave-one-year-out','10','leave_one_year_out.csv',{'candidate_id':2,'dataset':'New only'},'minimum step_K',2.45,min(loyo),.005)
calc('M3.1 leave-one-year-out','10','leave_one_year_out.csv',{'candidate_id':2,'dataset':'New only'},'maximum step_K',2.65,max(loyo),.005)
row('M3.1 outside earlier bracket','10','prior_interval_contrasts.csv',dict(dataset='New only',candidate_id=2),dict(prior_interval_contrast_K=round2(2.73)))
summary('S2 legacy replay','10',dict(legacy_replay_paired_residuals=26,legacy_replay_max_abs_K=(8.9e-16,.05e-16),legacy_support_mismatch=0))
for model,v in [('Step',2.56),('Linear ramp',2.70),('Accelerating ramp',2.71)]:
    row('S2 old-to-new timing transfer','11','reciprocal_fixed_timing_transfer.csv',dict(candidate_id=2,training_dataset='Landsat old',target_dataset='Landsat new',model=model),dict(fixed_amplitude_K=round2(v)))
for metric,v in [('NDVI',-.304),('NDMI',-.194),('BSI',.135)]:
    row('S3 C1 omission sensitivity','13','outlier_omission_R2_sensitivity.csv',dict(metric=metric,analysis='Unknown exploratory break'),dict(omission_effect=round3(v)))
row('S3 brightness omission','13','outlier_omission_R2_sensitivity.csv',dict(metric='brightness',analysis='Thermal step gap'),dict(primary_effect=round3(.042),omission_effect=round3(.016)))
for illum,raw,geom,weather,n,marg in [('Day',1.655,.453,.139,11,.615),('Night',.160,-.024,.031,10,-.273)]:
    for metric,v in [('matched_contrast_K',raw),('resid_geometry_K',geom),('resid_weather_K',weather)]:
        row('S4 meteorological departures','07','post_report_departure_summary.csv',dict(candidate_id=2,illumination=illum,alpha='10.0',scope='All complete',metric=metric),dict(median_K=round3(v)))
    row('S4 marginal range departure','07','post_report_departure_summary.csv',dict(candidate_id=2,illumination=illum,alpha='10.0',scope='Within marginal ranges',metric='resid_weather_K'),dict(n=n,median_K=round3(marg)))
row('S4 recent prediction','15','R2_blocked_year_model_skill.csv',dict(illumination='Day',endpoint='matched_contrast_K'),{'n_complete_dates':30,'n_valid_folds':4,'equal_year_RMSE_Timing & season':round3(1.331),'equal_year_RMSE_+ weather':round3(1.437),'equal_year_RMSE_+ weather & optics':round3(1.332)})
row('S4 recent night insufficient','15','R2_blocked_year_model_skill.csv',dict(illumination='Night',endpoint='matched_contrast_K'),dict(n_complete_dates=18,n_valid_folds=0))
for period,v in [('2022–23',1.52),('2024–26',.71)]:
    row('S5 8-day sensitivity','17','supported_period_residuals.csv',dict(sample='Sensitivity ≤8 days',method='Same overpass',model='HGB',illumination='Day',period=period),dict(median_month_reference_centered_K=round2(v)))
for model,v in [('Common-gated HGB',1.374),('Common-gated Ridge',1.070)]:
    row('M3.5 identical gated support','18','common_gated_Ridge_HGB_aggregate.csv',dict(analysis=model,illumination='Day',period_group='2022–26 overall'),dict(median_fold_paired_delta_K=round3(v)))
# Integrity of extracted evidence bytes
for r in csv.DictReader((ROOT/'archive_evidence_manifest.csv').open(encoding='utf-8')):
    if r['local_copy']:
        p=ROOT/r['local_copy']; actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=r['sha256']:raise RuntimeError('Evidence hash mismatch: '+str(p))
(ROOT/'results').mkdir(exist_ok=True)
with (ROOT/'results'/'numeric_claim_checks.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
counts=Counter(r['status'] for r in checks)
print('Numeric / support checks:',dict(counts))
for r in checks:
    if r['status']!='PASS':print(r)

if counts != Counter(PASS=459):raise SystemExit('Review required')
