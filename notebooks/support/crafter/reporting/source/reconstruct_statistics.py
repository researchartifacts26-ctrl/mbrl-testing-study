#!/usr/bin/env python3
"""Read-only Crafter saved-data statistical reconciliation and retrospective supplement.

Does not import or execute the experiment package.  Requires NumPy and SciPy.
Original S11 is checked, never edited. Inferential results reconstruct the evaluated
absolute-mean permutation procedure, with a separately stated retrospective
comparability restriction. All 55 originally planned pair slots remain in Holm.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np
import scipy
from scipy.stats import rankdata, permutation_test, kruskal, chi2

VERSION = 'crafter_saved_exact_mean_permutation_reconstruction_v1'
METHODS = ['QD-Testing', 'NR-RL', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph']
PLANNED = ['DLBT', 'QD-Testing', 'STARLA', 'Indago', 'NR-RL', 'SBF', 'MDPFuzz', 'pi-Fuzz', 'GMBT', 'CureFuzz', 'MDPMorph']
INELIGIBLE = {'DLBT':'conditional native suffix after safe target reach; different eligible denominator',
 'STARLA':'scientifically inapplicable saved native path; comparable full-horizon cohort absent',
 'Indago':'pending prerequisite; comparable full-horizon cohort absent',
 'SBF':'native reference-policy/boundary units differ; comparable full-horizon cohort absent',
 'pi-Fuzz':'scientifically inapplicable saved native path; comparable full-horizon cohort absent'}
CONDITIONS = ['clean', 'sham', 'rssm_memory_scale', 'rssm_posterior_permute']
METRICS = ['failure_rate', 'distinct_failing_cases', 'failure_type_count']
KNOWN = {
 '2bb265f4424b1619fb04781de1fd5177aaec3d9e5cbc150b1b3e9ff0d500197e': '2ed512294ca1f0ac207ce5e316759d9d2b11a3ee70794cb72b71f46e45f27b8f',
 '4c43b7d00289df3dd18013ecd80ba51ac765676fcbbade01960a28210e1421fb': '67288c0d985a7a6f9bb773eeeeab0b29504513ac95cfb3adbb3c629568d3e6b8'}
_allocations = {}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def write_csv(path, rows):
    if not rows:
        raise ValueError('Refuse an unexplained empty output')
    with Path(path).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def truth(value):
    return value is True or value in ('True', 'true', '1', 1)

def allocation_indices(total, left):
    key=(total,left)
    if key not in _allocations:
        _allocations[key]=np.asarray(list(itertools.combinations(range(total),left)),dtype=np.int16)
    return _allocations[key]

def exact_mean_test(a, b):
    """Reconstruct analysis.py:203-219, without importing experiment source.

    All C(n+m,n) label allocations count, including ties. The two-sided tail
    uses the absolute difference of arm means, not a rank-sum statistic.
    Centering and the declared floating-point tolerance follow the saved code.
    """
    a=np.asarray(a,float); b=np.asarray(b,float)
    if not len(a) or not len(b) or not np.isfinite(np.r_[a,b]).all():
        raise ValueError('Finite nonempty arms required')
    n,m=len(a),len(b); pooled=np.r_[a,b]
    centered=pooled-pooled.mean()
    sums=centered[allocation_indices(n+m,n)].sum(axis=1)
    permuted=sums/n-(centered.sum()-sums)/m
    effect=float(a.mean()-b.mean())
    tolerance=64*np.finfo(float).eps*max(1.0,float(np.abs(centered).max()))
    extreme=int(np.count_nonzero(np.abs(permuted)>=abs(effect)-tolerance))
    total=math.comb(n+m,n)
    wins=int(np.count_nonzero(a[:,None]>b)); ties=int(np.count_nonzero(a[:,None]==b))
    losses=n*m-wins-ties
    return {'p_raw':extreme/total,
      'extreme_allocations':extreme, 'total_allocations':total,
      'probability_left_greater_with_half_ties':(wins+0.5*ties)/(n*m),
      'cliffs_delta_left_minus_right':(wins-losses)/(n*m),
      'cross_arm_ties':ties, 'pooled_unique_values':len(set(pooled)),
      'test_status':'all_values_equal_exact_p_one' if len(set(pooled))==1 else 'available'}

def holm(p_values):
    """Step-down Holm retaining unavailable planned hypotheses in family size."""
    result=[None]*len(p_values); previous=0.0
    available=[i for i,v in enumerate(p_values) if v is not None]
    for rank,index in enumerate(sorted(available,key=p_values.__getitem__)):
        previous=max(previous,min(1.0,(len(p_values)-rank)*p_values[index]))
        result[index]=previous
    return result

def omnibus(groups):
    pooled=np.concatenate(groups); N=len(pooled); k=len(groups)
    ranks=rankdata(pooled,method='average'); _,counts=np.unique(pooled,return_counts=True)
    tie=1-float(np.sum(counts**3-counts))/(N**3-N)
    if tie==0:
        return {'h_tie_corrected':None,'df':k-1,'p_asymptotic_raw':None,
                'tie_correction':0.0,'status':'all_ties_degenerate_no_omnibus_inference'}
    start=0; terms=[]
    for g in groups:
        terms.append(float(ranks[start:start+len(g)].sum())**2/len(g)); start+=len(g)
    h=(12/(N*(N+1))*sum(terms)-3*(N+1))/tie
    h=max(0.0,h)
    return {'h_tie_corrected':h,'df':k-1,'p_asymptotic_raw':float(chi2.sf(h,k-1)),
            'tie_correction':tie,'status':'descriptive_asymptotic_small_n_ties_caution'}

def validate_test_engine():
    results=[]
    a=[1,3,5,7,9];b=[2,4,6,8,10]
    r=exact_mean_test(a,b)
    ref=permutation_test((a,b),lambda x,y:np.mean(x)-np.mean(y),n_resamples=np.inf,vectorized=False,alternative='two-sided')
    assert abs(r['p_raw']-ref.pvalue)<1e-14
    results.append({'fixture':'no_ties_vs_scipy_exhaustive_mean_permutation','passed':True,'p':r['p_raw']})
    # Four tied observations: 6 equally likely allocations, 2 extreme separations.
    r=exact_mean_test([0,0],[1,1]); assert r['extreme_allocations']==2 and r['total_allocations']==6
    assert r['p_raw']==1/3 and r['cliffs_delta_left_minus_right']==-1
    results.append({'fixture':'tied_exhaustive_hand_calculation','passed':True,'p':r['p_raw']})
    r=exact_mean_test([1,1],[1,1]); assert r['p_raw']==1 and r['cliffs_delta_left_minus_right']==0
    results.append({'fixture':'all_tied_pairwise','passed':True,'p':r['p_raw']})
    assert holm([0.01,0.04,0.03])==[0.03,0.06,0.06]
    assert holm([0.01,None,0.03])==[0.03,None,0.06]
    results.append({'fixture':'holm_stepdown_hand_calculation','passed':True})
    g=[np.array([1,1,2,3]),np.array([2,3,3,4]),np.array([4,5,5,6])]
    r=omnibus(g); ref=kruskal(*g)
    assert abs(r['h_tie_corrected']-ref.statistic)<1e-12 and abs(r['p_asymptotic_raw']-ref.pvalue)<1e-12
    assert omnibus([np.ones(10) for _ in range(6)])['p_asymptotic_raw'] is None
    results.append({'fixture':'tie_corrected_kw_vs_scipy_and_all_ties','passed':True})
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Study directory preserving evidence paths')
    p.add_argument('--evidence',type=Path,action='append',default=[],help='Optional supplemental directory overlay')
    p.add_argument('--tables',type=Path,required=True,help='Original rebuilt table directory')
    p.add_argument('--out',dest='output',type=Path,required=True)
    p.add_argument('--reconciliation-output',type=Path)
    p.add_argument('--package-root',type=Path,help='Optional evaluated package root for source hash recording')
    args=p.parse_args(); args.evidence=[args.source]+args.evidence
    args.prior_table=args.tables/'S11_protocol_unpaired_contrasts.csv'
    if not args.prior_table.is_file(): args.prior_table=args.tables/'tables/S11_protocol_unpaired_contrasts.csv'
    if args.reconciliation_output is None: args.reconciliation_output=args.output
    protected=[p.resolve() for p in args.evidence]+[args.tables.resolve()]
    if args.package_root: protected.append(args.package_root.resolve())
    for destination in {args.output.resolve(),args.reconciliation_output.resolve()}:
        if any(destination==p or destination.is_relative_to(p) or p.is_relative_to(destination) for p in protected):
            raise ValueError('Statistical outputs must be separate from evidence, original tables and evaluated source')
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError('Use a new or empty statistical output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    args.reconciliation_output.mkdir(parents=True,exist_ok=True)
    files={}; input_conflicts=[]
    for base in args.evidence:
        for path in sorted(base.rglob('*')):
            if path.is_file():
                rel=path.relative_to(base).as_posix()
                if rel in files and sha(files[rel])!=sha(path): input_conflicts.append(rel)
                files[rel]=path
    assert not input_conflicts, input_conflicts
    cfg=read_json(files['metadata/effective_config.json'])
    manifest=read_json(files['metadata/study_manifest.json'])
    subject=read_json(files['metadata/subject_description.json'])
    stats=cfg['statistics']; assert stats==manifest['definition']['scientific_configuration']['statistics']
    assert stats['bootstrap_resamples']==2000 and stats['alpha']==.05
    summaries=[]
    for rel,path in files.items():
        if rel.startswith('reviews/live_v2/runs/production/') and rel.endswith('/summary.json'):
            row=read_json(path);row['_source_ref']=rel;row['_source_sha256']=sha(path);summaries.append(row)
    rows=[r for r in summaries if r['framework'] in METHODS]
    assert len(rows)==240 and len({r['run_id'] for r in rows})==240
    groups=collections.defaultdict(list)
    for r in rows: groups[(r['framework'],r['condition'])].append(r)
    cohort=[]
    for f,c in itertools.product(METHODS,CONDITIONS):
        g=sorted(groups[f,c],key=lambda r:r['tester_rep']);groups[f,c]=g
        assert [r['tester_rep'] for r in g]==cfg['repetitions']==list(range(1,11))
        assert all(r['charged_physical_executions']==500 and r['policy_horizon']==250 for r in g)
        assert all(r['status']=='budget_exhausted' and r['common_eligible_episodes']>0 for r in g)
        assert all(abs(r['common_failure_rate']-r['common_task_failures']/r['common_eligible_episodes'])<1e-14 for r in g)
        cohort.append({'framework':f,'condition':c,'runs':len(g),'charged':sum(r['charged_physical_executions'] for r in g),
                       'eligible':sum(r['common_eligible_episodes'] for r in g)})
    ids={k:sorted({r[k] for r in rows}) for k in ['study_id','model_id','scientific_config_id','study_manifest_id']}
    assert all(len(v)==1 for v in ids.values()) and ids['study_manifest_id']==[manifest['identity']]
    assert ids['model_id']==[subject['model_id']]
    seed_values=[]
    for r in rows:
        encoded=json.dumps([int(cfg['master_seed']),'tester',r['run_id']],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
        seed_values.append(int(hashlib.sha256(encoded).hexdigest()[:16],16)%(2**31-1))
    assert len(set(seed_values))==240
    exclusions=[]
    for rid,episode in KNOWN.items():
        r=next(r for r in rows if r['run_id']==rid)
        rel=r['_source_ref'].replace('summary.json','episode_metrics.csv')
        observed=[q for q in csv_rows(files[rel]) if q['episode_id']==episode] if rel in files else []
        exclusions.append({'run_id':rid,'episode_id':episode,'framework':r['framework'],'condition':r['condition'],
            'tester_rep':r['tester_rep'],'row_present':bool(observed),
            'zero_policy_verified':bool(observed and float(observed[0]['policy_length'])==0),
            'row_common_failure_verified':bool(observed and truth(observed[0]['common_eligible']) and truth(observed[0]['failure'])),
            'original_eligible':r['common_eligible_episodes'],'original_failures':r['common_task_failures'],
            'catalogue_scope':('sensitivity_only; exact current row supplied; recorded verification flags apply'
                if observed else 'sensitivity_only; absent row is prior catalogue evidence, not reverified raw evidence')})
    saved=csv_rows(args.prior_table);by_key={(r['framework'],r['condition'],r['control_condition']):r for r in saved}
    assert len(by_key)==30
    checks=[]
    for f in METHODS:
        for c,control in list(itertools.product(CONDITIONS[2:],CONDITIONS[:2]))+[('sham','clean')]:
            left,right=groups[f,c],groups[f,control]
            seed=int(hashlib.sha256(f'crafter_protocol_unpaired_percentile_v1/{f}/{c}/{control}'.encode()).hexdigest()[:16],16)
            rng=np.random.default_rng(seed)
            ai=rng.integers(0,10,size=(2000,10)); bi=rng.integers(0,10,size=(2000,10))
            # Preserve the original arithmetic order: 100*failures/eligible.
            a=np.array([100*r['common_task_failures']/r['common_eligible_episodes'] for r in left])
            b=np.array([100*r['common_task_failures']/r['common_eligible_episodes'] for r in right])
            def corrected(g):
                return np.array([100*(r['common_task_failures']-int(r['run_id'] in KNOWN))/(r['common_eligible_episodes']-int(r['run_id'] in KNOWN)) for r in g])
            da,db=corrected(left),corrected(right)
            ci=np.quantile(a[ai].mean(1)-b[bi].mean(1),[.025,.975],method='linear')
            dci=np.quantile(da[ai].mean(1)-db[bi].mean(1),[.025,.975],method='linear')
            fields={'reported_mean_difference_pp':float(a.mean()-b.mean()),'bootstrap_95_low_pp':float(ci[0]),
              'bootstrap_95_high_pp':float(ci[1]),'derived_known_exclusions_mean_difference_pp':float(da.mean()-db.mean()),
              'derived_known_exclusions_bootstrap_95_low_pp':float(dci[0]),'derived_known_exclusions_bootstrap_95_high_pp':float(dci[1])}
            original=by_key[f,c,control]
            differences={k:abs(v-float(original[k])) for k,v in fields.items()}
            assert int(original['bootstrap_seed'])==seed and int(original['bootstrap_draws'])==2000
            assert max(differences.values())<1e-12, (f,c,control,differences)
            checks.append({'framework':f,'condition':c,'control_condition':control,'bootstrap_seed':seed,
                           **fields,'maximum_absolute_difference':max(differences.values()),'passed':True})
    # Derive the frozen failure_type_count endpoint from the supplied positive primary-type counters.
    metric_rows=[];detail_checks=[]
    for r in sorted(rows,key=lambda x:(METHODS.index(x['framework']),CONDITIONS.index(x['condition']),x['tester_rep'])):
        counts=r['primary_failure_type_counts'];assert all(int(v)>0 for v in counts.values())
        rel=r['_source_ref'].replace('summary.json','episode_metrics.csv')
        if rel in files:
            detailed=csv_rows(files[rel]); valid=[q for q in detailed if truth(q['common_eligible']) and truth(q['failure'])]
            types=set(t for q in valid for t in json.loads(q['failure_types']))
            cases={q['case_id'] for q in valid if q['case_id']}
            assert types==set(counts) and len(cases)==r['distinct_failing_cases']
            detail_checks.append({'run_id':r['run_id'],'framework':r['framework'],'condition':r['condition'],
              'tester_rep':r['tester_rep'],'failure_type_count':len(types),'distinct_failing_cases':len(cases),'passed':True})
        metric_rows.append({'run_id':r['run_id'],'framework':r['framework'],'condition':r['condition'],'tester_rep':r['tester_rep'],
          'failure_rate':r['common_task_failures']/r['common_eligible_episodes'], 'distinct_failing_cases':r['distinct_failing_cases'],
          'failure_type_count':len(counts),'eligible':r['common_eligible_episodes'],'failures':r['common_task_failures'],
          'primary_failure_types':';'.join(sorted(counts)),'source_ref':r['_source_ref'],'source_sha256':r['_source_sha256']})
    fixtures=validate_test_engine(); comparisons=[]; omnibus_rows=[]; summaries_out=[]
    for condition,metric in itertools.product(CONDITIONS,METRICS):
        samples={f:np.array([r[metric] for r in metric_rows if r['framework']==f and r['condition']==condition]) for f in METHODS}
        family=[]; family_id=f'{condition}/{metric}/all_prespecified_search_pairs'
        for f,a in samples.items():
            summaries_out.append({'framework':f,'condition':condition,'endpoint':metric,'n_runs':len(a),
               'mean':float(a.mean()),'sd':float(a.std(ddof=1)),'median':float(np.median(a)),'min':float(a.min()),'max':float(a.max())})
        for left,right in itertools.combinations(PLANNED,2):
            a,b=samples.get(left),samples.get(right)
            available=a is not None and b is not None
            result=exact_mean_test(a,b) if available else {key:None for key in [
                'p_raw','extreme_allocations','total_allocations','probability_left_greater_with_half_ties',
                'cliffs_delta_left_minus_right','cross_arm_ties','pooled_unique_values','test_status']}
            if not available: result['test_status']='unavailable_incomparable_or_missing_common_cohort'
            family.append({'analysis_version':VERSION,'family_id':family_id,'condition':condition,'endpoint':metric,
               'left':left,'right':right,'n_left':len(a) if a is not None else None,'n_right':len(b) if b is not None else None,
               'left_mean':float(a.mean()) if a is not None else None,'right_mean':float(b.mean()) if b is not None else None,
               'mean_difference_left_minus_right':float(a.mean()-b.mean()) if available else None,**result,
               'test':'exact_independent_label_permutation_two_sided_absolute_mean',
               'resampling_unit':'whole independent tester run conditional on fixed checkpoint',
               'scope':'saved_original_statistical_procedure_with_retrospective_comparability_restriction; no pairing; fixed checkpoint',
               'unavailable_reason':'; '.join(f'{f}: {INELIGIBLE[f]}' for f in (left,right) if f in INELIGIBLE) or None})
        assert len(family)==55
        adjusted=holm([r['p_raw'] for r in family])
        for r,q in zip(family,adjusted):
            r.update(p_holm=q,holm_family_size=55,alpha=.05,reject_holm_05=q<.05 if q is not None else None)
        comparisons.extend(family)
        omnibus_rows.append({'analysis_version':VERSION,'condition':condition,'endpoint':metric,'n_groups':6,'n_per_group':10,
          **omnibus(list(samples.values())),'multiplicity_scope':'Holm across the 12 primary condition/endpoint omnibus slots; timing endpoint unavailable',
          'method':'Kruskal_Wallis_midrank_tie_correction_chi_square_approximation'})
    assert len(comparisons)==660 and sum(r['p_raw'] is not None for r in comparisons)==180 and len(omnibus_rows)==12
    for r,q in zip(omnibus_rows,holm([r['p_asymptotic_raw'] for r in omnibus_rows])):
        r.update(p_holm=q,holm_family_size=12,reject_holm_05=q<.05 if q is not None else None)
    write_csv(args.output/'S24_retrospective_pairwise.csv',comparisons)
    write_csv(args.output/'S25_retrospective_omnibus.csv',omnibus_rows)
    write_csv(args.output/'endpoint_run_values.csv',metric_rows)
    write_csv(args.output/'endpoint_group_summary.csv',summaries_out)
    write_csv(args.output/'endpoint_detail_checks.csv',detail_checks)
    write_csv(args.output/'cohort_check.csv',cohort)
    write_json(args.output/'test_engine_validation.json',fixtures)
    # The evaluated source also considers timing contrasts and exploratory
    # rate/semantic-group associations. Preserve those slots without inventing
    # an endpoint from execution-call time or the primary failure-type count.
    timing_reason='marginal_testing_seconds unavailable; incomplete inclusive timing; execution-call time is not substituted'
    timing_pairs=[{'condition':c,'endpoint':'marginal_testing_seconds','left':left,'right':right,
        'family_id':f'{c}/marginal_testing_seconds/all_prespecified_search_pairs',
        'planned_holm_family_size':55,'p_raw':None,'p_holm':None,'reject_holm_05':None,
        'status':'unavailable','reason':timing_reason}
        for c in CONDITIONS for left,right in itertools.combinations(PLANNED,2)]
    timing_omnibus=[{'condition':c,'endpoint':'marginal_testing_seconds','statistic':None,
        'p_raw':None,'p_holm':None,'holm_family_size':None,'status':'unavailable',
        'reason':timing_reason,
        'family_scope':'Not appended to the source omnibus family; the 12 available primary slots are unchanged'}
        for c in CONDITIONS]
    correlations=[{'condition':c,'framework':f,'left_endpoint':'failure_rate',
        'right_endpoint':'semantic_failure_group_count','rho':None,'p_raw':None,
        'p_holm':None,'holm_family_size':None,
        'status':'unavailable_endpoint' if f in METHODS else 'unavailable_common_cohort',
        'reason':'semantic_failure_group_count is absent from supplied summaries and run_metrics; episode schema lacks semantic_group; primary failure_type_count is not substituted' if f in METHODS else INELIGIBLE[f],
        'scope':'Potential source-loop slot, not a frozen 44-hypothesis family; source only appends valid varying ten-run groups'}
        for c,f in itertools.product(CONDITIONS,PLANNED)]
    write_csv(args.output/'unavailable_timing_pairwise.csv',timing_pairs)
    write_csv(args.output/'unavailable_timing_omnibus.csv',timing_omnibus)
    write_csv(args.output/'unavailable_exploratory_correlations.csv',correlations)
    write_csv(args.reconciliation_output/'statistical_contrast_rechecks.csv',checks)
    old_p_fields=[k for k in saved[0] if k.startswith('p_') or 'p_value' in k or 'holm' in k]
    saved_inference=[rel for rel in files if any(Path(rel).name.startswith(s) for s in ['pairwise_tests_','global_tests_','summary_statistics_','analysis_final'])]
    reconciliation={'schema':'crafter_statistical_reconciliation_v1','audit_status':'passed_with_scope_gaps',
       'production_summaries':len(summaries),'cohort_runs':len(rows),'frameworks':METHODS,'conditions':CONDITIONS,
       'repetitions':cfg['repetitions'],'charged_physical_executions':sum(r['charged_physical_executions'] for r in rows),
       'eligible_common_episodes':sum(r['common_eligible_episodes'] for r in rows),'cohort_cells':cohort,
       'fixed_asset_identities':ids,'checkpoint_artifact_id':subject['identity']['checkpoint_artifact_id'],
       'checkpoint_tensor_identity':subject['identity']['checkpoint_tensor_identity'],
       'distinct_derived_tester_seeds':len(set(seed_values)), 'independence_scope':'design assumption supported by run-specific tester RNG streams, conditional on fixed assets; no training-population independence claim',
       'frozen_statistics':stats,'contrast_count':len(checks),'bootstrap_resamples':2000,
       'bootstrap_seed_declaration':'reporting code build_crafter_tables.py:516; contrast-specific SHA256 first16 hex; not listed as seed recipe in frozen metadata',
       'bootstrap_exactly_equal_contrasts':sum(r['maximum_absolute_difference']==0 for r in checks),
       'maximum_absolute_numerical_difference':max(r['maximum_absolute_difference'] for r in checks),
       'existing_s11_raw_or_holm_p_columns':old_p_fields,'existing_s11_holm_applied':False,
       'existing_s11_interval_scope':'pointwise95; neither simultaneous nor multiplicity-adjusted',
       'exported_original_analysis_inference_files':saved_inference,
       'known_exclusion_catalogue':exclusions,'currently_reverified_exclusion_rows':sum(r['zero_policy_verified'] for r in exclusions),
       'existing_report_reviewer_gap':'Original S11 does not supply within-condition between-framework hypothesis tests or apply the declared Holm rule. The separate saved-procedure supplement tests all15 comparable pairs per condition and endpoint while retaining all55 originally planned pair slots in each Holm family; combined configuration synthesis remains deferred.',
       'retrospective_extension':{'version':VERSION,'planned_pairwise_rows':len(comparisons),'tested_pairwise_rows':180,'families':12,'holm_family_size':55,
          'omnibus_rows':12,'endpoint_detail_run_checks':len(detail_checks),'original_s11_unchanged':True,
          'procedure_from_evaluated_source':True,'comparability_restriction_retrospectively_documented':True,'no_new_experiments':True},
       'provenance':{'evidence_roots':[str(x.resolve()) for x in args.evidence],
         'frozen_config_sha256':sha(files['metadata/effective_config.json']),
         'study_manifest_sha256':sha(files['metadata/study_manifest.json']),
         'prior_s11_sha256':sha(args.prior_table),'audit_script_sha256':sha(__file__),
         'numpy_version':np.__version__,'scipy_version':scipy.__version__},
       'contrasts':checks}
    write_json(args.reconciliation_output/'statistical_reconciliation.json',reconciliation)
    rejection_counts=collections.Counter((r['condition'],r['endpoint']) for r in comparisons if r['reject_holm_05'])
    detail_coverage={'checked_common_runs':len(detail_checks),'expected_common_runs':len(rows),
                     'complete_common_detail':len(detail_checks)==len(rows)}
    catalogue_coverage={'catalogued_cases':len(exclusions),
        'rows_present':sum(r['row_present'] for r in exclusions),
        'zero_policy_verified':sum(r['zero_policy_verified'] for r in exclusions),
        'eligible_failure_verified':sum(r['row_common_failure_verified'] for r in exclusions),
        'rows_absent':sum(not r['row_present'] for r in exclusions)}
    extension={'version':VERSION,'analysis_status':'saved_original_procedure_reconstructed_with_retrospective_comparability_restriction',
       'planned_pair_count':len(comparisons),'tested_pair_count':180,'unavailable_pair_count':480,'families':12,'holm_family_size':55,
       'holm_rejections':int(sum(r['reject_holm_05'] is True for r in comparisons)),
       'holm_rejections_by_family':[{'condition':c,'endpoint':m,'rejects':rejection_counts[c,m],'family_size':55,'testable':15} for c,m in itertools.product(CONDITIONS,METRICS)],
       'all_tied_pairwise':sum(r['test_status']=='all_values_equal_exact_p_one' for r in comparisons),
       'all_tied_omnibus':sum(r['status'].startswith('all_ties') for r in omnibus_rows),
       'failure_type_count_values':dict(collections.Counter(r['failure_type_count'] for r in metric_rows)),
       'underlying_defect_count_interpretation':False,'known_exclusion_sensitivity_applied_to_new_tests':False,
       'endpoint_detail_coverage':detail_coverage,'known_exclusion_row_coverage':catalogue_coverage,
       'endpoint_definition_source':'analysis.py:67-75,116-122; online_analysis_v2.py:173-180,300-303',
       'statistical_definition':'Exact independent label permutation; absolute difference of run means; all184756 label allocations per10v10 pair; tolerance64*machine_epsilon*max(1,maxabs(centered_values)); two-sided inclusive tail; Holm step-down across55 planned pairs including480 unavailable rows across12 families',
       'assumptions':['Independent tester runs conditional on fixed checkpoint and configuration','Exchangeable framework labels under the null of equal run-outcome distributions','No matched-run design inferred from equal repetition labels','The reported comparison cohort is restricted by common endpoint and budget, not observed rank','Holm corrects each condition/endpoint family, not all twelve families jointly','Differences in distinct case counts can reflect repeat/duplicate search behavior; these are not distinct defects','Failure types are observable labels, not root defects','The confidence intervals in original S11 remain pointwise and are not Holm-corrected'],
       'omitted_timing_endpoint':'Original analysis.py also lists marginal_testing_seconds; incomplete inclusive timing prevents reconstruction. The separate unavailable inventory retains all 220 timing pair slots and four timing omnibus slots without p-values. The 12 available primary omnibus family is unchanged.',
       'unavailable_additional_outputs':{'timing_pair_slots':len(timing_pairs),'timing_omnibus_slots':len(timing_omnibus),'exploratory_correlation_source_loop_slots':len(correlations),'correlation_reason':'semantic_failure_group_count unavailable; no failure-type-count substitution; no 44-slot Holm family is asserted'},
       'planned_frameworks':PLANNED,'comparable_frameworks':METHODS,'incomparable_reasons':INELIGIBLE,
       'outputs':['S24_retrospective_pairwise.csv','S25_retrospective_omnibus.csv','endpoint_run_values.csv','endpoint_group_summary.csv','endpoint_detail_checks.csv','cohort_check.csv','test_engine_validation.json','summary.json','extension_manifest.json','findings.md','unavailable_timing_pairwise.csv','unavailable_timing_omnibus.csv','unavailable_exploratory_correlations.csv'],
       'separate_reconciliation_outputs':['statistical_contrast_rechecks.csv','statistical_reconciliation.json'],
       'engine_fixtures':fixtures,'provenance':reconciliation['provenance']}
    if args.package_root:
        extension['evaluated_source_sha256']={str(p.relative_to(args.package_root)):sha(p) for p in [args.package_root/'crafter_revision/analysis.py',args.package_root/'crafter_revision/config.py',args.package_root/'crafter_revision/online_analysis_v2.py']}
    write_json(args.output/'extension_manifest.json',extension)
    write_json(args.output/'summary.json',extension)
    lines=['# Crafter statistical reconciliation and within-condition supplement','',
      f'All 30 original S11 bootstrap contrasts reproduce within {reconciliation["maximum_absolute_numerical_difference"]:.3g} percentage points. Their confidence intervals remain pointwise 95% percentile intervals. No raw or Holm-adjusted p-value is present in S11.','',
      'The separate supplement reconstructs the exact independent absolute-mean permutation procedure in evaluated analysis.py:203–230,246–323. The six comparable methods have ten runs in each of four conditions. The original eleven-method planning list remains visible: each condition/endpoint family contains 55 planned pairs, including 15 testable pairs and 40 unavailable pairs. Holm retains all 55 slots. This yields 660 planned comparisons, 180 tested and 480 unavailable. The common-endpoint restriction is stated retrospectively; it does not replace the original experimental evidence.','',
      'The three endpoints are run-level common failure rate, distinct failing case IDs, and the number of observed primary failure labels. The third is reconstructed from positive primary_failure_type_counts, matching the saved source definition. Distinct cases and observed labels do not count distinct underlying defects. Search repetition and duplication can affect case counts. MDPMorph uses repeated MR4 pairs, so its case-identity exposure differs by design at the same physical budget. Pairwise case-count results describe these executed procedures; they do not establish a defect-diversity ranking.','',
      f'Detailed episode rows verify distinct failing case IDs and primary failure-type counts for {detail_coverage["checked_common_runs"]}/{detail_coverage["expected_common_runs"]} common-cohort runs. '
      +('The common cohort has complete detailed-row coverage. ' if detail_coverage['complete_common_detail'] else 'The remaining common-cohort runs are supported by saved summaries only. ')
      +'Detailed-row consistency does not independently certify every raw trajectory.','',
      f'{extension["holm_rejections"]} of 180 testable comparisons meet the original p_Holm < 0.05 rule with family size 55. These are conditional comparisons for this fixed checkpoint. A difference in failure rate is not proof of fault-detection accuracy.','',
      '| Condition | Endpoint | Testable pairs | Holm rejections (55 planned slots) |','|---|---|---:|---:|']
    lines += [f'| {r["condition"]} | {r["endpoint"]} | 15 | {r["rejects"]} |' for r in extension['holm_rejections_by_family']]
    lines += ['', 'Kruskal–Wallis results use midranks, tie correction and the asymptotic chi-square reference distribution. Their raw and Holm-adjusted p-values are reported across 12 primary condition/endpoint slots. With ten runs per method and many ties, these omnibus p-values are approximate. All-tied cells remain explicitly degenerate. Pairwise p-values enumerate all 184,756 label allocations and retain ties.','',
      'Independent tester trials are the analysis units; repeated episodes are not resampled as independent observations. Run-specific tester seed streams support the design assumption conditional on the one fixed checkpoint. Equal repetition numbers do not establish pairing. No Friedman or paired test is used.','',
      f'The original S11 sensitivity catalogue contains {catalogue_coverage["catalogued_cases"]} zero-policy cases. '
      f'The present evidence supplies {catalogue_coverage["rows_present"]} exact catalogue rows: '
      f'{catalogue_coverage["zero_policy_verified"]} have verified zero policy length and '
      f'{catalogue_coverage["eligible_failure_verified"]} have verified eligible failure labels. '
      f'{catalogue_coverage["rows_absent"]} catalogue rows are absent. '
      'The new comparison supplement uses original recorded summary endpoints, does not subtract the catalogue cases, '
      'and preserves costs and adaptive search histories.','',
      'This addresses within-condition statistical comparison for every comparable framework pair. The combined seven-configuration synthesis remains deferred. Unlike native output units remain unavailable for pooled common-task inference. The original marginal-testing-time endpoint cannot be reconstructed from incomplete timing. Separate CSV inventories retain 220 unavailable timing pairs, four unavailable timing omnibus slots, and 44 potential exploratory correlation source-loop slots. The semantic-group endpoint is absent; observed primary failure-type count is not a substitute. The correlation slots are not a fixed 44-hypothesis Holm family. No unavailable slot is assigned a numerical result.','',
      'Reviewer alignment: MBRL Testing_Responses(4).pdf, E.C5 p2; R1.C2 p5; R4.C6 p15; R5.C1 p17; R5.C8 p20. The earlier S11-only report did not supply the requested between-framework test family. This separately labelled addition supplies the supported family and does not claim that Holm adjusts the old confidence intervals.','',
      'Source references: evaluated crafter_revision/config.py:9–10,69–75; analysis.py:67–75,116–122,203–230,246–323; online_analysis_v2.py:173–180,300–303; runtime.py:33–47; util.py:55–76; frozen metadata/effective_config.json statistics.','',
      'Reproduce with: `python reconstruct_statistics.py --source STUDY_DIR --tables ORIGINAL_TABLE_DIR --out STATISTICS_DIR`. NumPy and SciPy are required. The script reads saved data, validates the test engine, checks all 30 old contrasts, and writes this note from the same calculated results. It does not launch campaigns or import experimental modules.','']
    (args.output/'findings.md').write_text('\n'.join(lines))
    print(json.dumps({'original_contrasts_checked':len(checks),'max_difference':reconciliation['maximum_absolute_numerical_difference'],
        'new_pairwise_rows':len(comparisons),'holm_rejections':extension['holm_rejections'],
        'endpoint_detail_checks':len(detail_checks),'outputs':str(args.output)},indent=2))

if __name__=='__main__':
    main()
