#!/usr/bin/env python3
"""Independent read-only verification of recovered Crafter episode CSVs.

Reads compact saved rows and authenticated source definitions. No model,
environment, framework runner, or evaluated experiment module is imported.
CSV consistency does not certify absent journals or complete raw trajectories.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

COMMON=['QD-Testing','NR-RL','MDPFuzz','GMBT','CureFuzz','MDPMorph']
SEARCH=['DLBT','QD-Testing','STARLA','Indago','NR-RL','SBF','MDPFuzz','pi-Fuzz','GMBT','CureFuzz','MDPMorph']
CONDITIONS=['clean','sham','rssm_memory_scale','rssm_posterior_permute']
FRAMEWORKS=['AdaStop','F-Oracle','CUSUM-RL','DLBT','QD-Testing','STARLA','Indago','AlphaTest',
            'NR-RL','SBF','MDPFuzz','pi-Fuzz','GMBT','CureFuzz','RLMutation','FS','MDPMorph','μPRL']
CATALOGUE={
 '2bb265f4424b1619fb04781de1fd5177aaec3d9e5cbc150b1b3e9ff0d500197e':'2ed512294ca1f0ac207ce5e316759d9d2b11a3ee70794cb72b71f46e45f27b8f',
 '4c43b7d00289df3dd18013ecd80ba51ac765676fcbbade01960a28210e1421fb':'67288c0d985a7a6f9bb773eeeeab0b29504513ac95cfb3adbb3c629568d3e6b8'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def jread(path):return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

def parsed(value,default=None):
    if value in ('',None):return default
    return json.loads(value)

def boolean(value):
    if value in (True,'True','true','1'):return True
    if value in (False,'False','false','0'):return False
    return None

def number(value):
    if value in ('',None) or isinstance(value,bool):return None
    try:v=float(value)
    except (ValueError,TypeError):return None
    return v if math.isfinite(v) else None

def divide(a,b):return a/b if b else None

def same(a,b):
    if a is None or b is None:return a is b
    if isinstance(a,bool) or isinstance(b,bool):return a is b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8)
    if isinstance(a,dict) and isinstance(b,dict):
        return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def normalized(value,reference):
    if value=='':return None
    if isinstance(reference,bool):return boolean(value)
    if isinstance(reference,(int,float)):return number(value)
    if isinstance(reference,(list,dict)):return parsed(value)
    return value

def write_csv(path,data,fields=None):
    fields=fields or (list(data[0]) if data else ['no_records'])
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in data:
            w.writerow({k:json.dumps(v,sort_keys=True,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--package-root',type=Path,required=True)
    ap.add_argument('--expected-run-count',type=int,default=664)
    a=ap.parse_args();root=a.source.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=jread(root/'metadata/effective_config.json');manifest=jread(root/'metadata/study_manifest.json')
    plan=jread(root/'metadata/workload_plan.json')
    registry={r['run_id']:r for r in rows(root/'reviews/live_v2/run_metrics.csv')}
    summaries={p.parent.name:(p,jread(p)) for p in sorted((root/'reviews/live_v2/runs').glob('*/*/summary.json'))}
    detailed={p.parent.name:p for p in sorted((root/'reviews/live_v2/runs').glob('*/*/episode_metrics.csv'))}
    if len(summaries)!=a.expected_run_count or set(summaries)!=set(detailed) or set(summaries)!=set(registry):
        raise ValueError('Require the completed merge: expected summaries, episode CSVs and registry IDs must agree')
    minimum=int(cfg['oracle']['minimum_distinct_achievements'])
    checks=[];mismatches=[];row_issues=[];activation_checks=[];activation_groups=collections.defaultdict(collections.Counter)
    framework_activation=collections.defaultdict(collections.Counter)
    activation_exceptions=[];ineffective_injected=[];common_metrics=[];catalogue=[];zero_rows=[];nondeath=[];horizon_checks=[]
    threshold_rows=[];prefix_rows=[];global_episode_ids={};global_duplicates=[]
    allcounts=collections.Counter();counts_by_stage=collections.defaultdict(collections.Counter)
    header_sets=collections.Counter();missing_columns=[];field_check_counts=collections.Counter()
    def issue(s,r,code,detail):
        row_issues.append({'run_id':s['run_id'],'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],
            'tester_rep':s['tester_rep'],'episode_id':r.get('episode_id'),'issue':code,'detail':detail})
    def compare(s,field,expected,actual,scope='summary'):
        field_check_counts[scope]+=1
        if not same(expected,actual):
            mismatches.append({'run_id':s['run_id'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                'stage':s['stage'],'scope':scope,'field':field,'recorded':expected,'reconstructed':actual})
            return False
        return True
    for index,(rid,(sp,s)) in enumerate(summaries.items(),1):
        ep=detailed[rid];raw=list(rows(ep));before=len(mismatches);before_issues=len(row_issues)
        if raw:header_sets[tuple(raw[0])]+=1
        for field,recorded in registry[rid].items():
            if field in s:compare(s,field,s[field],normalized(recorded,s[field]),'run_registry')
        if s['run_id']!=rid or sp.parent.parent.name!=s['stage']:
            issue(s,{},'summary_path_identity','Run ID or stage differs from directory')
        if s['study_manifest_id']!=manifest['identity']:issue(s,{},'manifest_identity','Summary manifest ID differs')
        n=fail=0;case_ids=set();types=collections.Counter();outcomes=collections.Counter();symptoms=collections.Counter()
        issues=collections.Counter();precursors=collections.Counter();achievements=collections.Counter()
        returns=[];distinct=[];lengths=[];total_steps=call_seconds=timed_steps=timed_seconds=0.0
        timed_calls=missing_steps=missing_time=evidence_available=common_evidence_available=0
        activation=collections.Counter();delta_max=None;component_max={};horizons={};episode_ids=set();physical_indices=[]
        first=None;eligible_data=[];zero_common_count=0;oracle_checks=0;core_gate_difference=0
        for r in raw:
            eid=r['episode_id'];phys=number(r['physical_execution_index']);common=boolean(r['common_eligible'])
            oracle=boolean(r['oracle_eligible']);failure=boolean(r['failure']);death=boolean(r['death'])
            policy_length=number(r['policy_length']);ach=number(r['distinct_achievements'])
            rowtypes=parsed(r['failure_types'],[]);rowout=parsed(r['outcome_types'],[]);rowsym=parsed(r['symptom_types'],[])
            rowissues=parsed(r['execution_issue_types'],[]);act=parsed(r['activation'],{})
            hist=parsed(r['horizon_outcomes'],[]);ret=number(r['policy_return']);step=number(r['physical_steps']);secs=number(r['execution_seconds'])
            for field in ['framework','model_id','stage','tester_rep']:
                if str(r.get(field))!=str(s[field]):issue(s,r,'row_identity_'+field,str(r.get(field))+' != '+str(s[field]))
            if r.get('experiment_condition')!=str(s['condition']):
                issue(s,r,'experiment_condition_identity',str(r.get('experiment_condition'))+' != '+str(s['condition']))
            if not eid or eid in episode_ids:issue(s,r,'episode_id_absent_or_duplicated','Episode identity must be present and unique within run')
            episode_ids.add(eid)
            if eid in global_episode_ids and global_episode_ids[eid]!=rid:
                global_duplicates.append({'episode_id':eid,'first_run_id':global_episode_ids[eid],'second_run_id':rid})
            global_episode_ids[eid]=rid
            if phys is None or not float(phys).is_integer() or phys<=0 or phys>s['charged_physical_executions']:
                issue(s,r,'physical_index','Index absent, noninteger or outside charged range')
            else:physical_indices.append(int(phys))
            if len(rowtypes)!=len(set(rowtypes)):issue(s,r,'duplicate_primary_labels',str(rowtypes))
            if oracle is True:
                if failure is None:issue(s,r,'eligible_missing_failure','Oracle-eligible endpoint lacks a Boolean label')
                if death is None or ach is None:
                    issue(s,r,'oracle_inputs_missing','Cannot check saved endpoint rule from death and distinct-achievement fields')
                else:
                    expected=(['death'] if death else [])+(['no_achievement' if ach==0 else 'achievement_shortfall'] if ach<minimum else [])
                    oracle_checks+=1
                    if set(rowtypes)!=set(expected) or failure!=bool(expected):
                        issue(s,r,'saved_oracle_rule_mismatch',json.dumps({'expected':expected,'recorded_types':rowtypes,'failure':failure}))
            elif failure is not None:
                issue(s,r,'ineligible_has_failure','Non-oracle-eligible row retains a Boolean task failure')
            if common is None:issue(s,r,'common_eligibility_missing','Common eligibility must be Boolean')
            core=(s['stage']=='production' and s['framework'] in SEARCH and r['output_role']=='tested_subject' and oracle is True and failure is not None)
            if common and not core:issue(s,r,'common_eligibility_core_violation','Common row violates exported necessary endpoint gates')
            if core and not common:
                core_gate_difference+=1
                # setup_only/native_monitor case flags are omitted from this CSV schema.
            if step is None:missing_steps+=1
            else:total_steps+=step
            if secs is None or secs<0:missing_time+=1
            else:
                timed_calls+=1;call_seconds+=secs
                if step is not None:timed_steps+=step;timed_seconds+=secs
            issues.update(rowissues)
            available=r['failure_evidence_status']=='available';evidence_available+=int(available)
            active=act.get('active',act.get('activated',act.get('injection_applied')))
            effective=act.get('numerically_effective');actual_condition=r['condition'] or None
            ag=activation_groups[s['stage'],s['framework'],actual_condition,r['output_role']]
            ag['rows']+=1;ag['positive_policy_rows']+=int(policy_length is not None and policy_length>0)
            for key,v in [('active',active),('effective',effective),('actor_read',act.get('actor_read')),('component_read',act.get('component_read'))]:
                ag[key+('_true' if v is True else '_false' if v is False else '_unavailable')]+=1
            if actual_condition not in ('clean','sham',None):
                activation['intended_fault_execution_records']+=1
                activation['active_true' if active is True else 'active_false' if active is False else 'active_unavailable']+=1
                activation['effective_true' if effective is True else 'effective_false' if effective is False else 'effective_unavailable']+=1
                d=number(act.get('max_abs_delta',act.get('internal_delta_norm')))
                if d is not None:delta_max=d if delta_max is None else max(delta_max,d)
                for key in ['encoder_delta_norm','memory_delta_norm','posterior_delta_norm']:
                    v=number(act.get(key))
                    if v is not None:component_max[key]=max(component_max.get(key,v),v)
                for key in ['component_read','encoder_read','rssm_transition_read','rssm_posterior_read','actor_read']:
                    if act.get(key) is True:activation[key+'_records']+=1
            if actual_condition in CONDITIONS[2:] and policy_length is not None and policy_length>0:
                target='memory_delta_norm' if actual_condition=='rssm_memory_scale' else 'posterior_delta_norm'
                positive_delta=number(act.get(target)) is not None and float(act[target])>0
                fully_instrumented=active is True and effective is True and act.get('actor_read') is True and act.get('component_read') is True and positive_delta
                ag['positive_policy_target_delta_positive_rows']+=int(positive_delta)
                ag['positive_policy_fully_instrumented_rows']+=int(fully_instrumented)
                if not fully_instrumented:
                    activation_exceptions.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'experiment_condition':s['condition'],
                        'executed_condition':actual_condition,'episode_id':eid,'output_role':r['output_role'],'policy_length':policy_length,
                        'active':active,'effective':effective,'actor_read':act.get('actor_read'),'component_read':act.get('component_read'),
                        'target_delta':act.get(target),'interpretation':'Instrumentation exception; no automatic fault-detection conclusion'})
            if actual_condition in CONDITIONS[2:] and effective is False:
                ineffective_injected.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],
                    'executed_condition':actual_condition,'episode_id':eid,'role':r['role'],'output_role':r['output_role'],
                    'policy_length':policy_length,'common_eligible':common,'oracle_eligible':oracle,
                    'ineligible_reason':r['ineligible_reason'],'execution_issue_types':rowissues,
                    'active':active,'effective':effective,'component_read':act.get('component_read'),'actor_read':act.get('actor_read')})
            if actual_condition in ('clean','sham') and (active is True or effective is True):
                issue(s,r,'control_reports_active_or_effective_injection',json.dumps(act))
            if s['stage']=='production':
                fc=framework_activation[s['framework'],s['condition']]
                fc['committed_rows']+=1;fc['common_eligible_rows']+=int(common is True)
                if actual_condition in ('clean','sham'):
                    fc['clean_or_sham_rows']+=1
                    fc['controls_inactive_and_ineffective_rows']+=int(active is False and effective is False)
                if actual_condition in CONDITIONS[2:]:
                    fc['injected_rows']+=1
                    for key,v in [('active',active),('effective',effective),('component_read',act.get('component_read')),('actor_read',act.get('actor_read'))]:
                        fc[key+('_true' if v is True else '_false' if v is False else '_unavailable')]+=1
                    target='memory_delta_norm' if actual_condition=='rssm_memory_scale' else 'posterior_delta_norm'
                    positive_delta=number(act.get(target)) is not None and float(act[target])>0
                    fc['target_delta_positive_rows']+=int(positive_delta)
                    if policy_length is not None and policy_length>0:
                        fc['injected_positive_policy_rows']+=1
                        fc['positive_policy_target_delta_positive_rows']+=int(positive_delta)
                        fc['positive_policy_fully_instrumented_rows']+=int(active is True and effective is True and act.get('actor_read') is True and act.get('component_read') is True and positive_delta)
                    if effective is False:
                        fc['ineffective_zero_policy_rows']+=int(policy_length==0)
                        fc['ineffective_positive_policy_rows']+=int(policy_length is not None and policy_length>0)
            if common:
                n+=1;common_evidence_available+=int(available)
                if failure:
                    fail+=1;types.update(rowtypes)
                    if r['case_id']:case_ids.add(r['case_id'])
                    if first is None:first=int(phys)
                outcomes.update(rowout);symptoms.update(rowsym)
                for key,v in parsed(r['precursor_counts'],{}).items():
                    if number(v) is not None and v>=0:precursors[key]+=v
                achievements.update(parsed(r['named_new_achievements'],[]))
                if ret is not None:returns.append(ret)
                if ach is not None:distinct.append(ach)
                if policy_length is not None:lengths.append(policy_length)
                item={'episode_id':eid,'case_id':r['case_id'],'physical_execution_index':int(phys),'death':death,
                    'failure':failure,'distinct_achievements':ach,'policy_length':policy_length,'physical_steps':step,
                    'prefix_steps':number(r['prefix_steps']),'failure_types':rowtypes,'horizon_outcomes':hist}
                eligible_data.append(item)
                if policy_length is not None and policy_length<=0:
                    zero_common_count+=1;zero_rows.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],
                        'condition':s['condition'],'tester_rep':s['tester_rep'],**item,'previously_catalogued':CATALOGUE.get(rid)==eid})
                if failure is True and death is False:
                    nondeath.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],
                        'tester_rep':s['tester_rep'],**item,'policy_progress':parsed(r['policy_progress'],{}),
                        'outcome_types':rowout,'symptom_types':rowsym,'causal_scope':'saved observations; no root cause established'})
                for cut in hist:
                    h=cut.get('policy_horizon')
                    if not isinstance(h,int):continue
                    g=horizons.setdefault(h,dict(policy_horizon=h,available=0,unavailable=0,deaths=0,common_failures=0,
                        failure_labels_available=0,achievement_sum=0.0,achievement_count=0,return_sum=0.0,return_count=0))
                    if cut.get('available') is not True:g['unavailable']+=1;continue
                    g['available']+=1;g['deaths']+=int(cut.get('death') is True)
                    if isinstance(cut.get('common_task_failure'),bool):
                        g['failure_labels_available']+=1;g['common_failures']+=int(cut['common_task_failure'])
                    for source,target in [('new_distinct_achievements','achievement'),('policy_return','return')]:
                        v=number(cut.get(source))
                        if v is not None:g[target+'_sum']+=v;g[target+'_count']+=1
            if CATALOGUE.get(rid)==eid:
                catalogue.append({'run_id':rid,'episode_id':eid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                    'row_present':True,'policy_length':policy_length,'zero_policy_verified':policy_length==0,'common_eligible':common,'failure':failure,
                    'death':death,'distinct_achievements':ach,'prefix_steps':number(r['prefix_steps']),
                    'physical_steps':step,'failure_types':rowtypes,'execution_issue_types':rowissues,
                    'activation':act,'horizon_outcomes':hist,'source_ref':ep.relative_to(root).as_posix()})
        if len(physical_indices)!=len(set(physical_indices)):issue(s,{},'duplicate_physical_index','Multiple committed rows share one charged execution index')
        if physical_indices!=sorted(physical_indices):issue(s,{},'nonchronological_csv','Saved row order is not increasing physical execution order')
        horizon_rows=[]
        for h,g in sorted(horizons.items()):
            g.update(death_fraction=divide(g['deaths'],g['available']),common_failure_fraction=divide(g['common_failures'],g['failure_labels_available']),
                     mean_new_distinct_achievements=divide(g['achievement_sum'],g['achievement_count']),mean_policy_return=divide(g['return_sum'],g['return_count']))
            horizon_rows.append(g)
            horizon_checks.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],**g})
        reconstructed={'committed_episodes':len(raw),'common_eligible_episodes':n,'common_task_failures':fail,'common_failure_rate':divide(fail,n),
            'distinct_failing_cases':len(case_ids),'primary_failure_type_counts':dict(types),'observed_outcome_counts':dict(outcomes),
            'symptom_episode_counts':dict(symptoms),'execution_issue_episode_counts':dict(issues),'precursor_event_counts':dict(precursors),
            'named_achievement_episode_counts':dict(achievements),'mean_policy_return':statistics.fmean(returns) if returns else None,
            'mean_new_distinct_achievements':statistics.fmean(distinct) if distinct else None,
            'mean_observed_policy_steps':statistics.fmean(lengths) if lengths else None,'first_common_failure_physical_execution':first,
            'failure_evidence_available_records':evidence_available,'failure_evidence_missing_records':len(raw)-evidence_available,
            'common_failure_evidence_available_records':common_evidence_available,'common_failure_evidence_missing_records':n-common_evidence_available,
            'horizon_outcomes':horizon_rows,'fault_activation':{**dict(activation),'max_recorded_component_delta':delta_max,'component_delta_maxima':component_max},
            'recorded_completed_physical_steps':total_steps,'measured_execution_calls':timed_calls,'observed_execution_call_seconds':call_seconds,
            'matched_time_step_seconds':timed_seconds,'matched_timed_physical_steps':timed_steps,
            'seconds_per_measured_execution':divide(call_seconds,timed_calls),'milliseconds_per_matched_physical_step':divide(1000*timed_seconds,timed_steps),
            'missing_execution_timer_records':missing_time,'missing_physical_step_records':missing_steps}
        for field,value in reconstructed.items():compare(s,field,s.get(field),value)
        activation_checks.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
            'reconstructed':reconstructed['fault_activation'],'summary_match':same(s['fault_activation'],reconstructed['fault_activation'])})
        checks.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
            'rows':len(raw),'charged':s['charged_physical_executions'],'eligible':n,'failures':fail,'oracle_rule_rows_checked':oracle_checks,
            'common_core_true_but_excluded':core_gate_difference,'zero_policy_common_rows':zero_common_count,
            'summary_registry_mismatches':len(mismatches)-before,'row_inconsistencies':len(row_issues)-before_issues,
            'summary_sha256':sha(sp),'episode_csv_sha256':sha(ep),'source_ref':ep.relative_to(root).as_posix()})
        counts_by_stage[s['stage']].update(runs=1,rows=len(raw),eligible=n,failures=fail,oracle_checked=oracle_checks)
        allcounts.update(rows=len(raw),eligible=n,failures=fail,oracle_checked=oracle_checks,
            missing_execution_seconds=missing_time,zero_policy_common_rows=zero_common_count,core_gate_differences=core_gate_difference)
        if s['stage']=='production' and s['framework'] in COMMON:
            common_metrics.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                'charged':s['charged_physical_executions'],'committed':len(raw),'eligible':n,'failures':fail,'failure_rate':divide(fail,n),
                'distinct_failing_cases':len(case_ids),'failure_type_count':len(types),'primary_failure_type_counts':dict(types),
                'zero_policy_common_rows':zero_common_count,'source_ref':ep.relative_to(root).as_posix()})
            for threshold in cfg['oracle'].get('sensitivity_achievement_thresholds',[1,2,3]):
                available=[r for r in eligible_data if r['death'] is not None and r['distinct_achievements'] is not None]
                failures=sum(r['death'] or r['distinct_achievements']<threshold for r in available)
                threshold_rows.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                    'minimum_achievements':threshold,'eligible_original':n,'endpoint_fields_available':len(available),
                    'failures':failures,'failure_rate':divide(failures,len(available)),
                    'scope':'original eligible rows; existing executed endpoints; zero-policy catalogue retained; no adaptive rerun'})
            for cap in cfg['budgets'].get('report_prefixes',[300,500]):
                selected=[r for r in eligible_data if r['physical_execution_index']<=cap]
                observed=sum(v<=cap for v in physical_indices)
                prefix_rows.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                    'charged_prefix':cap,'run_reached_prefix':s['charged_physical_executions']>=cap,'committed_prefix_rows':observed,
                    'charged_positions_without_committed_row':cap-observed,'eligible':len(selected),'failures':sum(r['failure'] for r in selected),
                    'failure_rate':divide(sum(r['failure'] for r in selected),len(selected)),
                    'scope':'same adaptive execution prefix; missing attempt positions retain physical charges'})
        if index%100==0:print(f'Checked {index}/{len(summaries)} run CSVs; rows {allcounts["rows"]:,}; summary discrepancies {len(mismatches)}; row inconsistencies {len(row_issues)}',flush=True)
    grouped=collections.Counter((r['framework'],r['condition']) for r in common_metrics)
    assert len(common_metrics)==240 and all(grouped[f,c]==10 for f in COMMON for c in CONDITIONS)
    assert len([r for r in checks if r['stage']=='production'])==plan['all_tester_job_count']
    aggregate_activation=[{'stage':k[0],'framework':k[1],'executed_condition':k[2],'output_role':k[3],**dict(v)} for k,v in sorted(activation_groups.items(),key=str)]
    planned_groups=collections.defaultdict(list)
    for _,s in summaries.values():
        if s['stage']=='production':planned_groups[s['framework'],s['condition']].append(s)
    s27=[]
    injection_fields=['active_true','active_false','active_unavailable','effective_true','effective_false','effective_unavailable',
        'component_read_true','component_read_false','component_read_unavailable','actor_read_true','actor_read_false','actor_read_unavailable',
        'target_delta_positive_rows','injected_positive_policy_rows','positive_policy_target_delta_positive_rows',
        'positive_policy_fully_instrumented_rows','ineffective_zero_policy_rows','ineffective_positive_policy_rows']
    for framework in FRAMEWORKS:
        matching=[(condition,ss) for (f,condition),ss in planned_groups.items() if f==framework]
        for condition,ss in sorted(matching):
            g=framework_activation[framework,condition];n=g['committed_rows'];injected=g['injected_rows']
            reason='; '.join(sorted({s.get('reason') or s['status'] for s in ss})) if not n else None
            status='no_episode_records' if not n else 'injection_instrumentation_available' if injected else 'clean_or_sham_control_records_only'
            s27.append({'framework':framework,'condition':condition,'production_runs':len(ss),
                'native_status_counts':dict(collections.Counter(s['status'] for s in ss)),
                'balanced_common_cohort':framework in COMMON and condition in CONDITIONS,
                'committed_rows':n,'common_eligible_rows':g['common_eligible_rows'],'injected_rows':injected,
                'clean_or_sham_rows':g['clean_or_sham_rows'],
                'controls_inactive_and_ineffective_rows':g['controls_inactive_and_ineffective_rows'] if g['clean_or_sham_rows'] else None,
                **{key:g[key] if injected else None for key in injection_fields},
                'activation_endpoint_status':status,'no_record_reason':reason,
                'scope':'recorded physical-episode instrumentation; condition is run assignment; actual clean/control rows counted separately; no native-alarm truth',
                'source_ref':'reviews/live_v2/runs/production/*/episode_metrics.csv and summary.json'})
    assert set(r['framework'] for r in s27)==set(FRAMEWORKS)
    # Heterogeneous counters get one explicit shared column inventory.
    afields=['stage','framework','executed_condition','output_role']+sorted({col for r in aggregate_activation for col in r}-{'stage','framework','executed_condition','output_role'})
    file_outputs={'run_checks.csv':checks,'summary_mismatches.csv':mismatches,'row_inconsistencies.csv':row_issues,
        'activation_run_checks.csv':activation_checks,'activation_exceptions.csv':activation_exceptions,
        'S27_full_row_activation.csv':s27,
        'ineffective_injected_rows.csv':ineffective_injected,
        'common_cohort_240_endpoints.csv':common_metrics,'known_exclusion_rows.csv':catalogue,
        'all_zero_policy_common_rows.csv':zero_rows,'nondeath_common_failures.csv':nondeath,'horizon_reconstruction.csv':horizon_checks,
        'achievement_threshold_sensitivity_by_run.csv':threshold_rows,'budget_prefix_sensitivity_by_run.csv':prefix_rows,
        'duplicate_episode_ids_across_runs.csv':global_duplicates}
    for name,data in file_outputs.items():write_csv(out/name,data)
    write_csv(out/'activation_by_stage_framework_condition_role.csv',aggregate_activation,afields)
    extension_inputs={}
    for name,data in [('achievement_threshold',threshold_rows),('physical_prefix',prefix_rows)]:
        dim='minimum_achievements' if name=='achievement_threshold' else 'charged_prefix'
        gg=collections.defaultdict(list)
        for r in data:gg[r['framework'],r['condition'],r[dim]].append(r['failure_rate'])
        display=[]
        for (f,c,parameter),vals in gg.items():
            valid=[v for v in vals if v is not None]
            display.append({'framework':f,'condition':c,dim:parameter,'runs':len(valid),
                'mean_failure_rate':statistics.fmean(valid) if valid else None,'sample_sd':statistics.stdev(valid) if len(valid)>1 else None})
        write_csv(out/(name+'_summary.csv'),display);extension_inputs[name]={'run_rows':len(data),'group_rows':len(display)}
    activation_by_condition={}
    for label,selector in [('all_records',lambda r:True),
        ('balanced_production',lambda r:r['stage']=='production' and r['framework'] in COMMON)]:
        groups=collections.defaultdict(collections.Counter)
        for r in aggregate_activation:
            if selector(r):
                for k,v in r.items():
                    if k not in ('stage','framework','executed_condition','output_role'):groups[r['executed_condition']][k]+=v
        activation_by_condition[label]={k:dict(v) for k,v in groups.items()}
    summary={'schema':'crafter_recovered_episode_independent_audit_v1','source_root':str(root),'run_count':len(summaries),
      'detailed_csv_count':len(detailed),'registry_run_count':len(registry),'counts':dict(allcounts),
      'by_stage':{k:dict(v) for k,v in counts_by_stage.items()},'checks_per_scope':dict(field_check_counts),
      'summary_registry_mismatches':len(mismatches),'row_inconsistencies':len(row_issues),
      'row_issue_counts':dict(collections.Counter(r['issue'] for r in row_issues)),
      'all_summary_counts_and_endpoint_fields_match':not mismatches,
      'common_cohort_runs':len(common_metrics),'common_cohort_groups':len(grouped),
      'common_cohort_totals':{key:sum(r[key] for r in common_metrics) for key in ['charged','committed','eligible','failures','zero_policy_common_rows']},
      'known_exclusions_requested':len(CATALOGUE),'known_exclusions_found':len(catalogue),
      'known_exclusions_zero_policy_verified':sum(r['zero_policy_verified'] for r in catalogue),
      'total_observed_zero_policy_common_rows':len(zero_rows),'uncatalogued_zero_policy_common_rows':sum(not r['previously_catalogued'] for r in zero_rows),
      'nondeath_common_failure_rows':len(nondeath),'injected_positive_policy_instrumentation_exceptions':len(activation_exceptions),
      'activation_by_executed_condition':activation_by_condition,
      'S27':{'frameworks_visible':len({r['framework'] for r in s27}),'framework_condition_rows':len(s27),
             'no_episode_record_rows':sum(r['activation_endpoint_status']=='no_episode_records' for r in s27),
             'unit':'recorded episode execution; separate from fixed-panel matched pairs and native alarm accuracy'},
      'ineffective_injected_rows':len(ineffective_injected),
      'ineffective_injected_scope':{'framework_counts':dict(collections.Counter(r['framework'] for r in ineffective_injected)),
          'role_counts':dict(collections.Counter(r['role'] for r in ineffective_injected)),
          'all_zero_policy':all(r['policy_length']==0 for r in ineffective_injected),
          'all_common_ineligible':all(r['common_eligible'] is False for r in ineffective_injected),
          'all_oracle_ineligible':all(r['oracle_eligible'] is False for r in ineffective_injected)},
      'global_duplicate_episode_ids':len(global_duplicates),'supported_sensitivity_outputs':extension_inputs,
      'policy_horizon_rows_reconstructed':len(horizon_checks),
      'provenance':{'script_sha256':sha(__file__),'study_manifest_sha256':sha(root/'metadata/study_manifest.json'),
         'run_registry_sha256':sha(root/'reviews/live_v2/run_metrics.csv'),
         'evaluated_source_sha256':{name:sha(a.package_root/'crafter_revision'/name) for name in ['online_analysis_v2.py','oracles.py','runtime.py','failure_evidence.py']}},
      'interpretive_limits':['Compact CSV row consistency is not independent raw-trajectory reproduction.',
         'The common gate omits raw case.setup_only and case.native_monitor fields; exported necessary gates are checked and any extra exclusions are counted.',
         'Oracle labels are checked against saved death and achievement endpoint fields; this does not independently validate those fields against full raw arrays.',
         'Activation flags and delta counters document instrumentation; they do not by themselves establish induced behavioral failure or alarm accuracy.',
         'All sensitivities use existing executed trajectories; no counterfactual adaptive search is reconstructed.',
         'New recovered copies have their own hashes; complete detailed rows do not retroactively establish an atomic historical snapshot.',
         'CSV completeness does not fill missing session timing or omitted semantic-group endpoint fields.'],
      'outputs':list(file_outputs)+['activation_by_stage_framework_condition_role.csv','achievement_threshold_summary.csv','physical_prefix_summary.csv','summary.json','findings.md','changed_findings.md','changed_findings.json']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    lines=['# Recovered Crafter episode evidence: independent audit','',
      f'The merged evidence contains {len(summaries)} summaries, {len(detailed)} detailed episode CSVs and {len(registry)} registered runs. The CSVs contain {allcounts["rows"]:,} committed episode rows.','',
      f'There are {len(mismatches)} summary/registry reconstruction discrepancies and {len(row_issues)} row-level inconsistencies. All flags remain in the companion machine-readable files; no primary result was changed.','',
      f'All {len(common_metrics)} common-cohort runs have detailed endpoint verification. The audit checked {allcounts["oracle_checked"]:,} saved oracle-eligible labels against the recorded death and distinct-achievement fields. This is endpoint-record consistency, not a full raw-trajectory truth audit.','',
      f'Both prior catalogue IDs were sought: {len(catalogue)} were found and {sum(r["zero_policy_verified"] for r in catalogue)} have zero policy length. There are {len(zero_rows)} common-eligible zero-policy rows in the full evidence, of which {sum(not r["previously_catalogued"] for r in zero_rows)} were not in the prior catalogue.','',
      f'Injected executions with positive policy length have {len(activation_exceptions)} exceptions to the recorded active/effective/component-read/actor-read/positive-target-delta check. Per-run activation summaries were independently reconstructed. These fields do not supply native-alarm truth.','',
      '## Newly complete reporting support','',
      'The recovered rows support whole-cohort checks of distinct failing case IDs, observed primary failure-type counts, achievement thresholds, and charged physical prefixes. The saved horizon outcomes are independently aggregated from detailed rows and reconciled with summaries. These are analyses of the same executed evidence.','',
      'The full row schema still omits the original total-achievement semantic_group and inclusive session-time fields. Complete CSV availability does not authorize inventing those endpoints or interpreting execution-call totals as complete campaign elapsed time.','',
      '## Reporting statements reconciled after recovery','',
      f'Earlier partial-export reports described incomplete episode coverage and an absent catalogue row. Those statements are historical. '
      f'The recovered evidence now verifies {len(detailed)}/{len(registry)} detailed run CSVs, {len(common_metrics)} common-cohort runs, '
      f'and {sum(r["zero_policy_verified"] for r in catalogue)}/{len(CATALOGUE)} catalogue rows with zero policy length. '
      'The revised statistics generator reports catalogue and detailed-row coverage from current inputs. '
      'The original S11 estimates and primary outcome labels remain separate from coverage updates and labelled sensitivities.','',
      '## Limits','']+[f'- {v}' for v in summary['interpretive_limits']]+['']
    (out/'findings.md').write_text('\n'.join(lines))
    changed={'schema':'crafter_recovered_episode_changed_findings_v1',
        'detailed_episode_coverage':{'verified_csvs':len(detailed),'registered_runs':len(registry),'committed_rows':allcounts['rows'],
            'common_runs_verified':len(common_metrics),'summary_registry_discrepancies':len(mismatches),'row_inconsistencies':len(row_issues)},
        'common_cohort':summary['common_cohort_totals'],
        'all_common_endpoints_including_dlbt':{'eligible':allcounts['eligible'],'failures':allcounts['failures']},
        'known_exclusions':{'catalogued':len(CATALOGUE),'present':len(catalogue),
            'zero_policy_verified':sum(r['zero_policy_verified'] for r in catalogue),'additional_uncatalogued':sum(not r['previously_catalogued'] for r in zero_rows)},
        'activation_by_executed_condition':activation_by_condition,
        'ineffective_injected_rows':len(ineffective_injected),'ineffective_injected_scope':summary['ineffective_injected_scope'],
        'positive_policy_instrumentation_exceptions':len(activation_exceptions),
        'newly_complete_sensitivity_support':extension_inputs,
        'all_common_prefixes_have_full_committed_positions':all(r['charged_positions_without_committed_row']==0 and r['run_reached_prefix'] for r in prefix_rows),
        'observed_nondeath_common_failures':len(nondeath),'S27':summary['S27'],
        'changes_are_verification_and_reporting_only':True,
        'remaining_limits':summary['interpretive_limits'],
        'source_refs':['summary.json','run_checks.csv','common_cohort_240_endpoints.csv','known_exclusion_rows.csv','S27_full_row_activation.csv',
                       'activation_by_stage_framework_condition_role.csv','ineffective_injected_rows.csv','achievement_threshold_sensitivity_by_run.csv','budget_prefix_sensitivity_by_run.csv']}
    (out/'changed_findings.json').write_text(json.dumps(changed,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    balanced=activation_by_condition['balanced_production'];injected=sum(balanced[c]['rows'] for c in CONDITIONS[2:])
    injected_effective=sum(balanced[c].get('effective_true',0) for c in CONDITIONS[2:])
    all_positive=sum(activation_by_condition['all_records'][c]['positive_policy_rows'] for c in CONDITIONS[2:])
    all_positive_delta=sum(activation_by_condition['all_records'][c].get('positive_policy_target_delta_positive_rows',0) for c in CONDITIONS[2:])
    notes=['# Changed findings after the missing-evidence recovery','',
       f'All {len(detailed)}/{len(registry)} detailed episode CSVs are verified. They contain {allcounts["rows"]:,} committed rows. '
       f'The audit found {len(mismatches)} summary/registry discrepancies and {len(row_issues)} row-level inconsistencies.','',
       f'The complete common cohort has {len(common_metrics)} runs, {summary["common_cohort_totals"]["charged"]:,} charged and committed executions, '
       f'{summary["common_cohort_totals"]["eligible"]:,} eligible endpoints and {summary["common_cohort_totals"]["failures"]:,} failures. '
       f'Including DLBT’s separately gated suffixes gives {allcounts["eligible"]:,} eligible endpoints and {allcounts["failures"]:,} failures; that conditional denominator is not pooled into the balanced comparison.','',
       f'The evidence now supplies {len(catalogue)}/{len(CATALOGUE)} catalogue rows; all observed catalogue verification flags remain explicit. '
       f'The full evidence contains {len(zero_rows)} common-eligible zero-policy rows and {changed["known_exclusions"]["additional_uncatalogued"]} additional uncatalogued cases. '
       'The original endpoint labels remain unchanged. The known-exclusion calculation remains a separately labelled sensitivity.','',
       f'All {injected_effective:,}/{injected:,} balanced injected executions record numerical effects, active injection, component reads and actor reads. '
       f'Across all recorded stages and frameworks, {all_positive_delta:,}/{all_positive:,} injected executions with positive policy length have a positive targeted component delta. '
       f'There are {len(activation_exceptions)} positive-policy instrumentation exceptions. These are recorded component effects, not proof of induced behavioral failure or native-alarm accuracy.','',
       f'The {len(ineffective_injected)} numerically ineffective injected records are separately listed. Their framework and role counts are '
       f'{json.dumps(summary["ineffective_injected_scope"]["framework_counts"],sort_keys=True)} and '
       f'{json.dumps(summary["ineffective_injected_scope"]["role_counts"],sort_keys=True)}. '
       f'All have zero policy length: {summary["ineffective_injected_scope"]["all_zero_policy"]}; all are common-ineligible: '
       f'{summary["ineffective_injected_scope"]["all_common_ineligible"]}.','',
       f'Full common-run row coverage supports {len(threshold_rows)} achievement-threshold run views and {len(prefix_rows)} physical-prefix run views. '
       f'Every requested common physical prefix has all committed positions: {changed["all_common_prefixes_have_full_committed_positions"]}. '
       'These sensitivities describe the same executed trajectories. They do not rerun adaptive testing or select a new primary endpoint.','',
       'S27_full_row_activation.csv retains every framework, including no-record reasons. It is separate from the fixed-panel matched-pair table T4. '
       'Complete CSVs do not fill missing raw trajectories, session-inclusive timing, native learning artifacts or the total-achievement semantic-group endpoint.','']
    (out/'changed_findings.md').write_text('\n'.join(notes))
    print(json.dumps({k:summary[k] for k in ['run_count','detailed_csv_count','summary_registry_mismatches','row_inconsistencies',
        'common_cohort_runs','known_exclusions_found','total_observed_zero_policy_common_rows','uncatalogued_zero_policy_common_rows',
        'injected_positive_policy_instrumentation_exceptions']},indent=2))

if __name__=='__main__':main()
