#!/usr/bin/env python3
"""Build saved-evidence Crafter tables. Never imports or runs experiment code.

Inputs are read-only ZIPs or directories with the study-relative layout. Tables
preserve reported endpoints; separately labelled sensitivity excludes two
previously reviewed zero-policy cases. Missing evidence never becomes zero.
Only NumPy is required beyond Python's standard library (protocol bootstrap).
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import sys
import zipfile
from pathlib import Path

VERSION = 'crafter_saved_reporting_tables_v1'
REPORTING_ID = 'dreamer_V3_Crafter'
CAMPAIGN_ALIAS = 'dreamerv3_crafter'
COMMON = ['QD-Testing', 'NR-RL', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph']
CONDITIONS = ['clean', 'sham', 'rssm_memory_scale', 'rssm_posterior_permute']
FRAMEWORKS = ['AdaStop', 'F-Oracle', 'CUSUM-RL', 'DLBT', 'QD-Testing', 'STARLA',
              'Indago', 'AlphaTest', 'NR-RL', 'SBF', 'MDPFuzz', 'pi-Fuzz', 'GMBT',
              'CureFuzz', 'RLMutation', 'FS', 'MDPMorph', 'μPRL']
CONFIGURATIONS = [('dynaq_taxi', 'Dyna-Q', 'Taxi'),
 ('dynaq_frozenlake', 'Dyna-Q', 'FrozenLake'), ('muzero_connect_four', 'MuZero', 'Connect Four'),
 ('muzero_cartpole', 'MuZero', 'CartPole'), ('pets_pendulum', 'PETS-style', 'Pendulum'),
 ('dreamerv3_crafter', 'DreamerV3', 'Crafter'), ('muzero_lunarlander', 'MuZero', 'LunarLander')]
# A transparent amendment catalogue, not an overwrite of original evidence.
# The second row may be absent from a partial export; provenance remains explicit.
KNOWN_EXCLUSIONS = {
 '2bb265f4424b1619fb04781de1fd5177aaec3d9e5cbc150b1b3e9ff0d500197e':
 '2ed512294ca1f0ac207ce5e316759d9d2b11a3ee70794cb72b71f46e45f27b8f',
 '4c43b7d00289df3dd18013ecd80ba51ac765676fcbbade01960a28210e1421fb':
 '67288c0d985a7a6f9bb773eeeeab0b29504513ac95cfb3adbb3c629568d3e6b8'}

def sha(data): return hashlib.sha256(data).hexdigest()
def compact(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
def truth(value):
    if value in (True, 'True', 'true', '1', 1): return True
    if value in (False, 'False', 'false', '0', 0): return False
    return None
def number(value, default=None):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (ValueError, TypeError): return default
def integer(value, default=0):
    out = number(value)
    return int(out) if out is not None else default
def parsed(value, default=None):
    if isinstance(value, (dict, list)): return value
    try: return json.loads(value)
    except (ValueError, TypeError): return default
def average(values):
    vals = [float(x) for x in values if number(x) is not None]
    return statistics.mean(vals) if vals else None
def sd(values):
    vals = [float(x) for x in values if number(x) is not None]
    return statistics.stdev(vals) if len(vals) > 1 else None
def ratio(a, b, scale=1): return scale * a / b if b else None
def counts(rows, key): return dict(sorted(collections.Counter(r.get(key) for r in rows).items(), key=lambda p:str(p[0])))
def distinct(rows, key): return sorted({r.get(key) for r in rows if r.get(key) is not None}, key=str)
def reference_path(stage, run_id, filename='summary.json'):
    return f'reviews/live_v2/runs/{stage}/{run_id}/{filename}'

class Evidence:
    """Read-only union; overlapping unequal files are rejected, not overwritten."""
    def __init__(self, paths):
        self.entries = {}; self.containers = []; self.inputs = []; self.duplicates = []; self.read_hashes = {}
        for index, item in enumerate(paths):
            path = Path(item).expanduser().resolve()
            if path.is_dir():
                names = [p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()]
                handle = path
                digest = None
            else:
                handle = zipfile.ZipFile(path)
                names = [n for n in handle.namelist() if not n.endswith('/')]
                with path.open('rb') as file:
                    digest = hashlib.file_digest(file, 'sha256').hexdigest()
            self.containers.append(handle)
            self.inputs.append({'input_index':index, 'name':path.name, 'kind':'directory' if path.is_dir() else 'zip',
                                'sha256':digest, 'member_count':len(names)})
            for name in names:
                # Exact study-relative paths; no extraction and no arbitrary path execution.
                if name in self.entries:
                    previous = self.read(name)
                    current = (handle / name).read_bytes() if isinstance(handle, Path) else handle.read(name)
                    if previous != current:
                        raise ValueError(f'Conflicting evidence for {name}; select a single frozen snapshot')
                    self.duplicates.append({'member':name, 'identical':True, 'input_index':index})
                else: self.entries[name] = index
    def read(self, name):
        handle = self.containers[self.entries[name]]
        data = (handle / name).read_bytes() if isinstance(handle, Path) else handle.read(name)
        digest = sha(data)
        if name in self.read_hashes and self.read_hashes[name]['sha256'] != digest:
            raise ValueError(f'Evidence changed while being read: {name}')
        self.read_hashes[name] = {'member':name,'input_index':self.entries[name],'sha256':digest,'bytes':len(data)}
        return data
    def json(self, name, default=None):
        return json.loads(self.read(name)) if name in self.entries else default
    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig')))) if name in self.entries else None
    def matching(self, suffix, prefix=''):
        return sorted(n for n in self.entries if n.startswith(prefix) and n.endswith(suffix))

class Output:
    def __init__(self, directory):
        self.root = Path(directory).resolve(); self.root.mkdir(parents=True, exist_ok=True)
        self.tables = self.root / 'tables'; self.tables.mkdir(exist_ok=True)
        self.inventory = []; self.export_rows = []
    def write(self, filename, rows, fields=None):
        rows = list(rows)
        if fields is None:
            fields = list(dict.fromkeys(key for row in rows for key in row)) or ['status', 'reason']
        path = self.tables / filename
        with path.open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction='raise')
            writer.writeheader()
            for row in rows:
                writer.writerow({key: 'NA' if row.get(key) is None else compact(row[key]) if isinstance(row[key], (dict,list,tuple)) else row[key] for key in fields})
        self.export_rows.append({'file':'tables/'+filename, 'rows':len(rows), 'columns':len(fields),
                                 'sha256':sha(path.read_bytes()), 'bytes':path.stat().st_size})
        return rows
    def table(self, id, title, filename, rows, unit, scope, note, source_refs, **extra):
        result = self.write(filename, rows)
        self.inventory.append({'id':id,'title':title,'file':'tables/'+filename,'unit':unit,
                               'scope':scope,'note':note,'source_refs':source_refs,
                               'group':'main' if id.startswith('T') else 'supplement', **extra})
        return result

def authenticate_package(path):
    package = Path(path).resolve()
    manifest_path = package / 'release_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if sha(compact(manifest.get('files',{})).encode()) != manifest.get('package_id'):
        raise ValueError('Source package ID does not match its canonical file-hash map')
    checks = []
    for rel, expected in manifest.get('files', {}).items():
        file = package / rel
        resolved = file.resolve()
        if package not in resolved.parents: raise ValueError('Unsafe package manifest path')
        actual = sha(file.read_bytes()) if file.is_file() else None
        checks.append({'file':rel,'expected_sha256':expected,'actual_sha256':actual,'matches':actual == expected})
    if not checks or not all(row['matches'] for row in checks):
        raise ValueError('Evaluated source package failed manifest authentication')
    return package, manifest, checks

def group_runs(rows):
    out = collections.defaultdict(list)
    for row in rows: out[row['framework'], row['condition']].append(row)
    for values in out.values(): values.sort(key=lambda row:(integer(row.get('tester_rep')),row['run_id']))
    return out

def native_decisions(evidence, summaries):
    all_rows = []
    for summary in summaries:
        name = reference_path(summary['stage'], summary['run_id'], 'native_decision_index.csv')
        for record in evidence.csv(name) or []:
            detail = parsed(record.get('native_detail'), {})
            ref = parsed(record.get('independent_truth'), {})
            record = {**record, 'native_detail':detail, 'independent_truth':ref,
                      'run_id':summary['run_id'], 'framework':summary['framework'], 'condition':summary['condition'],
                      'tester_rep':summary['tester_rep'],'stage':summary['stage'],'source_ref':name}
            all_rows.append(record)
    return all_rows

def build(args):
    import numpy as np
    ev = Evidence([args.source] + args.evidence)
    out = Output(args.out)
    package, release, source_checks = authenticate_package(args.source_package)
    cfg = ev.json('metadata/effective_config.json')
    manifest = ev.json('metadata/study_manifest.json')
    plan = ev.json('metadata/workload_plan.json')
    subject = ev.json('metadata/subject_description.json', {})
    report = ev.json('reviews/live_v2/report.json', {})
    if not all([cfg,manifest,plan]): raise ValueError('Missing required frozen configuration, manifest, or workload plan')
    frozen = manifest.get('definition', {}).get('scientific_configuration', {})
    if cfg.get('study_id') != 'dreamerv3_crafter_revision_v2_h250':
        raise ValueError('This importer is specific to the revised Crafter H250 study')
    names = ev.matching('/summary.json','reviews/live_v2/runs/')
    summaries = []
    for name in names:
        row = ev.json(name); row['_source_ref'] = name
        summaries.append(row)
    summaries.sort(key=lambda row:(row['stage'], FRAMEWORKS.index(row['framework']) if row['framework'] in FRAMEWORKS else 99, str(row['condition']),integer(row['tester_rep']),row['run_id']))
    if len({s['run_id'] for s in summaries}) != len(summaries): raise ValueError('Duplicate run summaries')
    production = [s for s in summaries if s['stage']=='production']
    by_run = {s['run_id']:s for s in summaries}; grouped = group_runs(production)
    for field in ['study_id','scientific_config_id','model_id','study_manifest_id']:
        identities = distinct(production, field)
        if len(identities) != 1: raise ValueError(f'Mixed {field}: {identities}')
    if distinct(production, 'study_manifest_id') != [manifest['identity']]: raise ValueError('Manifest identity mismatch')
    native = native_decisions(ev, summaries)
    native_groups = collections.defaultdict(list)
    for row in native: native_groups[row['framework'],row['condition'],row['claim'],row['unit']].append(row)
    episode_cache = {}; row_checks = []; zero_rows = []; nondeath_rows = []
    for s in summaries:
        name = reference_path(s['stage'],s['run_id'],'episode_metrics.csv')
        rows = ev.csv(name)
        if rows is None: continue
        episode_cache[s['run_id']] = rows
        valid = [r for r in rows if truth(r.get('common_eligible')) is True]
        failures = [r for r in valid if truth(r.get('failure')) is True]
        identity_ok = all(r.get('framework')==s['framework'] and r.get('model_id')==s['model_id'] and integer(r.get('tester_rep'))==integer(s['tester_rep']) for r in rows)
        check = {'run_id':s['run_id'],'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],
                 'tester_rep':s['tester_rep'],'detail_rows':len(rows),'summary_committed':s['committed_episodes'],
                 'detail_common_eligible':len(valid),'summary_common_eligible':s['common_eligible_episodes'],
                 'detail_common_failures':len(failures),'summary_common_failures':s['common_task_failures'],
                 'identity_match':identity_ok,'source_ref':name}
        check['counts_match'] = len(rows)==integer(s['committed_episodes']) and len(valid)==integer(s['common_eligible_episodes']) and len(failures)==integer(s['common_task_failures'])
        row_checks.append(check)
        for r in valid:
            detail = {'run_id':s['run_id'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                      **{k:r.get(k) for k in ['episode_id','case_id','physical_execution_index','policy_length','prefix_steps','physical_steps','failure','death','truncated','failure_types','outcome_types','execution_issue_types']},'source_ref':name}
            if number(r.get('policy_length')) is not None and number(r['policy_length']) <= 0: zero_rows.append(detail)
            if truth(r.get('failure')) is True and truth(r.get('death')) is False:
                progress = parsed(r.get('policy_progress'), {})
                horizon = next((h for h in parsed(r.get('horizon_outcomes'), []) if integer(h.get('policy_horizon'))==250),{})
                nondeath_rows.append({**detail,'minimum_health':progress.get('resource_minima',{}).get('health'),
                    'final_health_h250':horizon.get('final_health'),'distinct_achievements':r.get('distinct_achievements'),
                    'policy_return':r.get('policy_return'),'symptom_types':r.get('symptom_types'),
                    'precursor_counts':r.get('precursor_counts'),'raw_trace_supplied':bool(r.get('trace_path') in ev.entries),
                    'scope':'CSV-derived observations; causal attribution unresolved'})
    if any(not r['counts_match'] or not r['identity_match'] for r in row_checks):
        out.write('row_validation_checks.csv', row_checks)
        raise ValueError('Episode CSV summaries/identities disagree; see row_validation_checks.csv')
    out.write('row_validation_checks.csv',row_checks)
    out.write('observed_zero_policy_eligible_rows.csv',zero_rows)
    out.write('observed_nondeath_common_failure_rows.csv',nondeath_rows)

    # Design-selected cohort: six mechanisms with the same full-horizon subject endpoint,
    # 500 charged physical executions, all four conditions, and all ten tester runs.
    cohort_complete = {}
    for f in COMMON:
        rows = [s for s in production if s['framework']==f]
        cohort_complete[f] = all(len(grouped[f,c])==len(cfg['repetitions']) and
            {integer(r['tester_rep']) for r in grouped[f,c]}==set(cfg['repetitions']) and
            all(integer(r['charged_physical_executions'])==integer(cfg['budgets']['physical_evaluations']) and integer(r['policy_horizon'])==integer(cfg['episode']['max_steps']) and number(r.get('common_failure_rate')) is not None for r in grouped[f,c]) for c in CONDITIONS)
    common_runs = [r for r in production if r['framework'] in COMMON]
    common_ids = {r['run_id'] for r in common_runs}
    readiness = {r['framework']:r for r in ev.json('metadata/native_readiness_worker_0.json',{}).get('frameworks',[])}
    evidence_map = json.loads((package/'docs/framework_evidence.json').read_text())
    mechanism = {r['framework']:r for r in evidence_map['frameworks']}
    budget_map = {r['framework']:r for r in plan['budget_table']}
    eligibility = collections.defaultdict(list)
    for row in plan['eligibility']: eligibility[row['framework']].append(row)
    sid = {'reporting_id':REPORTING_ID,'study_id':cfg['study_id'],'subject_id':cfg['subject_id'],
           'model_id':production[0]['model_id'],'scientific_config_id':production[0]['scientific_config_id'],
           'study_manifest_id':manifest['identity'],'package_id':release['package_id']}
    all_details = len(episode_cache); common_details = sum(rid in episode_cache for rid in common_ids)

    t1=[]
    for rid, agent, task in CONFIGURATIONS:
        here = rid==CAMPAIGN_ALIAS
        t1.append({'reporting_id':REPORTING_ID if here else rid,'registry_reporting_id':rid,'agent':agent,'task':task,'study_id':cfg['study_id'] if here else None,
            'evidence_status':'saved_Crafter_snapshot_partial_episode_detail' if here and all_details<len(summaries) else 'saved_Crafter_snapshot' if here else 'not_assessed_in_this_package',
            'production_run_summaries':len(production) if here else None,'all_run_summaries':len(summaries) if here else None,
            'episode_csvs_available':all_details if here else None,'common_cohort_runs':len(common_runs) if here else None,
            'common_cohort_episode_csvs':common_details if here else None,'source_ref':'metadata/study_manifest.json; reviews/live_v2/runs/**/summary.json' if here else None,
            'scope':'Configuration-specific results only; cross-configuration attribution is not established here'})
    out.table('T1','Study configurations and evidence coverage','T1_configurations.csv',t1,'configuration','seven planned reporting configurations; only Crafter processed','Reporting IDs do not replace frozen study IDs.', ['metadata/study_manifest.json','reviews/live_v2/report.json'])
    settings = [('policy_horizon',cfg['episode']['max_steps'],'policy actions after handover'),
     ('native_environment_limit',cfg['environment']['native_time_limit'],'not the common failure deadline'),
     ('common_physical_cap',cfg['budgets']['physical_evaluations'],'all charged initialization, search, probes and pair roles'),
     ('repetitions',cfg['repetitions'],'tester repetitions conditional on one fixed checkpoint'),
     ('primary_oracle',cfg['oracle'],'death or no new distinct achievement by H250; administratively truncated survival alone is not failure'),
     ('horizon_origin',cfg['episode']['horizon_change_justification'],'prospective study profile; not literature-standard deadline'),
     ('conditions',cfg['conditions'],'clean and sham controls, two declared component injections'),
     ('faults', {k:cfg['faults'][k] for k in cfg['conditions']},'only these evaluated conditions'),
     ('bootstrap',cfg['statistics'],'unpaired unless explicit matched block IDs; 2000 resamples'),
     ('independent_component_panel_worlds',cfg['reference']['validation_worlds'],'fixed panel separate from discovery-selected validation'),
     ('discovery_selection',{'failures':cfg['reference']['discovery_failure_cases'],'nonfailures':cfg['reference']['discovery_nonfailure_cases']},'first selected distinct cases; not a population-prevalence sample'),
     ('native_learning',cfg['native_learning'],'native prerequisites retain separate IDs and status; bounded continuation is not full original training')]
    out.table('T2','Crafter design and settings','T2_design.csv',[{'setting':k,'value':v,'interpretation':n,'source_ref':'metadata/effective_config.json'} for k,v,n in settings],'setting','frozen Crafter H250 protocol','No budget, horizon, oracle, seed, or condition is retuned in reporting.',['metadata/effective_config.json','metadata/study_manifest.json'])

    t3=[]; s1=[]
    for f in FRAMEWORKS:
        rr=[s for s in production if s['framework']==f]; e=eligibility[f][0] if eligibility[f] else {}; ready=readiness.get(f,{}); m=mechanism.get(f,{})
        status=counts(rr,'status'); reasons=distinct(rr,'reason')
        if f in COMMON: c='balanced_common_H250_500_physical'; why='Design-comparable full-horizon common endpoint; includes all ten runs in each condition'
        elif f=='DLBT': c='conditional_native_suffix'; why='Eligible suffix occurs only after safe target reach; separate conditional denominator'
        else: c='native_role_or_unavailable'; why='Native unit, endpoint or prerequisites differ from balanced full-horizon common cohort'
        t3.append({'framework':f,'mechanism_family':e.get('family',m.get('mechanism_family')),
            'native_question':e.get('native_question'),'native_output_unit':e.get('output_unit'),
            'production_runs':len(rr),'actual_status_counts':status,'actual_reasons':reasons,
            'cohort':c,'balanced_common_eligible':f in COMMON and cohort_complete.get(f,False),
            'cohort_reason':why,'common_eligible_episodes':sum(integer(r.get('common_eligible_episodes')) for r in rr),
            'primary_native_fault_accuracy':None,'accuracy_reason':'Claim-level independent truth is generally absent; qualified AdaStop negative controls are separate in S6',
            'intrinsic_native_incompatibility_established':False,'source_ref':'metadata/workload_plan.json; production summaries'})
        s1.append({'framework':f,'mechanism_family':e.get('family',m.get('mechanism_family')),
            'native_mechanism':m.get('native_mechanism'),'entrypoint':m.get('entrypoint',e.get('code_entry_point')),
            'implementation_files':m.get('implementation_files'),'declared_adaptation':m.get('declared_adaptation'),
            'runtime_scope':ready.get('implementation_scope'),'actual_status_counts':status,'actual_reasons':reasons,
            'metadata_blocker_attribution':ready.get('blocker_attribution'),'prerequisites':e.get('required_inputs'),
            'exact_frozen_settings':cfg['frameworks'].get(f), 'native_budget':budget_map.get(f,{}).get('native_budget'),
            'published_contracts_all_validated':False,'fidelity_scope':'Authenticated saved implementation metadata; independent source audit is a separate deliverable',
            'sources':m.get('sources',m.get('primary_source')),
            'source_ref':'docs/framework_evidence.json; metadata/native_readiness_worker_0.json; metadata/effective_config.json'})
    out.table('T3','Framework scope, applicability and cohorts','T3_framework_scope.csv',t3,'framework','all 18 frameworks','A blocked or unsupported contract is not a zero detection result.',['metadata/workload_plan.json','production summaries'])
    out.table('S1','Framework mechanisms, settings and fidelity','S1_mechanisms_settings.csv',s1,'framework','all 18 frameworks','Metadata fidelity declarations are not a proof of full native equivalence.',['evaluated source: docs/framework_evidence.json','metadata/effective_config.json','metadata/native_readiness_worker_0.json'])

    pair_rows=[]; fixed_pairs=[]
    for name in ev.matching('/validation_manifest.json','artifacts/'):
        data=ev.json(name)
        if '/discovery_validation/' not in name and '/fault_validation/' not in name: continue
        for p in data.get('pairs',[]):
            record={k:p.get(k) for k in ['pair_id','framework','condition','tester_rep','source_run_id','source_case_id','source_episode_id','source_physical_execution_index','case_id','clean_episode_id','faulty_episode_id','classification','replay_verified','search_replay_reproduced','action_sequence_changed','clean_task_failure','faulty_task_failure','induced_failure','inherited_failure','behavioural_positive','reason','causal_scope','validation_sampling','truth_unit','sham_equal']}
            record.update({'injection_applied':p.get('activation',{}).get('injection_applied'),'numerically_effective':p.get('activation',{}).get('numerically_effective'),
                           'actor_read':p.get('activation',{}).get('actor_read'),'component_read':p.get('activation',{}).get('component_read'),
                           'activation':p.get('activation'),'source_ref':name})
            (pair_rows if '/discovery_validation/' in name else fixed_pairs).append(record)
    out.write('T4_component_pairs.csv',fixed_pairs)
    t4=[]
    for condition in ['sham','rssm_memory_scale','rssm_posterior_permute']:
        rows=[r for r in fixed_pairs if r['condition']==condition]
        t4.append({'condition':condition,'pairs':len(rows),'injection_applied':sum(r['injection_applied'] is True for r in rows),
            'numerically_effective':sum(r['numerically_effective'] is True for r in rows),'actor_read':sum(r['actor_read'] is True for r in rows),
            'replay_verified':sum(r['replay_verified'] is True for r in rows),'sham_equal':sum(r['sham_equal'] is True for r in rows) if condition=='sham' else None,
            'action_sequence_changed':sum(r['action_sequence_changed'] is True for r in rows) if condition!='sham' else None,
            'induced_failures':sum(r['induced_failure'] is True for r in rows),'inherited_failures':sum(r['inherited_failure'] is True for r in rows),
            'classifications':counts(rows,'classification'),'unit':'matched fixed component pair',
            'source_ref':'; '.join(distinct(rows,'source_ref')),'scope':'Fixed independent component panel; not a framework detection-rate sample'})
    out.table('T4','Fixed-panel fault activation and observed effects','T4_component_validation.csv',t4,'matched component pair','fixed independent 36-pair panel','Component activation, action changes and induced common failures are distinct.',['artifacts/fault_validation/**/validation_manifest.json'])
    rules=[('common_FR','Mean of per-run failures / eligible full-horizon subject episodes','Do not pool native roles or encode unavailable as zero'),
      ('native_alarm','Recorded Boolean decision for its named claim and native unit','Alarm is not automatically a correctly detected injected fault'),
      ('RQ2','Physical executions and steps to first common failure; timing only within observed scope','First failure is not a first distinct defect'),
      ('RQ4','Recorded work across setup, execution, preparation, persistence and analysis','Invocation lower bounds are not makespan; nested scopes are not additive'),
      ('RQ5','SD over ten independent tester runs conditional on fixed subject','Not ten independently trained subjects'),
      ('RQ6','Observable endpoint types and overlapping symptoms','Case identity and symptoms do not count distinct root defects'),
      ('RQ7','Fixed component panel and separately discovery-selected replay panels','No population-prevalence inference from first-failure selected panels'),
      ('missing','Literal NA plus reason','No valid native or common unit means unavailable, not 0%'),
      ('statistics','2000 independent-arm percentile bootstrap; deterministic hash seeds','Pointwise exploratory contrasts under frozen protocol; no paired inference from repetition labels'),
      ('APFD','Unavailable','No ordered common test-by-distinct-fault matrix'),
      ('horizons','Saved H100/H150/H200/H250 prefix observations','Same executed trajectories, not new adaptive campaigns'),
      ('known_exclusion_sensitivity','Two catalogued zero-policy cases removed only in labelled sensitivity','Original outcomes, costs and adaptive search histories retained')]
    out.table('T5','Measurement and comparison rules','T5_measurement_rules.csv',[{'measurement':m,'definition':d,'limitation':l} for m,d,l in rules],'measurement rule','all Crafter reporting','The protocol is not changed to obtain more separated rates.',['metadata/study_manifest.json','docs/cost_accounting.md','docs/failure_taxonomy_v2.md'])

    s2=[]; common_by_run=[]; corrections=[]
    for s in summaries:
        rid=s['run_id']; den=integer(s.get('common_eligible_episodes')); failures=integer(s.get('common_task_failures'))
        s2.append({**{k:s.get(k) for k in ['run_id','stage','framework','condition','tester_rep','status','reason','charged_physical_executions','committed_episodes','common_eligible_episodes','common_task_failures','policy_horizon','native_decision_records','recorded_completed_physical_steps','model_id','scientific_config_id','study_manifest_id','hardware_id','journal_head_sha256']},
            'episode_csv_available':rid in episode_cache,'native_index_available':reference_path(s['stage'],rid,'native_decision_index.csv') in ev.entries,
            'balanced_common_cohort':rid in common_ids,'source_ref':s['_source_ref']})
        if rid not in common_ids: continue
        exc=1 if rid in KNOWN_EXCLUSIONS else 0
        common_by_run.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
            'charged_physical_executions':s['charged_physical_executions'],'eligible':den,'failures':failures,
            'fr_percent':ratio(failures,den,100),'known_exclusions':exc,'derived_eligible':den-exc,'derived_failures':failures-exc,
            'derived_fr_percent':ratio(failures-exc,den-exc,100),'distinct_failing_cases':s.get('distinct_failing_cases'),
            'first_failure_physical_execution':s.get('first_common_failure_physical_execution'),
            'recorded_completed_physical_steps':s.get('recorded_completed_physical_steps'),
            'execution_call_seconds':s.get('observed_execution_call_seconds'),'invocation_seconds_lower_bound':s.get('observed_invocation_seconds_lower_bound'),
            'episode_csv_available':rid in episode_cache,'complete_protocol_cohort':cohort_complete[s['framework']], 'source_ref':s['_source_ref']})
        if exc:
            exact=[r for r in episode_cache.get(rid,[]) if r.get('episode_id')==KNOWN_EXCLUSIONS[rid]]
            corrections.append({'run_id':rid,'episode_id':KNOWN_EXCLUSIONS[rid],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                'reason':'Previously reviewed eligible zero-policy setup termination','row_present_in_current_export':bool(exact),
                'current_row_zero_policy_verified':bool(exact and number(exact[0].get('policy_length'))==0),
                'original_eligible':den,'original_failures':failures,'derived_eligible':den-1,'derived_failures':failures-1,
                'provenance':'Frozen prior-reviewed correction catalogue in reporting code; current rows checked where supplied',
                'limitation':'Sensitivity only; does not recreate an adaptive campaign after an earlier search-label correction'})
    out.table('S2','Execution coverage and physical denominators','S2_run_coverage.csv',s2,'saved run','all production, validation, reference and profile runs','A run summary may be available when detailed episode rows are not.',['reviews/live_v2/runs/**/summary.json'])
    out.write('common_by_run.csv',common_by_run)
    out.write('known_exclusion_sensitivity.csv',corrections)
    s3=[]
    for f in FRAMEWORKS:
        cs=CONDITIONS if any((f,c) in grouped for c in CONDITIONS) else distinct([s for s in production if s['framework']==f],'condition') or ['not_recorded']
        for c in cs:
            rows=grouped.get((f,c),[]); valid=[r for r in rows if number(r.get('common_failure_rate')) is not None]
            vals=[100*r['common_failure_rate'] for r in valid]
            derived=[r['derived_fr_percent'] for r in common_by_run if r['framework']==f and r['condition']==c]
            s3.append({'framework':f,'condition':c,'runs':len(rows),'runs_with_common_endpoint':len(valid),
                'common_failure_rate_mean_percent':average(vals),'common_failure_rate_sd_pp':sd(vals),
                'common_failure_rate_min_percent':min(vals) if vals else None,'common_failure_rate_max_percent':max(vals) if vals else None,
                'charged_physical_executions':sum(integer(r.get('charged_physical_executions')) for r in rows),
                'eligible':sum(integer(r.get('common_eligible_episodes')) for r in rows),
                'failures':sum(integer(r.get('common_task_failures')) for r in rows),
                'derived_known_exclusions_mean_percent':average(derived),
                'status_counts':counts(rows,'status'),'balanced_common_cohort':f in COMMON and cohort_complete.get(f,False),
                'scope':'balanced full-horizon H250 common endpoint' if f in COMMON else 'conditional DLBT suffix only' if f=='DLBT' else 'native roles kept separate',
                'na_reason':None if vals else '; '.join(distinct(rows,'reason')) or 'No common full-horizon endpoint for this native unit',
                'source_ref':'reviews/live_v2/runs/production/**/summary.json'})
    out.table('S3','Common outcomes and separate native-role outcomes','S3_common_outcomes.csv',s3,'framework × condition; mean across tester runs','all 18 frameworks with explicit unavailable cells','Only the six design-comparable methods form the balanced primary cohort. DLBT is a conditional suffix.',['production summaries'])

    out.table('S4','Matched behavioral exposure and inherited failures','S4_discovery_selected_pairs.csv',pair_rows,'discovery-selected matched pair','all saved discovery panels','First 18 failures and first 3 nonfailures; selected-panel proportions are not unbiased campaign prevalence.',['artifacts/discovery_validation/**/validation_manifest.json'])
    pair_summary=[]
    for f in FRAMEWORKS:
        for c in ['rssm_memory_scale','rssm_posterior_permute']:
            rows=[p for p in pair_rows if p['framework']==f and p['condition']==c]
            counter=counts(rows,'classification')
            pair_summary.append({'framework':f,'condition':c,'selected_pairs':len(rows) if rows else None,
                'runs_with_selected_panel':len(distinct(rows,'source_run_id')) if rows else None,
                'induced':sum(p.get('induced_failure') is True for p in rows) if rows else None,
                'inherited':sum(p.get('inherited_failure') is True for p in rows) if rows else None,
                'changed_without_task_failure':counter.get('changed_without_task_failure',0) if rows else None,
                'unresolved_composite':counter.get('unresolved_composite_intervention',0) if rows else None,
                'unresolved_replay':counter.get('unresolved',0) if rows else None,
                'classification_counts':counter,'na_reason':None if rows else 'No discovery-selected matched panel for this framework/condition',
                'scope':'Selected cases, fixed checkpoint and seeds; not framework accuracy or population prevalence'})
    out.write('S4_discovery_selected_summary.csv',pair_summary)

    s5=[]; s6=[]; s7=[]
    for (f,c,claim,unit),rows in sorted(native_groups.items()):
        alarms=[truth(r.get('native_alarm')) for r in rows]
        refs=[r for r in rows if truth(r.get('truth')) is not None]
        counts_alarm=collections.Counter(alarms)
        s5.append({'framework':f,'condition':c,'claim':claim,'unit':unit,'runs':len(distinct(rows,'run_id')),
            'decision_records':len(rows),'positive':counts_alarm[True],'negative':counts_alarm[False],'unavailable':counts_alarm[None],
            'native_variants':distinct(rows,'native_variant'),'explicit_reference_records':len(refs),
            'status':'recorded_claim_records','accuracy_eligible':False,
            'scope':'Claim-specific records; repeated looks and within-run decisions are not independent tester repetitions'})
        eligible_refs=[r for r in refs if isinstance(r.get('independent_truth'),dict) and r['independent_truth'].get('independent_of_observed_alarm') is True and truth(r.get('native_alarm')) is not None]
        cells=collections.Counter((truth(r['truth']),truth(r['native_alarm'])) for r in eligible_refs)
        reason=None if eligible_refs else 'No independent recorded reference matched to this claim and native unit'
        s6.append({'framework':f,'condition':c,'claim':claim,'unit':unit,'recorded_reference_records':len(refs),
            'operational_cross_tab_reference_records':len(eligible_refs),'TP':cells[True,True] if eligible_refs else None,
            'FN':cells[True,False] if eligible_refs else None,'FP':cells[False,True] if eligible_refs else None,
            'TN':cells[False,False] if eligible_refs else None,'native_fault_accuracy':None,
            'accuracy_reason':'No positive-reference coverage or validated injected-fault reference population; operational negative controls only' if eligible_refs else reason,
            'reference_scope':'Saved fixed-checkpoint clean/sham null controls' if eligible_refs else None,
            'reference_provenance':sorted({compact(r.get('independent_truth')) for r in eligible_refs}),
            'independence_interpretation':'Saved flag asserts reference was specified independently of alarm; not proof of general truth completeness, injected-fault FPR, or training-population validity' if eligible_refs else None,
            'source_refs':distinct(rows,'source_ref')})
        s7.append({'framework':f,'condition':c,'claim':claim,'native_unit':unit,'decision_records':len(rows),
            'available_alarm_records':counts_alarm[True]+counts_alarm[False], 'explicit_truth_records':len(refs),
            'truth_reasons':distinct(rows,'truth_reason'),'native_reasons':distinct(rows,'reason'),
            'fault_accuracy_eligible':False,'accuracy_limit':'A declared component injection and common death do not supply truth for every native claim',
            'unit_limit':'Keep claim types and their independent experimental units separate'})
    for f in FRAMEWORKS:
        if not any(r['framework']==f for r in s5):
            why='; '.join(distinct([s for s in production if s['framework']==f],'reason')) or 'No native claim index supplied'
            s5.append({'framework':f,'condition':'all_evaluated','claim':None,'unit':None,'runs':len([s for s in production if s['framework']==f]),'decision_records':None,'positive':None,'negative':None,'unavailable':None,'native_variants':None,'explicit_reference_records':None,'status':'unavailable_contract','accuracy_eligible':False,'scope':why})
            s6.append({'framework':f,'condition':'all_evaluated','claim':None,'unit':None,'recorded_reference_records':None,'operational_cross_tab_reference_records':None,'TP':None,'FN':None,'FP':None,'TN':None,'native_fault_accuracy':None,'accuracy_reason':why,'reference_scope':None,'reference_provenance':None,'independence_interpretation':None,'source_refs':None})
            s7.append({'framework':f,'condition':'all_evaluated','claim':None,'native_unit':None,'decision_records':None,'available_alarm_records':None,'explicit_truth_records':None,'truth_reasons':None,'native_reasons':why,'fault_accuracy_eligible':False,'accuracy_limit':why,'unit_limit':'Unavailable is not zero'})
    out.table('S5','Native decisions and reference coverage','S5_native_decisions.csv',s5,'native claim × condition','all 18 frameworks','Positive and negative decisions are meaningful only for their named native claim and unit.',['all native_decision_index.csv'])
    out.table('S6','Operational alarm-reference cross-tabs','S6_native_reference_crosstabs.csv',s6,'native claim × condition','qualified saved reference subset','Twenty AdaStop negative controls are tabulated; no general fault detection accuracy, injected-fault FPR or sensitivity is inferred.',['native_decision_index.csv: truth, independent_truth, native_alarm'])
    out.table('S7','Native claim definitions and accuracy eligibility','S7_native_claim_scope.csv',s7,'native claim','all 18 frameworks','Unresolved claim-level truth remains unresolved.',['native_decision_index.csv','metadata/workload_plan.json'])

    # DLBT's subject/comparator safety counts and final available Fisher look are
    # distinct from its setup attempts and from repeated sequential look records.
    dlbt_rows=[]
    for s in [r for r in production if r['framework']=='DLBT']:
        decisions=[r for r in native if r['run_id']==s['run_id']]
        safety=[r for r in decisions if r['claim']=='dlbt_safety_after_target']
        valid=[r for r in safety if truth(r.get('native_alarm')) is not None]
        fisher=[r for r in decisions if r['claim']=='dlbt_native_repeated_fisher_safety_difference']
        failures=sum(truth(r.get('native_alarm')) is True for r in valid)
        subject_n=integer(s['common_eligible_episodes']);subject_f=integer(s['common_task_failures'])
        dlbt_rows.append({'run_id':s['run_id'],'framework':'DLBT','condition':s['condition'],'tester_rep':s['tester_rep'],
            'attempted_physical_executions':s['charged_physical_executions'],'subject_eligible':subject_n,
            'subject_failures':subject_f if subject_n else None,'subject_fr_percent':ratio(subject_f,subject_n,100),
            'comparator_eligible':len(valid)-subject_n,'comparator_failures':failures-subject_f if len(valid)>subject_n else None,
            'native_safety_unavailable':len(safety)-len(valid),'fisher_look_records':len(fisher),
            'fisher_positive_look_records':sum(truth(r.get('native_alarm')) is True for r in fisher),
            'final_available_fisher_p':number(fisher[-1].get('p_value')) if fisher else None,
            'final_available_fisher_alarm':truth(fisher[-1].get('native_alarm')) if fisher else None,
            'final_fisher_status':'available' if fisher else 'unavailable_no_eligible_comparison',
            'scope':'Conditional target-reached suffix; repeated Fisher looks are not independent comparisons',
            'source_ref':reference_path('production',s['run_id'],'native_decision_index.csv')})
    out.write('S5_dlbt_native_by_run.csv',dlbt_rows)

    s8=[{'framework':'MDPMorph','relation':'MR4','evaluated':True,'claim':'Exact matched-seed/history policy repeatability',
         'threshold':cfg['frameworks']['MDPMorph'].get('threshold'),'settings':cfg['frameworks']['MDPMorph'],
         'scope':'Only the implemented MR4 subset; source repeatability can preserve a bad outcome',
         'rationale_limit':'Repeatability is not success, safety, or component-fault detection; no justification for unimplemented relations'},
        {'framework':'MDPMorph','relation':'other_relations','evaluated':False,'claim':None,'threshold':None,'settings':None,
         'scope':'Not evaluated in this Crafter profile','rationale_limit':'No broader MDPMorph coverage claim'}]
    out.table('S8','MDPMorph relation subset and rationale limits','S8_mdpmorph_relations.csv',s8,'metamorphic relation','MR4 only','No extra relation is inferred from source availability.',['metadata/effective_config.json: frameworks.MDPMorph','MDPMorph native indices'])
    mr=[r for r in native if r['framework']=='MDPMorph' and r['claim']=='mdpmorph_MR4_observed_trajectory_repeatability']
    s9=[]
    for c in CONDITIONS:
        rows=[r for r in mr if r['condition']==c]
        distances=[number(r['native_detail'].get('distance',r.get('statistic'))) for r in rows]
        s9.append({'condition':c,'runs':len(distinct(rows,'run_id')),'repeatability_pairs':len(rows),
            'alarms':sum(truth(r['native_alarm']) is True for r in rows),'negative':sum(truth(r['native_alarm']) is False for r in rows),
            'unavailable':sum(truth(r['native_alarm']) is None for r in rows),'distance_values_available':sum(d is not None for d in distances),
            'max_recorded_distance':max([d for d in distances if d is not None],default=None),
            'threshold':cfg['frameworks']['MDPMorph'].get('threshold'),'scope':'Native repeatability pairs; failures may be equally repeated'})
    out.table('S9','MDPMorph saved repeatability audit','S9_mdpmorph_repeatability.csv',s9,'recorded MR4 pair','saved decision records; no replay executed','A zero MR4 violation count is not a zero common-failure count.',['MDPMorph native_decision_index.csv'])
    g=[r for r in native if r['framework']=='GMBT' and r['claim']=='gmbt_generated_crash']
    s10=[]
    for c in CONDITIONS:
        rows=[r for r in g if r['condition']==c]; fits=[number(r['native_detail'].get('fit_version')) for r in rows]
        s10.append({'framework':'GMBT','condition':c,'native_variants':distinct(rows,'native_variant'),'decision_records':len(rows),
            'crash_alarms':sum(truth(r['native_alarm']) is True for r in rows),'fit_versions_observed':sorted({v for v in fits if v is not None}),
            'records_after_fit_version_zero':sum(v is not None and v>0 for v in fits),
            'retained_variant':'paper_objective_score_function_correction','guidance_activity_claim':'Saved fit-version progression; gradient/weight change audit is separate',
            'limitation':'This corrected objective is a declared implementation variant, not unqualified native-package equivalence',
            'source_ref':'GMBT native indices; evaluated search_models source'})
    out.table('S10','Retained GMBT variant and guidance evidence','S10_gmbt_variant.csv',s10,'framework-condition evidence','saved corrected GMBT variant','Fit versions alone do not prove nonzero gradients or parameter changes.',['GMBT native_decision_index.csv','docs/search_framework_evidence.json'])

    # Direct reconstruction of the previously specified protocol bootstrap.
    s11=[]
    for f in COMMON:
        for c,control in [(a,b) for a in CONDITIONS[2:] for b in CONDITIONS[:2]]+[('sham','clean')]:
            left=sorted([r for r in common_by_run if r['framework']==f and r['condition']==c],key=lambda r:r['tester_rep'])
            right=sorted([r for r in common_by_run if r['framework']==f and r['condition']==control],key=lambda r:r['tester_rep'])
            record={'framework':f,'condition':c,'control_condition':control,'contrast_kind':'sham_minus_clean' if c=='sham' else 'injection_minus_control',
                'condition_runs':len(left),'control_runs':len(right),'reported_condition_mean_fr_percent':average([r['fr_percent'] for r in left]),
                'reported_control_mean_fr_percent':average([r['fr_percent'] for r in right]),'bootstrap_draws':integer(cfg['statistics']['bootstrap_resamples']),
                'resampling_unit':'independent tester run within arm, conditional on fixed subject assets',
                'interval_scope':'pointwise 95% percentile; not simultaneous or multiplicity-adjusted',
                'protocol_alignment':'2000 independent-arm resamples; no pairing from repetition labels',
                'inference_scope':'Complete cohort only; no across-training or across-configuration inference'}
            if cohort_complete[f]:
                key='crafter_protocol_unpaired_percentile_v1/'+'/'.join([f,c,control]);seed=int(sha(key.encode())[:16],16)
                rng=np.random.default_rng(seed);draws=record['bootstrap_draws']
                ai=rng.integers(0,len(left),size=(draws,len(left)));bi=rng.integers(0,len(right),size=(draws,len(right)))
                a=np.asarray([r['fr_percent'] for r in left]);b=np.asarray([r['fr_percent'] for r in right])
                da=np.asarray([r['derived_fr_percent'] for r in left]);db=np.asarray([r['derived_fr_percent'] for r in right])
                low,high=np.quantile(a[ai].mean(axis=1)-b[bi].mean(axis=1),[.025,.975],method='linear')
                dlow,dhigh=np.quantile(da[ai].mean(axis=1)-db[bi].mean(axis=1),[.025,.975],method='linear')
                record.update({'reported_mean_difference_pp':float(a.mean()-b.mean()),'bootstrap_95_low_pp':float(low),'bootstrap_95_high_pp':float(high),
                    'derived_known_exclusions_mean_difference_pp':float(da.mean()-db.mean()),'derived_known_exclusions_bootstrap_95_low_pp':float(dlow),
                    'derived_known_exclusions_bootstrap_95_high_pp':float(dhigh),'bootstrap_seed':seed,'status':'available','na_reason':None})
            else:
                record.update({k:None for k in ['reported_mean_difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp','derived_known_exclusions_mean_difference_pp','derived_known_exclusions_bootstrap_95_low_pp','derived_known_exclusions_bootstrap_95_high_pp','bootstrap_seed']})
                record.update({'status':'unavailable','na_reason':'Incomplete frozen cohort; partial inference disabled'})
            s11.append(record)
    out.table('S11','Statistical contrasts under the frozen analysis rule','S11_protocol_unpaired_contrasts.csv',s11,'independent tester-run contrast','six common methods; 30 protocol-aligned directional contrasts','No new Kruskal–Wallis, Mann–Whitney or paired test has been introduced.',['metadata/study_manifest.json: statistics','production summaries'])
    s12=[{'framework':f,'conditions':distinct([s for s in production if s['framework']==f],'condition'),
        'complete_balanced_common_cohort':cohort_complete.get(f,False),'common_inference_status':'eligible for independent-arm run contrasts' if cohort_complete.get(f,False) else 'not in balanced full-horizon common cohort',
        'within_condition_rank_test':'not introduced by this reporting analysis','paired_test':'not justified by repetition labels alone',
        'training_population_inference':'unavailable; one fixed subject checkpoint','native_scope':readiness.get(f,{}).get('implementation_scope'),
        'common_unit':'independent tester run conditional on fixed checkpoint' if f in COMMON else None,
        'source_ref':'metadata/study_manifest.json; workload_plan.json'} for f in FRAMEWORKS]
    out.table('S12','Within-condition inference coverage and native scope','S12_inference_scope.csv',s12,'framework','all 18 frameworks','No statistical test is added simply to populate an inventory slot.',['metadata/study_manifest.json','metadata/workload_plan.json'])

    s13=[]; s14=[]; s15=[]; prefixes=[]; horizon_rows=[]; s17=[]
    for s in summaries:
        rid=s['run_id']; eligible=integer(s.get('common_eligible_episodes')); idx=number(s.get('first_common_failure_physical_execution'))
        event_status='event' if idx is not None else 'right_censored_at_observed_budget' if eligible>0 else 'unavailable_no_common_endpoint'
        ep=episode_cache.get(rid)
        prefix_to_event=[r for r in ep or [] if idx is not None and number(r.get('physical_execution_index'),math.inf)<=idx]
        time_values=[number(r.get('execution_seconds')) for r in prefix_to_event]
        step_values=[number(r.get('physical_steps')) for r in prefix_to_event]
        complete_prefix=idx is not None and len(prefix_to_event)==int(idx) and {integer(r.get('physical_execution_index')) for r in prefix_to_event}==set(range(1,int(idx)+1))
        s13.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
            'event_status':event_status,'first_failure_physical_execution':idx,'observed_charged_executions':s['charged_physical_executions'],
            'first_failure_execution_call_seconds':sum(time_values) if complete_prefix and all(v is not None for v in time_values) else None,
            'first_failure_physical_steps':sum(step_values) if complete_prefix and all(v is not None for v in step_values) else None,
            'first_failure_wall_seconds':None,'wall_time_reason':'Full pre-event wall-clock tails and all nested preparation clocks are not reconstructable from these summary/episode files',
            'physical_clock_scope':'All charged physical executions from invocation endpoint order, including setup/pairs; not policy actions',
            'episode_prefix_available':complete_prefix,'na_reason':'No common endpoint for native role or blocked run' if eligible==0 else None,
            'balanced_common_cohort':rid in common_ids,'source_ref':s['_source_ref']})
        s14.append({**{k:s.get(k) for k in ['run_id','stage','framework','condition','tester_rep','hardware_id','charged_physical_executions','recorded_completed_physical_steps','observed_execution_call_seconds','measured_execution_calls','missing_execution_timer_records','matched_time_step_seconds','matched_timed_physical_steps','observed_invocation_seconds_lower_bound','invocation_timing_complete','total_invocation_seconds','observed_interrupted_steps_lower_bound','interrupted_attempts','exclusive_scope_seconds','reporting_tail_unrecorded']},
            'cost_scope':'Recorded work summed across run evidence; invocation clocks are lower bounds, not makespan',
            'nested_scopes_additive':False,'source_ref':s['_source_ref']})
        s15.append({'run_id':rid,'stage':s['stage'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
            'invocation_timing_complete':s.get('invocation_timing_complete'),'recorded_session_snapshots_closed':s.get('recorded_session_snapshots_closed'),
            'reporting_tail_unrecorded':s.get('reporting_tail_unrecorded'),'invocation_timer_scope':s.get('invocation_timer_scope'),
            'missing_execution_timer_records':s.get('missing_execution_timer_records'),'missing_physical_step_records':s.get('missing_physical_step_records'),
            'amendment_limit':'Outcome/prefix recovery does not reconstruct missing elapsed-time tails','source_ref':s['_source_ref']})
        if rid in common_ids:
            for budget in cfg['budgets']['report_prefixes']:
                subset=[r for r in ep or [] if integer(r.get('physical_execution_index'))<=budget]
                available=ep is not None and len(subset)==budget and {integer(r.get('physical_execution_index')) for r in subset}==set(range(1,budget+1))
                valid=[r for r in subset if truth(r.get('common_eligible')) is True];fail=[r for r in valid if truth(r.get('failure')) is True]
                prefixes.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                    'physical_budget':budget,'available':available,'eligible':len(valid) if available else None,'failures':len(fail) if available else None,
                    'failure_rate_percent':ratio(len(fail),len(valid),100) if available else None,
                    'na_reason':None if available else 'Detailed ordered episode CSV unavailable or incomplete for this prefix',
                    'scope':'Observed prefix of executed campaign; not an independently rerun shorter-budget search'})
            for h in s.get('horizon_outcomes',[]):
                horizon_rows.append({'run_id':rid,'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],**h,
                    'scope':'Same executed trajectory at saved policy horizon; not a counterfactual adaptive campaign','source_ref':s['_source_ref']})
        if s['stage']=='production':
            for family, field in [('terminal_outcome','observed_outcome_counts'),('primary_failure','primary_failure_type_counts'),
                                  ('symptom_episodes','symptom_episode_counts'),('precursor_events','precursor_event_counts'),
                                  ('execution_issue','execution_issue_episode_counts'),('achievement_attainment','named_achievement_episode_counts')]:
                label_counts=dict(s.get(field,{}))
                verified_zero_labels=set()
                if family=='symptom_episodes' and eligible>0 and s.get('common_failure_evidence_missing_records')==0 and s.get('common_failure_evidence_available_records')==eligible:
                    # Evaluated source uses a sparse episode Counter, but records
                    # explicit zero event counts for the six measured symptoms.
                    # A missing key is zero only with this additional evidence;
                    # absence from a blocked/non-common endpoint remains NA.
                    for label in ['health_loss','food_depleted','drink_depleted','energy_depleted',
                                  'repeated_action_without_observed_progress','achievement_stagnation']:
                        if label not in label_counts and s.get('precursor_event_counts',{}).get(label)==0:
                            label_counts[label]=0;verified_zero_labels.add(label)
                for label,value in label_counts.items():
                    s17.append({'framework':s['framework'],'condition':s['condition'],'run_id':rid,'tester_rep':s['tester_rep'],
                        'family':family,'label':label,'count':value,'common_eligible_episodes':eligible,
                        'balanced_common_cohort':rid in common_ids,
                        'count_basis':'complete_common_evidence_and_explicit_zero_precursor_events' if label in verified_zero_labels else 'saved_summary_counter',
                        'scope':'Symptoms refer to common-eligible policy phases; labels overlap and do not establish root causes' if family=='symptom_episodes' else 'Saved observation/event count; do not infer distinct root causes',
                        'source_ref':s['_source_ref']})
    for (f,c),rr in grouped.items():
        if not any(r['framework']==f and r['condition']==c for r in s17):
            s17.append({'framework':f,'condition':c,'run_id':None,'tester_rep':None,'family':'availability',
                'label':'common_observable_type_endpoint_unavailable','count':None,'common_eligible_episodes':0,
                'balanced_common_cohort':False,'count_basis':'unavailable_common_endpoint',
                'scope':'; '.join(distinct(rr,'reason')) or 'Native roles have no shared common endpoint',
                'source_ref':'production summaries'})
    out.table('S13','First-failure events, clocks and censoring','S13_first_failure.csv',s13,'run','common endpoint events separated from unavailable native units','Right-censoring is distinct from absence of an eligible endpoint. Native first alarms require their own claim clock.',['all summary.json','available episode_metrics.csv'])
    out.table('S14','Computational work, timing scopes and hardware','S14_cost_by_run.csv',s14,'run','production and all recorded auxiliary work','Execution calls, invocation lower bounds, physical steps and exclusive/nested scopes are not interchangeable.',['all summary.json'])
    out.table('S15','Timing gaps and amendment limits','S15_timing_gaps.csv',s15,'run','recorded gaps in elapsed-time evidence','Recovered outcomes do not recover unrecorded time.',['all summary.json'])
    out.table('S16','Prefix-budget observations','S16_physical_prefixes.csv',prefixes,'run × physical budget','saved 300/500 charged-execution prefixes','Missing episode CSVs produce NA, not interpolated prefixes. Horizon sensitivity is a distinct axis in S19.',['available episode_metrics.csv'])
    out.table('S17','Observable symptoms and distinctness limits','S17_observed_types_by_run.csv',s17,'run × observation label','production evidence; common cohort explicitly marked','Counts can overlap; precursor event counts differ from episodes with a symptom; root causes remain unresolved.',['all production summary.json'])
    costs=[]
    scopes=[('all_recorded',summaries),('production',production),('balanced_common',common_runs)]
    for scope,rows in scopes:
        costs.append({'scope':scope,'runs':len(rows),'physical_executions':sum(integer(r['charged_physical_executions']) for r in rows),
            'physical_steps':sum(number(r.get('recorded_completed_physical_steps'),0) for r in rows),
            'execution_call_seconds':sum(number(r.get('observed_execution_call_seconds'),0) for r in rows),
            'execution_call_resource_hours':sum(number(r.get('observed_execution_call_seconds'),0) for r in rows)/3600,
            'invocation_seconds_lower_bound':sum(number(r.get('observed_invocation_seconds_lower_bound'),0) for r in rows),
            'invocation_resource_hours_lower_bound':sum(number(r.get('observed_invocation_seconds_lower_bound'),0) for r in rows)/3600,
            'invocation_timing_complete_runs':sum(r.get('invocation_timing_complete') is True for r in rows),
            'campaign_makespan_seconds':None,'hardware_ids':distinct(rows,'hardware_id'),
            'note':'Do not add invocation lower bound to nested execution-call time'})
    out.write('S14_cost_totals.csv',costs)
    cost_groups=[]
    for (f,c),rows in grouped.items():
        cost_groups.append({'framework':f,'condition':c,'runs':len(rows),'physical_executions':sum(integer(r['charged_physical_executions']) for r in rows),
            'physical_steps':sum(number(r.get('recorded_completed_physical_steps'),0) for r in rows),
            'execution_call_seconds':sum(number(r.get('observed_execution_call_seconds'),0) for r in rows),
            'invocation_seconds_lower_bound':sum(number(r.get('observed_invocation_seconds_lower_bound'),0) for r in rows),
            'balanced_common_cohort':f in COMMON,'status_counts':counts(rows,'status')})
    out.write('S14_cost_by_framework_condition.csv',cost_groups)
    symptom_summary=[]
    agg=collections.defaultdict(list)
    for r in s17: agg[r['framework'],r['condition'],r['family'],r['label']].append(r)
    for (f,c,family,label),rows in sorted(agg.items()):
        rr=grouped[f,c]
        symptom_summary.append({'framework':f,'condition':c,'family':family,'label':label,'count':sum(integer(r['count']) for r in rows) if family!='availability' else None,
            'runs_with_label_count':len(rows),'production_runs':len(rr),'eligible':sum(integer(r['common_eligible_episodes']) for r in rr),
            'balanced_common_cohort':f in COMMON,'scope':'Observable label/event; overlapping labels are not distinct root defects'})
    out.write('S17_observed_types_summary.csv',symptom_summary)

    mu=[s for s in production if s['framework']=='μPRL']
    out.table('S18','μPRL population outcomes and limits','S18_muprl_population.csv',[{'framework':'μPRL','runs':len(mu),
        'status_counts':counts(mu,'status'),'reasons':distinct(mu,'reason'),'mutants_evaluated':None,'mutants_killed':None,'mutation_score':None,
        'native_artifact_status':'Exact matching native learning receipt unavailable or unlinked; new learning disabled',
        'intrinsic_framework_incompatibility_established':False,'unit':'native mutant/training population',
        'scope':'Not zero killed mutants; no mutation adequacy result from absent native artifacts',
        'configured_operators':cfg['frameworks']['μPRL'],'source_ref':'; '.join(s['_source_ref'] for s in mu)}],
        'native population','one unavailable native population job','A missing native population has an undefined mutation-score denominator.',['μPRL production summary and native decision index'])

    out.write('S19_horizon_outcomes_by_run.csv',horizon_rows)
    hagg=collections.defaultdict(list)
    for h in horizon_rows: hagg[h['framework'],h['condition'],h['policy_horizon']].append(h)
    hsummary=[]
    for (f,c,h),rows in sorted(hagg.items()):
        denom=sum(integer(r.get('failure_labels_available')) for r in rows);fail=sum(integer(r.get('common_failures')) for r in rows)
        vals=[ratio(integer(r.get('common_failures')),integer(r.get('failure_labels_available')),100) for r in rows]
        hsummary.append({'framework':f,'condition':c,'policy_horizon':h,'runs':len(rows),
            'available':sum(integer(r.get('available')) for r in rows),'unavailable':sum(integer(r.get('unavailable')) for r in rows),
            'failure_labels_available':denom,'common_failures':fail,'deaths':sum(integer(r.get('deaths')) for r in rows),
            'mean_run_fr_percent':average(vals),'sd_run_fr_pp':sd(vals),'pooled_fr_percent':ratio(fail,denom,100),
            'scope':'Same executed trajectory at recorded horizon; original endpoint labels retained; no adaptive rerun'})
    out.write('S19_horizon_sensitivity.csv',hsummary)
    thresholds_complete=True
    for s in common_runs:
        records=episode_cache.get(s['run_id'])
        eligible_records=[r for r in records or [] if truth(r.get('common_eligible')) is True]
        if (records is None or len(eligible_records)!=integer(s['common_eligible_episodes'])
                or any(number(r.get('distinct_achievements')) is None for r in eligible_records)):
            thresholds_complete=False
    closures=[('summary_coverage',len(summaries),'saved run summaries','Complete summaries do not imply complete episode/raw-array audit'),
        ('episode_detail_coverage',{'available':all_details,'expected':len(summaries)},'partial' if all_details<len(summaries) else 'complete','Raw-array audit remains separate'),
        ('balanced_common_episode_detail',{'available':common_details,'expected':len(common_runs)},'partial' if common_details<len(common_runs) else 'complete','Missing detailed rows do not erase authenticated summary results' if common_details<len(common_runs) else 'All balanced common-cohort episode tables are available; primary summary outcomes are retained'),
        ('known_zero_policy_corrections',len(corrections),'labelled sensitivity','Original summaries retained; no search history reconstructed'),
        ('saved_horizon_sensitivity',[100,150,200,250],'available','No extrapolation to H540 or native 10000-step environment limit'),
        ('threshold_sensitivity',[1,2,3],'complete_common_cohort_rows' if thresholds_complete else 'partial_rows_only','Post-execution endpoint sensitivity from available complete episode rows; not a retuned search or a replacement primary oracle'),
        ('root_cause_validation',None,'unavailable','Observable symptoms are not causal diagnoses'),
        ('native_accuracy',None,'generally unavailable','S6 retains only recorded claim-specific AdaStop null references'),
        ('final_scientific_signoff',False,'not_established_by_this_generator','Source fidelity, raw traces, episode coverage and claim-level prerequisites remain separately reviewed')]
    out.table('S19','Analysis closure, oracle sensitivity and remaining limits','S19_closure.csv',
        [{'item':item,'value':value,'status':status,'limit':limit} for item,value,status,limit in closures],
        'closure criterion','saved-evidence reporting only','Generating all requested objects does not make every scientific claim eligible.',['frozen metadata','summary and row coverage','saved horizon outcomes'])
    # Threshold diagnostics only where complete detailed run rows are available.
    sensitivity=[]
    for s in common_runs:
        rows=episode_cache.get(s['run_id']); eligible=[r for r in rows or [] if truth(r.get('common_eligible')) is True]
        for threshold in cfg['oracle']['sensitivity_achievement_thresholds']:
            available=rows is not None and len(eligible)==integer(s['common_eligible_episodes']) and all(number(r.get('distinct_achievements')) is not None for r in eligible)
            fail=sum(truth(r.get('death')) is True or number(r['distinct_achievements'])<threshold for r in eligible) if available else None
            sensitivity.append({'run_id':s['run_id'],'framework':s['framework'],'condition':s['condition'],'tester_rep':s['tester_rep'],
                'minimum_new_achievements':threshold,'available':available,'eligible':len(eligible) if available else None,'failures':fail,
                'fr_percent':ratio(fail,len(eligible),100) if available else None,'scope':'Post-execution endpoint sensitivity; not retuned search or primary oracle',
                'na_reason':None if available else 'Required detailed eligible episode outcomes not supplied'})
    out.write('S19_achievement_threshold_sensitivity.csv',sensitivity)

    lineage=[{'identity_type':k,'value':v,'source_ref':'metadata/study_manifest.json; production summaries; release_manifest.json'} for k,v in sid.items()]
    for item in ev.inputs: lineage.append({'identity_type':'input_'+str(item['input_index']),'value':item,'source_ref':item['name']})
    lineage.extend([{'identity_type':'source_package_authentication','value':{'listed_files':len(source_checks),'matching_files':sum(r['matches'] for r in source_checks)},'source_ref':'evaluated source release_manifest.json'},
        {'identity_type':'manifest_file_sha256','value':sha(ev.read('metadata/study_manifest.json')),'source_ref':'metadata/study_manifest.json'},
        {'identity_type':'generator_sha256','value':sha(Path(__file__).read_bytes()),'source_ref':'build_crafter_tables.py'},
        {'identity_type':'legacy_pooling','value':False,'source_ref':'reporting contract'},
        {'identity_type':'known_exclusion_policy','value':'Original endpoint and separately labelled sensitivity; two explicit case IDs','source_ref':'known_exclusion_sensitivity.csv'},
        {'identity_type':'overlapping_input_files','value':len(ev.duplicates),'source_ref':'Identical duplicates verified; unequal overlays rejected'}])
    out.table('S20','Evidence identity and correction lineage','S20_lineage.csv',lineage,'identity/provenance fact','revised H250 study only','No historical H540 results or other configuration results are pooled.',['frozen metadata','release_manifest.json','input hashes'])
    hardware=[]
    for name,hw in [('metadata/effective_config.json',cfg.get('runtime_hardware',{})),('metadata/profile.json',ev.json('metadata/profile.json',{}).get('hardware',{}))]:
        if hw: hardware.append({'environment':'experiment_recorded_hardware','source_ref':name,**{k:hw.get(k) for k in ['hardware_id','gpu','cpu_count','python','platform','packages','threads']},'scope':'This saved metadata record; not proof every campaign run used this device'})
    for hid in distinct(summaries,'hardware_id'):
        rr=[s for s in summaries if s.get('hardware_id')==hid]
        if not any(r.get('hardware_id')==hid for r in hardware):
            hardware.append({'environment':'experiment_run_hardware_id_unmapped','source_ref':'run summaries','hardware_id':hid,'gpu':None,'cpu_count':None,'python':None,'platform':None,'packages':None,'threads':None,'scope':f'{len(rr)} saved runs; this export supplies identity without complete device metadata'})
    hardware.append({'environment':'reporting_runtime','source_ref':'current generator process','hardware_id':None,'gpu':None,'cpu_count':None,
        'python':platform.python_version(),'platform':platform.platform(),'packages':{'numpy':np.__version__},'threads':None,
        'scope':'Saved-data analysis only; experiment software was not imported or executed'})
    out.table('S21','Experimental and reporting environments','S21_environments.csv',hardware,'recorded environment identity','saved hardware records and analysis process','The L4 profiling record and later T4 metadata are both retained; hardware is not assumed uniform.',['metadata/effective_config.json','metadata/profile.json','run hardware IDs'])

    identity=subject.get('identity',{})
    facts=[('model_id',subject.get('model_id'),'verified restored checkpoint identity'),
        ('checkpoint_artifact_id',identity.get('checkpoint_artifact_id'),'acting-cache artifact'),
        ('checkpoint_tensor_identity',identity.get('checkpoint_tensor_identity'),'tensor content identity'),
        ('checkpoint_counters',identity.get('checkpoint_counters'),'saved actions/batches/updates; not a training quality assessment'),
        ('author_source_commit',identity.get('source_commit'),'verified compatible source; historical source provenance retains its qualification'),
        ('checkpoint_source_provenance',identity.get('checkpoint_source_provenance'),'do not infer original historical commit from weights alone'),
        ('historical_training_seed',None,'Not authenticated by the supplied historical learner/seed manifest'),
        ('saved_configuration_seed',identity.get('effective_config',{}).get('seed'),'Saved config default, if present, is not proof of historical training-seed provenance'),
        ('master_seed',cfg.get('master_seed'),'prospective tester/stream namespace'),
        ('tester_repetitions',cfg.get('repetitions'),'ten tester trials conditional on fixed subject assets'),
        ('reference_split',cfg.get('reference'),'independent component worlds and selected validation protocol'),
        ('rng_policy',identity.get('rng_policy'),'declared per-episode policy stream'),
        ('eval_mode',identity.get('eval_mode'),'categorical actor sampling remains part of acting source'),
        ('preprocessing',identity.get('preprocessing'),'actual image preprocessing'),
        ('controller_profile',identity.get('controller_profile'),'acting computation profile'),
        ('architecture',identity.get('architecture'),'saved checkpoint architecture; not inferred retraining'),
        ('subject_capabilities',subject.get('capabilities'),'acting interface and component access'),
        ('native_learning_origin',cfg.get('native_learning'),'declared continuation; exact native artifacts required'),
        ('opponents',None,'Not applicable to single-agent Crafter; no opponent-pool comparison'),
        ('pairing_contract',cfg['statistics']['pairing'],'rep labels alone do not establish shared random blocks')]
    out.table('S23','Training, inference, opponents and seed contract','S23_subject_seed_contract.csv',
        [{'field':k,'value':v,'scope':n,'source_ref':'metadata/subject_description.json; metadata/effective_config.json'} for k,v,n in facts],
        'subject or seed-contract fact','one verified fixed subject checkpoint','Historical training provenance and prospective tester seeds are separate.',['metadata/subject_description.json','metadata/effective_config.json','metadata/study_manifest.json'])
    out.write('source_package_file_checks.csv',source_checks)
    out.write('input_evidence_file_hashes.csv',[ev.read_hashes[k] for k in sorted(ev.read_hashes)])
    out.table('S22','Analysis-export inventory','S22_export_inventory.csv',list(out.export_rows),'generated file','this reporting output','Inventory excludes its own hash and the enclosing manifest to avoid circular hashing.',['generated tables'])
    out.inventory.sort(key=lambda r:(0 if r['id'][0]=='T' else 1,int(r['id'][1:])))
    inventory={'schema':VERSION,'configuration':sid,'evidence_scope':{'summary_runs':len(summaries),'production_runs':len(production),
        'episode_csvs_available':all_details,'episode_csvs_missing':len(summaries)-all_details,'balanced_common_runs':len(common_runs),
        'balanced_common_episode_csvs':common_details,'supplemental_inputs':len(args.evidence),'partial_detail':all_details<len(summaries),
        'final_scientific_signoff':False},'tables':out.inventory,'additional_exports':out.export_rows}
    (out.root/'table_inventory.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    audit={'schema':VERSION,**sid,'input_files':ev.inputs,'identical_overlap_files':ev.duplicates,
        'package_listed_files':len(source_checks),'package_matching_files':sum(r['matches'] for r in source_checks),
        'summary_rows':len(summaries),'production_rows':len(production),'stage_counts':counts(summaries,'stage'),
        'production_status_counts':counts(production,'status'),'native_decision_records':len(native),
        'native_alarm_counts':dict(collections.Counter(str(truth(r.get('native_alarm'))) for r in native)),
        'independent_reference_records':sum(truth(r.get('truth')) is not None for r in native),
        'detailed_episode_csvs':all_details,'detailed_common_csvs':common_details,'all_available_row_checks_pass':all(r['counts_match'] and r['identity_match'] for r in row_checks),
        'fixed_component_pairs':len(fixed_pairs),'discovery_selected_pairs':len(pair_rows),'discovery_classifications':counts(pair_rows,'classification'),
        'common_cohort_complete':cohort_complete,'known_exclusions':corrections,'observed_zero_policy_eligible_rows':len(zero_rows),
        'read_only_inputs':True,'models_or_environments_executed':False,'new_statistical_test_families':False,
        'native_accuracy_generalization':False,'scientific_signoff':False}
    (out.root/'generation_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    first_common=[r for r in s13 if r['balanced_common_cohort']]
    common_primary=collections.Counter()
    common_outcomes=collections.Counter()
    common_symptoms=collections.Counter()
    for row in common_runs:
        common_primary.update(row.get('primary_failure_type_counts',{}))
        common_outcomes.update(row.get('observed_outcome_counts',{}))
        common_symptoms.update(row.get('symptom_episode_counts',{}))
    report_summary={
        'schema':VERSION, 'identity':sid, 'scope':'Read-only revised H250 Crafter evidence; other six configurations not processed',
        'coverage':inventory['evidence_scope'], 'stage_counts':counts(summaries,'stage'),
        'production_status_counts':counts(production,'status'), 'framework_scope':t3,
        'common':{'frameworks':COMMON,'complete_cohort':cohort_complete,'runs':len(common_runs),
            'charged_physical_executions':sum(integer(r['charged_physical_executions']) for r in common_runs),
            'reported_eligible':sum(integer(r['common_eligible_episodes']) for r in common_runs),
            'reported_failures':sum(integer(r['common_task_failures']) for r in common_runs),
            'known_exclusions':len(corrections),'derived_eligible':sum(r['derived_eligible'] for r in common_by_run),
            'derived_failures':sum(r['derived_failures'] for r in common_by_run),
            'rates':[r for r in s3 if r['framework'] in COMMON],
            'primary_failure_counts':dict(common_primary),'outcome_counts':dict(common_outcomes),
            'endpoint_count_note':'Original primary failure labels include two catalogued zero-policy cases. Saved horizon and observed policy-outcome labels omit those cases; H250 sensitivity has its own available denominator.',
            'symptom_episode_counts':dict(common_symptoms),
            'first_failure_status_counts':counts(first_common,'event_status'),
            'first_failure_physical_execution_distribution':dict(collections.Counter(str(integer(r['first_failure_physical_execution'])) for r in first_common if r['first_failure_physical_execution'] is not None))},
        'validation':{'fixed_pairs':len(fixed_pairs),'fixed_panel':t4,
            'discovery_panels':len(ev.matching('/validation_manifest.json','artifacts/discovery_validation/')),
            'selected_pairs':len(pair_rows),'selected_classifications':counts(pair_rows,'classification'),
            'selected_summary':pair_summary},
        'native':{'decision_records':len(native),'alarm_record_counts':audit['native_alarm_counts'],
            'recorded_reference_records':audit['independent_reference_records'],'claims':s5,
            'qualified_reference_crosstabs':[r for r in s6 if r.get('operational_cross_tab_reference_records')],
            'dlbt_by_run':dlbt_rows,'mdpmorph_repeatability':s9,'gmbt_variant':s10,
            'generic_fault_detection_accuracy':None,'scope':'Native units are heterogeneous; decision totals are not a pooled detection rate'},
        'timing':costs,'hardware':hardware,'horizon_sensitivity':hsummary,
        'statistical_contrasts':s11,'closure':closures,'final_scientific_signoff':False,
        'source_refs':['metadata/study_manifest.json','reviews/live_v2/runs/**/summary.json',
                       'reviews/live_v2/runs/**/native_decision_index.csv','artifacts/**/validation_manifest.json']}
    (out.root/'report_summary.json').write_text(json.dumps(report_summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Crafter saved-evidence table package','',
      'This package rebuilds T1–T5 and S1–S23 from a frozen revised Crafter H250 snapshot. It never executes experiment code, loads policy weights, or starts environments. Input files are read only; conflicting overlay files stop the importer.',
      '', '## Run','',
      '```bash','python build_crafter_tables.py --source /path/to/study_snapshot --source-package /path/to/evaluated/DreamerV3_Crafter_Complete --evidence /path/to/part001.zip --out /path/to/new_reporting_output','```','',
      '`--source` and repeated `--evidence` accept a ZIP or a directory preserving study-relative paths. NumPy is required for the frozen 2000-resample independent-arm percentile bootstrap. `--review-data` is accepted for compatibility but is not needed or read. No original source-package module is imported.',
      '', '## Interpretation','',
      'CSV `NA` means unavailable or not applicable, with an adjacent reason. Zero means an observed zero only. Rates in S3 are means of tester-run percentages; SD is sample SD across runs. The six balanced common methods were selected by their shared H250/500-physical execution contract, not by their outcome rankings. Other methods retain their native units or unavailable states.',
      '', 'The primary S3 endpoints remain as originally saved. `known_exclusion_sensitivity.csv` and the derived columns transparently exclude two previously reviewed zero-policy cases. Missing current detailed rows for a catalogue case remain explicit. This sensitivity does not reconstruct adaptive search history.',
      '', 'S4 contains discovery-selected replay cases. It is separate from the fixed 36-pair component panel in T4. The 42 replay-unresolved cases are not repaired or relabelled. Recorded matched-pair classifications do not constitute universal native-alarm truth.',
      '', 'S6 retains the saved AdaStop negative-control reference subset, including provenance. It does not estimate generic detection accuracy or injected-fault false-positive rate. Native claims, repeated looks, episode decisions and population units must not be pooled into one denominator.',
      '', 'S13 separates first-event, right-censored and unavailable endpoints. S14 records execution-call time and invocation lower bounds separately. Neither recovers missing time tails or campaign makespan. Hardware records retain their IDs; L4 profiling and later T4 runtime metadata are not conflated.',
      '', 'S16 uses available detailed physical-execution prefixes. S19_horizon_sensitivity.csv uses all saved common-cohort H100/150/200/250 summaries, retaining their available denominators. Those are observations of the same executed trajectories, not independent shorter-horizon campaigns. Symptom counts in S17 overlap and do not identify root causes.',
      '', '## Table definitions','']
    for item in out.inventory:
        lines.extend([f"### {item['id']} — {item['title']}",'',f"File: `{item['file']}`. Unit: {item['unit']}. Scope: {item['scope']}. {item['note']}",''])
    lines.extend(['## Evidence limitations','',f"Available detailed CSVs: {all_details}/{len(summaries)} total runs and {common_details}/{len(common_runs)} balanced common runs. Complete table generation is distinct from complete detail verification and final scientific claim eligibility.",''])
    (out.root/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'generated_saved_evidence_tables','out':str(out.root),'tables':len(out.inventory),
       'summary_rows':len(summaries),'episode_csvs_available':all_details,'common_episode_csvs_available':common_details,
       'discovery_pairs':len(pair_rows),'fixed_component_pairs':len(fixed_pairs),'partial_detail':all_details<len(summaries)},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--evidence',action='append',default=[])
    parser.add_argument('--source-package',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--review-data',help='Compatibility argument; prior empirical caches are not required or read')
    build(parser.parse_args())

if __name__=='__main__': main()
