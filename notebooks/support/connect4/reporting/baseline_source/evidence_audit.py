"""Read-only, saved-index audit. No learner, policy, or campaign runner is imported.

This layer verifies supplied exports and reconstructs their summaries. It does
not authenticate unavailable Drive commit chunks, weights, or training assets.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['QD-Testing', 'MDPFuzz', 'CureFuzz', 'Indago', 'GMBT', 'STARLA',
         'NR-RL', 'pi-Fuzz', 'SBF', 'MDPMorph', 'DLBT', 'AdaStop', 'CUSUM-RL',
         'F-Oracle', 'AlphaTest', 'RLMutation', 'μPRL', 'FS']
CONDITIONS = ['clean', 'sham', 'dynamics_action_shift', 'reward_sign', 'backup_player_sign']
COMMON = ORDER[:6]
CONFIG_ID = 'muzero_connect_four'
EXPECTED_CAMPAIGN = 'db8951fd1544bc0d090e16bbb4ba715590c34d896fa42d7f3bc6ad4326468b79'
EXPECTED_SOURCE = 'a379e1e5c0de91288f72c00d21dbb1c210b405065813c1875a25763b068fb18e'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.generic):
        return clean_json(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(obj), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, records):
    d = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for c in d.columns:
        if d[c].map(lambda v: isinstance(v, (dict, list, tuple))).any():
            d = d.copy()
            d[c] = d[c].map(lambda v: json.dumps(clean_json(v), ensure_ascii=False, sort_keys=True)
                          if isinstance(v, (dict, list, tuple)) else v)
    d.to_csv(path, index=False, float_format='%.17g')


def frame(root, stem, **kw):
    kw.setdefault('low_memory', False)
    return pd.read_csv(Path(root) / f'{stem}_all_repetitions.csv', **kw)


def jcell(v, default=None):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == '':
        return default
    return json.loads(v) if isinstance(v, str) else v


def boolean(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if v is True or v in ('True', 'true'):
        return True
    if v is False or v in ('False', 'false'):
        return False
    if v is None or v == '' or (isinstance(v, float) and math.isnan(v)):
        return None
    raise ValueError(f'Non-Boolean evidence value {v!r}')


def notebook_context(input_dir):
    root = Path(input_dir).parent / 'attachments'
    result = {'available': False, 'source': 'Executed_Experiments.ipynb stored cell outputs; not fresh execution'}
    p = root / 'Executed_Experiments.ipynb'
    if p.exists():
        nb = json.loads(p.read_text())
        result['available'] = True
        result['file_sha256'] = sha256(p)
        for i, c in enumerate(nb['cells']):
            for out in c.get('outputs', []):
                obj = out.get('data', {}).get('application/json')
                if not isinstance(obj, dict):
                    continue
                if all(k in obj for k in ['protocol', 'study_id', 'master_seed', 'methods']):
                    result['executed_config'] = obj
                    result['executed_config_cell_index'] = i
                if 'output_agents_root' in obj and 'historical_reproduction' in obj:
                    result['preparation_receipt'] = obj
                    result['preparation_receipt_cell_index'] = i
                if 'source_campaign_id' in obj and 'job_status_counts' in obj:
                    result['earlier_campaign_status'] = {k: obj[k] for k in
                        ['created_at','source_campaign_id','job_status_counts','selected_jobs','complete_jobs']}
    if not result['available']:
        frozen = Path(__file__).resolve().parents[1] / 'protocol' / 'supplied_notebook_context.json'
        if frozen.is_file():
            result = json.loads(frozen.read_text())
            result['context_access'] = 'frozen extraction from supplied notebook, not a fresh Drive/runtime inspection'
    return result


def inventory(input_dir, source_root, out, provided_inventory=None):
    start = time.monotonic()
    inp, out = Path(input_dir), Path(out)
    manifest = json.loads((inp / 'analysis_manifest_all_repetitions.json').read_text())
    if manifest.get('source_campaign_id') != EXPECTED_CAMPAIGN:
        raise ValueError('Different campaign selected. Do not mix it with this audited contribution.')
    if manifest.get('repetition') is not None or manifest.get('label') != 'all_repetitions':
        raise ValueError('This adapter requires the all-repetitions export.')
    files = []
    bytes_done = 0
    if provided_inventory is not None:
        files=[{**r,'verification':'local_export_bytes_hashed_before_analysis'} for r in provided_inventory]
        paths=[inp/r['path'] for r in files]
        total_bytes=sum(r['bytes'] for r in files)
        print(f'Reusing current-attempt verified input hashes: {len(files)} files, {total_bytes:,} bytes',flush=True)
    else:
        paths = sorted(p for p in inp.rglob('*') if p.is_file())
        total_bytes = sum(p.stat().st_size for p in paths)
        for i, p in enumerate(paths, 1):
            files.append({'path': str(p.relative_to(inp)), 'bytes': p.stat().st_size,
                          'sha256': sha256(p), 'verification': 'local_export_bytes_hashed'})
            bytes_done += p.stat().st_size
            if i % 8 == 0 or i == len(paths):
                print(f'Input hashing {i}/{len(paths)} files, {bytes_done:,}/{total_bytes:,} bytes, '
                      f'{time.monotonic()-start:.1f}s', flush=True)
    source = {'status': 'unavailable', 'reason': 'Executed implementation source not supplied'}
    if source_root and Path(source_root).is_dir():
        sr = Path(source_root)
        rel = json.loads((sr / 'release_manifest.json').read_text())
        checks = []
        for name, declared in rel['files'].items():
            p = sr / name
            actual = sha256(p) if p.is_file() else None
            checks.append({'path': name, 'declared_sha256': declared,
                           'actual_sha256': actual, 'matches': actual == declared})
        write_csv(out / 'source_release_checks.csv', checks)
        changed = [r for r in checks if not r['matches']]
        if changed:
            raise ValueError(f'Executed source release has {len(changed)} mismatches; see source_release_checks.csv')
        mapping = {str(p.relative_to(sr)): sha256(p) for p in sorted((sr / 'muzero_study').rglob('*'))
                   if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json')}
        actual = canonical_hash(mapping)
        if actual != EXPECTED_SOURCE:
            raise ValueError('Framework source fingerprint does not match selected campaign evidence.')
        source = {'status': 'verified_within_declared_scope', 'release': rel['version'],
                  'files_verified': len(checks), 'framework_source_id': actual,
                  'meaning': 'Local recovered code matches declared release and indexed framework source ID; not proof of unavailable runtime bytes.'}
    ctx = notebook_context(inp)
    write_json(out / 'notebook_context.json', ctx)
    rows = frame(inp, 'run_metrics')
    if rows.job_id.duplicated().any():
        raise ValueError('Duplicate run ID')
    if set(rows.framework) != set(ORDER):
        raise ValueError('Framework registry differs from the selected 18-framework contract.')
    if len(rows) != manifest['selected_jobs'] or rows.status.value_counts().to_dict() != manifest['job_status_counts']:
        raise ValueError('Run ledger and analysis manifest disagree.')
    if set(rows.job_id) != set(manifest['job_commits']):
        raise ValueError('Analysis manifest commit references do not cover exactly the run ledger.')
    workload = json.loads((inp / 'workload_plan.json').read_text())
    subject = workload['subject']
    receipt = {'reporting_id': CONFIG_ID, 'campaign_id': manifest['source_campaign_id'],
        'study_id': ctx.get('executed_config', {}).get('study_id'),
        'analysis_created_at': manifest['created_at'], 'analysis_manifest_sha256': sha256(inp / 'analysis_manifest_all_repetitions.json'),
        'selected_jobs': len(rows), 'status_counts': rows.status.value_counts().to_dict(),
        'frameworks': ORDER, 'conditions': CONDITIONS, 'subject': subject,
        'framework_source_verification': source, 'input_files': len(paths), 'input_bytes': total_bytes,
        'job_commit_references': sum(map(len, manifest['job_commits'].values())),
        'auxiliary_commit_references': sum(map(len, manifest['auxiliary_commits'].values())),
        'raw_commit_chain_verification': 'unverified_pending_original_chunks_and_manifest',
        'checkpoint_bytes_verification': 'unverified_pending_original_and_exported_weights',
        'missing_not_zero': True, 'source_evidence_unchanged': True}
    write_csv(out / 'input_inventory.csv', files)
    write_json(out / 'input_verification.json', receipt)
    return receipt, ctx


def audit_native(input_dir, out):
    """Reconstruct saved cross-tabs; independent accuracy is a separate eligibility gate."""
    wanted = ['job_id','framework','condition','tester_rep','claim','unit','event_id','native_alarm',
              'independent_truth','status','truth_reason','reason','relation','relations',
              'supported_relations','threshold_basis','thresholds','source_profile',
              'control','p_value','selection','native_result','power','source_artifact_power_filtered_alarm',
              'source_criterion_without_power_filter','source_operator']
    actual = pd.read_csv(Path(input_dir)/'native_decisions_all_repetitions.csv', nrows=0).columns
    d = frame(input_dir, 'native_decisions', usecols=[c for c in wanted if c in actual], keep_default_na=False)
    if d.event_id.duplicated().any():
        raise ValueError('Duplicate native-decision event ID')
    groups, statuses = [], []
    compare = []
    saved = frame(input_dir, 'native_claim_validation').set_index(['framework','condition','claim','unit'])
    for keys, g in d.groupby(['framework','condition','claim','unit'], sort=False, dropna=False):
        alarms, truths = [boolean(x) for x in g.native_alarm], [boolean(x) for x in g.independent_truth]
        counts = Counter()
        for a, t in zip(alarms, truths):
            if t is None:
                counts['unknown_truth'] += 1
            elif a is None:
                counts['unknown_alarm'] += 1
            else:
                counts[('T' if a == t else 'F') + ('P' if a else 'N')] += 1
        c = {k: counts[k] for k in ['TP','FP','TN','FN','unknown_truth','unknown_alarm']}
        expected = saved.loc[keys]
        for k, v in c.items():
            compare.append(dict(zip(['framework','condition','claim','unit'],keys), metric=k,
                                saved=int(expected[k]), reconstructed=v, matches=v==int(expected[k])))
        fw, cond, claim, unit = keys
        complete_statuses = Counter(g.status)
        groups.append(dict(framework=fw, condition=cond, claim=claim, unit=unit,
            decision_records=len(g), alarms_true=sum(a is True for a in alarms),
            alarms_false=sum(a is False for a in alarms), alarms_missing=sum(a is None for a in alarms),
            references_true=sum(t is True for t in truths), references_false=sum(t is False for t in truths),
            references_missing=sum(t is None for t in truths),
            alarm_true_reference_true=c['TP'], alarm_true_reference_false=c['FP'],
            alarm_false_reference_false=c['TN'], alarm_false_reference_true=c['FN'],
            unknown_truth=c['unknown_truth'], known_truth_unknown_alarm=c['unknown_alarm'],
            negative_reference_denominator=c['FP']+c['TN'],
            operational_false_alarm_fraction=c['FP']/(c['FP']+c['TN']) if c['FP']+c['TN'] else None,
            accuracy_status='unverified' if c['TP']+c['FP']+c['TN']+c['FN'] else 'unavailable',
            accuracy_reason=('Only structural identical-law controls have aligned Boolean values. Independent reference and calibration coverage are not certified from exports.'
                if c['TP']+c['FP']+c['TN']+c['FN'] else 'No eligible independently validated Boolean alarm-reference pairs.'),
            reference_independence='not_established_by_nonempty_truth_reason', statuses=dict(complete_statuses),
            no_native_accuracy_claim=True))
        for state, h in g.groupby('status', sort=False, dropna=False):
            statuses.append(dict(framework=fw, condition=cond, claim=claim, unit=unit,
                status=state or 'not_recorded', records=len(h),
                distinct_jobs=h.job_id.nunique(), reasons=sorted(set(h.reason)-{''})))
    checks = pd.DataFrame(compare)
    write_csv(Path(out)/'native_cross_tab_reconciliation.csv', checks)
    if not checks.matches.all():
        raise ValueError('Native cross-tab reconstruction mismatch; do not publish affected native tables.')
    write_csv(Path(out)/'native_operational_agreement.csv', groups)
    write_csv(Path(out)/'native_status_counts.csv', statuses)
    # Preserve final or population-level observations without treating interim decisions as new trials.
    detail = d[d.framework.isin(['F-Oracle','AlphaTest','RLMutation','μPRL','CUSUM-RL'])].copy()
    write_csv(Path(out)/'native_population_record_audit.csv',detail)
    mr = d[d.framework=='MDPMorph']
    mr_rows=[]
    for r in mr.to_dict('records'):
        for relation,passed in jcell(r['relations'],{}).items():
            mr_rows.append({'condition':r['condition'],'relation':relation,'pair_status':r['status'],
                'relation_pass':boolean(passed),'threshold':jcell(r['thresholds'],{}).get(relation),
                'threshold_basis':r['threshold_basis']})
    mrs=pd.DataFrame(mr_rows).groupby(['condition','relation','pair_status','relation_pass','threshold','threshold_basis'],
                                   dropna=False).size().reset_index(name='pair_records')
    write_csv(Path(out)/'mdpmorph_observed_relations.csv',mrs)
    return pd.DataFrame(groups), pd.DataFrame(statuses)


def audit_faults(input_dir, out):
    cols = ['job_id','framework','condition','tester_rep','event_id','fault_event_id','fault_instance_id',
            'case_id','component_reads','internal_changes','tested_action_sequence_changed','fault_status',
            'induced_failure','inherited_failure','fault_verified','clean_verified','randomness_coupling']
    d = frame(input_dir, 'matched_counterfactuals', usecols=cols, keep_default_na=False)
    if d.fault_event_id.duplicated().any():
        raise ValueError('More than one counterpart for the same faulty execution')
    runs = frame(input_dir, 'run_metrics').set_index('job_id')
    rows, discrepancies = [], []
    summaries = frame(input_dir,'fault_exposure_summary').set_index(['framework','condition','tester_rep','fault_instance_id'])
    for keys, g in d.groupby(['framework','condition','tester_rep','fault_instance_id'], sort=False):
        fw, co, rep, fid = keys
        cv=[jcell(x) for x in g.clean_verified];fv=[jcell(x) for x in g.fault_verified]
        valid=[a.get('trace_valid') is True and b.get('trace_valid') is True and
               a.get('verified_failure') is not None and b.get('verified_failure') is not None for a,b in zip(cv,fv)]
        induced=[(b['verified_failure'] is True and a['verified_failure'] is False) if ok else None
                 for a,b,ok in zip(cv,fv,valid)]
        inherited=[(b['verified_failure'] is True and a['verified_failure'] is True) if ok else None
                   for a,b,ok in zip(cv,fv,valid)]
        recorded=g[['event_id','induced_failure','inherited_failure']].itertuples(index=False,name=None)
        for (event_id,recorded_induced,recorded_inherited),a,b in zip(recorded,induced,inherited):
            if a != boolean(recorded_induced) or b != boolean(recorded_inherited):
                discrepancies.append({'event_id':event_id,'kind':'derived_failure_classification_mismatch'})
        job = str(g.job_id.iloc[0]); run = runs.loc[job]
        row=dict(framework=fw,condition=co,tester_rep=int(float(rep)),fault_instance_id=fid,
            job_id=job,matched_cases=len(g),valid_pairs=sum(valid),
            exercised_cases=int((pd.to_numeric(g.component_reads)>0).sum()),
            component_changed_cases=int((pd.to_numeric(g.internal_changes)>0).sum()),
            tested_action_sequence_changed_cases=sum(boolean(x) is True for x in g.tested_action_sequence_changed),
            induced_failures=sum(x is True for x in induced),inherited_failures=sum(x is True for x in inherited),
            unresolved_cases=sum(x is None for x in induced),
            at_least_one_external_consequence_found=any(x is True for x in induced),
            run_status=run.status,complete_run=bool(run.complete),
            full_budget_eligible=bool(run.complete) and bool(run.valid_allocated_cap_completion),
            unit='matched execution; run summaries conditional on this fixed subject',
            matching_status='index_derived_verdicts_reconstructed; full_pair_trace_and_rng_check_pending_raw',
            activation_statuses=dict(Counter(g.fault_status)))
        expected = summaries.loc[(fw,co,float(rep),fid)]
        for k in ['matched_cases','induced_failures','inherited_failures','unresolved_cases']:
            if row[k] != int(expected[k]):
                discrepancies.append({'job_id':job,'kind':'saved_fault_summary_mismatch','metric':k})
        rows.append(row)
    write_json(Path(out)/'matched_reconciliation.json',{'records':len(d),'groups':len(rows),'discrepancies':discrepancies,
        'classification_source':'two independently recorded verdict objects; matching identity is not re-executed here'})
    if discrepancies:
        raise ValueError('Matched-outcome discrepancy; see matched_reconciliation.json')
    write_csv(Path(out)/'matched_run_audit.csv', rows)
    panel=frame(input_dir,'independent_fault_panel',keep_default_na=False)
    if panel.duplicated(['condition','case_id','seed']).any():
        raise ValueError('Duplicate fixed-panel unit')
    panel_rows=[]
    for cond, g in panel.groupby('condition',sort=False):
        n=len(g)
        for stage, column, mode in [('component_read','component_reads','positive'),
                                    ('local_component_change','internal_changes','positive'),
                                    ('tested_action_sequence_change','tested_action_sequence_changed','boolean'),
                                    ('new_observable_failure','induced_failure','boolean')]:
            vals=[(float(v)>0) if mode=='positive' and v!='' else boolean(v) for v in g[column]]
            eligible=sum(v is not None for v in vals)
            panel_rows.append(dict(condition=cond,stage=stage,numerator=sum(v is True for v in vals),
                denominator=eligible,examined=n,unknown=n-eligible,rate=sum(v is True for v in vals)/eligible if eligible else None,
                unit='fixed-panel matched start/seed pair',scope='heldout fixed panel; not native detector recall',
                injection_verification='source_operator_declared; raw manifest/weight byte audit pending',
                status='available' if eligible else 'unavailable'))
    write_csv(Path(out)/'fault_panel_stages.csv',panel_rows)
    # Real but small opponent panel is a sensitivity check, not a framework comparison.
    opp=frame(input_dir,'opponent_sensitivity',keep_default_na=False)
    opp_rows=[]
    for name,g in opp.groupby('opponent',sort=False):
        n=len(g);loss=sum(boolean(x) is True for x in g.loss);draw=sum(boolean(x) is True for x in g.draw)
        opp_rows.append(dict(opponent=name,observations=n,distinct_starts=g.case_id.nunique(),losses=loss,
            draws=draw,wins=sum(boolean(x) is True for x in g.win),loss_fraction=loss/n,
            nonwin_fraction=(loss+draw)/n,scope='heldout fixed-start clean-controller panel; no inference beyond this panel'))
    write_csv(Path(out)/'opponent_panel_summary.csv',opp_rows)
    return pd.DataFrame(rows),pd.DataFrame(panel_rows),pd.DataFrame(opp_rows)


def audit_costs(input_dir, out):
    scope_rows, reconciliations = [], []
    totals = {}
    for stem, origin in [('cost_segments','main'),('auxiliary_cost_segments','auxiliary')]:
        header=frame(input_dir,stem,nrows=0).columns
        use=[c for c in ['framework','condition','tester_rep','job_id','parent_job_id','auxiliary_id','event_id',
                        'hardware_id','session_id','wall_seconds','cpu_seconds','exclusive',
                        'excluded_from_marginal_testing_seconds','observed_lower_bound'] if c in header]
        d=frame(input_dir,stem,usecols=use,keep_default_na=False)
        groups=defaultdict(lambda:{'seconds':0.,'segments':0,'sessions':set(),'hardware':set()})
        wall = 0.;exclude=0.
        for r in d.to_dict('records'):
            measured=float(r['wall_seconds']);wall+=measured
            ex=r.get('excluded_from_marginal_testing_seconds');exclude+=float(ex) if ex not in ('',None) else 0.
            scopes=jcell(r.get('exclusive'),{})
            diff=sum(scopes.values())-measured
            reconciliations.append({'origin':origin,'event_id':r['event_id'],'scope_sum':sum(scopes.values()),
                                    'parent_seconds':measured,'difference':diff,'matches':abs(diff)<=max(1e-6,1e-8*abs(measured))})
            for scope, sec in scopes.items():
                k=(r.get('framework'),r.get('condition'),scope)
                x=groups[k];x['seconds']+=sec;x['segments']+=1;x['sessions'].add(r.get('session_id'));x['hardware'].add(r.get('hardware_id'))
        for (fw,cond,scope),v in groups.items():
            scope_rows.append({'origin':origin,'framework':fw,'condition':cond,'scope':scope,
                'observed_seconds':v['seconds'],'segments':v['segments'],'sessions':len(v['sessions']),
                'hardware_ids':sorted(v['hardware']), 'measurement':'observed active-time sum, not calendar makespan',
                'missing_active_tails':'unknown; see timing gaps','not_added_to_parent_again':True})
        totals[origin]={'observed_seconds':wall,'marginal_observed_seconds':wall-exclude,'segments':len(d)}
    checks=pd.DataFrame(reconciliations)
    write_csv(Path(out)/'cost_partition_reconciliation.csv',checks)
    if not checks.matches.all():
        raise ValueError('Exclusive cost partitions disagree with parent segments.')
    acct=frame(input_dir,'campaign_cost_accounting').iloc[0]
    for name,key in [('main','main_session_seconds_observed'),('auxiliary','auxiliary_session_seconds_observed')]:
        if not math.isclose(totals[name]['observed_seconds'],float(acct[key]),rel_tol=1e-10,abs_tol=1e-4):
            raise ValueError('Cost total disagrees with saved campaign accounting')
    write_csv(Path(out)/'cost_scope_audit.csv',scope_rows)
    write_json(Path(out)/'cost_audit_summary.json',{'totals':totals,'exclusive_partitions_checked':len(checks),
        'saved_accounting':acct.to_dict(),'calendar_makespan':None,
        'reason':'Parallel/session overlap, missing crash tails, historical training and reporting costs are not a complete end-to-end experiment timer.'})
    return pd.DataFrame(scope_rows),totals


def audit_native_outcomes(input_dir,out):
    """Retain policy/role/endpoint/effective condition boundaries; never pool unlike assays."""
    d=frame(input_dir,'native_execution_metrics')
    run=frame(input_dir,'run_metrics')[['job_id','complete','status']]
    d=d.merge(run,on='job_id',validate='many_to_one')
    rows=[]
    keys=['framework','condition','policy_origin','role','endpoint','effective_condition','complete','status']
    for key,g in d.groupby(keys,dropna=False,sort=False):
        n=int(g.verified_executions.sum());failed=int(g.observable_failures.sum())
        row=dict(zip(keys,key),job_rows=len(g),distinct_jobs=g.job_id.nunique(),
            physical_executions=int(g.physical_executions.sum()),verified_executions=n,observable_failures=failed,
            observable_failure_fraction=failed/n if n else None,wins=int(g.wins.sum()),draws=int(g.draws.sum()),
            losses=int(g.losses.sum()),illegal_actions=int(g.illegal_actions.sum()),
            rate_status='available' if n else 'unavailable',
            rate_reason='descriptive pooled physical observations within recorded policy/role/condition cohort; not independent samples or a common ranking',
            interpreted_execution_scope=('scripted winning reference sequence, not the MuZero policy; original policy_origin field preserved'
                if key[0]=='SBF' and key[3]=='fuzz_reference_replay' else
                'recorded native/tester role; see source-specific fidelity notes'))
        rows.append(row)
    write_csv(Path(out)/'native_role_outcomes.csv',rows)
    return pd.DataFrame(rows)


def saved_oracle_examples(input_dir,out):
    """Illustrations selected from stored traces, never new policy executions."""
    path=Path(input_dir)/'representative_traces_all_repetitions.json.gz'
    examples=[]
    with gzip.open(path,'rt',encoding='utf-8') as stream:traces=json.load(stream)
    selections=[
        ('common_loss',lambda r:r['common_endpoint_eligible'] and r['condition']=='clean' and r['independent_validation']['task_loss'] is True),
        ('common_nonfailure',lambda r:r['common_endpoint_eligible'] and r['condition']=='clean' and r['independent_validation']['verified_failure'] is False),
        ('native_tactical_violation',lambda r:r['endpoint']=='tactical' and r['condition']=='clean' and r['independent_validation']['verified_failure'] is True)]
    for label,select in selections:
        record=next((r for r in traces if select(r)),None)
        if record is None:
            examples.append({'example':label,'status':'unavailable','reason':'No matching trace in the supplied illustrative subset.'});continue
        result=record['result']
        examples.append({'example':label,'status':'available','event_id':record['event_id'],
            'case_id':record['case_id'],'framework':record['framework'],'condition':record['condition'],
            'tester_rep':record['tester_rep'],'role':record['role'],'endpoint':record['endpoint'],
            'setup_prefix':result['setup_prefix'],'tested_player':result['tested_player'],
            'actions':[{'player':a.get('player'),'role':a.get('role'),'column':a.get('action')} for a in result.get('action_trace',[])],
            'score':result.get('score'),'draw':result.get('draw'),'illegal_action':result.get('illegal_action'),
            'verified_failure':record['independent_validation']['verified_failure'],
            'labels':record['independent_validation'].get('labels',[]),
            'independent_verdict':record['independent_validation'],
            'selection':'First matching record in supplied selected-trace order; illustrative only, not representative sampling.',
            'new_policy_execution':False})
    write_json(Path(out)/'illustrative_saved_examples.json',{'scope':'Stored input/oracle illustrations, not new observations or a prevalence sample.',
        'input_sha256':sha256(path),'examples':examples})
    return examples


def run_evidence_audit(input_dir,output_dir,source_root=None,provided_inventory=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    receipt,ctx=inventory(input_dir,source_root,out,provided_inventory)
    print('Reconstructing native decisions and reference coverage',flush=True)
    native,status=audit_native(input_dir,out)
    print('Reconstructing matched pairs and fixed panels',flush=True)
    matched,panel,opponents=audit_faults(input_dir,out)
    print('Checking exclusive timing partitions',flush=True)
    costs,cost_totals=audit_costs(input_dir,out)
    roles=audit_native_outcomes(input_dir,out)
    examples=saved_oracle_examples(input_dir,out)
    return dict(receipt=receipt,context=ctx,native=native,native_status=status,
                matched=matched,panel=panel,opponents=opponents,costs=costs,cost_totals=cost_totals,roles=roles,examples=examples)
