"""Read-only numeric replay audit. Never imports an experiment or loads a pickle.

Usage: python audit_saved_replay_traces.py --part <part001.zip> [--part <part002.zip>] --out <new-output-dir>
Requires NumPy only in addition to the Python standard library.
"""
from pathlib import Path, PurePosixPath
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import zipfile
import numpy as np

ROLES = ('source', 'clean', 'clean_replay', 'faulty')
PAIRS = (('source', 'faulty'), ('clean', 'clean_replay'), ('clean', 'faulty'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def safe_path(s):
    p = PurePosixPath(s)
    if p.is_absolute() or '..' in p.parts or not p.parts or '\\' in s or '\0' in s:
        raise ValueError('Unsafe archive path')
    return s


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def scalar(x):
    return x.item() if isinstance(x, np.generic) else x


def comparison(a, b):
    """Exact equality, shape, and first differing time index; no tolerance verdict."""
    out = {'left_shape': list(a.shape), 'right_shape': list(b.shape),
           'left_dtype': str(a.dtype), 'right_dtype': str(b.dtype),
           'equal': bool(np.array_equal(a, b))}
    if a.ndim == 0 or b.ndim == 0 or a.ndim != b.ndim or a.shape[1:] != b.shape[1:]:
        out['first_different_common_index_zero_based'] = None
        out['common_prefix_equal'] = bool(np.array_equal(a, b))
        return out
    n = min(len(a), len(b))
    mask = a[:n] != b[:n]
    if a.ndim > 1:
        mask = np.any(mask, axis=tuple(range(1, a.ndim)))
    inds = np.flatnonzero(mask)
    out['common_length'] = n
    out['common_prefix_equal'] = not bool(len(inds))
    out['first_different_common_index_zero_based'] = int(inds[0]) if len(inds) else None
    out['different_time_indices_in_common_length'] = int(len(inds))
    if a.dtype.kind in 'fiu' and b.dtype.kind in 'fiu' and n:
        diff = np.abs(a[:n].astype(np.float64)-b[:n].astype(np.float64))
        out['max_absolute_difference_over_common_length'] = float(diff.max())
        out['first_time_index_max_absolute_difference'] = float(np.max(diff[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', type=Path, action='append')
    ap.add_argument('--source-dir', type=Path)
    ap.add_argument('--diagnostics', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if bool(args.part)==bool(args.source_dir):
        raise ValueError('Use either --part ZIP(s) or --source-dir, not both')
    if args.source_dir and not args.diagnostics:
        raise ValueError('Directory mode requires the separately derived --diagnostics row-selection JSON')
    args.out.mkdir(parents=True, exist_ok=True)
    archives = [zipfile.ZipFile(p) for p in (args.part or [])]
    members = {}
    provenance = []
    for p, z in zip(args.part or [], archives):
        provenance.append({'name': p.name, 'size_bytes': p.stat().st_size,
                           'sha256': sha(p.read_bytes())})
        for info in z.infolist():
            name = safe_path(info.filename)
            if name == 'export_part_receipt.json':
                continue
            if name in members:
                raise ValueError('Duplicate source path across supplied parts: '+name)
            members[name] = z
    if args.source_dir:
        source_root=args.source_dir.resolve()
        if args.source_dir.is_symlink():raise ValueError('Directory source must not be a symlink')
        if args.diagnostics.stat().st_size>4*1024**2:raise ValueError('Oversized diagnostics metadata')
        selected_bytes=args.diagnostics.read_bytes()
        selected=json.loads(selected_bytes)
        class DirectoryReader:
            def path(self,name):
                rel=PurePosixPath(safe_path(name))
                p=source_root
                for part in rel.parts:
                    p=p/part
                    if p.is_symlink():raise ValueError('Symlink source refused')
                if not p.resolve().is_relative_to(source_root):raise ValueError('Directory source escape')
                return p
            def read(self,name):
                if name=='derived/replay_hash_diagnostics.json':return selected_bytes
                p=self.path(name)
                before=p.stat()
                if before.st_size>64*1024**2:raise ValueError('Oversized raw trace/metadata')
                data=p.read_bytes();after=p.stat()
                if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                    raise ValueError('Source changed during numeric audit')
                if len(data)!=before.st_size:raise ValueError('Incomplete source read')
                return data
        reader=DirectoryReader()
        members['derived/replay_hash_diagnostics.json']=reader
        for panel in selected['panels']:
            for field in ('source_run_id','validation_run_id'):
                if len(panel[field])!=64 or any(c not in '0123456789abcdef' for c in panel[field]):
                    raise ValueError('Invalid selected run identity')
            lookup={}
            for stage,rid in [('production',panel['source_run_id']),('validation',panel['validation_run_id'])]:
                csv_name=f'reviews/live_v2/runs/{stage}/{rid}/episode_metrics.csv'
                members[csv_name]=reader
                for row in csv_rows(reader.read(csv_name)):lookup[row['episode_id']]=row
            manifest_name=f"artifacts/discovery_validation/{panel['source_run_id']}/validation_manifest.json"
            members[manifest_name]=reader
            for pair in panel['pairs']:
                for role in ROLES:
                    row=lookup[pair[role+'_episode_id']]
                    trace=row['trace_path'];parts=PurePosixPath(safe_path(trace)).parts
                    rid=panel['source_run_id'] if role=='source' else panel['validation_run_id']
                    first='runs' if role=='source' else 'validation'
                    if len(parts)!=6 or parts[0]!=first or parts[2]!=rid or parts[3]!='traces':
                        raise ValueError('Selected trace outside its exact run directory')
                    for name in (trace,trace[:-4]+'.json'):
                        if reader.path(name).is_file():members[name]=reader
        provenance.append({'name':source_root.name,'kind':'staged_saved_directory',
                           'path':str(source_root),'selection_diagnostics_sha256':sha(selected_bytes),
                           'scope':'Only explicit selected CSV, manifest and trace paths; no directory-wide search'})
    def read(name):
        return members[name].read(name)
    diagnostics = json.loads(read('derived/replay_hash_diagnostics.json'))
    all_cases = []
    trace_rows = []
    missing = []
    for panel in diagnostics['panels']:
        panel_cases = []
        source_run = panel['source_run_id']
        validation_run = panel['validation_run_id']
        src_name = f'reviews/live_v2/runs/production/{source_run}/episode_metrics.csv'
        val_name = f'reviews/live_v2/runs/validation/{validation_run}/episode_metrics.csv'
        rows = {r['episode_id']: r for r in csv_rows(read(src_name))+csv_rows(read(val_name))}
        manifest_name = f'artifacts/discovery_validation/{source_run}/validation_manifest.json'
        manifest = json.loads(read(manifest_name))
        mpairs = {r['source_episode_id']:r for r in manifest['pairs']}
        for selected in panel['pairs']:
            original = mpairs[selected['source_episode_id']]
            item = {'framework': panel['framework'], 'tester_rep': panel['tester_rep'],
                    'source_episode_id': selected['source_episode_id'],
                    'source_case_id': selected['source_case_id'],
                    'source_physical_execution_index': selected['source_physical_execution_index'],
                    'manifest_replay_verified': original['replay_verified'],
                    'manifest_search_replay_reproduced': original['search_replay_reproduced'],
                    'manifest_classification': original['classification'],
                    'roles':{}, 'comparisons':{}}
            arrays = {}
            sidecars = {}
            for role in ROLES:
                eid=selected[role+'_episode_id']
                row=rows[eid]
                if role in ('source','clean','faulty'):
                    require(eid == original[role+'_episode_id'], 'Selected episode differs from the saved manifest')
                require(row['case_id']==selected['source_case_id'], 'Selected case differs from the saved CSV')
                if role != 'source':
                    expected_role={'clean':'independent_clean','clean_replay':'independent_clean_replay','faulty':'independent_fault_replay'}[role]
                    require(row['role']==expected_role, 'Selected replay role differs from the saved CSV')
                name=safe_path(row['trace_path'])
                side_name=name[:-4]+'.json'
                present=name in members
                side_present=side_name in members
                rr={'episode_id':eid,'trace_path':name,'trace_present':present,
                    'sidecar_path':side_name,'sidecar_present':side_present,
                    'csv_action_sequence_hash':row['action_sequence_hash'],
                    'csv_initial_state_fingerprint':row['initial_state_fingerprint'],
                    'csv_failure':row['failure']=='True','csv_policy_length':int(row['policy_length']),
                    'csv_physical_steps':int(row['physical_steps']),'csv_prefix_steps':int(row['prefix_steps']),
                    'world_seed':int(row['world_seed']),'agent_seed':int(row['agent_seed']),
                    'condition':row['condition'],'experiment_condition':row['experiment_condition']}
                if side_present:
                    side=json.loads(read(side_name))
                    sidecars[role]=side
                    rr['sidecar_case_matches_csv_seeds']=all(side['case'][k]==rr[k] for k in ('world_seed','agent_seed'))
                    rr['sidecar_model_matches_csv']=side['result_identities']['model_id']==row['model_id']
                    rr['sidecar_environment_id']=side['environment']['environment_id']
                    rr['sidecar_case_id']=side['result_identities']['case_id']
                    rr['sidecar_case_id_caveat']='Sidecar identity uses a different representation from canonical CSV case_id; not compared as interchangeable IDs.'
                    require(rr['sidecar_case_matches_csv_seeds'] and rr['sidecar_model_matches_csv'], 'Trace sidecar seeds/model differ from CSV')
                if present:
                    data=read(name)
                    rr['trace_sha256']=sha(data)
                    rr['trace_hash_matches_csv']=rr['trace_sha256']==row['trace_sha256']
                    require(rr['trace_hash_matches_csv'], 'Saved trace SHA256 differs from CSV')
                    # Numeric/string arrays only. Any object dtype cannot be read with this flag.
                    with np.load(io.BytesIO(data),allow_pickle=False) as a:
                        arr={key:a[key] for key in a.files}
                    require(not any(v.dtype.kind=='O' for v in arr.values()), 'Object arrays are forbidden in numeric trace audit')
                    arrays[role]=arr
                    rr['array_shapes']={k:list(v.shape) for k,v in arr.items()}
                    rr['array_dtypes']={k:str(v.dtype) for k,v in arr.items()}
                    rr['actions_sha256_int32_bytes']=sha(arr['actions'].astype('<i4',copy=False).tobytes())
                    rr['action_hash_matches_csv']=rr['actions_sha256_int32_bytes']==row['action_sequence_hash']
                    rr['initial_fingerprint_matches_csv']=str(arr['state_fingerprints'][0])==row['initial_state_fingerprint']
                    rr['physical_steps_matches_csv']=len(arr['actions'])==int(row['physical_steps'])
                    rr['prefix_steps_matches_csv']=int(arr['prefix_steps'])==int(row['prefix_steps'])
                    rr['policy_steps_matches_csv']=int(np.count_nonzero(arr['phase']=='test'))==int(row['policy_length'])
                    require(all(rr[x] for x in ('action_hash_matches_csv','initial_fingerprint_matches_csv','physical_steps_matches_csv','prefix_steps_matches_csv','policy_steps_matches_csv')), 'Raw trace actions/steps/fingerprint disagree with CSV')
                    rr['all_float_arrays_finite']=all(bool(np.all(np.isfinite(v))) for v in arr.values() if v.dtype.kind=='f')
                    require(rr['all_float_arrays_finite'], 'Saved trace contains a nonfinite float')
                else:
                    missing.append({'framework':panel['framework'],'source_episode_id':selected['source_episode_id'],'role':role,'trace_path':name,'sidecar_path':side_name})
                item['roles'][role]=rr
                trace_rows.append({'framework':panel['framework'],'tester_rep':panel['tester_rep'],
                    'source_episode_id':selected['source_episode_id'],'role':role,'episode_id':eid,
                    'trace_path':name,'trace_present':present,'sidecar_present':side_present,
                    'trace_hash_matches_csv':rr.get('trace_hash_matches_csv'),
                    'action_hash_matches_csv':rr.get('action_hash_matches_csv'),
                    'initial_fingerprint_matches_csv':rr.get('initial_fingerprint_matches_csv'),
                    'policy_length':rr['csv_policy_length'],'prefix_steps':rr['csv_prefix_steps']})
            item['all_four_raw_traces_present']=len(arrays)==4
            item['all_four_sidecars_present']=len(sidecars)==4
            if len(sidecars)==4:
                item['all_four_sidecar_cases_equal']=all(sidecars[k]['case']==sidecars['source']['case'] for k in ROLES)
                item['all_four_sidecar_environments_equal']=all(sidecars[k]['environment']==sidecars['source']['environment'] for k in ROLES)
                item['all_four_sidecar_result_identities_equal']=all(sidecars[k]['result_identities']==sidecars['source']['result_identities'] for k in ROLES)
            for left,right in PAIRS:
                name=left+'_vs_'+right
                csv_l=item['roles'][left];csv_r=item['roles'][right]
                co={'csv_action_hashes_present':bool(csv_l['csv_action_sequence_hash'] and csv_r['csv_action_sequence_hash']),
                    'csv_action_hash_equal':csv_l['csv_action_sequence_hash']==csv_r['csv_action_sequence_hash'],
                    'csv_initial_fingerprints_equal':csv_l['csv_initial_state_fingerprint']==csv_r['csv_initial_state_fingerprint'],
                    'csv_seeds_equal':all(csv_l[k]==csv_r[k] for k in ('world_seed','agent_seed')),
                    'raw_comparison_available':left in arrays and right in arrays}
                if left in arrays and right in arrays:
                    a,b=arrays[left],arrays[right]
                    co['array_key_sets_equal']=set(a)==set(b)
                    co['arrays']={k:comparison(a[k],b[k]) for k in sorted(set(a)&set(b))}
                    co['all_arrays_exactly_equal']=co['array_key_sets_equal'] and all(v['equal'] for v in co['arrays'].values())
                    n=min(int(a['prefix_steps']),int(b['prefix_steps']))
                    co['equal_declared_prefix_steps']=int(a['prefix_steps'])==int(b['prefix_steps'])
                    co['executed_setup_actions_equal']=bool(np.array_equal(a['actions'][:n],b['actions'][:n]))
                    co['environment_fingerprints_through_handover_equal']=bool(np.array_equal(a['state_fingerprints'][:n+1],b['state_fingerprints'][:n+1]))
                    co['observations_through_handover_equal']=bool(np.array_equal(a['observations'][:n+1],b['observations'][:n+1]))
                    first=co['arrays']['actions']['first_different_common_index_zero_based']
                    co['first_different_executed_action_physical_ordinal']=first+1 if first is not None else None
                    co['first_different_executed_action_policy_ordinal']=first-n+1 if first is not None and first>=n else None
                    co['first_action_difference_after_handover']=first>=n if first is not None else None
                    if first is not None:
                        co['actions_at_first_difference']=[int(a['actions'][first]),int(b['actions'][first])]
                    if name=='source_vs_faulty':
                        # Diagnose earliest recorded numerical differences; do not infer their origin.
                        initial_diff=np.abs(a['action_probabilities'][0].astype(float)-b['action_probabilities'][0].astype(float))
                        co['initial_probability_max_absolute_difference']=float(initial_diff.max())
                        co['initial_probability_total_absolute_difference']=float(initial_diff.sum())
                        co['initial_probability_argmax_equal']=bool(np.argmax(a['action_probabilities'][0])==np.argmax(b['action_probabilities'][0]))
                        co['initial_latent_projection_equal']=bool(np.array_equal(a['latent_projection'][0],b['latent_projection'][0]))
                        co['initial_carry_fingerprint_equal']=bool(a['carry_fingerprints'][0]==b['carry_fingerprints'][0])
                        if left in sidecars and right in sidecars:
                            la=sidecars[left]['activation_rows'];ra=sidecars[right]['activation_rows']
                            co['initial_activation_row_equal']=la[0]==ra[0]
                            co['initial_activation_rows']={'source':la[0],'faulty':ra[0]}
                            idx=[i for i in range(min(len(la),len(ra))) if la[i]!=ra[i]]
                            co['first_different_activation_row_zero_based']=idx[0] if idx else None
                item['comparisons'][name]=co
            item['causal_verdict_changed']=False
            item['scientific_classification_preserved']='unresolved'
            all_cases.append(item)
    summaries=[]
    for framework in dict.fromkeys(x['framework'] for x in all_cases):
        cases=[x for x in all_cases if x['framework']==framework]
        complete=[x for x in cases if x['all_four_raw_traces_present']]
        s={'framework':framework,'selected_cases':len(cases),'fully_raw_covered_cases':len(complete),
           'trace_files_present':sum(r['trace_present'] for c in cases for r in c['roles'].values()),
           'sidecars_present':sum(r['sidecar_present'] for c in cases for r in c['roles'].values()),
           'source_faulty_csv_actions_unequal':sum(not c['comparisons']['source_vs_faulty']['csv_action_hash_equal'] for c in cases),
           'clean_repeat_csv_actions_equal':sum(c['comparisons']['clean_vs_clean_replay']['csv_action_hash_equal'] for c in cases),
           'source_faulty_raw_actions_unequal':sum(not c['comparisons']['source_vs_faulty']['arrays']['actions']['equal'] for c in complete),
           'clean_repeat_all_arrays_exactly_equal':sum(c['comparisons']['clean_vs_clean_replay']['all_arrays_exactly_equal'] for c in complete),
           'source_faulty_setup_actions_equal':sum(c['comparisons']['source_vs_faulty']['executed_setup_actions_equal'] for c in complete),
           'source_faulty_environment_fingerprints_through_handover_equal':sum(c['comparisons']['source_vs_faulty']['environment_fingerprints_through_handover_equal'] for c in complete),
           'source_faulty_observations_through_handover_equal':sum(c['comparisons']['source_vs_faulty']['observations_through_handover_equal'] for c in complete),
           'initial_source_faulty_probabilities_differ':sum(c['comparisons']['source_vs_faulty']['initial_probability_max_absolute_difference']>0 for c in complete),
           'initial_source_faulty_latents_equal':sum(c['comparisons']['source_vs_faulty']['initial_latent_projection_equal'] for c in complete),
           'initial_source_faulty_carry_fingerprints_equal':sum(c['comparisons']['source_vs_faulty']['initial_carry_fingerprint_equal'] for c in complete),
           'all_sidecar_cases_equal':sum(c.get('all_four_sidecar_cases_equal',False) for c in complete),
           'all_sidecar_environments_equal':sum(c.get('all_four_sidecar_environments_equal',False) for c in complete),
           'all_sidecar_result_identities_equal':sum(c.get('all_four_sidecar_result_identities_equal',False) for c in complete)}
        for key in ('first_different_executed_action_physical_ordinal','first_different_executed_action_policy_ordinal','initial_probability_max_absolute_difference'):
            vals=[c['comparisons']['source_vs_faulty'][key] for c in complete if c['comparisons']['source_vs_faulty'][key] is not None]
            s[key+'_min']=min(vals) if vals else None;s[key+'_max']=max(vals) if vals else None
        summaries.append(s)
    final={'schema':'crafter_saved_raw_trace_audit_v1','source_parts':provenance,
           'numpy_version':np.__version__,'np_load_allow_pickle':False,
           'physical_experiment_executions':0,'source_files_modified':False,
           'causal_verdicts_modified':False,'panels':summaries,
           'observed_replay_failure':'Recorded original-search and fresh-faulty action sequences differ; this is a content mismatch, not missing hashes.',
           'root_cause':'Not identified. Numerical divergence is observable but runtime, backend, precision, RNG, cached compiled functions and other implementation causes cannot be isolated by these saved arrays.',
           'index_conventions':{'array_index':'zero based','physical_action_ordinal':'one based','policy_action_ordinal':'one based after the declared setup prefix','state_array':'index 0 is reset; index k follows k executed actions'},
           'limits':['Only explicitly selected staged files or supplied ZIP parts are inspected; absence here does not establish absence elsewhere on Drive.','State fingerprints are recorded hashes, not restorable simulator snapshots.','Exact clean-repeat arrays refer to saved replay executions, not a newly executed replay.','All 42 original classifications remain unresolved; no native accuracy denominator is constructed.'],
           'missing_traces':missing,'cases':all_cases}
    (args.out/'raw_trace_audit.json').write_text(json.dumps(final,indent=2,ensure_ascii=False)+'\n')
    for name,records in [('trace_file_coverage.csv',trace_rows),('panel_summary.csv',summaries),('missing_trace_selection.csv',missing)]:
        if records:
            with (args.out/name).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        elif name=='missing_trace_selection.csv':
            with (args.out/name).open('w',newline='',encoding='utf-8') as f:
                csv.writer(f).writerow(['framework','source_episode_id','role','trace_path','sidecar_path'])
    flattened=[]
    for c in all_cases:
        r={k:c[k] for k in ('framework','tester_rep','source_episode_id','source_physical_execution_index','all_four_raw_traces_present')}
        r['manifest_classification']=c['manifest_classification']
        sf=c['comparisons']['source_vs_faulty'];cr=c['comparisons']['clean_vs_clean_replay']
        r['source_faulty_csv_action_hash_equal']=sf['csv_action_hash_equal']
        r['clean_repeat_csv_action_hash_equal']=cr['csv_action_hash_equal']
        for k in ('first_different_executed_action_physical_ordinal','first_different_executed_action_policy_ordinal','initial_probability_max_absolute_difference','initial_latent_projection_equal','initial_carry_fingerprint_equal','executed_setup_actions_equal','environment_fingerprints_through_handover_equal','observations_through_handover_equal'):
            r[k]=sf.get(k)
        r['clean_repeat_all_arrays_exactly_equal']=cr.get('all_arrays_exactly_equal')
        for k in ('actions','proposed_actions','state_fingerprints','carry_fingerprints','latent_projection','action_probabilities','observations'):
            r['source_faulty_first_different_'+k+'_zero_based']=sf.get('arrays',{}).get(k,{}).get('first_different_common_index_zero_based')
        flattened.append(r)
    with (args.out/'case_comparisons.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(flattened[0]));w.writeheader();w.writerows(flattened)
    print(json.dumps({'panels':summaries,'missing_trace_count':len(missing),'out':str(args.out)},indent=2))
    for z in archives:z.close()


if __name__=='__main__':
    main()
