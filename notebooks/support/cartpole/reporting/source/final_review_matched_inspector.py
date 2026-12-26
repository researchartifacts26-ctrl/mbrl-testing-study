"""Read-only, targeted final RQ7 provenance and input-identity inspection.

Reads the completed review export; does not import evaluated campaign code or
rerun any experiment. Outputs new diagnostic ledgers only.
"""
from pathlib import Path
import collections
import csv
import gzip
import hashlib
import io
import json
import zipfile

BASE = Path('/workspace/scratch/414b9a900bd8')
ROOT = BASE / 'cartpole_paper/evidence'
OUT = BASE / 'cartpole_paper/final_review_matched'
COMMON = {'QD-Testing', 'MDPFuzz', 'GMBT', 'CureFuzz'}
DROP = {'request_id', 'role', 'seed', 'pair_id', 'parent_index', 'source_request_id'}

def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def digest(x):
    return hashlib.sha256(canon(x)).hexdigest()

def eligible(r):
    p = r.get('physical_failure')
    st = r.get('trace', {}).get('state_summary', {})
    return (r.get('charged_physical_executions') == 1 and
            r.get('common_endpoint_eligible') is True and
            r.get('_reporting_reduction', {}).get('common_endpoint_reaudit_eligible') is True and
            type(p) is bool and r.get('independent_truth', {}).get('failure') is p and
            st.get('physical_failure') is p and
            st.get('status') == 'verified_from_stored_physical_states' and
            st.get('invalid_state_count') == 0 and r.get('process_error') is None and
            r.get('invalid_action') is not True and (p or r.get('success') is True))

def main():
    OUT.mkdir(exist_ok=True)
    export = json.loads((ROOT / 'EXPORT_SUMMARY.json').read_text())
    tasks = {t['relative_store']: t for t in json.loads((ROOT / 'metadata/TASKS.json').read_text())}
    counts = collections.Counter()
    refs_by_fw = collections.Counter()
    refs_by_condition = collections.Counter()
    unique_ids = set()
    common_ids = set()
    annotated_stores = set()
    common_annotated_stores = set()
    missing_known_fields = collections.Counter()
    common_runs = {}
    request_keys = collections.Counter()
    nonempty_common_params = collections.Counter()
    reference_fields = ['framework', 'controller', 'condition', 'tester_rep',
        'source_store', 'frozen_commit_file', 'frozen_commit_sha256',
        'review_unit_file', 'source_record_ordinal', 'source_record_canonical_sha256',
        'faulty_episode_id', 'input_id', 'clean_artifact_id',
        'clean_manifest_relative_path', 'clean_evidence_relative_path',
        'clean_episode_id', 'annotation_status', 'in_common_framework_eligible_cohort']
    with gzip.open(OUT / 'missing_counterfactual_reference_index.csv.gz', 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=reference_fields)
        w.writeheader()
        for idx, unit in enumerate(export['successful_units']):
            task = tasks[unit['relative_store']]
            if task['role'] != 'tester_job':
                continue
            with zipfile.ZipFile(ROOT / 'review_units' / unit['review_file']) as z:
                meta = json.loads(gzip.decompress(z.read('review_metadata.json.gz')))
                ident = meta['identity']
                head = meta['frozen_head']
                key = tuple(ident[k] for k in ('framework', 'controller', 'condition', 'tester_rep'))
                compact_inputs = []
                with gzip.GzipFile(fileobj=z.open('review_records.jsonl.gz')) as stream:
                    for raw in stream:
                        row = json.loads(raw)
                        counts['tester_rows_visited'] += 1
                        is_common = ident['framework'] in COMMON and eligible(row)
                        if is_common:
                            req = row['request']
                            snap = row['initial_snapshot']
                            origin = int(req.get('elapsed_steps', 0))
                            intervention = {k:v for k,v in req.items() if k not in DROP}
                            reid = digest({'physical_start':snap['physical_state'],
                                'elapsed_steps':origin,'request_intervention':intervention,
                                'environment_parameters':{}})
                            counts['common_inputs_reconstructed'] += 1
                            counts['common_input_id_mismatches'] += reid != row['input_id']
                            counts['common_initial_request_start_mismatches'] += req.get('start') != snap['physical_state']
                            counts['common_elapsed_mismatches'] += origin != snap['elapsed_steps']
                            request_keys.update(req.keys())
                            for k,v in req.items():
                                if k not in DROP | {'start', 'elapsed_steps', 'kind'} and v:
                                    nonempty_common_params[k] += 1
                            compact_inputs.append({'input_id':row['input_id'],
                                'physical_only':canon(snap['physical_state']).decode(),
                                'state_elapsed':canon([snap['physical_state'],origin]).decode(),
                                'seed':req.get('matched_agent_seed',req.get('seed'))})
                        a = row.get('counterfactual_confirmation')
                        if not isinstance(a, dict):
                            continue
                        counts['annotations'] += 1
                        counts['status:' + str(a.get('status'))] += 1
                        aid = a.get('clean_artifact_id')
                        if not aid:
                            counts['annotations_without_clean_artifact_id'] += 1
                            continue
                        counts['referenced_cases'] += 1
                        unique_ids.add(aid)
                        annotated_stores.add(unit['relative_store'])
                        refs_by_fw[ident['framework']] += 1
                        refs_by_condition[ident['condition']] += 1
                        counts['pointer_shape_mismatches'] += (
                            a.get('manifest_path') != f'assets/counterfactual_controls/{aid}.json' or
                            a.get('evidence_path') != f'assets/counterfactual_controls/{aid}.json.gz')
                        if is_common:
                            common_ids.add(aid)
                            common_annotated_stores.add(unit['relative_store'])
                            counts['common_referenced_cases'] += 1
                        reduction = row.get('_reporting_reduction', {})
                        item = {k:ident[k] for k in ('framework','controller','condition','tester_rep')}
                        item.update(source_store=unit['relative_store'],
                            frozen_commit_file=head.get('commit_file'), frozen_commit_sha256=head.get('sha256'),
                            review_unit_file=unit['review_file'],
                            source_record_ordinal=reduction.get('source_record_ordinal'),
                            source_record_canonical_sha256=reduction.get('source_record_canonical_sha256'),
                            faulty_episode_id=row.get('episode_id'),input_id=row.get('input_id'),
                            clean_artifact_id=aid,clean_manifest_relative_path=a.get('manifest_path'),
                            clean_evidence_relative_path=a.get('evidence_path'),
                            clean_episode_id=a.get('clean_episode_id'),annotation_status=a.get('status'),
                            in_common_framework_eligible_cohort=is_common)
                        for k,v in item.items():
                            if v is None:
                                missing_known_fields[k] += 1
                        w.writerow(item)
                if ident['framework'] in COMMON:
                    common_runs[key] = compact_inputs
            if idx % 100 == 0:
                print('visited unit', idx, 'of', len(export['successful_units']), flush=True)
    overlap = []
    for (fw,ctrl,cond,rep), rows in sorted(common_runs.items()):
        if cond == 'clean': continue
        clean = common_runs[(fw,ctrl,'clean',rep)]
        n = min(len(clean),len(rows),500)
        d = dict(framework=fw,controller=ctrl,condition=cond,tester_rep=rep,
            eligible_prefix=n,clean_full_count=len(clean),other_full_count=len(rows))
        for scope,left,right in [('prefix',clean[:n],rows[:n]),('full',clean,rows)]:
            for kind in ('input_id','physical_only','state_elapsed','seed'):
                cs={r[kind] for r in left}; fs={r[kind] for r in right}
                d[f'{scope}_{kind}_clean_distinct']=len(cs)
                d[f'{scope}_{kind}_other_distinct']=len(fs)
                d[f'{scope}_{kind}_shared']=len(cs & fs)
        overlap.append(d)
    with (OUT/'independent_physical_input_overlap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(overlap[0]));w.writeheader();w.writerows(overlap)
    local_control_paths = []
    for p in (ROOT/'metadata').rglob('*'):
        if p.is_file() and 'counterfactual_controls' in p.parts:
            local_control_paths.append(str(p.relative_to(ROOT)))
    zip_checks=[]
    for p in BASE.rglob('*.zip'):
        if any(k in p.parts for k in ('review_units','units','.venv')):
            continue
        with zipfile.ZipFile(p) as z:
            hits=[n for n in z.namelist() if 'counterfactual_controls/' in n]
            zip_checks.append({'path':str(p.relative_to(BASE)),'members':len(z.infolist()),
                'direct_counterfactual_control_members':hits[:5],'counterfactual_member_count':len(hits)})
    result={
        'source_root':next(iter(tasks.values()))['source_root'],
        'counts':dict(counts),'unique_clean_artifact_ids':len(unique_ids),
        'annotated_source_stores':len(annotated_stores),
        'unique_common_clean_artifact_ids':len(common_ids),
        'common_annotated_source_stores':len(common_annotated_stores),
        'references_by_framework':dict(refs_by_fw),'references_by_condition':dict(refs_by_condition),
        'missing_reference_fields':dict(missing_known_fields),
        'common_request_keys':dict(request_keys),'nonstandard_common_request_fields':dict(nonempty_common_params),
        'comparisons':len(overlap),
        'prefix_recorded_input_id_nonzero_overlap_comparisons':sum(r['prefix_input_id_shared']>0 for r in overlap),
        'prefix_physical_only_nonzero_overlap_comparisons':sum(r['prefix_physical_only_shared']>0 for r in overlap),
        'full_physical_only_nonzero_overlap_comparisons':sum(r['full_physical_only_shared']>0 for r in overlap),
        'local_metadata_counterfactual_control_files':local_control_paths,
        'local_zip_index_checks':zip_checks,
        'drive_accessed':False,
    }
    (OUT/'targeted_rq7_final_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
