"""Independent matched confirmation of generated behavioural failures.

Confirmation outcomes never enter a tester's fitting or search feedback. A
matching immutable clean execution can serve multiple consumers; it is not
charged again as a fresh execution.
"""
from __future__ import annotations
import gzip,json
from pathlib import Path
from .util import atomic_bytes,canonical,digest,read_json,sha256,write_json
from .environment import run_episode
from .subject import FAULTS

def confirm_generated_failure(config,subject,row,heartbeat=None):
    fault=row['condition']
    if fault in {'clean','sham'} or not row.get('physical_failure'):
        return {'status':'not_required','reason':'not_a_reported_fault_condition_physical_failure','new_physical_executions':0}
    req={k:v for k,v in row['request'].items() if k not in {'request_id','role','dataset_split_id','parent_index','source_request_id'}}
    identity={'subject_id':subject.subject_id,'controller_id':row['controller_id'],'clean_request':req,'oracle':row['oracle_id'],'source_code_id':row.get('source_code_id')}
    key=digest(identity);root=config.root/'assets'/'counterfactual_controls';manifest=root/(key+'.json');evidence=root/(key+'.json.gz');reused=False
    if manifest.exists():
        meta=read_json(manifest)
        if meta['identity']!=identity or not evidence.exists() or sha256(evidence)!=meta['sha256']:raise ValueError('Counterfactual evidence identity/hash conflict; existing evidence preserved')
        clean=json.loads(gzip.decompress(evidence.read_bytes()));reused=True
    else:
        request={**req,'request_id':key,'role':'independent_confirmation','dataset_split_id':'generated_failure_confirmation'}
        if heartbeat:heartbeat.update(phase='independent_generated_failure_confirmation')
        clean=run_episode(subject,request,row['controller'],'clean',heartbeat)
        atomic_bytes(evidence,gzip.compress(canonical(clean),mtime=0))
        write_json(manifest,{'artifact_id':key,'identity':identity,'sha256':sha256(evidence),'bytes':evidence.stat().st_size,'physical_executions':1,'cost':clean['cost'],'producer_framework':row.get('framework'),'producer_job_id':row.get('job_id')})
        if heartbeat:heartbeat.update(advance=True,completed_episodes=int(heartbeat.data['completed_episodes'])+1)
    truth_agrees=clean.get('oracle_agrees_with_independent_truth') and row.get('oracle_agrees_with_independent_truth')
    changed=any(v.get('changed') for v in row['activation']['internal_changes'].values())
    induced=bool(truth_agrees and not clean['physical_failure'] and clean['success'] and row['physical_failure'])
    inherited=bool(truth_agrees and clean['physical_failure'] and row['physical_failure'])
    status='verified_induced_failure' if induced and changed else 'inherited_failure' if inherited else 'unresolved'
    return {'status':status,'claim':'component_condition_induced_physical_failure_at_this_generated_input','claim_unit':'matched_generated_case','independent_truth':induced if truth_agrees and (clean['success'] or clean['physical_failure']) else None,'induced_failure':induced,'inherited_failure':inherited,'internal_changed':changed,'downstream_action_changed':clean['trace']['actions']!=row['trace']['actions'],'clean_physical_failure':clean['physical_failure'],'clean_survival_success':clean['success'],'fault_physical_failure':row['physical_failure'],'fault_instance_id':row['fault_instance_id'],'fault_type':FAULTS[fault]['component'],'mbrl_specific':FAULTS[fault]['mbrl_specific'],'clean_episode_id':clean['episode_id'],'clean_artifact_id':key,'evidence_path':str(evidence.relative_to(config.root)),'manifest_path':str(manifest.relative_to(config.root)),'shared_control_reused':reused,'new_physical_executions':0 if reused else 1,'validation_execution_seconds_new':0.0 if reused else clean['cost']['execution_wall_seconds'],'matched_initial_state':clean['initial_snapshot']==row['initial_snapshot'],'controller_randomness_scope':'same private initial seed; divergent trees can consume different random draws','validation_excluded_from_search_feedback':True}

