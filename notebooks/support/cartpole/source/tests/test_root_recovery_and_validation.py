"""Development fixtures, never evidence from the user's historical checkpoint."""
import copy,gzip,json,time
from pathlib import Path
import pytest
from cartpole_revision.config import Config
from cartpole_revision.subject import Subject
from cartpole_revision.environment import run_episode
from cartpole_revision.validation import confirm_generated_failure
from cartpole_revision.storage import CommitStore,ConflictError,recover_previous_commit
from cartpole_revision.exports import export_worker,merge_worker_exports
from cartpole_revision.analysis import review
from cartpole_revision.util import read_json,write_json
from test_structural_integration import fixture_network

def test_generated_failure_confirmation_uses_real_clean_control_and_cache(tmp_path):
    model,arch=fixture_network();subject=Subject(model,arch,'development_fixture',Config().planning_profile,'cpu')
    cfg=Config(project_root=str(tmp_path),study_id='fixture',conditions=('representation_permute',),controllers=('historical_head',))
    request={'start':[.01,-.01,.015,-.02],'seed':9,'role':'fixture_search'}
    row=run_episode(subject,request,'historical_head','representation_permute')
    assert row['physical_failure']
    row.update(source_code_id='fixture_code',framework='QD-Testing',job_id='fixture',tester_rep=1)
    confirmation=confirm_generated_failure(cfg,subject,row)
    assert confirmation['status']=='verified_induced_failure'
    assert confirmation['new_physical_executions']==1
    again=confirm_generated_failure(cfg,subject,row)
    assert again['clean_artifact_id']==confirmation['clean_artifact_id']
    assert again['new_physical_executions']==0 and again['shared_control_reused']
    row['counterfactual_confirmation']=confirmation
    identity={'framework':'QD-Testing','controller':'historical_head','condition':'representation_permute','tester_rep':1,'comparison_group':'fixture','subject_id':subject.subject_id}
    store=CommitStore(cfg.root/'jobs/fixture',identity)
    store.commit([row],{'completed':True,'native_summary':{'status':'complete'},'engine':{},'native_results':[]},status='complete')
    out=review(cfg.root,1,cfg.root/'reviews/check',False)
    assert out['integrity_issues']==0
    import pandas as pd
    table=pd.read_csv(Path(out['output_dir'])/'fault_discovery.csv')
    assert len(table)>0

def test_explicit_previous_commit_recovery_is_audited_and_nondestructive(tmp_path):
    root=tmp_path/'job';identity={'fixture':True};store=CommitStore(root,identity)
    first=store.commit([{'id':1}],{'counter':1})
    second=store.commit([{'id':2}],{'counter':2})
    corrupt=root/store.head['manifest']['state_path'];corrupt.write_bytes(b'corrupt_state_preserved')
    with pytest.raises(ConflictError):CommitStore(root,identity)
    receipt=recover_previous_commit(root)
    assert receipt['recovered_head']['sha256']==first and receipt['timing_gap']
    assert corrupt.read_bytes()==b'corrupt_state_preserved'
    assert CommitStore(root,identity).restore()['counter']==1
    assert len(list((root/'recovery').glob('*.json')))==1
    with pytest.raises(ValueError):recover_previous_commit(root)

def test_disjoint_exports_merge_hashes_and_reject_conflicts(tmp_path):
    archives=[];identity={'scientific_id':'fixture','source_code_id':'fixture','worker_count':2}
    for i in [0,1]:
        root=tmp_path/f'w{i}';write_json(root/'campaign_identity.json',identity);write_json(root/'workload_plan.json',{'jobs':[]})
        store=CommitStore(root/'jobs'/f'job{i}',{'worker':i});store.commit([{'id':i}],{'complete':True})
        path=tmp_path/f'worker{i}.zip';export_worker(root,path);archives.append(path)
    result=merge_worker_exports(archives,tmp_path/'merged')
    assert result['conflicts']==0 and len(list((tmp_path/'merged/jobs').glob('*/HEAD.json')))==2
    # Re-exporting the exact same immutable bytes is deduplicated, not double-counted.
    merge_worker_exports([archives[0],archives[0]],tmp_path/'deduplicated')
    assert len(list((tmp_path/'deduplicated/jobs').glob('*/HEAD.json')))==1

def test_malformed_head_recovery_preserves_exact_rejected_pointer(tmp_path):
    root=tmp_path/'job';identity={'fixture':True};store=CommitStore(root,identity)
    first=store.commit([{'id':1}],{'counter':1})
    store.commit([{'id':2}],{'counter':2})
    malformed=b'{"commit_file": "cut-off'
    (root/'HEAD.json').write_bytes(malformed)
    receipt=recover_previous_commit(root)
    assert receipt['rejected_head'] is None
    assert (root/receipt['rejected_head_bytes_path']).read_bytes()==malformed
    assert receipt['recovered_head']['sha256']==first
    assert CommitStore(root,identity).restore()['counter']==1

def test_indago_genuine_one_class_history_is_inconclusive_and_content_identified(tmp_path):
    from cartpole_revision.campaign import method_settings,make_engine
    history=tmp_path/'history.json'
    cfg=Config(project_root=str(tmp_path),framework_settings={'Indago':{'training_history_path':str(history)}})
    rows=[{'start':[i/10000.,0.,0.,0.],'failure':False,'training_episode':i,'training_instance_id':'development_fixture','source_checkpoint':'fixture_lineage'} for i in range(40)]
    payload={'metadata':{'final_subject_checkpoint_sha256':cfg.expected_checkpoint_sha256,'compatible_deployment_controllers':['historical_head']},'episodes':rows}
    write_json(history,payload)
    identity=cfg.scientific_id
    settings=method_settings(cfg,'Indago','historical_head')
    engine=make_engine('Indago',settings,1)
    assert engine.status=='inconclusive' and engine.done
    assert 'one class' in engine.blocking_reasons[0]
    payload['episodes'][0]['failure']=True;write_json(history,payload)
    assert cfg.scientific_id!=identity

def test_first_review_session_pause_keeps_first_repetition_scope(tmp_path):
    from test_structural_campaign import fixture_config
    from cartpole_revision.campaign import run
    cfg=fixture_config(tmp_path,mode='validate_first',frameworks=('QD-Testing',),controllers=('historical_head',),conditions=('clean',),repetitions=(1,),budget=4,prefix=2,stages=('testing',),max_session_hours=0.)
    result=run(cfg)
    assert result['status']=='first_review_partial_session_limit'
    assert result['recommended_next_mode']=='validate_first'
    assert result['review']['unique_physical_executions']==0
    assert not list(cfg.root.glob('jobs/*/HEAD.json'))

