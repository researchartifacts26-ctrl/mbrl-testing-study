"""Projection arithmetic and persistence, without running an experiment."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'package'))
from cartpole_revision import profiling
from cartpole_revision.native_learning import LearningSpec
from cartpole_revision.util import write_json


def projection_fixture():
    identity=LearningSpec(checkpoint_sha256='source',controller_id='mcts',source_hash='code',seed=1,
                          episodes=10,updates_per_episode=2,batch_size=32).identity
    original={'training_id':'original','identity':identity,'effective_episodes':10,'max_updates':20,
              'work_kind':'bounded_continuation'}
    cached={**original,'training_id':'cached'}
    prefix={**original,'training_id':'prefix','effective_episodes':5,'max_updates':10,
            'work_kind':'exact_saved_prefix_derivation','prefix_source_training_id':'original'}
    jobs=[{'controller':'head','condition':'clean','tester_rep':1,'cap':10},
          {'controller':'mcts','condition':'reward_sign','tester_rep':1,'cap':20},
          {'controller':'mcts','condition':'sham','tester_rep':2,'cap':30}]
    native_rows=[original,cached,prefix,deepcopy(original)]
    plan={'scientific_id':'study','subject_id':'subject','source_code_id':'source_code',
          'first_repetition':1,'validation_physical_executions_upper_bound':6,'jobs':jobs,
          'unique_training_jobs':[{'job':j,'consumers':['RLMutation','μPRL']} for j in native_rows],
          'native_plan':[{'framework':'μPRL','full':{'unique_learning_jobs':native_rows},
                         'validate_first':{'unique_learning_jobs':[original,prefix]}},
                        {'framework':'AlphaTest','full':{'dynamic_job_upper_bound':6},
                         'validate_first':{'dynamic_job_upper_bound':6,'first_validation_new_training_jobs':1}},
                        {'framework':'CUSUM-RL','full':{'auxiliary_episodes':100},
                         'validate_first':{'auxiliary_episodes':100}}]}
    probe={**identity,'batch_size':4}
    profile={'profile_id':'profile','recommended_device':'cpu','recommended_threads':1,
             'episode_measurements':[{'controller':'head','seconds':1.},{'controller':'head','seconds':2.},
                                     {'controller':'mcts','seconds':3.},{'controller':'mcts','seconds':5.}],
             'compressed_episode_measurements':[{'controller':'head','compressed_bytes':100},{'controller':'head','compressed_bytes':200},
                                                {'controller':'mcts','compressed_bytes':300},{'controller':'mcts','compressed_bytes':500}],
             'native_continuation_probe':{'spec':probe,'self_play_measurements':[{'units':1,'seconds':4.},{'units':1,'seconds':6.}],
                                         'optimization_measurements':[{'units':2,'seconds':.4},{'units':2,'seconds':.6}]}}
    return profile,plan


def test_caps_shared_validation_cache_prefix_and_unknown_native_costs():
    measured,plan=projection_fixture()
    result=profiling.project_workload(measured,plan,{'head':2,'mcts':4},['cached'])
    first=result['common_evaluation']['first_repetition']
    whole=result['common_evaluation']['whole_campaign']
    assert first['total_physical_execution_cap']==56  # 30 search + 20 confirmation + 6 shared controls
    assert first['covered_conditional_seconds_if_all_caps_used']==[144.,244.]
    assert whole['total_physical_execution_cap']==86
    assert whole['covered_conditional_seconds_if_all_caps_used']==[234.,394.]
    native=result['native_learning']['whole_campaign']
    assert native['unique_static_jobs']==3  # duplicate consumer is not a new training population
    assert native['verified_completed_jobs']==1
    assert native['exact_prefix_derivations_without_new_learning']==1
    assert native['jobs_requiring_new_or_unfinished_learning']==1
    assert native['remaining_static_episode_cap']==10
    assert native['remaining_static_update_cap']==20
    assert native['measured_component_subtotals']['self_play']['covered_seconds']==[40.,60.]
    assert native['measured_component_subtotals']['optimization']['unmeasured_units']==20
    original=next(j for j in native['static_jobs'] if j['training_id']=='original')
    assert original['components']['optimization']['conditional_seconds_at_cap'] is None
    assert original['components']['optimization']['probe_configuration_mismatches']==['batch_size']
    assert native['additional_dynamic_work'][0]['adaptive_jobs_upper_bound']==6
    assert result['native_learning']['first_native_block']['additional_dynamic_work'][0]['adaptive_jobs_upper_bound']==1
    assert result['total_wall_time_estimate_seconds'] is None
    disk=result['disk_projection']
    assert disk['scopes']['first_repetition']['tester_and_confirmation_episode_payload_cap']==50
    assert disk['scopes']['first_repetition']['covered_conditional_compressed_payload_bytes_at_cap']==[13000,22000]
    assert disk['scopes']['whole_campaign']['covered_conditional_compressed_payload_bytes_at_cap']==[22000,37000]
    assert disk['complete_campaign_storage_bound_bytes'] is None
    assert result['native_measured_rates']['optimization']['unit_extrema_are_batch_averages']
    json.dumps(result,allow_nan=False)
    # A prefix whose original is absent cannot be counted as free learning.
    missing=deepcopy(plan);missing['unique_training_jobs']=[plan['unique_training_jobs'][2]]
    fallback=profiling.project_workload(measured,missing)
    assert fallback['native_learning']['whole_campaign']['jobs_requiring_new_or_unfinished_learning']==1


def test_native_cache_projection_verifies_bytes_without_model_load(tmp_path):
    _,plan=projection_fixture();job=plan['unique_training_jobs'][0]['job'];directory=tmp_path/job['training_id']
    directory.mkdir();raw=b'opaque final weights for integrity-only test'
    (directory/'final_weights.pt').write_bytes(raw)
    write_json(directory/'spec.json',job['identity'])
    write_json(directory/'completed.json',{'complete':True,'training_id':job['training_id'],'final_weights_sha256':hashlib.sha256(raw).hexdigest()})
    assert profiling._completed_native_cache(plan,tmp_path)['verified_training_ids']==['original']
    (directory/'final_weights.pt').write_bytes(b'changed')
    assert profiling._completed_native_cache(plan,tmp_path)['verified_training_ids']==[]


def test_native_probe_records_real_phase_deltas_and_checkpoint_writes(tmp_path,monkeypatch):
    from test_learning_mechanisms import model_fixture,play_fixture
    model=model_fixture()
    adapter=SimpleNamespace(model=model,self_play=play_fixture,progress=lambda **kwargs:None,
                            controller_id='fixture_mcts',source_hash='fixture_source')
    monkeypatch.setattr(profiling,'NativeAdapter',lambda *args:adapter)
    config=SimpleNamespace(base_seed=7,profile_episodes=2,profile_native_updates=2)
    subject=SimpleNamespace(checkpoint_sha='fixture_sha',support_size=5)
    initial_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        result=profiling._measure_native(config,subject,None,tmp_path)
    finally:
        torch.set_num_threads(initial_threads)
    assert result['completed_episodes']==2 and result['completed_updates']==4
    assert sum(s['units'] for s in result['self_play_measurements'])==2
    assert sum(s['units'] for s in result['optimization_measurements'])==4
    for phase in ('self_play','optimization'):
        assert sum(s['seconds'] for s in result[phase+'_measurements'])==pytest.approx(result['exclusive_cost'][phase])
    assert len(result['checkpoint_measurements'])==5
    assert all(s['seconds']>0 for s in result['checkpoint_measurements'])
    assert result['spec']['batch_size']==4


def test_profile_saves_partial_projection_tests_cpu2_and_restores_runtime(tmp_path,monkeypatch):
    from cartpole_revision import campaign
    initial_threads=torch.get_num_threads();torch.set_num_threads(1)
    class Model:
        def to(self,device):self.device=device;return self
    model=Model();model.device='cpu'
    subject=SimpleNamespace(device='cpu',model=model,subject_id='subject',
        instrument=lambda condition:nullcontext(model),
        act=lambda obs,controller,rng,model:(0,{'logits':[1.,0.],'q_values':[2.,1.]}))
    config=SimpleNamespace(root=tmp_path,base_seed=7,profile_episodes=1,profile_inferences=1,
        profile_native_updates=0,controllers=('head',),conditions=('clean',),validation_episodes=1,
        bounds=((-0.05,)*4,(0.05,)*4),scientific_id='study')
    plan={'scientific_id':'study','subject_id':'subject','first_repetition':1,'jobs':[],
          'unique_training_jobs':[],'native_plan':[],'validation_physical_executions_upper_bound':1}
    monkeypatch.setattr(profiling.os,'cpu_count',lambda:2)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(profiling,'hardware',lambda:{'fixture':True})
    monkeypatch.setattr(profiling,'run_episode',lambda s,r,c,f,h:{'controller':c,'steps':2,'cost':{'execution_wall_seconds':.02}})
    monkeypatch.setattr(campaign,'make_engine',lambda *a,**kw:SimpleNamespace(done=True))
    try:
        result=profiling.profile(config,subject,{'cold_import_seconds':.1},SimpleNamespace(update=lambda **kwargs:None),plan)
        assert {r['threads'] for r in result['device_measurements']}=={1,2}
        assert subject.device==model.device=='cpu'
        assert torch.get_num_threads()==1
        assert Path(result['workload_projection']).is_file()
        assert Path(result['workload_plan']).is_file()
        assert Path(result['development_episode_evidence']).is_file()
        assert result['compressed_trace_bytes_per_observed_episode']>0
        assert 'Cumulative process high-water' in result['memory_measurements']['process_peak_scope']
        assert (tmp_path/'latest_workload_projection.json').is_file()
        saved=json.loads(Path(result['workload_projection']).read_text())
        assert saved['total_wall_time_estimate_seconds'] is None
        assert len(saved['measured_persistence']['actual_profile_artifact_writes'])==2
        assert saved['common_evaluation']['whole_campaign']['covered_conditional_seconds_if_all_caps_used']==[.02,.02]
        def failed(*args,**kwargs):
            subject.device='changed';model.device='changed';torch.set_num_threads(2)
            raise RuntimeError('failed profile probe')
        monkeypatch.setattr(profiling,'_run_profile',failed)
        with pytest.raises(RuntimeError,match='failed profile probe'):
            profiling.profile(config,subject,{},None,plan)
        assert subject.device==model.device=='cpu'
        assert torch.get_num_threads()==1
    finally:
        torch.set_num_threads(initial_threads)
