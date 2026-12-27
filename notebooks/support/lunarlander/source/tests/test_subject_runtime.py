"""Development fixtures only: never evidence that the user's weights were run."""
from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np

from lunar_revision.provenance import (ProvenanceError, inspect_serialization, recover_manifest,
    select_checkpoint, sha256_file, stage_checkpoint)
from lunar_revision.environment import terminal_outcome, validate_case


class ProvenanceTests(unittest.TestCase):
    def test_no_filename_ranking(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p/'step_1.checkpoint').write_bytes(b'one')
            (p/'step_99999.checkpoint').write_bytes(b'two')
            with self.assertRaises(ProvenanceError):
                select_checkpoint(p)
            self.assertEqual(select_checkpoint(p,'step_1.checkpoint').name,'step_1.checkpoint')

    def test_native_zip_not_unpacked_as_outer(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'model.checkpoint.zip'
            torch.save({'weights': {'x': torch.ones(2)}},p)
            self.assertEqual(inspect_serialization(p)['format'],'torch_zip')
            dest, first = stage_checkpoint(p,Path(td)/'stage')
            second_dest, second = stage_checkpoint(p,Path(td)/'stage')
            self.assertTrue(second['reused'])
            self.assertEqual(dest,second_dest)
            with ZipFile(Path(td)/'outer.zip','w') as z:
                z.write(p,'saved/model.checkpoint')
            _, receipt = stage_checkpoint(Path(td)/'outer.zip',Path(td)/'outerstage')
            self.assertEqual(receipt['staged_sha256'],sha256_file(p))

    def test_historical_metadata_not_invented(self):
        with tempfile.TemporaryDirectory() as td:
            _, blockers = recover_manifest(td,{})
            self.assertGreaterEqual(len(blockers),5)
            _, candidate = recover_manifest(td,{'subject_identity_mode':'reconstructed_declared',
                                                'reconstruction_rationale':'test fixture only'})
            self.assertEqual(candidate,[])

    def test_empty_notebook_defaults_do_not_erase_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            sidecar={'subject_identity_mode':'reconstructed_declared','reconstruction_rationale':'test',
                     'effective_config':{'num_simulations':50},'environment_manifest':{'raw_class':'Expected'}}
            Path(td,'subject_provenance.json').write_text(json.dumps(sidecar))
            effective,_=recover_manifest(td,{'effective_config':{},'environment_manifest':{}})
            self.assertEqual(effective['effective_config'],sidecar['effective_config'])
            self.assertEqual(effective['environment_manifest'],sidecar['environment_manifest'])

    def test_observation_vector_not_state(self):
        with self.assertRaises(ValueError):
            validate_case({'seed':1,'parameters':{'state':[0]*8}})


class OracleTests(unittest.TestCase):
    def test_timeout_is_not_physical_failure(self):
        physical={'game_over':False,'lander':{'awake':True,'position':[10,5]},'legs':[],
                  'helipad':[8,12,3]}
        result=terminal_outcome(20,60,1000,False,True,np.zeros(8),physical,'physical_terminal')
        self.assertFalse(result['failure'])
        self.assertTrue(result['historical_return50_failure'])
        self.assertIn('timeout',result['labels'])

    def test_contact_success_and_crash_distinct(self):
        physical={'game_over':False,'lander':{'awake':False,'position':[10,3]},
                  'legs':[{'ground_contact':True},{'ground_contact':True}],'helipad':[8,12,3]}
        landed=terminal_outcome(70,210,100,True,False,np.zeros(8),physical,'physical_terminal')
        self.assertTrue(landed['landing_success'])
        self.assertFalse(landed['failure'])
        physical['game_over']=True
        crash=terminal_outcome(70,210,100,True,False,np.zeros(8),physical,'physical_terminal')
        self.assertTrue(crash['failure'])
        self.assertFalse(crash['historical_return50_failure'])

    def test_property_or_process_not_episode_failure(self):
        r=terminal_outcome(0,0,3,False,True,np.zeros(8),{},property_window=True)
        self.assertIsNone(r['failure']); self.assertFalse(r['oracle_eligible'])
        r=terminal_outcome(0,0,0,False,False,np.zeros(8),{},process_error={'type':'RuntimeError'})
        self.assertIsNone(r['failure']); self.assertFalse(r['oracle_eligible'])


HAVE_PHYSICS = importlib.util.find_spec('gym') is not None and importlib.util.find_spec('Box2D') is not None


@unittest.skipUnless(HAVE_PHYSICS, 'Gym/Box2D development fixture dependencies are absent')
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from lunar_revision.subject import load_upstream,recover_subject
        cls.tmp=tempfile.TemporaryDirectory()
        root=Path(cls.tmp.name)
        agents=root/'agents'/'muzero'/'lunalander'; agents.mkdir(parents=True)
        vendor=Path(__file__).resolve().parents[1]/'vendor/muzero_general_0825bd'
        models,game,scope,identity=load_upstream(vendor)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            network=models.MuZeroNetwork(game.MuZeroConfig())
        torch.save({'weights':network.state_dict(),'training_step':0,'fixture_only':True},agents/'model.checkpoint.zip')
        cls.subject=recover_subject(root/'agents',root/'local',{
            'subject_identity_mode':'reconstructed_declared','reconstruction_rationale':'RANDOM development fixture, never production',
            'source_root':str(vendor),'primary_oracle':'physical_terminal'},device='cpu',purpose='preflight')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _case(self):
        return {'seed':991,'parameters':{'initial_force_x':300.,'initial_force_y':-100.},
                'intervention':{'native_window_steps':3}}

    def test_clean_sham_seed_and_episode_boundary_equivalence(self):
        clean=self.subject.run_episode(self._case(),'clean',policy_seed=65)
        sham=self.subject.run_episode(self._case(),'sham',policy_seed=65)
        resumed=self.subject.run_episode(self._case(),'clean',policy_seed=65)
        self.assertIsNone(clean['process_error'])
        self.assertEqual(clean['trace'],sham['trace'])
        self.assertEqual(clean['trace'],resumed['trace'])
        self.assertEqual(clean['reset_evidence'],resumed['reset_evidence'])
        self.assertFalse(clean['oracle_eligible'])
        self.assertEqual(clean['component_evidence']['model_queries'],3*51)
        self.assertEqual(sham['component_evidence']['changed_queries'],0)
        self.assertEqual(clean['reset_evidence']['initial_force'][0]['applied'],300.)
        self.assertTrue(all(sum(v)==50 for v in clean['policy_features']['visit_counts']))
        self.assertTrue(all(a['max_effective_backup_residual']<1e-8 for a in clean['policy_features']['backup_audit']))

    def test_all_active_component_paths(self):
        for condition in ['reward_sign','value_sign','dynamics_latent_scale','dynamics_action_alias','planner_discount_zero']:
            result=self.subject.run_episode(self._case(),condition,policy_seed=65)
            self.assertIsNone(result['process_error'],result['process_error'])
            self.assertGreater(result['component_evidence']['component_reads'],0)
            self.assertGreater(result['component_evidence']['changed_queries'],0)
        wrong=self.subject.run_episode(self._case(),'reward_sign',policy_seed=65,
                    controller={'condition_override':'clean','controller_id':'historical_clean'})
        self.assertEqual(wrong['condition'],'clean')

    def test_prefix_actions_and_auxiliary_random_behavior(self):
        case=self._case(); case['intervention']['action_prefix']=[2,3]
        result=self.subject.run_episode(case,policy_seed=51)
        self.assertEqual(result['trace']['actions'][:2],[2,3])
        self.assertEqual(result['trace']['action_actor'][:2],['tester_action_prefix']*2)
        self.assertEqual(result['component_evidence']['model_queries'],51)
        case=self._case(); case['intervention']['behavior_epsilon']=1.
        result=self.subject.run_episode(case,policy_seed=51)
        self.assertEqual(result['component_evidence']['model_queries'],0)
        self.assertEqual(result['trace']['action_actor'],['auxiliary_uniform_behavior']*3)

    def test_native_clone_reward_and_observation_transform(self):
        clone=self.subject.clone_network()
        result=self.subject.run_episode(self._case(),policy_seed=77,network=clone,training=True,
            temperature=.35,add_exploration_noise=True,
            reward_transform=lambda s,a,sp,r:-r/3,
            observation_transform=lambda s,t:s)
        self.assertIsNone(result['process_error'],result['process_error'])
        np.testing.assert_allclose(result['trace']['rewards'],-np.array(result['trace']['base_rewards']))
        self.assertEqual(len(result['trace']['observations']),4)
        self.assertTrue(all(len(v)==4 for v in result['trace']['visit_distributions']))

    def test_original_search_decisions_unchanged_by_audit(self):
        from lunar_revision.subject import FaultView,_NumpyFacade
        from lunar_revision.environment import GameEpisode
        s=self.subject; env=GameEpisode(s.game_module,self._case())
        try: obs=env.reset()
        finally: env.close()
        actual,detail=s.act(obs,policy_seed=32,return_details=True)
        s.search_scope['numpy']=_NumpyFacade(np.random.RandomState(32))
        import torch
        with torch.inference_mode():
            root,_=s.search_scope['MCTS'](s.config).run(s.network,obs,list(s.config.action_space),0,False)
            expected=s.search_scope['select_action'](root,0.)
        self.assertEqual(actual,expected)
        self.assertEqual(detail['visit_counts'],[c.visit_count for c in root.children.values()])

    def test_environment_preflight_and_device_probe(self):
        manifest=self.subject.subject_manifest
        self.assertEqual(manifest['actual_environment_validation'],'verified_reset_and_one_step')
        self.assertFalse(manifest['historical_verified'])
        self.assertAlmostEqual(manifest['identity']['environment']['reward_scale'],1/3)
        prof=self.subject.profile_devices(max_actions=2,devices=['cpu'])
        self.assertFalse(prof['production_repetition'])
        self.assertEqual(prof['results'][0]['model_queries'],102)

    def test_component_preflight_six_original_mcts_one_step_windows(self):
        import torch
        subject=self.subject
        before={k:v.clone() for k,v in subject.network.state_dict().items()}
        scope_before=subject.search_scope['numpy']
        details_before=subject.last_action_details
        report=subject.verify_components()
        self.assertEqual(report['status'],'verified_bounded_component_interfaces')
        self.assertEqual(report['physical_attempts'],6)
        self.assertEqual(report['cost']['completed_external_steps'],6)
        self.assertEqual(report['cost']['model_queries'],6*51)
        self.assertEqual(report['predeclared_budget']['mcts_simulations_per_decision'],50)
        self.assertTrue(report['clean_sham_consistency']['verified'])
        self.assertTrue(report['base_weights_unchanged']);self.assertTrue(report['effective_config_unchanged'])
        self.assertIs(subject.search_scope['numpy'],scope_before)
        self.assertIs(subject.last_action_details,details_before)
        self.assertTrue(all(torch.equal(value,subject.network.state_dict()[key]) for key,value in before.items()))
        self.assertEqual(len(report['component_observations']),4)
        for result in report['episodes']:
            self.assertEqual(result['steps'],1)
            self.assertEqual(len(result['trace']['observations']),2)
            self.assertTrue(result['development_only'])
            self.assertTrue(result['native_property_window'])
            self.assertFalse(result['oracle_eligible']);self.assertIsNone(result['failure'])
            self.assertEqual(result['component_evidence']['recurrent_queries'],50)

    def test_component_preflight_failed_gate_attaches_full_partial_evidence(self):
        original=self.subject.run_episode
        def tamper(result,kind):
            if kind=='process_error':result['process_error']={'type':'FixtureError','message':'development fixture'}
            elif kind=='nonfinite':result['component_evidence']['nonfinite_model_output']=True
            elif kind=='count':result['component_evidence']['recurrent_queries']-=1
            elif kind=='reset':result['reset_evidence']['observation']=[]
            elif kind=='semantics':result['trace']['action_actor']=['fixture_changed_actor']
            elif kind=='sham':result['trace']['rewards'][0]+=1
            return result
        for kind in ('process_error','nonfinite','count','reset','semantics','sham'):
            with self.subTest(kind=kind):
                def fake(*args,**kwargs):
                    result=original(*args,**kwargs)
                    return tamper(result,kind) if kind!='sham' or kwargs['condition']=='sham' else result
                with patch.object(self.subject,'run_episode',side_effect=fake):
                    with self.assertRaises(ProvenanceError) as caught:self.subject.verify_components()
                report=caught.exception.component_report
                self.assertEqual(report['status'],'failed')
                self.assertEqual(report['physical_attempts'],2 if kind=='sham' else 1)
                self.assertEqual(len(report['episodes']),report['physical_attempts'])
                self.assertTrue(report['acceptance_errors'])
                self.assertTrue(report['base_weights_unchanged'])
                self.assertGreaterEqual(report['cost']['wall_seconds'],0)

    def test_component_preflight_zero_delta_is_inconclusive_not_rejection(self):
        import torch
        from lunar_revision.subject import MuZeroSubject
        network=self.subject.clone_network()
        with torch.no_grad():
            for parameter in network.parameters():parameter.zero_()
        manifest=copy.deepcopy(self.subject.subject_manifest)
        manifest['subject_id']='all_zero_development_fixture_only'
        zero=MuZeroSubject(self.subject.models,self.subject.game_module,self.subject.search_scope,
                          copy.copy(self.subject.config),network,manifest,'cpu',self.subject.profile)
        report=zero.verify_components()
        self.assertEqual(report['status'],'verified_bounded_component_interfaces')
        rows={row['condition']:row for row in report['component_observations']}
        for name in ('dynamics_latent_scale','reward_sign','value_sign'):
            self.assertFalse(rows[name]['internal_change_observed'])
            self.assertEqual(rows[name]['internal_change_interpretation'],'no_delta_observed_inconclusive')
            self.assertFalse(rows[name]['single_decision_action_changed'])
            self.assertEqual(rows[name]['behavior_interpretation'],'no_action_difference_observed_inconclusive')
        self.assertTrue(all('ineffective' not in e['component_evidence']['status'] for e in report['episodes']))


if __name__=='__main__':
    unittest.main()
