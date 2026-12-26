"""Tester-mechanism and real broker recovery tests using explicit fixtures.

Synthetic results here are development evidence, not experiment results or
validation of the user's recovered historical weights.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

from lunar_revision.config import default_config
from lunar_revision.context import ExperimentContext
from lunar_revision.persistence import UnitStore
from lunar_revision.search_frameworks import run_search
from lunar_revision.search_support import (GuidedDiffusion, RND, FailurePredictor,
    OnlineGaussianMixture, ResetDomain, observations, digest)


class RichFixtureSubject:
    def __init__(self):
        self.calls = 0
        self.config = SimpleNamespace(num_simulations=50)
    def run_episode(self, case, condition='clean', policy_seed=0, intervention=None, **kwargs):
        self.calls += 1
        intervention = intervention or {}
        rng = np.random.default_rng(case['seed'])
        x = rng.normal(0, .2)
        physical = np.asarray([[x,.7,.02,-.1,0,0,0,0], [x,.2,.01,-.1,0,0,0,0],
                               [x,0,0,0,0,0,1,1]],float)
        failure = case['seed'] % 2 == 0
        prefix = intervention.get('action_prefix', [])
        if prefix:
            failure = prefix[0] == 0
        labels = ['crash'] if failure else ['landing_success']
        actions = list(prefix[:2]) if len(prefix) >= 2 else [2,0]
        if 'nr_attack' in intervention:
            actions[-1] = 1
        rewards = [0., -100. if failure else 100.]
        setup_evidence = None
        if 'dlbt_setup_policy' in intervention:
            from lunar_revision.search_support import DLBTSetupPolicy
            setup=DLBTSetupPolicy(intervention['dlbt_setup_policy'])
            setup.act(physical[0]);setup.act(physical[1])
            setup_evidence=setup.evidence
        audit = {'node_updates':50,'visit_increment_errors':0,'max_effective_backup_residual':0.,
                 'max_declared_clean_backup_residual':0. if condition=='clean' else .5,'samples':[]}
        result={'return':sum(rewards),'failure':failure,'oracle_eligible':not bool(intervention.get('native_window_steps')),
                'labels':labels,'observations':physical,'actions':actions,'rewards':rewards,
                'terminated':True,'truncated':False,
                'policy_features':{'q_values':[[1.,2.,3.,4.],[2.,3.,4.,5.]],
                                   'visit_counts':[[10,10,20,10],[10,10,20,10]],'backup_audit':[audit,audit]},
                'trace':{'physical_observations':physical.reshape(3,1,1,8).tolist()},
                'dlbt_setup_evidence':setup_evidence}
        return result


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def context(self,name,budget=12,settings=None,folder=None,subject=None):
        config=default_config();config['episode_budget']=budget;config['local_work_root']=str(self.root/'local')
        config['framework_settings']={name:settings or {}}
        unit={'framework':name,'condition':'clean','tester_rep':1,'unit_id':folder or name}
        store=UnitStore(self.root/'units'/(folder or name),{**unit,'subject_id':'fixture','source_id':'fixture'})
        return ExperimentContext(config,subject or RichFixtureSubject(),store,lambda *a,**k:None,unit,self.root)

    def test_qd_replays_committed_result_after_feedback_interruption(self):
        subject=RichFixtureSubject();ctx=self.context('QD-Testing',8,{'initial_executions':2},subject=subject)
        def stop_before_feedback(state):raise KeyboardInterrupt()
        ctx.checkpoint=stop_before_feedback
        with self.assertRaises(KeyboardInterrupt):run_search('QD-Testing',ctx)
        self.assertEqual(subject.calls,1)
        restored=self.context('QD-Testing',8,{'initial_executions':2},subject=subject)
        result=run_search('QD-Testing',restored)
        self.assertEqual(subject.calls,8)
        self.assertEqual(result['physical_executions'],8)
        self.assertGreaterEqual(result['archive_cells'],1)
        again=self.context('QD-Testing',8,{'initial_executions':2},subject=subject)
        self.assertEqual(run_search('QD-Testing',again),result)
        self.assertEqual(subject.calls,8)

    def test_curefuzz_probes_charged_and_target_frozen(self):
        class SafeFixture(RichFixtureSubject):
            def run_episode(self,*args,**kwargs):
                r=super().run_episode(*args,**kwargs);r.update(failure=False,labels=['landing_success']);return r
        ctx=self.context('CureFuzz',10,{'initial_executions':2},subject=SafeFixture())
        result=run_search('CureFuzz',ctx)
        episodes=[ctx.store.read(i)['result'] for i in range(len(ctx.store.head['events'])) if ctx.store.read(i)['record_type']=='episode']
        self.assertEqual(len(episodes),10)
        self.assertEqual(sum(r['role']=='robustness_probe' for r in episodes),5)
        rnd=RND(83);before=digest(rnd.state()['target']);pred=digest(rnd.state()['predictor'])
        novelty=rnd.observe(np.random.default_rng(2).normal(size=(8,8)))
        self.assertGreaterEqual(novelty,0)
        self.assertEqual(before,digest(rnd.state()['target']))
        self.assertNotEqual(pred,digest(rnd.state()['predictor']))

    def test_gmbt_actual_guidance_gradient_and_resume_state(self):
        import torch
        model=GuidedDiffusion(98,steps=5)
        rng=np.random.default_rng(77);_,path=model.sample(rng)
        gradients=torch.autograd.grad(model.path_log_prob(path),tuple(model.net.parameters()))
        self.assertGreater(float(sum(g.square().sum() for g in gradients)),0.)
        zero_model=GuidedDiffusion(98,saved=model.state(),steps=5)
        zero=zero_model.fit_step(rng.normal(size=(16,2)),rng,[{'path':path,'cost':0.}],novelty_weight=1.)
        self.assertEqual(zero['novelty_gradient_norm'],0.)
        changed=model.fit_step(rng.normal(size=(16,2)),rng,[{'path':path,'cost':1.}],novelty_weight=1.)
        self.assertGreater(changed['novelty_gradient_norm'],0.)
        saved=model.state();new=GuidedDiffusion(1,saved=saved,steps=5)
        self.assertEqual(digest(saved),digest(new.state()))
        ctx=self.context('GMBT',8,{'initial_executions':2,'normal_batch':1,'generated_batch':2,
                                 'pretrain_updates':2,'pretrain_configurations':16,'diffusion_steps':5})
        result=run_search('GMBT',ctx)
        self.assertEqual(result['physical_executions'],8)
        self.assertTrue(result['generated_cases']>0)
        self.assertTrue(any(v>0 for v in result['novelty_gradient_norms']))

    def test_mdpfuzz_real_online_em_and_charged_sensitivity(self):
        class SafeFixture(RichFixtureSubject):
            def run_episode(self,*args,**kwargs):
                r=super().run_episode(*args,**kwargs);r.update(failure=False,labels=['landing_success']);return r
        ctx=self.context('MDPFuzz',10,{'initial_executions':2,'mixture_components':2},subject=SafeFixture())
        result=run_search('MDPFuzz',ctx)
        self.assertEqual(result['status'],'complete',result)
        self.assertGreater(result['generated_mutations'],0)
        rows=[ctx.store.read(i)['result'] for i in range(len(ctx.store.head['events'])) if ctx.store.read(i)['record_type']=='episode']
        self.assertEqual(sum(r['role']=='sensitivity_probe' for r in rows),5)

    def test_gaussian_mixture_serialization_and_update(self):
        rng=np.random.default_rng(1);x=np.concatenate([rng.normal(-1,.2,(30,2)),rng.normal(1,.2,(30,2))])
        model=OnlineGaussianMixture(x,components=2);saved=model.state()
        restored=OnlineGaussianMixture(saved=saved)
        np.testing.assert_allclose(model.logpdf(x),restored.logpdf(x))
        before=model.logpdf(x[:1]);model.update(x[:2])
        self.assertFalse(np.array_equal(before,model.logpdf(x[:1])))

    def test_mdpmorph_pairs_and_nrrl_grid_units(self):
        ctx=self.context('MDPMorph',8)
        result=run_search('MDPMorph',ctx)
        self.assertEqual(result['pairs'],4)
        self.assertEqual(result['violations'],{'MR4':0,'MR5':0})
        ctx=self.context('NR-RL',20,{'strengths':[.1],'starts':1})
        result=run_search('NR-RL',ctx)
        self.assertEqual(result['attack_profiles'],18)
        self.assertEqual(result['physical_executions'],19)

    def test_missing_scientific_preconditions_are_not_completed_native_methods(self):
        ctx=self.context('pi-Fuzz');result=run_search('pi-Fuzz',ctx)
        self.assertEqual(result['status'],'scientific_precondition_unmet')
        self.assertEqual(ctx.subject.calls,0)
        ctx=self.context('Indago');result=run_search('Indago',ctx)
        self.assertEqual(result['status'],'missing_artifact')
        self.assertEqual(ctx.subject.calls,0)
        ctx=self.context('FS',4,{'property_cases':2});result=run_search('FS',ctx)
        self.assertEqual(result['status'],'scientific_precondition_unmet')
        self.assertEqual(result['study_property_status'],'complete')
        self.assertEqual(result['physical_executions'],2)

    def test_indago_genuine_history_classifier_and_saliency_execution(self):
        domain=ResetDomain();rng=np.random.default_rng(47)
        records=[]
        for i in range(80):
            case=domain.sample(rng)
            records.append({'input':case,'failure':case['parameters']['initial_force_x']>0,
                            'training_step':i})
        dataset={'subject_id':'fixture','condition':'clean','training_instance_id':'fixture_training',
                 'data_role':'subject_training','records':records}
        path=self.root/'history.json';path.write_text(json.dumps(dataset))
        ctx=self.context('Indago',4,{'training_dataset_path':str(path),'fit_updates':5,'hill_steps':3,'neighbors':4})
        result=run_search('Indago',ctx)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['physical_executions'],4)
        predictor=FailurePredictor(93,saved=ctx.state['predictor'])
        self.assertGreater(float(np.linalg.norm(predictor.gradient([.1,.2]))),0.)

    def test_starla_actual_forest_search_and_replay_with_broker(self):
        ctx=self.context('STARLA',40,{'initial_executions':16,'population':6,'classifier_trees':4,
                                    'max_generations':20,'archive_fraction':.15})
        result=run_search('STARLA',ctx)
        self.assertEqual(result['status'],'complete',result)
        self.assertGreater(result['generations'],0)
        self.assertGreater(result['matching_crossovers'],0)
        self.assertGreaterEqual(result['confirmed_archive']+result['rejected_archive'],1)

    def test_dlbt_real_ioalergia_and_stochastic_reachability(self):
        ctx=self.context('DLBT',16,{'learning_per_arm':2,'learning_steps':3,'setup_horizon':2,
                                  'safety_suffix_steps':1,'target_names':['low_descent']})
        result=run_search('DLBT',ctx)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['learning_executions'],2)  # identical clean arms share one asset
        self.assertTrue(all(n>0 for n in result['model_states'].values()))
        self.assertTrue(result['conditional_safety_comparisons'])
        second=self.context('DLBT',16,{'learning_per_arm':2,'learning_steps':3,'setup_horizon':2,
                                  'safety_suffix_steps':1,'target_names':['low_descent']},folder='DLBT_reused')
        reused=run_search('DLBT',second)
        self.assertEqual(reused['learning_executions'],0)
        self.assertEqual(reused['fresh_safety_executions'],12)
        self.assertEqual(second.subject.calls,12)
        self.assertTrue(all(v['reused'] for v in reused['preparation_assets'].values()))

    def test_dlbt_cache_commit_before_tester_state_recovers_without_relearning(self):
        settings={'learning_per_arm':2,'learning_steps':3,'setup_horizon':2,
                  'safety_suffix_steps':1,'target_names':['low_descent']}
        subject=RichFixtureSubject();ctx=self.context('DLBT',16,settings,folder='DLBT_interrupt',subject=subject)
        def crash(state):raise KeyboardInterrupt()
        ctx.checkpoint=crash
        with self.assertRaises(KeyboardInterrupt):run_search('DLBT',ctx)
        self.assertEqual(subject.calls,2)
        restored=self.context('DLBT',16,settings,folder='DLBT_interrupt',subject=subject)
        result=run_search('DLBT',restored)
        self.assertEqual(result['learning_executions'],2)
        self.assertEqual(result['fresh_safety_executions'],12)
        self.assertEqual(subject.calls,14)
        self.assertEqual(result['physical_executions'],14)

    def test_sbf_all_native_phases_have_actual_executions(self):
        ctx=self.context('SBF',30,{'dfs_macro_action_steps':2,'dfs_fraction':.3,'fuzz_fraction':.3,
                                 'fuzz_population':2,'fuzz_generations':3,'performance_prefix_step':1})
        result=run_search('SBF',ctx)
        self.assertEqual(result['status'],'complete',result)
        self.assertTrue(result['reference_found'])
        self.assertGreater(result['fuzz_executions'],0)
        self.assertGreater(result['performance_pairs'],0)


if __name__=='__main__':unittest.main()
