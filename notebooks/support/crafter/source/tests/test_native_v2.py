"""Synthetic controller/evidence-contract tests; no real env, GPU or weights."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from crafter_revision import search_models as dlbt
from crafter_revision.config import settings
from crafter_revision.native_assets import base_job, learning_plan, PendingNativeArtifact
from crafter_revision.native_readiness_v2 import native_readiness_report
from crafter_revision.planning import eligibility


def model(stochastic=False):
    def node(bins, edges):
        return {'bins': bins, 'label': ':'.join(map(str, bins)), 'transitions': edges}
    return {'initial': 'start', 'states': {
        'start': node([2, 2, 2, 2, 2, 2, 0, 0], {'0': [{'target': 'start', 'probability': 1.}],
            '1': ([{'target': 'target', 'probability': .2}, {'target': 'start', 'probability': .8}]
                  if stochastic else [{'target': 'target', 'probability': 1.}])}),
        'target': node([0, 2, 2, 2, 2, 2, 0, 0], {})}}


def raw(step=0, health=1., food=1., horizon=250):
    return [health, food, 1., 1., .5, .5, 0., step / horizon]


class DLBTContext:
    def __init__(self, directory, *, target=False, policy_length=0, eligible=False):
        self.framework='DLBT';self.condition='clean';self.model_id='synthetic';self.evaluation_cap=1
        self.config={'development_fixture':True,'episode':{'max_steps':250,'action_count':17},
            'frameworks':{'DLBT':{'comparison_subject':None,'setup_steps':3,'targets':['low_health'],'max_runs_per_target':1}}}
        self.rng=np.random.default_rng(7);self.directory=Path(directory);self.used=0;self.decisions=[]
        self.latest_state=None;self.target=target;self.policy_length=policy_length;self.eligible=eligible
    @property
    def remaining(self):return 1-self.used
    @property
    def exhausted(self):return self.used>=1
    def checkpoint(self,state,decisions=None):
        self.latest_state=copy.deepcopy(state);self.decisions.extend(decisions or [])
    def heartbeat(self,**kwargs):pass
    def set_status(self,status,reason=None):self.status=status
    def reference_dataset(self,*args,**kwargs):
        return {'role':'calibration','dataset_split_id':'synthetic_reference','rows':[{'episode_id':'reference','valid':True,'return':0.}]}
    def prepare(self,kind,identity,builder):
        path=self.directory/kind;path.mkdir();builder(path)
        return {'path':str(path),'artifact_id':kind}
    def evaluate(self,case,**kwargs):
        self.case=case;self.used+=1
        return {'episode_id':'synthetic_execution','valid':True,'return':0.,'failure_types':[],
                'setup_target_reached':self.target,'policy_length':self.policy_length,'oracle_eligible':self.eligible}


class NativeV2Tests(unittest.TestCase):
    def test_mechanical_preflight_is_no_execution(self):
        report=dlbt.dlbt_mechanical_preflight()
        self.assertEqual(report['status'],'passed');self.assertEqual(report['new_resets'],0)
        self.assertFalse(report['scientific_effectiveness_validated'])

    def test_remaining_horizon_breaks_stationary_self_loop(self):
        c=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250)
        state=None;actions=[]
        for step in range(3):
            choice=dlbt.choose_setup_action(c,raw(step),state);actions.append(choice['action']);state=choice['state']
        self.assertEqual(actions,[0,0,1])
        final=dlbt.choose_setup_action(c,raw(3,health=1/9),state)
        self.assertTrue(final['target_reached']);self.assertEqual(final['state']['steps'],3)
        self.assertTrue(dlbt.verify_controller(c))

    def test_stochastic_reachability_matches_closed_form(self):
        c=dlbt.reachability_controller(model(True),'low_health',10,semantic_horizon=250)
        self.assertAlmostEqual(c['abstract_target_value_at_full_budget']['start'],1-.8**10,places=13)
        self.assertTrue(dlbt.verify_controller(c))
        self.assertTrue(all(dlbt.action_for_remaining_steps(c,'start',r)==1 for r in range(1,11)))

    def test_dead_target_and_nonfinite_are_never_accepted(self):
        c=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250)
        for health in (0.,-1.,float('nan'),float('inf')):
            out=dlbt.choose_setup_action(c,raw(health=health))
            self.assertTrue(out['inconclusive']);self.assertFalse(out['target_reached']);self.assertIsNone(out['action'])
        self.assertTrue(dlbt.choose_setup_action(c,raw(health=1/9))['target_reached'])

    def test_live_clock_mismatch_and_fraction_fail_closed(self):
        c=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250)
        for step in (1,.5):
            out=dlbt.choose_setup_action(c,raw(step))
            self.assertTrue(out['inconclusive']);self.assertIn('clock',out['reason'])

    def test_unsupported_transition_has_no_nearest_action(self):
        c=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250)
        out=dlbt.choose_setup_action(c,raw(1,food=.5),{'steps':1,'node':'start','previous_action':0})
        self.assertTrue(out['inconclusive']);self.assertIsNone(out['action'])
        self.assertFalse(out['model_path_supported']);self.assertEqual(out['nearest_fallback_count'],1)

    def test_cap_never_extended_and_input_not_mutated(self):
        source=model();before=copy.deepcopy(source)
        c=dlbt.reachability_controller(source,'low_health',3,semantic_horizon=250)
        out=dlbt.choose_setup_action(c,raw(3),{'steps':3,'node':'start','previous_action':0})
        self.assertIsNone(out['action']);self.assertTrue(out['inconclusive']);self.assertEqual(source,before)
        for limit in (0,151,True):
            with self.assertRaises(ValueError):dlbt.reachability_controller(source,'low_health',limit)

    def test_bellman_verification_rejects_rehashed_wrong_policy(self):
        c=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250)
        index=c['node_index']['start'];row=list(c['policy_by_remaining_steps'][1]);row[index]='0'
        c['policy_by_remaining_steps'][1]=''.join(row)
        payload=dict(c);payload.pop('controller_id')
        c['controller_id']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError,'Bellman'):dlbt.verify_controller(c)

    def test_legacy_controller_is_not_accepted(self):
        with self.assertRaises(ValueError):dlbt.choose_setup_action(model(),raw())

    def test_pending_controller_from_other_variant_cannot_resume(self):
        with TemporaryDirectory() as directory, patch.object(dlbt,'_learn_dlbt',return_value=model()):
            ctx=DLBTContext(directory)
            other=dlbt.reachability_controller(model(),'low_health',3,semantic_horizon=250,
                                               fallback_policy='nearest_recorded')
            saved={'framework':'DLBT','cursor':0,'pending':{'case':{'setup_controller':other}}}
            with self.assertRaisesRegex(dlbt.ScientificPrecondition,'mixed-variant'):
                dlbt.run_dlbt(ctx,saved)
            self.assertEqual(ctx.used,0)

    def test_actual_dlbt_entry_compiles_current_horizon_and_excludes_unmet(self):
        with TemporaryDirectory() as directory, patch.object(dlbt,'_learn_dlbt',return_value=model()):
            ctx=DLBTContext(directory)
            state=dlbt.run_dlbt(ctx)
            self.assertEqual(ctx.case['setup_controller']['semantic_horizon'],250)
            self.assertEqual(ctx.case['setup_controller']['fallback_policy'],'stop')
            self.assertEqual(state['outcomes']['low_health/subject'],{'pass':0,'fail':0,'inconclusive':1})
            self.assertIsNone(ctx.decisions[0]['native_alarm'])
            receipt=json.loads((Path(directory)/'dlbt_controllers'/'controller_validation.json').read_text())
            self.assertTrue(receipt['all_Bellman_rows_verified'])

    def test_reached_target_without_subject_phase_is_not_a_pass(self):
        with TemporaryDirectory() as directory, patch.object(dlbt,'_learn_dlbt',return_value=model()):
            ctx=DLBTContext(directory,target=True,policy_length=0,eligible=True)
            state=dlbt.run_dlbt(ctx)
            self.assertEqual(state['outcomes']['low_health/subject']['inconclusive'],1)

    def test_reached_target_with_valid_subject_phase_can_be_classified(self):
        with TemporaryDirectory() as directory, patch.object(dlbt,'_learn_dlbt',return_value=model()):
            ctx=DLBTContext(directory,target=True,policy_length=1,eligible=True)
            state=dlbt.run_dlbt(ctx)
            self.assertEqual(state['outcomes']['low_health/subject']['pass'],1)

    def test_missing_artifacts_do_not_mean_native_incompatibility(self):
        report=native_readiness_report(settings())
        self.assertEqual(len(report['frameworks']),18);self.assertFalse(report['new_learning_gate']['new_learning_attempt_enabled'])
        for row in report['frameworks']:
            self.assertFalse(row['native_result_established'])
        methods={r['framework']:r for r in report['frameworks']}
        self.assertEqual(methods['RLMutation']['blocker_attribution'],'artifact_and_execution_scope')
        self.assertEqual(methods['pi-Fuzz']['blocker_attribution'],'uninstantiated_task_adapter_contract')
        self.assertEqual(methods['CUSUM-RL']['status'],'held_native_contract_review')

    def test_manifest_presence_does_not_authenticate_payload(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);learner=root/'learner';replay=root/'replay';learner.mkdir();replay.mkdir()
            for p in (learner/'agent.pkl',learner/'done',replay/'chunk.npz'):p.write_bytes(b'synthetic')
            def manifest(path,key):
                return {key:str(path),'files':[{'path':str(p),'sha256':'0'*64,'size_bytes':p.stat().st_size} for p in path.iterdir()]}
            cfg=settings(native_learning={'source_training_manifest':manifest(learner,'checkpoint_dir'),
                'replay_manifest':manifest(replay,'directory'),'allow_new_learning':True,'steps':10,'max_updates':1,
                'allowed_job_families':['matched_learning'],'max_new_jobs_this_invocation':1})
            audit=native_readiness_report(cfg)
            self.assertTrue(audit['new_learning_gate']['new_learning_attempt_enabled'])
            self.assertTrue(audit['new_learning_gate']['payload_authentication_still_required'])
            self.assertFalse(audit['inputs']['source_training_manifest']['payload_content_authenticated'])

    def test_default_unique_jobs_and_reuse_preserve_independence(self):
        cfg=settings();identity={'model_id':'synthetic','source_commit':'commit','effective_config':{}}
        plan=learning_plan(cfg,identity)
        self.assertEqual(plan['unique_fixed_job_count'],130)
        originals=[j for j in plan['unique_fixed_learning_jobs'] if not j['operators']]
        self.assertEqual(len(originals),10)
        self.assertTrue(all(set(j['consumers'])=={'RLMutation','μPRL'} for j in originals))
        first=base_job(cfg,identity,block=1,family='RLMutation');shared=base_job(cfg,identity,block=1,family='muPRL')
        self.assertEqual(first['training_instance_id'],shared['training_instance_id'])
        self.assertNotEqual(first['training_instance_id'],base_job(cfg,identity,block=2)['training_instance_id'])

    def test_pending_requirement_is_explicitly_scoped(self):
        error=PendingNativeArtifact('No linked receipt','synthetic',{'path':'not_linked'})
        self.assertFalse(error.requirement['intrinsic_framework_incompatibility_established'])
        self.assertIn('exact_scientific_job_id',error.requirement['search_scope'])

    def test_cusum_chronology_does_not_clear_axis_gate(self):
        cfg=settings(reference={'chronological_dataset_manifest':{'dataset_id':'synthetic'}})
        row=next(row for row in eligibility(cfg) if row['framework']=='CUSUM-RL')
        self.assertEqual(row['execution_status'],'held_native_contract_review')
        self.assertIn('episode-index',row['precondition_reason'])

    def test_missing_fs_initial_evidence_remains_unknown(self):
        from crafter_revision.fs_evidence import evaluate_trace
        trace={'observations':np.zeros((2,8,8,3),np.uint8), 'actions':np.ones(1,np.int32),
               'proposed_actions':np.ones(1,np.int32),'initial_is_terminal':np.asarray(False)}
        verdict=evaluate_trace(trace,{'observation_low':0,'observation_high':255})
        self.assertIsNone(verdict['properties']['initial_not_terminal'])
        self.assertEqual(verdict['status'],'partially_observed')


if __name__=='__main__':unittest.main()
