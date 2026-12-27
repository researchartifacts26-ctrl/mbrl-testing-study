"""Synthetic transition evidence tests. No Crafter/model/checkpoint execution."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from crafter_revision.failure_evidence import summarize_trace, EVENT_BITS
from crafter_revision.environment import CrafterEpisode, task_oracle


def fixture(n=6, setup=0):
    achievements=np.zeros((n+1, 2), dtype=np.int32)
    if n:
        achievements[min(n,2):,0]=1
    return dict(inventory=np.full((n+1,4),9,dtype=np.int32),
                inventory_keys=['health','food','drink','energy'],
                achievements=achievements,achievement_keys=['collect_wood','collect_stone'],
                positions=np.column_stack([np.arange(n+1),np.zeros(n+1)]),
                actions=np.ones(n,dtype=np.int32),proposed_actions=np.ones(n,dtype=np.int32),
                rewards=np.ones(n,dtype=np.float64),phases=['setup']*setup+['test']*(n-setup),
                terminated=False,truncated=True,horizon=n-setup or 1,
                oracle_eligible=True,setup_target_reached=True,setup_only=False,
                monitor_stopped=False,process_error=None,
                config={'oracle':{'minimum_distinct_achievements':1,'stagnation_window':3},
                        'failure_evidence':{'policy_horizons':[2,4,6,10], 'repeated_action_window':3}})


class FailureEvidenceTests(unittest.TestCase):
    def test_truncation_is_an_outcome_not_itself_a_failure(self):
        row,arr=summarize_trace(**fixture())
        self.assertEqual(row['outcome_types'],['administrative_truncation'])
        self.assertFalse(row['horizon_outcomes'][-1]['common_task_failure'])
        self.assertIsNone(row['death_cause'])
        self.assertFalse(row['symptoms_are_task_failures'])
        self.assertEqual(len(arr['evidence_event_mask']),6)

    def test_death_and_depletion_are_observations_not_a_caused_by_label(self):
        x=fixture();x['inventory'][3:,1]=0;x['inventory'][4:,0]=5;x['inventory'][-1,0]=0
        x.update(terminated=True,truncated=False)
        row,arr=summarize_trace(**x)
        self.assertIn('death',row['outcome_types'])
        self.assertIn('food_depleted',row['symptom_types'])
        self.assertEqual(row['precursor_counts']['health_loss_while_food_already_depleted'],2)
        self.assertEqual(row['death_cause'],'unresolved')
        self.assertFalse(row['direct_damage_mechanism_observed'])
        self.assertNotIn('starvation',json.dumps(row))
        self.assertEqual(np.count_nonzero(arr['evidence_event_mask'] & EVENT_BITS['health_loss']),2)

    def test_death_before_horizon_is_known_not_censored(self):
        x=fixture(n=3);x['inventory'][-1,0]=0;x.update(terminated=True,truncated=False,horizon=10)
        row,_=summarize_trace(**x)
        last=row['horizon_outcomes'][-1]
        self.assertTrue(last['available']);self.assertTrue(last['death'])
        self.assertEqual(last['observed_policy_steps'],3)
        self.assertFalse(last['administrative_truncation'])
        self.assertEqual(last['new_distinct_achievements'],1)

    def test_insufficient_alive_followup_is_unavailable(self):
        x=fixture(n=3);x.update(horizon=10,oracle_eligible=False,truncated=False,monitor_stopped=True)
        row,_=summarize_trace(**x)
        self.assertFalse(row['horizon_outcomes'][-1]['available'])
        self.assertIsNone(row['horizon_outcomes'][-1]['common_task_failure'])
        self.assertTrue(row['horizon_outcomes'][0]['available'])
        self.assertIsNone(row['horizon_outcomes'][0]['common_task_failure'])

    def test_setup_achievement_and_damage_do_not_become_policy_progress(self):
        x=fixture(n=6,setup=2);x['inventory'][1:,0]=8
        row,arr=summarize_trace(**x)
        self.assertEqual(row['policy_new_distinct_achievements'],0)
        self.assertIn('no_new_achievement',row['outcome_types'])
        self.assertEqual(row['health_loss_events_by_phase'],{'setup':1,'test':0})
        self.assertEqual(arr['evidence_policy_step'].tolist(),[0,0,1,2,3,4])
        self.assertEqual(row['policy_progress']['handover_physical_step'],2)

    def test_setup_death_is_not_an_eligible_subject_failure(self):
        x=fixture(n=2,setup=2);x['inventory'][-1,0]=0
        x.update(terminated=True,truncated=False,oracle_eligible=False,setup_target_reached=False,setup_only=True)
        row,_=summarize_trace(**x)
        self.assertEqual(row['outcome_types'],[])
        self.assertIn('death_before_subject_test',row['setup_outcome_types'])
        self.assertIn('terminated_during_setup',row['execution_issue_types'])
        self.assertTrue(all(not r['available'] for r in row['horizon_outcomes']))

    def test_repetition_is_only_a_symptom_and_inventory_gain_resets_it(self):
        x=fixture();x['positions'][:]=0;x['achievements'][:]=0
        row,_=summarize_trace(**x)
        self.assertIn('repeated_action_without_observed_progress',row['symptom_types'])
        self.assertEqual(row['precursor_counts']['repeated_action_without_observed_progress'],4)
        self.assertNotIn('repeated_action_without_observed_progress',row['outcome_types'])
        x['inventory'][3:,3]=10
        row,_=summarize_trace(**x)
        self.assertEqual(row['precursor_counts']['repeated_action_without_observed_progress'],1)

    def test_error_does_not_make_partial_trace_a_completed_task_failure(self):
        x=fixture();x['actions']=np.r_[x['actions'],2];x['proposed_actions']=np.r_[x['proposed_actions'],2]
        x.update(oracle_eligible=False,process_error={'type':'FloatingPointError','message':'Nonfinite output','phase':'policy_inference'})
        row,_=summarize_trace(**x)
        self.assertEqual(row['outcome_types'],[])
        self.assertIn('numerical_error',row['execution_issue_types'])
        self.assertEqual(row['proposals_without_completed_transition'],1)
        self.assertIsNone(row['horizon_outcomes'][-1]['common_task_failure'])

    def test_no_mutation_and_npz_event_roundtrip(self):
        x=fixture();original=copy.deepcopy(x)
        row,arr=summarize_trace(**x)
        for key,value in original.items():
            if isinstance(value,np.ndarray):np.testing.assert_array_equal(x[key],value)
            else:self.assertEqual(x[key],value)
        json.dumps(row,allow_nan=False)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'trace.npz';np.savez_compressed(p,**arr)
            with np.load(p,allow_pickle=False) as saved:
                for key in arr:np.testing.assert_array_equal(saved[key],arr[key])

    def test_misaligned_evidence_stays_unavailable(self):
        x=fixture();x['inventory']=x['inventory'][:-1]
        row,arr=summarize_trace(**x)
        self.assertEqual(row['status'],'unavailable');self.assertEqual(arr,{})

    def test_nondefault_task_threshold_uses_the_primary_oracle_labels(self):
        x=fixture();x['config']['oracle'].update(minimum_distinct_achievements=2,low_return_diagnostic=4.25)
        row,_=summarize_trace(**x)
        primary=task_oracle({'oracle_eligible':True,'achievements':{'collect_wood':1},
                            'final_health':9,'terminated':False,'truncated':True,
                            'length':6,'last_achievement_step':2,'return':6},x['config']['oracle'])
        self.assertEqual(row['horizon_outcomes'][-1]['primary_failure_types'],primary['primary_failure_types'])
        self.assertEqual(row['settings']['low_return_diagnostic_threshold'],4.25)

    def test_executor_reporting_does_not_change_actions_and_survives_diagnostic_error(self):
        class Environment:
            def __init__(self):
                self._step=0;self._length=10000
                self._player=SimpleNamespace(inventory={k:9 for k in ('health','food','drink','energy')},
                    achievements={'collect_wood':0,'collect_stone':0},pos=np.asarray([0,0]),health=9)
            def reset(self):return np.zeros((2,2,3),np.uint8)
            def step(self,action):
                self._step+=1;self._player.pos[0]+=1
                if self._step==2:self._player.achievements['collect_wood']=1
                return np.zeros((2,2,3),np.uint8),0.,False,{'discount':1.,'achievements':dict(self._player.achievements)}
            def close(self):pass
        class Subject:
            model_id='synthetic'
            def reset(self,seed):self.observed=[]
            def act(self,*args,**kwargs):return {'action':1,'probabilities':np.ones(17)/17,'features':np.zeros(32)}
            def synchronize(self):pass
            def observe_executed_action(self,a):self.observed.append(a)
        config={'episode':{'max_steps':4},'oracle':{'minimum_distinct_achievements':1},
                'failure_evidence':{'policy_horizons':[2,4]}}
        with patch('crafter_revision.environment.make_environment',side_effect=lambda *_:Environment()), \
             patch('crafter_revision.environment.environment_identity',return_value={'environment_id':'fixture'}), \
             patch('crafter_revision.environment.semantic_features',side_effect=lambda env,h:np.array([1,1,1,1,0,0,0,env._step/h],np.float32)), \
             patch('crafter_revision.environment.physical_state_fingerprint',side_effect=lambda env,*_:str(env._step)):
            subject=Subject();first=CrafterEpisode(config).run(subject,{'world_seed':7})
            first_actions=list(subject.observed)
            with patch('crafter_revision.failure_evidence.summarize_trace',side_effect=RuntimeError('synthetic diagnostic error')):
                second=CrafterEpisode(config).run(subject,{'world_seed':7})
        self.assertEqual(first_actions,subject.observed)
        self.assertEqual(first['action_sequence_hash'],second['action_sequence_hash'])
        self.assertEqual(first['failure'],second['failure'])
        self.assertEqual(first['policy_return'],second['policy_return'])
        self.assertEqual(first['failure_evidence']['status'],'available')
        self.assertEqual(second['failure_evidence']['status'],'unavailable')
        self.assertIsNone(second['process_error'])


if __name__=='__main__':unittest.main()
