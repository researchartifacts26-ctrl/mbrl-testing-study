"""Bounded CPU-only cost contracts; all evidence here is development fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from crafter_revision.campaign import Campaign
from crafter_revision.config import DEFAULT,paths
from crafter_revision.cost_analysis import CostInvocationRecorder,cost_tables
from crafter_revision.persistence import CostLedger,Journal
from crafter_revision.util import digest,read_json,write_json


class Clock:
    def __init__(self):self.value=0.
    def __call__(self):return self.value
    def advance(self,seconds):self.value+=seconds


class CostAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.config=deepcopy(DEFAULT)
        self.config.update(project_root=str(self.root/'result'),local_work_root=str(self.root/'local'))
        self.pp=paths(self.config)
    def tearDown(self):self.temp.cleanup()

    def journal(self,stage,label,scopes,steps=0,closed=True):
        identity={'framework':label,'condition':'clean','tester_rep':1,'model_id':'development_cost_fixture'}
        jid=digest(identity);folder=self.pp['task']/('runs' if stage=='production' else stage)/'rep_01'/jid
        journal=Journal(folder,identity)
        if steps:
            journal.append('execution_started',{'attempt_id':label+'-attempt','request_key':'one','physical_index':1})
            journal.append('episode',{'request_key':'one','attempt_id':label+'-attempt','request_identity':'fixture',
                'result':{'episode_id':label+'-episode','length':steps,'execution_seconds':scopes.get('physical_agent_execution',0),
                          'cost':{'environment_steps':steps},'development_fixture':True}})
        journal.append('session',{'session_id':label+'-session','closed':closed,'timing_complete':closed,
            'cost':{'inclusive_elapsed_seconds':sum(scopes.values()),'exclusive_seconds':scopes},
            'updated_at':'2099-12-31T23:59:59+00:00'})
        return {'run_id':jid,'identity':identity,'journal':journal,'directory':folder,
                'rows':[x['result'] for x in journal.requests.values()]}

    def test_shared_journals_native_snapshots_and_setup_are_unique_and_nonadditive(self):
        production=self.journal('production','production',{'physical_agent_execution':8.,'persistence':1.,
            'tester_overhead':2.,'shared_preparation_wait':4.,'native_learning':5.},7)
        reference=self.journal('reference','reference',{'physical_agent_execution':3.,'tester_overhead':1.},4)
        self.journal('profile','profile',{'physical_agent_execution':1.5,'tester_overhead':.5},2)
        validation=self.journal('validation','legacy_validation',{'physical_agent_execution':2.,'tester_overhead':8.},5)
        # A later snapshot replaces this session, rather than creating another
        # elapsed interval. Identical exported production inputs also deduplicate.
        j=production['journal']
        j.append('session',{'session_id':'production-session','closed':True,'timing_complete':True,
            'cost':{'inclusive_elapsed_seconds':20.,'exclusive_seconds':{'physical_agent_execution':8.,
                'persistence':1.,'tester_overhead':2.,'shared_preparation_wait':4.,'native_learning':5.}}})
        native=self.pp['artifacts']/'native_learning'/'one'
        write_json(native/'native_receipt.json',{'training_instance_id':'one','status':'completed',
            'elapsed_seconds_observed':6.,'native_wall_seconds_observed':7.,'physical_steps':10,
            'imagined_steps':20,'optimizer_updates':2})
        write_json(native/'state/latest.json',{'training_instance_id':'one','elapsed_seconds_observed':5.,
            'physical_steps':8,'optimizer_updates':1})
        clock=Clock()
        with CostInvocationRecorder(self.pp['metadata'],'setup_restore',latest_name='restore_receipt.json',clock=clock) as timing:
            for name,duration in [('inventory_and_staging',2),('checkpoint_load_and_sync',3),('inference_cache_publication',1)]:
                with timing.stage(name):clock.advance(duration)
        write_json(self.pp['metadata']/'dependency_setup_receipt.json',{'elapsed_seconds':1.,'elapsed_seconds_including_testers':2.})
        write_json(self.pp['artifacts']/'fit'/'one'/'artifact_manifest.json',{'artifact_id':'fit1','kind':'fit','preparation_seconds':100.})
        original_heads={x['directory']: (x['directory']/'HEAD.json').read_bytes() for x in (production,reference,validation)}
        tables=cost_tables(self.config,[production,production]);metrics={x['metric']:x['value'] for x in tables['cost_summary']}
        self.assertEqual(metrics['observed_context_elapsed_seconds_diagnostic_sum'],36.)
        self.assertEqual(metrics['native_learning_union_seconds_lower_bound'],7.)
        self.assertEqual(metrics['setup_and_verification_observed_seconds_lower_bound'],8.)
        self.assertEqual(metrics['observed_named_work_seconds_lower_bound'],34.)
        self.assertEqual(metrics['physical_environment_steps_observed_lower_bound'],28.)
        self.assertIsNone(metrics['campaign_elapsed_seconds'])
        self.assertEqual(len(tables['cost_episode_measurements']),4)
        self.assertFalse(tables['cost_artifact_preparation'][0]['additive_to_journal_costs'])
        for directory,head in original_heads.items():self.assertEqual((directory/'HEAD.json').read_bytes(),head)
        json.dumps(tables,allow_nan=False)

    def test_interrupted_progress_is_visible_but_not_added_twice_to_parent_time(self):
        run=self.journal('production','lost',{'tester_overhead':.5},closed=False)
        run['journal'].append('execution_started',{'attempt_id':'lost-attempt','request_key':'pending','physical_index':1})
        write_json(run['directory']/'active_attempt.json',{'attempt_id':'lost-attempt','completed_steps':3,
                   'elapsed_seconds':7.,'updated_at':'2300-01-01T00:00:00+00:00'})
        tables=cost_tables(self.config,[run]);metrics={x['metric']:x['value'] for x in tables['cost_summary']}
        self.assertEqual(metrics['observed_named_work_seconds_lower_bound'],.5)
        self.assertEqual(metrics['physical_environment_steps_observed_lower_bound'],3.)
        self.assertEqual(metrics['unclosed_sessions'],1)
        self.assertIsNone(tables['cost_sources'][0]['total_seconds_if_complete'])
        event=next(x for x in tables['cost_exclusions'] if x.get('related_source_id')=='lost-attempt')
        self.assertEqual(event['observed_seconds'],7.)
        self.assertFalse(event['additive'])

    def test_recorded_invocations_preserve_legacy_measurement_and_failure_boundary(self):
        write_json(self.pp['metadata']/'restore_receipt.json',{'load_seconds':7.,'model_id':'legacy'})
        clock=Clock()
        with CostInvocationRecorder(self.pp['metadata'],'setup_restore',latest_name='restore_receipt.json',clock=clock) as first:
            with first.stage('load'):
                live=read_json(first.path)
                self.assertTrue(live['active']);self.assertIsNone(live['segments'][0]['duration_seconds'])
                clock.advance(10)
        with self.assertRaisesRegex(RuntimeError,'fixture'):
            with CostInvocationRecorder(self.pp['metadata'],'setup_restore',latest_name='restore_receipt.json',clock=clock) as second:
                with second.stage('load'):
                    clock.advance(4);raise RuntimeError('fixture interruption')
        receipt=read_json(second.path)
        self.assertFalse(receipt['active']);self.assertEqual(receipt['status'],'failed')
        self.assertTrue(receipt['timing_complete']);self.assertTrue(receipt['incomplete_work'])
        tables=cost_tables(self.config,[]);metrics={x['metric']:x['value'] for x in tables['cost_summary']}
        self.assertEqual(metrics['setup_and_verification_observed_seconds_lower_bound'],21.)
        self.assertEqual(len([x for x in tables['cost_sources'] if x['source_kind']=='setup_invocation']),3)

    def test_external_historical_learning_is_visible_but_not_new_campaign_work(self):
        self.config['native_learning']['saved_assets_manifest']={'assets':[{'receipt':{
            'training_instance_id':'historical','status':'completed','elapsed_seconds_observed':100.,
            'physical_steps':50,'imagined_steps':80,'optimizer_updates':4}}]}
        tables=cost_tables(self.config,[]);metrics={x['metric']:x['value'] for x in tables['cost_summary']}
        self.assertEqual(metrics['observed_named_work_seconds_lower_bound'],0.)
        self.assertEqual(metrics['physical_environment_steps_observed_lower_bound'],0.)
        self.assertTrue(tables['cost_native_learning'][0]['external_historical_asset'])
        self.assertEqual(tables['cost_native_learning'][0]['observed_seconds_lower_bound'],100.)

    def test_preflight_cache_preserves_original_timing_and_records_each_call(self):
        clock=Clock()
        class Subject:
            model_id='development_cost_fixture';identity={'development_fixture':True}
            staged_manifest=base_staged_manifest={'development_fixture':True}
            def verify_restore(self,config):
                clock.advance(5)
                return {k:True for k in ('real_checkpoint','restored_tensors_verified',
                    'instrumented_policy_equivalence','observation_dependence','carry_reset')}|{'physical_probe_steps':3}
        def replay(_):clock.advance(7);return {'passed':True,'physical_probe_steps':4}
        with patch('crafter_revision.cost_analysis.time.monotonic',side_effect=clock), \
             patch('crafter_revision.environment.validate_environment_replay',side_effect=replay), \
             patch('crafter_revision.campaign.hardware',return_value={'hardware_id':'fixture'}), \
             patch('crafter_revision.campaign.package_source_id',return_value='fixture'), \
             patch('crafter_revision.campaign.workload_plan',return_value={'all_tester_job_count':0,'maximum_common_physical_executions':0}):
            campaign=Campaign(self.config,subject=Subject())
            first=campaign.preflight()['verification'];second=campaign.preflight()['verification']
        self.assertEqual(first['verification_seconds'],12.)
        self.assertEqual(second['verification_seconds'],12.)
        self.assertEqual(second['verification_call_seconds'],0.)
        self.assertTrue(second['verification_reused'])
        tables=cost_tables(self.config,[]);metrics={x['metric']:x['value'] for x in tables['cost_summary']}
        self.assertEqual(metrics['setup_and_verification_observed_seconds_lower_bound'],12.)
        self.assertEqual(metrics['physical_environment_steps_observed_lower_bound'],7.)
        self.assertEqual(len([x for x in tables['cost_sources'] if x['source_kind']=='setup_invocation']),2)

    def test_restore_segments_staging_loading_publication_and_reuses_resident_subject(self):
        clock=Clock()
        class Subject:
            model_id='development_restore_cost_fixture';identity={'development_fixture':True}
            def synchronize(self):clock.advance(1)
        subject=Subject()
        def inventory(*args):clock.advance(2);return {'inventory':'fixture'}
        def stage(*args):clock.advance(3);return {'staged':'fixture'}
        def load(*args,**kwargs):clock.advance(6);return subject
        def publish(*args):clock.advance(4)
        with patch('crafter_revision.cost_analysis.time.monotonic',side_effect=clock), \
             patch('crafter_revision.campaign.inventory',side_effect=inventory), \
             patch('crafter_revision.campaign.stage_inference',side_effect=stage), \
             patch('crafter_revision.campaign.publish_inference_cache',side_effect=publish), \
             patch('crafter_revision.dreamer.DreamerSubject.load',side_effect=load) as loader, \
             patch('crafter_revision.campaign.hardware',return_value={'hardware_id':'fixture'}):
            campaign=Campaign(self.config)
            self.assertIs(campaign.restore(),subject)
            self.assertIs(campaign.restore(),subject)
        self.assertEqual(loader.call_count,1)
        latest=read_json(self.pp['metadata']/'restore_receipt.json')
        self.assertEqual(latest['load_seconds'],7.)
        self.assertEqual([x['duration_seconds'] for x in latest['segments']],[5.,7.,4.])
        self.assertEqual(latest['elapsed_seconds_observed'],16.)
        self.assertEqual(len(list((self.pp['metadata']/'cost_invocations'/'setup_restore').glob('*.json'))),1)

    def test_fault_panel_marks_inactive_context_time_and_reads_only_needed_trace_keys(self):
        clock=Clock();contexts={};trace_keys=[]
        config=deepcopy(self.config);config['conditions']=['clean','sham'];config['reference']['validation_worlds']=1
        class Subject:model_id='development_cost_fixture'
        class Context:
            def __init__(self,condition):self.condition=condition;self.cost=CostLedger();self.saved=None
            def evaluate(self,*args,**kwargs):
                with self.cost.scope('physical_agent_execution'):clock.advance(2)
                return {'episode_id':kwargs['key'],'case_id':'fixture_case','oracle_eligible':True,'failure':False,
                    'initial_state_fingerprint':'same','action_sequence_hash':'same','activation':{}}
            def load_trace(self,row,keys=None):
                trace_keys.append(keys);clock.advance(1)
                return {'actions':np.asarray([1]),'state_fingerprints':np.asarray(['a','b'])}
            def checkpoint(self,state):
                with self.cost.scope('persistence'):clock.advance(1)
            def set_status(self,status):clock.advance(.1)
            def close(self):self.saved=self.cost.snapshot()
        def context(job,stage):
            value=Context(job['condition']);contexts[job['condition']]=value;return value
        with patch('crafter_revision.persistence.time.perf_counter',side_effect=clock):
            campaign=Campaign(config,subject=Subject());campaign._ctx=context
            result=campaign.validate_fault_panel()
        self.assertEqual(len(result['pairs']),1)
        self.assertTrue(all(keys==['actions','state_fingerprints'] for keys in trace_keys))
        active=sum(sum(v for k,v in ctx.saved['exclusive_seconds'].items() if k!='validation_context_idle') for ctx in contexts.values())
        self.assertAlmostEqual(active,clock.value)
        self.assertGreater(sum(ctx.saved['exclusive_seconds']['validation_context_idle'] for ctx in contexts.values()),0)


if __name__=='__main__':unittest.main()
