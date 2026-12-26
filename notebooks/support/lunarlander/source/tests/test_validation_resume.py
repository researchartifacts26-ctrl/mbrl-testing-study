"""Boundary regressions: completed primary work and independent validation."""
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lunar_revision.campaign import run_campaign, study_root, validate_counterfactuals
from lunar_revision.config import default_config
from lunar_revision.context import ExperimentContext
from lunar_revision.io import IntegrityError, digest, load_envelope, save_envelope
from lunar_revision.persistence import UnitStore


class SubjectFixture:
    subject_manifest = {"subject_id":"development_fixture_only"}
    def __init__(self, failure_mode=None):
        self.calls=[]; self.failure_mode=failure_mode
    def run_episode(self, case, condition="clean", controller=None, **kwargs):
        condition=(controller or {}).get("condition_override",condition)
        self.calls.append(condition)
        if condition=="clean" and self.failure_mode:
            mode=self.failure_mode;self.failure_mode=None
            if mode=="interrupt": raise KeyboardInterrupt("development interruption")
            raise RuntimeError("development validation exception")
        failed=condition!="clean"
        return {"condition":condition,"failure":failed,"oracle_eligible":True,
                "return":-1. if failed else 1.,"steps":1,
                "observations":[[0.]*8,[0.]*8],"actions":[0 if failed else 2],"rewards":[-1. if failed else 1.],
                "reset_evidence":{"seed":case["seed"]},"labels":["crash"] if failed else ["landing_success"]}


class ValidationResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)
        self.cfg=default_config();self.cfg.update(project_root=str(self.path),local_work_root=str(self.path/'local'),
            mode="continue_campaign",selected_repetitions=[1],frameworks=["QD-Testing"],conditions=["reward_sign"],profile_frozen=True,
            stages=["testing","validation"])
        self.cfg['validation']['max_extra_executions_per_unit']=3
        self.unit={"framework":"QD-Testing","condition":"reward_sign","tester_rep":1,"unit_id":"1"*20}
        self.search_calls=0
        self.patches=[patch('lunar_revision.campaign.planned_units',return_value=[self.unit]),
                      patch('lunar_revision.campaign.source_manifest',return_value={'source_id':'fixed_fixture_source'}),
                      patch('lunar_revision.campaign.make_workload_plan',return_value={'fixture':True}),
                      patch('lunar_revision.search_frameworks.run_search',side_effect=self.search)]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()
    def search(self,name,ctx,state=None):
        self.search_calls+=1
        ctx.execute({'seed':73,'parameters':{}})
        ctx.checkpoint({'phase':'finished_development_fixture'})
        return {'complete':True,'status':'complete','framework':name}
    def run_stage(self,subject,stages=None):
        cfg=deepcopy(self.cfg)
        if stages is not None:cfg['stages']=stages
        return run_campaign(cfg,subject,lambda *a,**k:None)
    def primary(self):
        path=study_root(self.cfg)/'units'/self.unit['unit_id']
        head=load_envelope(path/'commit.json.gz')
        return UnitStore(path,head['identity'])
    def attempts(self):
        return load_envelope(study_root(self.cfg)/'validation_units'/self.unit['unit_id']/'physical_attempts.json.gz')

    def test_validation_stage_resumes_without_repeating_completed_primary(self):
        subject=SubjectFixture()
        self.run_stage(subject,['testing'])
        self.assertTrue(self.primary().head['summary']['primary_complete'])
        self.assertFalse(self.primary().head['complete'])
        self.run_stage(subject,['validation'])
        self.assertEqual(self.search_calls,1)
        self.assertEqual(subject.calls,['reward_sign','clean'])
        self.assertTrue(self.primary().head['complete'])
        self.run_stage(subject)
        self.assertEqual(subject.calls,['reward_sign','clean'])

    def test_validation_exception_retains_primary_completion(self):
        subject=SubjectFixture('error')
        self.run_stage(subject)
        self.assertTrue(self.primary().head['summary']['primary_complete'])
        self.assertEqual(self.primary().head['summary']['status'],'validation_blocked')
        self.run_stage(subject,['validation'])
        self.assertEqual(self.search_calls,1)
        self.assertTrue(self.primary().head['complete'])
        self.assertEqual([a['status'] for a in self.attempts()],['process_error','finished'])
        self.assertTrue(all(a['agent_failure'] is None for a in self.attempts()))

    def test_interrupted_validation_is_charged_then_resumed(self):
        subject=SubjectFixture('interrupt')
        with self.assertRaises(KeyboardInterrupt):self.run_stage(subject)
        self.assertTrue(self.primary().head['summary']['primary_complete'])
        self.assertFalse(self.primary().head['complete'])
        self.run_stage(subject,['validation'])
        self.assertEqual(self.search_calls,1)
        self.assertEqual([a['status'] for a in self.attempts()],['interrupted_unknown_outcome','finished'])
        self.assertTrue(self.primary().head['complete'])
        self.assertEqual(self.primary().head['summary']['independent_validation']['physical_attempts'],2)

    def test_interrupted_attempt_consumes_cap_without_hidden_exceedance(self):
        self.cfg['validation']['max_extra_executions_per_unit']=1
        subject=SubjectFixture('interrupt')
        with self.assertRaises(KeyboardInterrupt):self.run_stage(subject)
        self.run_stage(subject,['validation'])
        summary=self.primary().head['summary']
        self.assertFalse(summary['complete']);self.assertTrue(summary['primary_complete'])
        self.assertEqual(summary['independent_validation']['status'],'validation_physical_cap_exhausted')
        self.assertEqual(subject.calls,['reward_sign','clean'])
        self.assertEqual(self.search_calls,1)
        self.run_stage(subject,['validation'])
        self.assertEqual(subject.calls,['reward_sign','clean'])

    def test_hard_termination_started_ledger_preserves_observed_time(self):
        subject=SubjectFixture();self.run_stage(subject,['testing'])
        primary=self.primary();fault=primary.read(0)['result']['episode_id']
        identity=dict(primary.identity,unit_id=primary.identity['unit_id']+'_validation',role='independent_validation')
        path=study_root(self.cfg)/'validation_units'/self.unit['unit_id']
        UnitStore(path,identity)
        save_envelope(path/'physical_attempts.json.gz',[{'index':1,'identity_hash':digest(identity),
            'attempt_id':'simulated_hard_termination','fault_episode_id':fault,'status':'started',
            'observed_seconds_lower_bound':2.5,'completed_steps':20,'agent_failure':None,'timing_complete':False}])
        self.run_stage(subject,['validation'])
        attempts=self.attempts()
        self.assertEqual(attempts[0]['status'],'interrupted_unknown_outcome')
        self.assertEqual(attempts[0]['observed_seconds_lower_bound'],2.5)
        self.assertFalse(attempts[0]['timing_complete'])
        self.assertEqual(len(attempts),2)
        self.assertTrue(self.primary().head['complete'])

    def test_committed_validation_reconciles_started_marker_without_reexecution(self):
        subject=SubjectFixture();self.run_stage(subject)
        attempts=self.attempts();attempts[0]['status']='started'
        path=study_root(self.cfg)/'validation_units'/self.unit['unit_id']/'physical_attempts.json.gz'
        save_envelope(path,attempts)
        primary=self.primary()
        primary.finish({'primary_complete':True,'method_status':'complete','complete':False,'status':'validation_pending'})
        self.run_stage(subject,['validation'])
        self.assertEqual(subject.calls,['reward_sign','clean'])
        self.assertEqual(self.search_calls,1)
        self.assertEqual(self.attempts()[0]['status'],'finished')
        self.assertTrue(self.attempts()[0]['reconciled_from_durable_counterfactual'])
        self.assertTrue(self.primary().head['complete'])


class CallableIdentityTests(unittest.TestCase):
    def test_callable_identity_replay_and_changed_transform_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg=default_config();cfg['local_work_root']=str(root/'local')
            unit={'framework':'QD-Testing','condition':'clean','tester_rep':1,'unit_id':'callable_fixture'}
            identity={**unit,'subject_id':'fixture','source_id':'fixture'};subject=SubjectFixture()
            def context():return ExperimentContext(cfg,subject,UnitStore(root/'unit',identity),lambda *a,**k:None,unit,root)
            with self.assertRaises(ValueError):
                context().execute({'seed':1},observation_transform=lambda s,t:s)
            first=context().execute({'seed':1},observation_transform=lambda s,t:s,observation_transform_id='identity_v1')
            second=context().execute({'seed':1},observation_transform=lambda s,t:s,observation_transform_id='identity_v1')
            self.assertTrue(second['replayed']);self.assertEqual(first['episode_id'],second['episode_id'])
            self.assertEqual(len(subject.calls),1)
            with self.assertRaises(IntegrityError):
                context().execute({'seed':1},observation_transform=lambda s,t:s+1,observation_transform_id='offset_v1')

    def test_validation_does_not_silently_drop_callable_transform(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg=default_config();cfg['local_work_root']=str(root/'local')
            unit={'framework':'QD-Testing','condition':'reward_sign','tester_rep':1,'unit_id':'callable_fixture'}
            identity={**unit,'subject_id':'fixture','source_id':'fixture'};subject=SubjectFixture()
            ctx=ExperimentContext(cfg,subject,UnitStore(root/'unit',identity),lambda *a,**k:None,unit,root)
            ctx.execute({'seed':1},observation_transform=lambda s,t:s,observation_transform_id='identity_v1')
            with self.assertRaisesRegex(IntegrityError,'cannot reconstruct a callable'):
                validate_counterfactuals(ctx)
            self.assertEqual(subject.calls,['reward_sign'])
            self.assertFalse((root/'validation_units'/'callable_fixture'/'physical_attempts.json.gz').exists())


if __name__=='__main__':unittest.main()
