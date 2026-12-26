"""Development fixtures only: no claim the historical user checkpoint was run."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from lunar_revision.io import digest, save_envelope, load_envelope, write_json, IntegrityError
from lunar_revision.persistence import UnitStore
from lunar_revision.context import ExperimentContext
from lunar_revision.config import default_config, FRAMEWORKS, planned_units
from lunar_revision.analysis import apfd_from_detection_matrix, analyze, holm_adjust


class FixtureSubject:
    def __init__(self):self.calls=0
    def run_episode(self,case,condition="clean",policy_seed=0,**kwargs):
        self.calls+=1
        fail=case["seed"]%2==0
        return {"return":100. if not fail else -100.,"failure":fail,"oracle_eligible":True,
                "labels":["crash"] if fail else ["landing_success"],"observations":np.zeros((3,8)),
                "actions":[0,2],"rewards":[0.,-100. if fail else 100.],"terminated":True,"truncated":False,
                "outcome":{"historical_failure_return50":fail},"reset_evidence":{"seed":case["seed"]}}


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.config=default_config();self.config["local_work_root"]=str(self.root/"local")
        self.config["project_root"]=str(self.root);self.config["episode_budget"]=3
        self.unit={"framework":"QD-Testing","condition":"clean","tester_rep":1,"unit_id":"unitfixture"}
        self.identity={**self.unit,"subject_id":"fixture","source_id":"fixture"}
    def tearDown(self):self.tmp.cleanup()
    def context(self,subject=None):
        store=UnitStore(self.root/"units"/self.unit["unit_id"],self.identity)
        return ExperimentContext(self.config,subject or FixtureSubject(),store,lambda *a,**kw:None,self.unit,self.root)

    def test_safe_arrays_and_nonfinite_rejection(self):
        p=self.root/"data.json.gz";x={"x":np.arange(8).reshape(2,4),"t":(1,2),"keys":{1:True}}
        save_envelope(p,x);y=load_envelope(p)
        self.assertTrue(np.array_equal(x["x"],y["x"]));self.assertEqual(y["t"],(1,2));self.assertEqual(y["keys"],{1:True})
        with self.assertRaises(ValueError):save_envelope(p,{"invalid":float("nan")})

    def test_episode_commit_before_feedback_replays_without_execution(self):
        subject=FixtureSubject();ctx=self.context(subject)
        seed=int(ctx.rng.integers(1000));first=ctx.execute({"seed":seed,"parameters":{}})
        # Simulated loss before algorithm feedback checkpoint. Recovery restores
        # the earlier RNG and consumes the existing immutable episode exactly.
        again=self.context(subject);self.assertEqual(int(again.rng.integers(1000)),seed)
        replay=again.execute({"seed":seed,"parameters":{}})
        self.assertEqual(subject.calls,1);self.assertTrue(replay["replayed"])
        self.assertEqual(first["episode_id"],replay["episode_id"])
        again.checkpoint({"completed":1})
        resumed=self.context(subject);self.assertEqual(resumed.state,{"completed":1});self.assertEqual(resumed.cursor,1)

    def test_incompatible_request_and_identity_rejected(self):
        ctx=self.context();ctx.execute({"seed":2,"parameters":{}})
        with self.assertRaises(IntegrityError):self.context().execute({"seed":3,"parameters":{}})
        with self.assertRaises(IntegrityError):UnitStore(ctx.store.root,{**self.identity,"subject_id":"different"})

    def test_interrupted_physics_attempt_not_agent_failure(self):
        class Interrupt(FixtureSubject):
            def run_episode(self,*a,**kw):raise KeyboardInterrupt()
        ctx=self.context(Interrupt())
        with self.assertRaises(KeyboardInterrupt):ctx.execute({"seed":2,"parameters":{}})
        restored=self.context();self.assertEqual(restored.attempts[0]["status"],"interrupted_unknown_outcome")
        self.assertIsNone(restored.attempts[0]["agent_failure"]);self.assertEqual(restored.physical_remaining,2)

    def test_no_process_error_as_task_failure(self):
        class Broken(FixtureSubject):
            def run_episode(self,*a,**kw):raise FloatingPointError("fixture nonfinite")
        result=self.context(Broken()).execute({"seed":1,"parameters":{}})
        self.assertIsNone(result["failure"]);self.assertFalse(result["common_eligible"])

    def test_apfd_cost_units_and_undetected_faults(self):
        mat=[[True,False],[False,True],[False,False]]
        a=apfd_from_detection_matrix(mat,[1,1,1],["f1","f2"],["t1","t2","t3"])
        b=apfd_from_detection_matrix(mat,[1000,1000,1000],["f1","f2"],["t1","t2","t3"])
        self.assertAlmostEqual(a["apfd"],2/3);self.assertAlmostEqual(a["apfdc"],a["apfd"])
        self.assertAlmostEqual(a["apfdc"],b["apfdc"])
        self.assertIsNone(apfd_from_detection_matrix([[True,False]],[1],["f1","f2"],["t1"])["apfd"])

    def test_holm_all_pairs_family(self):
        adjusted=holm_adjust([.01,.04,.03]);self.assertEqual(adjusted,[.03,.06,.06])

    def test_analysis_is_readonly_and_repetition_specific(self):
        ctx=self.context();ctx.execute({"seed":2,"parameters":{}});ctx.checkpoint({"completed":1})
        ctx.store.finish({"complete":True,"status":"complete"})
        write_json(self.root/"expected_units.json",[self.unit])
        before=ctx.store.head_path.read_bytes()
        result=analyze(self.root,repetitions=[1],output_root=self.root/"review")
        self.assertEqual(ctx.store.head_path.read_bytes(),before)
        self.assertEqual(result["completed_units"],1)
        self.assertTrue(result["diagnostic_zip"].endswith("rep_01.zip"))

    def test_exact_eighteen_registry_and_no_random_testing_row(self):
        self.assertEqual(len(FRAMEWORKS),18);self.assertNotIn("RandomTesting",FRAMEWORKS)
        self.assertEqual({u["framework"] for u in planned_units(default_config())},set(FRAMEWORKS))


if __name__=="__main__":unittest.main()
