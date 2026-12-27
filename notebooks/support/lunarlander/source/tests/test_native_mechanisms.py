"""Development fixtures. These never certify the user's missing checkpoint."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch
from lunar_revision.native_learning import (make_job_spec, default_learning_settings, ensure_learning_asset,
                                            load_asset_network, fuzzy_membership, identity)
from lunar_revision.native_statistics import (SequentialPermutation, fuzzy_trend, paired_binary_evidence,
                                              linear_fqi_cusum)
from lunar_revision.native_frameworks import native_plan, finalize_mutation_records, run_native


class TinyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rep=torch.nn.Linear(8,6)
        self.dyn=torch.nn.Linear(10,6)
        self.value=torch.nn.Linear(6,5)
        self.reward=torch.nn.Linear(6,5)
        self.policy=torch.nn.Linear(6,4)
    def initial_inference(self,x):
        h=torch.tanh(self.rep(x.flatten(1)))
        return self.value(h),self.reward(h)*0,self.policy(h),h
    def recurrent_inference(self,h,a):
        one=torch.nn.functional.one_hot(a.flatten(),4).float()
        h=torch.tanh(self.dyn(torch.cat([h,one],1)))
        return self.value(h),self.reward(h),self.policy(h),h


class FixtureSubject:
    def __init__(self):
        torch.manual_seed(7)
        self.network=TinyNetwork();self.device="cpu";self.training_reward_scale=1/3
        self.config=SimpleNamespace(observation_shape=(1,1,8),stacked_observations=0,
                                    support_size=2,action_space=list(range(4)),discount=0.95)
        self.models=SimpleNamespace(support_to_scalar=lambda x,s:(torch.softmax(x,-1)*torch.arange(-s,s+1)).sum(-1))
        self.subject_manifest={"subject_id":"DEVELOPMENT_FIXTURE", "identity":{"checkpoint_sha256":"fixture", "source_id":"fixture"},
                               "cold_load_seconds":0,"device":"cpu"}
    def clone_network(self):return copy.deepcopy(self.network)
    def run_episode(self,case,**kw):
        rng=np.random.default_rng(case["seed"]);net=kw["network"]
        physical=rng.normal(0,0.1,(5,8)).astype(np.float32);observed=[];rewards=[];policies=[];values=[]
        actions=[0,1,2,3];obsfn=kw.get("observation_transform");rewfn=kw.get("reward_transform")
        observed.append(obsfn(physical[0],0) if obsfn else physical[0])
        for i,a in enumerate(actions):
            with torch.no_grad():v,r,p,h=net.initial_inference(torch.tensor(observed[-1]).reshape(1,1,1,8))
            policies.append(torch.softmax(p,-1).flatten().tolist());values.append(float(self.models.support_to_scalar(v,2)))
            rewards.append(rewfn(physical[i],a,physical[i+1],float(a)) if rewfn else a/3)
            observed.append(obsfn(physical[i+1],i+1) if obsfn else physical[i+1])
        return {"trace":{"observations":np.asarray(observed).tolist(),"actions":actions,"rewards":rewards,
                          "base_rewards":[a/3 for a in actions],"visit_distributions":policies,"root_values":values},
                "terminated":True,"process_error":None,"outcome":{"terminated":True}}


class NativeMechanismTests(unittest.TestCase):
    def test_identity_ignores_hardware_and_load_time(self):
        s=FixtureSubject();a=make_job_spec(s.subject_manifest,{},17)
        bmanifest=copy.deepcopy(s.subject_manifest);bmanifest["cold_load_seconds"]=99;bmanifest["device"]="cuda"
        b=make_job_spec(bmanifest,{},17)
        self.assertEqual(a["training_instance_id"],b["training_instance_id"])
        c=make_job_spec(bmanifest,{},18)
        self.assertNotEqual(a["training_instance_id"],c["training_instance_id"])

    def test_native_resume_equivalence_and_nei_prefix_reuse(self):
        subject=FixtureSubject()
        settings={**default_learning_settings(),"training_episodes":2,"updates_per_episode":2,
                  "batch_size":2,"unroll_steps":2,"td_steps":2,"checkpoint_updates":1}
        spec=make_job_spec(subject.subject_manifest,settings,219)
        with tempfile.TemporaryDirectory() as d:
            complete=ensure_learning_asset(subject,spec,Path(d)/"uninterrupted",allow_new_learning=True)
            partial=ensure_learning_asset(subject,spec,Path(d)/"resumed",stop_after_updates=1,allow_new_learning=True)
            self.assertEqual(partial["status"],"incomplete_bounded_probe")
            resumed=ensure_learning_asset(subject,spec,Path(d)/"resumed",allow_new_learning=True)
            a=load_asset_network(subject,complete).state_dict();b=load_asset_network(subject,resumed).state_dict()
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            self.assertTrue(resumed["timing_incomplete"])
            nei_spec=make_job_spec(subject.subject_manifest,settings,219,mutation={"operator":"NEI","fraction":0.5})
            nei=ensure_learning_asset(subject,nei_spec,Path(d)/"uninterrupted",allow_new_learning=True)
            self.assertEqual(nei["episodes"],1)
            self.assertEqual(nei["prefix_reused_from"],spec["training_instance_id"])
            self.assertEqual(nei["additional_native_training_seconds"],0.0)
            self.assertFalse(all(torch.equal(a[k],subject.network.state_dict()[k]) for k in a))

    def test_adastop_resume_and_constant_null(self):
        a=SequentialPermutation(3,4,499,0.05,9)
        a.add_block([[1,2,3],[1,2,3]])
        b=SequentialPermutation(3,4,499,0.05,9);b.load_state(a.state_dict())
        self.assertEqual(a.add_block([[2,3,4],[2,3,4]]),b.add_block([[2,3,4],[2,3,4]]))
        for _ in range(2):r=a.add_block([[2,2,2],[2,2,2]])
        self.assertEqual(r["decisions"],["no_difference_detected"])

    def test_fuzzy_membership_and_trend(self):
        refs=np.zeros((2,8));refs[1,0]=1
        policy={"reference_states":refs.tolist(),"intended_actions":[0,1],"scales":[1]*8}
        state,step=fuzzy_membership(refs,[0,0],policy)
        np.testing.assert_allclose(state,[1,1]);np.testing.assert_allclose(step,[1,0])
        self.assertFalse(fuzzy_trend([1,.9,.8,.7],3)["native_pass"])
        self.assertTrue(fuzzy_trend([0,.2,.4,.6],3)["native_pass"])

    def test_muprl_native_counts_and_population_duplicates(self):
        binary=paired_binary_evidence([False]*20,[True]*20)
        self.assertTrue(binary["native_pair_killed"])
        row={"framework":"RLMutation","operator":{"operator":"RN"},"training_block":1,"tester_rep":1,
             "original_training_id":"original","mutant_training_id":"mutant","original_mean_return":1.,"mutant_mean_return":0.}
        report=finalize_mutation_records([row,row],10)
        self.assertEqual(report[0]["independent_pairs"],1)
        self.assertEqual(report[0]["status"],"population_pending")

    def test_cusum_rejects_survivor_filter_and_missing_support(self):
        short={"observations":np.zeros((5,8)).tolist(),"actions":[0]*4,"rewards":[0]*4}
        r=linear_fqi_cusum([short,short],{"window_steps":8},1)
        self.assertEqual(r["status"],"inconclusive_short_trajectory")
        unsupported={"observations":np.zeros((17,8)).tolist(),"actions":[0]*16,"rewards":[0]*16}
        r=linear_fqi_cusum([unsupported]*4,{"window_steps":16},1)
        self.assertEqual(r["status"],"inconclusive_FQI_or_support")

    def test_workload_uses_exact_config_and_explicit_native_caps(self):
        config={"episode_budget":500,"base_seed":7,"tester_repetitions":10,
                "native":{"episodes_per_job":10,"updates_per_job":100,"batch_size":16,"training_blocks":10}}
        p=native_plan(config,FixtureSubject().subject_manifest)
        self.assertEqual(p["unique_jobs"][0]["spec"]["learning"]["training_episodes"],10)
        self.assertEqual(p["unique_jobs"][0]["spec"]["learning"]["batch_size"],16)
        self.assertGreater(p["native_evaluation_caps"]["RLMutation"],500)
        self.assertGreater(p["maximum_total_learning_episodes"],p["unique_selfplay_episodes"])

    def test_six_native_dispatch_paths_on_declared_fixture(self):
        class Context:
            def __init__(self,root,method):
                self.subject=FixtureSubject();self.framework=method;self.condition="clean";self.tester_rep=1
                self.seed=719;self.budget=1000;self.calls=0;self.rng=np.random.default_rng(self.seed)
                self.native_asset_root=Path(root)/"native_assets";self.progress=lambda **kwargs:None
                self.config={"base_seed":32,"episode_budget":500,"tester_repetitions":10,
                    "profile_frozen":True,"allow_native_learning":True,
                    "native":{"episodes_per_job":3,"updates_per_job":3,"batch_size":2,
                              "unroll_steps":1,"td_steps":2,"checkpoint_every_updates":1,
                              "training_blocks":10,"active_training_blocks":[1]}}
                self.framework_config={"scores_per_arm_per_look":2,"permutations":99,
                    "auxiliary_trajectories":2,"window_steps":8,"bootstrap_samples":99,
                    "intended_policies":1,"reference_states":2,"reference_episodes":1,
                    "adaptation_restarts":1,"evaluation_episodes":2,"max_points":2,
                    "max_boundary_points":2,"suite_size":2,"candidate_pool_size":4,
                    "reference_replay_cases":2,"predictor_epochs":2}
                self.decisions=[];self.state=None
                if method=="AdaStop":self.budget=8
            @property
            def remaining(self):return self.budget-self.calls
            def execute(self,case,role="search",controller=None,**kwargs):
                self.calls+=1
                result=self.subject.run_episode(case,network=(controller or {}).get("network",self.subject.network))
                result.update({"return":2.,"failure":False,"oracle_eligible":True,"terminated":True,"truncated":False,
                               "episode_id":f"fixture_{self.calls}","observations":result["trace"]["observations"]})
                return result
            def checkpoint(self,state):self.state=copy.deepcopy(state)
            def decision(self,row):self.decisions.append(copy.deepcopy(row))
            def calibration(self,kind,builder,identity):return builder()
        with tempfile.TemporaryDirectory() as root:
            for method in ("AdaStop","CUSUM-RL","F-Oracle","AlphaTest","RLMutation","μPRL"):
                with self.subTest(method=method):
                    ctx=Context(root,method)
                    result=run_native(method,ctx)
                    self.assertEqual(result["framework"],method)
                    self.assertTrue(ctx.decisions)
                    json.dumps(result,allow_nan=False)


if __name__=="__main__":unittest.main()
