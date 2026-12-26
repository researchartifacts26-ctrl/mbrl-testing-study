"""Development-only deterministic tests; no real Dreamer checkpoint claim."""
from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from crafter_revision._search_common import digest, CaseCodec
from crafter_revision.search_basic import run_qd,run_mdpfuzz,OnlineGaussianMixture,sequence_log_density
from crafter_revision.search_models import choose_setup_action,reachability_controller,_mosa_select
from crafter_revision.search_oracles import run_nr,run_mdpmorph,run_pi_fuzz,run_sbf,apply_nr_heuristic

class Interrupted(Exception):pass

class FixtureContext:
    def __init__(self,framework,budget=10,seed=10,root=None):
        self.framework=framework;self.condition='clean';self.rep=1;self.run_id='fixture_'+framework;self.model_id='DEVELOPMENT_FIXTURE'
        self.config={'development_fixture':True,'episode':{'max_steps':12,'prefix_max_steps':4,'action_count':17},
                     'frameworks':{framework:{'initialization_executions':4,'components':2,'dfs_executions':3,'fuzz_executions':2,'boundary_executions':2}}}
        self.rng=np.random.default_rng(seed);self.budget=budget;self.rows={};self.traces={};self.decisions=[];self.status=None
        self.latest_state=None;self.saved_rng=None;self.fail_after=None;self.failed=False;self.commits=0
        self.workdir=Path(root or tempfile.mkdtemp());self.artifacts=self.workdir/'artifacts';self.artifacts.mkdir(exist_ok=True)
        self.subject=SimpleNamespace(capabilities={'policy_gradient':True})
    @property
    def remaining(self):return self.budget-len(self.rows)
    @property
    def exhausted(self):return self.remaining<=0
    def checkpoint(self,state,decisions=None):
        json.dumps(state,allow_nan=False)
        self.latest_state=copy.deepcopy(state);self.saved_rng=copy.deepcopy(self.rng.bit_generator.state)
        self.decisions.extend(copy.deepcopy(decisions or []));self.commits+=1
    def heartbeat(self,**fields):pass
    def emit_decision(self,d):self.decisions.append(copy.deepcopy(d))
    def set_status(self,status,reason=None):self.status=(status,reason)
    def evaluate(self,case,*,key,role='search',parent_id=None,metadata=None,subject=None):
        if key in self.rows:return copy.deepcopy(self.rows[key])
        if self.exhausted:raise AssertionError('Budget exceeded')
        base=(int(case['world_seed'])%100)/100
        prefix=case.get('action_prefix',[]);length=len(prefix) if case.get('setup_only') else 12
        v=np.tile([.8,.8,.8,.8,base,.5,0.,0.],(length+1,1));v[:,7]=np.arange(length+1)/12
        v[:,4]=np.mod(base+np.arange(length+1)*.03+sum(prefix)*.001,1)
        if prefix and prefix[-1]==0:v[-1,0]=0.
        else:v[-1,0]=.6
        crash=bool(v[-1,0]==0);ret=(base+sum(prefix)*.01)*10
        if case.get('observation_transform'):ret-=1
        cid=digest(case);row={'episode_id':digest({'key':key,'case':case}), 'case_id':cid,'case':copy.deepcopy(case),'valid':True,
                            'return':ret,'policy_return':ret,'failure':crash,'failure_types':['death'] if crash else [],'length':length,
                            'achievements':{},'oracle_eligible':not case.get('setup_only',False),'process_error':None,
                            'trace_path':key,'coverage_features':v[-1].tolist(),'behaviour':v[-1].tolist()}
        self.traces[key]={'semantic_state_features':v,'actions':np.asarray((prefix+[1]*length)[:length]),
                          'rewards':np.full(length,ret/max(1,length)),'action_probabilities':np.full((length,17),1/17)}
        self.rows[key]=copy.deepcopy(row)
        if self.fail_after==len(self.rows) and not self.failed:self.failed=True;raise Interrupted('After durable episode before feedback')
        return row
    def load_trace(self,row):return self.traces[row['trace_path']]
    def reference_dataset(self,*args,**kwargs):return {'rows':[],'role':'calibration'}
    def prepare(self,kind,identity,builder):
        aid=digest({'kind':kind,'identity':identity});out=self.artifacts/aid
        if not out.exists():out.mkdir();builder(out)
        return {'path':str(out),'artifact_id':aid,'identity':identity,'reused':False}

class SearchTests(unittest.TestCase):
    def test_selective_semantic_trace_reader_and_legacy_context(self):
        from crafter_revision._search_common import states
        class Selective:
            def __init__(self):self.requested=[]
            def load_trace(self,row,keys=None):
                self.requested.append(keys)
                self_outer.assertEqual(keys,('semantic_state_features',))
                return {'semantic_state_features':np.ones((3,8))}
        self_outer=self;selected=Selective()
        self.assertEqual(states(selected,{}).shape,(3,8))
        self.assertEqual(states(selected,{}).shape,(3,8))
        legacy=FixtureContext('QD-Testing');row=legacy.evaluate({'world_seed':3,'agent_seed':2,'max_steps':12,'action_prefix':[]},key='fixture')
        self.assertEqual(states(legacy,row).shape,(13,8))
    def test_case_codec_exact_roundtrip(self):
        c=FixtureContext('QD-Testing');case={'world_seed':2**30+200,'agent_seed':66,'max_steps':12,'action_prefix':[0,16,5],'observation_transform':None}
        for onehot in [False,True]:
            codec=CaseCodec(c,onehot);self.assertEqual(case,codec.decode(codec.encode(case),66))
    def test_qd_interrupted_equivalence(self):
        first=FixtureContext('QD-Testing');run_qd(first)
        interrupted=FixtureContext('QD-Testing');interrupted.fail_after=5
        with self.assertRaises(Interrupted):run_qd(interrupted)
        interrupted.rng.bit_generator.state=copy.deepcopy(interrupted.saved_rng)
        run_qd(interrupted,interrupted.latest_state)
        self.assertEqual(first.rows,interrupted.rows)
        self.assertEqual(first.latest_state,interrupted.latest_state)
        self.assertEqual(len(interrupted.rows),10)
    def test_mdpfuzz_probe_interrupted_equivalence(self):
        first=FixtureContext('MDPFuzz',14);run_mdpfuzz(first)
        second=FixtureContext('MDPFuzz',14);second.fail_after=4
        with self.assertRaises(Interrupted):run_mdpfuzz(second)
        second.rng.bit_generator.state=copy.deepcopy(second.saved_rng)
        run_mdpfuzz(second,second.latest_state)
        self.assertEqual(first.rows,second.rows);self.assertEqual(first.latest_state,second.latest_state)
        self.assertTrue(any(x['claim']=='mdpfuzz_sensitivity' for x in first.decisions))
    def test_final_pending_execution_feedback_is_recovered(self):
        first=FixtureContext('QD-Testing',6);run_qd(first)
        second=FixtureContext('QD-Testing',6);second.fail_after=6
        with self.assertRaises(Interrupted):run_qd(second)
        second.rng.bit_generator.state=copy.deepcopy(second.saved_rng)
        run_qd(second,second.latest_state)
        self.assertEqual(first.latest_state,second.latest_state)
        self.assertEqual(second.latest_state['cursor'],6)
    def test_gmm_state_continuation(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(20,3));g=OnlineGaussianMixture(x[:3],.01,.001)
        g.update(x[:10]);saved=g.state_dict();clone=OnlineGaussianMixture(x[:3],.01,.001);clone.load_state(saved)
        g.update(x[10:]);clone.update(x[10:]);np.testing.assert_array_equal(g.log_density(x),clone.log_density(x))
    def test_nr_pair_costs_and_missing_denominator(self):
        ctx=FixtureContext('NR-RL',7);run_nr(ctx)
        self.assertEqual(len(ctx.rows),6)
        pairs=[d for d in ctx.decisions if d['claim']=='nr_observation_robustness'];self.assertEqual(len(pairs),3)
        self.assertTrue(all(len(d['evidence_episode_ids'])==2 for d in pairs))
    def test_mdpmorph_exact_repetition(self):
        ctx=FixtureContext('MDPMorph',6);run_mdpmorph(ctx)
        verdicts=[x for x in ctx.decisions if x['claim']=='mdpmorph_MR4_observed_trajectory_repeatability']
        self.assertEqual(len(verdicts),3);self.assertTrue(all(x['native_alarm'] is False for x in verdicts))
    def test_pi_fuzz_refuses_unproved_relaxation(self):
        ctx=FixtureContext('pi-Fuzz');run_pi_fuzz(ctx)
        self.assertEqual(len(ctx.rows),0);self.assertEqual(ctx.status[0],'scientifically_inapplicable')
    def test_sbf_exhausted_dfs_not_bad_state_claim(self):
        ctx=FixtureContext('SBF');run_sbf(ctx)
        self.assertEqual(len(ctx.rows),3);self.assertEqual(ctx.status[0],'inconclusive')
        self.assertIsNone(ctx.latest_state['reference'])
    def test_attack_does_not_modify_input(self):
        image=np.full((8,8,3),100,dtype=np.uint8);original=image.copy()
        y=apply_nr_heuristic(image,{'magnitude':'space','direction':'opposite','epsilon':.1},np.random.default_rng(2))
        np.testing.assert_array_equal(image,original);self.assertTrue((y<image).all())
    def test_dlbt_nearest_observation_and_target_handover(self):
        initial=[2,2,2,2,0,0,0,0];target=[0,2,2,2,0,0,0,0]
        model={'initial':'a','states':{'a':{'label':':'.join(map(str,initial)),'bins':initial,'transitions':{'3':[{'target':'b','probability':1.}]}},
                                     'b':{'label':':'.join(map(str,target)),'bins':target,'transitions':{}}}}
        controller=reachability_controller(model,'low_health',10)
        out=choose_setup_action(controller,[.9,.9,.9,.9,0,0,0,0]);self.assertEqual(out['action'],3)
        # One observed transition advances the physical elapsed-time witness.
        end=choose_setup_action(controller,[.1,.9,.9,.9,0,0,0,1/540],out['state']);self.assertTrue(end['target_reached'])
    def test_mosa_preserves_objective_extremes(self):
        pop=[{'objectives':[0,5,5]},{'objectives':[5,0,5]},{'objectives':[5,5,0]},{'objectives':[6,6,6]}]
        selected=_mosa_select(pop,3);self.assertEqual(selected,pop[:3])

if __name__=='__main__':unittest.main()

class NeuralTesterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
    def test_rnd_target_fixed_optimizer_resume(self):
        from crafter_revision.search_basic import RND
        p={'hidden':8,'output':8,'learning_rate':.001,'l2':.0001};ctx=FixtureContext('CureFuzz')
        x=np.random.default_rng(1).normal(size=(12,8));rnd=RND(8,p,11)
        before={k:v.clone() for k,v in rnd.target.state_dict().items()}
        rnd.observe(x[:6],ctx);saved=rnd.save();clone=RND(8,p,11);clone.load(saved)
        a=rnd.observe(x[6:],ctx);b=clone.observe(x[6:],ctx)
        self.assertEqual(a,b);self.assertEqual(rnd.save(),clone.save())
        for key,value in rnd.target.state_dict().items():np.testing.assert_array_equal(before[key].numpy(),value.numpy())
    def test_curefuzz_interrupted_equivalence(self):
        from crafter_revision.search_basic import run_curefuzz
        first=FixtureContext('CureFuzz',10);first.config['frameworks']['CureFuzz'].update({'hidden':8,'output':8})
        run_curefuzz(first)
        second=FixtureContext('CureFuzz',10);second.config['frameworks']['CureFuzz'].update({'hidden':8,'output':8});second.fail_after=6
        with self.assertRaises(Interrupted):run_curefuzz(second)
        second.rng.bit_generator.state=copy.deepcopy(second.saved_rng);run_curefuzz(second,second.latest_state)
        self.assertEqual(first.rows,second.rows);self.assertEqual(first.latest_state,second.latest_state)
    def test_diffusion_guidance_has_actual_gradient(self):
        from crafter_revision.search_models import DiffusionGenerator
        p={'diffusion_steps':5,'learning_rate':.0003};d=DiffusionGenerator(4,p,111)
        rng=np.random.default_rng(6);paths=[d.sample(rng)[1] for _ in range(3)]
        before={k:v.detach().clone() for k,v in d.net.state_dict().items()}
        result=d.novelty_update(paths,[.2,.6,.9],.1)
        self.assertGreater(result['gradient_norm'],0)
        self.assertTrue(any(not np.array_equal(before[k].numpy(),v.detach().numpy()) for k,v in d.net.state_dict().items()))
    def test_gmbt_interrupted_generation_equivalence(self):
        from crafter_revision.search_models import run_gmbt
        params={'initialization_executions':4,'initial_fit_steps':3,'tune_fit_steps':2,'diffusion_steps':5,'tuning_interval':2,'normal_refresh':1}
        first=FixtureContext('GMBT',10);first.config['frameworks']['GMBT'].update(params);run_gmbt(first)
        second=FixtureContext('GMBT',10);second.config['frameworks']['GMBT'].update(params);second.fail_after=6
        with self.assertRaises(Interrupted):run_gmbt(second)
        second.rng.bit_generator.state=copy.deepcopy(second.saved_rng);run_gmbt(second,second.latest_state)
        self.assertEqual(first.rows,second.rows)
        self.assertEqual(first.latest_state['fit_version'],second.latest_state['fit_version'])
        self.assertGreaterEqual(first.latest_state['fit_version'],2)
    def test_indago_genuine_history_fit_path(self):
        from crafter_revision.search_models import run_indago
        ctx=FixtureContext('Indago',4);ctx.config['frameworks']['Indago'].update({'epochs':3,'hc_steps':2,'neighbors':2})
        ref=FixtureContext('REFERENCE',80)
        for i in range(80):
            case={'world_seed':i*1223,'agent_seed':i,'max_steps':12,'action_prefix':[0 if i%2==0 else 1],'observation_transform':None}
            ref.evaluate(case,key='history/'+str(i))
        rows=list(ref.rows.values())
        for i,row in enumerate(rows):row['training_episode_index']=i
        ctx.traces.update(ref.traces)
        ctx.reference_dataset=lambda *a,**kw:{'rows':rows,'role':'learning_history','dataset_split_id':'DEVELOPMENT_ONLY','training_identity':{'development_fixture':True}}
        run_indago(ctx)
        self.assertEqual(len(ctx.rows),4);self.assertIn('predictor_artifact',ctx.latest_state)
        diagnostic=json.loads((Path(ctx.latest_state['predictor_artifact']['path'])/'diagnostics.json').read_text())
        self.assertGreater(diagnostic['held_out_training_groups'],0)
    def test_actual_ioalergia_pipeline(self):
        from crafter_revision.search_models import run_dlbt
        ctx=FixtureContext('DLBT',4);ref=FixtureContext('REFERENCE',6)
        for i in range(6):
            ref.evaluate({'world_seed':i,'agent_seed':i,'max_steps':12,'action_prefix':[0 if i%2==0 else 1]},key='ref/'+str(i))
        ctx.traces.update(ref.traces)
        ctx.reference_dataset=lambda *a,**kw:{'rows':list(ref.rows.values()),'role':'calibration','dataset_split_id':'DEVELOPMENT_ONLY'}
        run_dlbt(ctx)
        self.assertEqual(len(ctx.rows),4);self.assertIn('model_artifact',ctx.latest_state)
        model=json.loads((Path(ctx.latest_state['model_artifact']['path'])/'model.json').read_text())
        self.assertEqual(model['source'],'IOAlergia/AALpy');self.assertGreater(len(model['states']),1)
