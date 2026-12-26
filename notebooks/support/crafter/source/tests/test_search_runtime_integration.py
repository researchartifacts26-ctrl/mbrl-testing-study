"""Exercise actual journals/artifact publication/RuntimeContext with fixture physics.

No test fixture can pass the production Dreamer restore gate.
"""
from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from crafter_revision.config import settings
from crafter_revision.runtime import RuntimeContext
from crafter_revision.search import run_framework
from crafter_revision.util import digest

class SimulatedDisconnection(Exception):pass

class FixtureSubject:
    model_id='DEVELOPMENT_CHECKPOINT'
    identity={'development_fixture':True}
    capabilities={'policy_gradient':True}
    def synchronize(self):pass


def runner(subject,case,config,condition,trace_path,on_step):
    length=len(case['action_prefix']) if case.get('setup_only') else int(config['episode']['max_steps'])
    base=(case['world_seed']%100)/100.;prefix=case['action_prefix']
    values=np.tile([.8,.8,.8,.8,base,.5,0.,0.],(length+1,1))
    values[:,7]=np.arange(length+1)/config['episode']['max_steps']
    values[:,4]=np.mod(base+np.arange(length+1)*.03+sum(prefix)*.001,1)
    values[-1,0]=0. if prefix and prefix[-1]==0 else .6
    crash=values[-1,0]==0;ret=(base+sum(prefix)*.01)*10-(1 if case.get('observation_transform') else 0)
    arrays={'semantic_state_features':values,'actions':np.asarray((prefix+[1]*length)[:length]),
            'proposed_actions':np.ones(length,dtype=int),'rewards':np.full(length,ret/max(1,length)),
            'state_fingerprints':np.asarray([digest({'world':case['world_seed'],'i':i,'prefix':prefix[:i]}) for i in range(length+1)]),
            'action_probabilities':np.full((length,17),1/17)}
    np.savez_compressed(trace_path,**arrays);on_step({'step':length})
    return {'case':case,'return':ret,'policy_return':ret,'valid':True,'failure':bool(crash),
            'failure_types':['death'] if crash else [],'length':length,'final_health':float(values[-1,0]*9),
            'prefix_steps':len(prefix),'achievements':{},'oracle_eligible':not case.get('setup_only',False),
            'process_error':None,'environment_id':'DEVELOPMENT_ENV','behaviour':values[-1].tolist(),
            'coverage_features':values[-1].tolist(),'cost':{'environment_steps':length,'imagined_steps':0,'optimizer_updates':0}}

class RuntimeSearchIntegration(unittest.TestCase):
    def make(self,name,budget=10,root=None):
        root=Path(root or tempfile.mkdtemp());config=settings(project_root=str(root/'drive'),local_work_root=str(root/'local'),
               development_fixture=True,episode={'max_steps':12,'horizon_change_justification':'development fixture only','prefix_max_steps':4},
               budgets={'physical_evaluations':budget,'change_justification':'development fixture only'})
        config['frameworks'][name].update({'initialization_executions':4,'components':2,'hidden':8,'output':8,
                                          'initial_fit_steps':3,'tune_fit_steps':2,'diffusion_steps':5,'tuning_interval':2,'normal_refresh':1})
        job={'framework':name,'condition':'clean','tester_rep':1,'job_id':'fixture_'+name,
             'identity':{'model_id':'DEVELOPMENT_CHECKPOINT','development_fixture':True,'framework':name}}
        ctx=RuntimeContext(config,job,FixtureSubject(),lambda **kw:None,episode_runner=runner)
        return ctx
    def normalized(self,ctx):
        return [(r['result']['episode_id'],r['result']['case'],r['result']['return']) for r in ctx.journal.requests.values()]
    def test_qd_selective_trace_runtime(self):
        ctx=self.make('QD-Testing',6)
        original=ctx.load_trace;requests=[]
        def tracked(row,keys=None):
            requests.append(keys)
            return original(row,keys=keys)
        ctx.load_trace=tracked
        run_framework(ctx);ctx.close()
        self.assertEqual(len(ctx.journal.requests),6)
        self.assertTrue(requests)
        self.assertTrue(all(keys==('semantic_state_features',) for keys in requests))
    def test_real_context_search_resumption_and_charge(self):
        for name in ['QD-Testing','MDPFuzz','CureFuzz','GMBT','NR-RL','MDPMorph']:
            with self.subTest(framework=name):
                import torch;torch.set_num_threads(1)
                original=self.make(name);run_framework(original);original.close()
                interrupted=self.make(name);old_evaluate=interrupted.evaluate
                def fail_after_commit(*args,**kwargs):
                    result=old_evaluate(*args,**kwargs)
                    if len(interrupted.journal.requests)==6:raise SimulatedDisconnection()
                    return result
                interrupted.evaluate=fail_after_commit
                with self.assertRaises(SimulatedDisconnection):run_framework(interrupted)
                resumed=RuntimeContext(interrupted.config,interrupted.job,FixtureSubject(),lambda **kw:None,episode_runner=runner)
                run_framework(resumed,copy.deepcopy(resumed.journal.state));resumed.close()
                self.assertEqual(self.normalized(original),self.normalized(resumed))
                self.assertEqual(len(resumed.journal.attempts),10)
                self.assertEqual(resumed.journal.state['cursor'],10)
                self.assertTrue(all(r['result']['development_fixture'] for r in resumed.journal.requests.values()))
                if name=='CureFuzz':self.assertGreater(resumed.cost.snapshot()['exclusive_seconds']['tester_fitting'],0)
    def test_real_context_unsupported_gate_preserves_evidence(self):
        for name in ['STARLA','pi-Fuzz']:
            ctx=self.make(name);run_framework(ctx);receipt=ctx.close()
            self.assertEqual(receipt['status'],'scientifically_inapplicable')
            self.assertEqual(receipt['committed_episodes'],0)
    def test_sbf_successful_reference_genetic_and_performance_paths(self):
        ctx=self.make('SBF',26)
        ctx.config['frameworks']['SBF'].update({'dfs_executions':4,'boundary_executions':2,'safety_executions':2,'fuzz_executions':4,'fuzz_population':2})
        def goal_runner(subject,case,config,condition,path,on_step):
            result=runner(subject,case,config,condition,path,on_step)
            with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
            if len(arrays['semantic_state_features'])>=3:
                arrays['semantic_state_features'][2:,6]=1/22
                result['achievements']={'collect_wood':1}
            np.savez_compressed(path,**arrays)
            return result
        ctx.episode_runner=goal_runner
        run_framework(ctx);ctx.close()
        self.assertIsNotNone(ctx.journal.state['reference'])
        self.assertGreater(len(ctx.journal.state['fittest']),0)
        self.assertTrue(any(d['claim']=='sbf_reference_dominates_policy_return' for d in ctx.journal.decisions))
        self.assertTrue(all('positive_reward' in x and 'negative_reward' in x and 'visited_states' in x for x in ctx.journal.state['fittest']))
    def test_dlbt_actual_runtime_and_calibration_artifact(self):
        ctx=self.make('DLBT',4)
        reference_job=copy.deepcopy(ctx.job);reference_job['job_id']='fixture_reference';reference_job['framework']='reference_collection';reference_job['tester_rep']=0
        reference=RuntimeContext(ctx.config,reference_job,FixtureSubject(),lambda **kw:None,stage='reference',episode_runner=runner)
        rows=[]
        for i in range(6):
            rows.append(reference.evaluate({'world_seed':i,'agent_seed':i,'max_steps':12,'action_prefix':[0 if i%2==0 else 1]},key='ref/'+str(i),role='calibration'))
        reference.close()
        ctx.reference_provider=lambda *_a,**_kw:{'rows':rows,'role':'calibration','dataset_split_id':'DEVELOPMENT_ONLY','model_id':ctx.model_id}
        run_framework(ctx);ctx.close()
        self.assertEqual(len(ctx.journal.requests),4)
        self.assertTrue(Path(ctx.journal.state['model_artifact']['path']).is_dir())
        cases=[d['result']['case'] for d in ctx.journal.requests.values()]
        self.assertTrue(all(c.get('max_setup_steps',0)>0 and c.get('setup_controller') for c in cases))
    def test_real_context_final_episode_feedback_recovery(self):
        original=self.make('QD-Testing',6);old=original.evaluate
        def stop(*a,**kw):
            result=old(*a,**kw)
            if len(original.journal.requests)==6:raise SimulatedDisconnection()
            return result
        original.evaluate=stop
        with self.assertRaises(SimulatedDisconnection):run_framework(original)
        resumed=RuntimeContext(original.config,original.job,FixtureSubject(),lambda **kw:None,episode_runner=runner)
        run_framework(resumed,copy.deepcopy(resumed.journal.state));resumed.close()
        self.assertEqual(resumed.journal.state['cursor'],6)
        self.assertIsNone(resumed.journal.state['pending'])
        self.assertEqual(len(resumed.journal.attempts),6)

if __name__=='__main__':unittest.main()
