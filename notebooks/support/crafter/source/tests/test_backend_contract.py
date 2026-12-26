"""Development contracts; BF16 verification tests also use ml_dtypes and JAX."""
import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from crafter_revision.environment import task_oracle,image_block_features
from crafter_revision.native_backend import (TransitionMutator,fuzzy_reward,_operator_configuration,
                                             _manifest_digest,_verify_origin_manifest_identity,_verify_manifest_files,
                                             NativeSnapshotStore)
from crafter_revision.dreamer import (_export_inference_cache,_tensor_hash,_json_hash,_hash_bytes,
    _finite_array_allclose,_finite_tree_allclose,_read_inference_arrays,
    CheckpointEvidenceError,read_agent_checkpoint,DreamerSubject)


class BackendContractTests(unittest.TestCase):
    def observation(self,image_value,reward,terminal=False):
        return {'image':np.full((2,2,3),image_value,np.uint8),'reward':np.float32(reward),
                'is_first':np.bool_(False),'is_last':np.bool_(terminal),'is_terminal':np.bool_(terminal)}

    def test_missing_terminal_defect_does_not_overwrite_truth(self):
        real=self.observation(3,1,True)
        op=TransitionMutator([{'operator':'MTS','probability':1}],9)
        faulty=op.apply(0,self.observation(1,0),real)
        self.assertTrue(real['is_terminal']);self.assertFalse(faulty['is_terminal'])
        self.assertTrue(faulty['is_last']);self.assertEqual(op.changed_counts['MTS'],1)
        self.assertTrue(op.examples[0]['terminal_before']);self.assertFalse(op.examples[0]['terminal_after'])

    def test_repeat_keeps_successor_reward_pair_together(self):
        op=TransitionMutator([{'operator':'R','probability':1}],4)
        first=op.apply(0,None,self.observation(11,2))
        second=op.apply(0,first,self.observation(22,7))
        self.assertTrue(np.array_equal(second['image'],first['image']))
        self.assertEqual(float(second['reward']),2)
        self.assertEqual(op.counts['R'],1)

    def test_missing_state_update_can_be_active_without_changed_pixels(self):
        op=TransitionMutator([{'operator':'MSU','probability':1}],4)
        first=self.observation(7,0)
        same=op.apply(0,first,self.observation(7,1))
        changed=op.apply(0,same,self.observation(9,1))
        self.assertEqual(op.counts['MSU'],2)
        self.assertEqual(op.changed_counts['MSU'],1)
        self.assertTrue(np.all(changed['image']==7))

    def test_fuzzy_reward_uses_actual_reference_action_and_compact_support(self):
        policy={'reference_states':[[0.,0.],[2.,0.]],'intended_actions':[1,2],
                'feature_scale':[1.,1.],'minimum_reference_separation':2.,'reward_min':-1.,'reward_max':0.}
        self.assertEqual(fuzzy_reward(policy,[0,0],1),0)
        self.assertEqual(fuzzy_reward(policy,[0,0],2),-1)
        self.assertEqual(fuzzy_reward(policy,[1,0],1),-1)
        self.assertAlmostEqual(fuzzy_reward(policy,[.5,0],1),-.5)

    def test_image_features_preserve_exact_declared_block_means(self):
        image=np.zeros((64,64,3),np.uint8);image[:16,:16,0]=255
        features=image_block_features(image)
        self.assertEqual(features.shape,(48,));self.assertEqual(features[0],1)
        self.assertEqual(float(features.sum()),1)

    def test_nei_budget_is_not_reduced_again_in_backend(self):
        raw={'agent':{'horizon':333,'imag_loss':{'actent':.0003},'slowvalue':{'rate':.02,'every':1}}}
        changed,*_= _operator_configuration(raw,[{'operator':'NEI','fraction':.5}],'from_start')
        self.assertEqual(raw,changed)

    def test_gamma_transformation_and_exact_no_discount_are_distinct(self):
        raw={'agent':{'horizon':333}}
        changed,model_only,*_= _operator_configuration(raw,[{'operator':'SDF','value':.95}],'continuation')
        self.assertAlmostEqual(1-1/changed['agent']['horizon'],.95)
        raw2,model_only,*_= _operator_configuration(raw,[{'operator':'NDF'}],'continuation')
        self.assertEqual(1-1/model_only['horizon'],1.)
        self.assertEqual(raw2,raw)
        json.dumps(raw2,allow_nan=False)

    def test_task_truncation_is_not_itself_a_failure(self):
        evidence={'oracle_eligible':True,'achievements':{'collect_wood':1},'final_health':9,
                  'terminated':False,'truncated':True,'length':540,'last_achievement_step':500,'return':.9}
        verdict=task_oracle(evidence)
        self.assertFalse(verdict['failure']);self.assertIn('time_limit',verdict['failure_types'])
        evidence['oracle_eligible']=False
        self.assertIsNone(task_oracle(evidence)['failure'])

    def test_inference_recovery_needs_no_native_pickle_but_checks_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);config=folder/'config.yaml';config.write_text('agent: example\n')
            params={'enc/a':np.arange(6,dtype=np.float32),'dyn/a':np.ones(3,np.float32),'pol/a':np.zeros(2,np.float32)}
            path=folder/'acting.npz';np.savez(path,**params)
            descriptors={k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':_tensor_hash(v)} for k,v in params.items()}
            metadata={'format':'dreamer_cdf57090_acting_npz_v1','artifact_id':'fixture',
                'source_files':{'original/config.yaml':_hash_bytes(config)},
                'cache_size_bytes':path.stat().st_size,'cache_sha256':_hash_bytes(path),
                'tensor_descriptors':descriptors,'tensor_identity':_json_hash(descriptors)}
            manifest=folder/'manifest.json';manifest.write_text(json.dumps(metadata))
            staged={'inference_only':True,'inference_cache_manifest':str(manifest),'config_path':str(config),'artifact_id':'fixture'}
            actual,_,reused=_export_inference_cache(staged,{},None)
            self.assertTrue(reused);self.assertTrue(np.array_equal(actual['enc/a'],params['enc/a']))
            with path.open('ab') as stream:stream.write(b'broken')
            with self.assertRaises(CheckpointEvidenceError):_export_inference_cache(staged,{},None)

    def test_changed_origin_manifest_cannot_reuse_frozen_training_identity(self):
        manifest={'checkpoint_dir':'/external/committed','provenance':'μPRL original','files':[]}
        job={'scientific_identity':{'origin':{'source_training_manifest':{'manifest_sha256':_manifest_digest(manifest)}}}}
        _verify_origin_manifest_identity(job,'source_training_manifest',manifest)
        with self.assertRaises(CheckpointEvidenceError):
            _verify_origin_manifest_identity(job,'source_training_manifest',{**manifest,'checkpoint_dir':'/another/agent'})

    def test_native_pickle_is_hash_verified_during_same_stream_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);path=folder/'agent.pkl';(folder/'done').write_bytes(b'')
            value={'params':{'enc/a':np.arange(200000,dtype=np.float32)},'counters':{'updates':1,'actions':2,'batches':1}}
            with path.open('wb') as stream:pickle.dump(value,stream,protocol=5)
            expected={str(path.resolve()):_hash_bytes(path)}
            actual=read_agent_checkpoint(folder,expected)
            np.testing.assert_array_equal(actual['params']['enc/a'],value['params']['enc/a'])
            with path.open('ab') as stream:stream.write(b'undeclared trailing change')
            with self.assertRaises(CheckpointEvidenceError):read_agent_checkpoint(folder,expected)

    def test_native_input_corruption_and_unlisted_replay_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);first=folder/'chunk.npz';first.write_bytes(b'first genuine input')
            manifest={'files':[{'path':str(first),'sha256':_hash_bytes(first),'size_bytes':first.stat().st_size}]}
            _verify_manifest_files(manifest,[first])
            second=folder/'unlisted.npz';second.write_bytes(b'unfrozen input')
            with self.assertRaises(CheckpointEvidenceError):_verify_manifest_files(manifest,[first,second])
            first.write_bytes(b'other changed input')
            with self.assertRaises(CheckpointEvidenceError):_verify_manifest_files(manifest,[first])

    def test_snapshot_retention_preserves_two_valid_commits_and_skips_incomplete_folder(self):
        # File-retention fixture only: genuine learner recovery is checked by the
        # separately supplied real-author-API development program.
        with tempfile.TemporaryDirectory() as tmp:
            store=NativeSnapshotStore(tmp)
            chunk=SimpleNamespace(data={'image':np.zeros((4,2,2,3),np.uint8)},length=1,size=4,time='fixture',succ='next')
            replay=SimpleNamespace(chunks={'chunk':chunk},refs={},items={},fifo=[],itemid=0,current={},streams={},metrics={},online=False,sampler=None)
            agent=SimpleNamespace(save=lambda:{'params':{'enc/test':np.zeros(1,np.float32)},'counters':{'updates':0}})
            state={'training_instance_id':'retention_development_fixture','physical_steps':0,'updates':0,'elapsed_seconds_observed':0.0}
            with patch('crafter_revision.native_backend._snapshot_sampler',return_value={'kind':'explicit_test_fixture'}), \
                 patch.dict('sys.modules',{'cloudpickle':pickle}):
                first=store.save(agent,replay,state)
                store.dirty.add('chunk');second=store.save(agent,replay,state)
                (Path(tmp)/'checkpoint_000003').mkdir()
                store.dirty.add('chunk');third=store.save(agent,replay,state)
            self.assertEqual(third['generation'],4)
            self.assertFalse(Path(first['checkpoint_dir']).exists())
            self.assertTrue(Path(second['checkpoint_dir']).is_dir())
            self.assertTrue(Path(third['checkpoint_dir']).is_dir())
            self.assertTrue((Path(tmp)/'checkpoint_000003').is_dir())
            self.assertEqual(json.loads((Path(tmp)/'previous.json').read_text()),second)
            self.assertEqual(json.loads((Path(tmp)/'latest.json').read_text()),third)
            self.assertFalse((Path(tmp)/'replay_chunks/chunk/000001.npz').exists())
            self.assertTrue((Path(tmp)/'replay_chunks/chunk/000002.npz').exists())


class DTypeVerificationContractTests(unittest.TestCase):
    """Small detached-array/mock-carry tests, never real checkpoint evidence."""
    @classmethod
    def setUpClass(cls):
        try:
            import jax
            from ml_dtypes import bfloat16
        except ImportError as exc:
            raise unittest.SkipTest('BF16 contracts require the declared JAX/ml_dtypes dependencies.') from exc
        cls.jax=jax;cls.bfloat16=bfloat16

    def test_bfloat16_comparison_preserves_source_dtype_and_bits(self):
        expected=np.asarray([0,.5,-2,32],self.bfloat16);observed=expected.copy()
        before=(expected.dtype,expected.tobytes(),observed.dtype,observed.tobytes())
        self.assertTrue(_finite_array_allclose(expected,observed))
        self.assertEqual(before,(expected.dtype,expected.tobytes(),observed.dtype,observed.tobytes()))
        observed[-1]=33
        self.assertFalse(_finite_array_allclose(expected,observed))
        for dtype in (np.float16,np.float32,np.float64):
            a=np.asarray([1.,2.],dtype);b=a.copy();b[-1]+=dtype(.001)
            self.assertTrue(_finite_array_allclose(a,b,atol=.002))
            self.assertFalse(_finite_array_allclose(a,b,atol=.00001))

    def test_comparison_rejects_broadcasting_and_original_dtype_changes(self):
        a=np.ones((2,1),self.bfloat16)
        self.assertFalse(_finite_array_allclose(a,np.ones((2,),self.bfloat16)))
        self.assertFalse(_finite_array_allclose(a,a.astype(np.float32)))
        self.assertFalse(_finite_array_allclose(np.asarray(1,np.float32),np.asarray([1],np.float32)))
        self.assertFalse(_finite_array_allclose(np.asarray([1],np.int32),np.asarray([1],np.int64)))

    def test_integer_and_boolean_comparison_is_exact_despite_tolerances(self):
        for dtype,value in ((np.int64,2**60),(np.uint64,2**63)):
            a=np.asarray([value],dtype);b=np.asarray([value+1],dtype)
            self.assertTrue(_finite_array_allclose(a,a.copy()))
            self.assertFalse(_finite_array_allclose(a,b,rtol=1,atol=1e20))
        self.assertTrue(_finite_array_allclose(np.asarray([True,False]),np.asarray([True,False])))
        self.assertFalse(_finite_array_allclose(np.asarray([True]),np.asarray([False]),atol=2))

    def test_matching_nonfinite_leaves_never_pass_verification(self):
        for dtype in (self.bfloat16,np.float16,np.float32,np.float64):
            for value in (np.nan,np.inf,-np.inf):
                with self.subTest(dtype=str(dtype),value=value):
                    a=np.asarray([value],dtype)
                    self.assertFalse(_finite_array_allclose(a,a.copy()))
                    self.assertFalse(_finite_array_allclose(a,np.asarray([0],dtype)))
        self.assertFalse(_finite_array_allclose(np.asarray(['unsupported']),np.asarray(['unsupported'])))

    def test_tree_comparison_checks_keys_nesting_and_every_leaf(self):
        state=np.asarray([[1,2]],self.bfloat16);action=np.asarray([3],np.int32)
        expected=({'state':state},{'action':action})
        self.assertTrue(_finite_tree_allclose(expected,copy.deepcopy(expected),self.jax.tree))
        alternatives=[({'other_key':state},{'action':action}),
                      [{'state':state},{'action':action}],
                      ({'state':{'nested':state}},{'action':action}),
                      ({'state':state},{'action':np.asarray([4],np.int32)}),
                      ({'state':state},{'action':action,'extra':action})]
        for observed in alternatives:
            with self.subTest(observed=str(observed)):
                self.assertFalse(_finite_tree_allclose(expected,observed,self.jax.tree))

    def _subject(self,*,bad_recurrent_structure=False,bad_reset=False):
        # Only the callable model is mocked; exercise the actual reset, action
        # feedback, dtype-safe verification and fingerprint implementations.
        subject=DreamerSubject.__new__(DreamerSubject)
        subject.jax=self.jax;subject.params={};subject.config={}
        subject.development_fixture=True;subject.tensor_identity='mock_contract_only'
        subject.checkpoint_metadata={'source_checkpoint_counters':{'updates':1}}
        initial_calls=[0]
        def initial(params,seed):
            initial_calls[0]+=1
            value=initial_calls[0] if bad_reset else 0
            return ({},{'deter':np.full((1,2),value,self.bfloat16)}, {},
                    {'action':np.asarray([0],np.int32)})
        def step(params,seed,carry,obs,*,instrumented=False):
            value=int(np.asarray(self.jax.device_get(obs['image']))[0,0,0,0])
            state=np.full((1,2),value+1,self.bfloat16)
            key='wrong_key' if instrumented and bad_recurrent_structure and not bool(obs['is_first'][0]) else 'deter'
            action={'action':np.asarray([value%17],np.int32)}
            next_carry=({}, {key:state}, {}, action)
            probabilities=np.ones((1,17),np.float32);probabilities[0,0]+=value
            probabilities/=probabilities.sum()
            out={'probabilities':probabilities,'projection':np.zeros((1,32),np.float32),
                 'activation':np.zeros(9,np.float32),'posterior':state,'deter':state}
            return next_carry,action,out
        subject._initial=initial
        subject._original=lambda params,seed,carry,obs:step(params,seed,carry,obs)
        subject._instrument=lambda params,seed,carry,obs,*args:step(params,seed,carry,obs,instrumented=True)
        subject.reset(123)
        return subject

    def _restore_report(self,subject):
        class ImageEnvironment:
            def reset(self):self.value=1;return np.full((64,64,3),self.value,np.uint8)
            def step(self,action):
                self.value+=1
                return np.full((64,64,3),self.value,np.uint8),0.,False,{}
            def close(self):pass
        with patch('crafter_revision.environment.make_environment',side_effect=lambda *args:ImageEnvironment()):
            return subject.verify_restore()

    def test_both_verification_gates_accept_finite_bfloat16_and_preserve_reset(self):
        subject=self._subject();before=subject.carry_fingerprint()
        images=[np.full((64,64,3),x,np.uint8) for x in (1,2)]
        first=subject.verify_checkpoint(images)
        self.assertTrue(first['instrumented_policy_equivalence'])
        self.assertEqual(before,subject.carry_fingerprint())
        result=self._restore_report(subject)
        self.assertTrue(result['instrumented_policy_equivalence'])
        self.assertTrue(result['execution_context_update']);self.assertTrue(result['carry_reset'])
        self.assertFalse(result['production_checkpoint_verified'])
        self.assertEqual(str(subject.carry[1]['deter'].dtype),'bfloat16')
        self.assertEqual(subject.action_index,0);self.assertEqual(subject.episode_seed,0)

    def test_recurrent_gate_rejects_changed_structure_with_same_leaf_count(self):
        result=self._restore_report(self._subject(bad_recurrent_structure=True))
        self.assertTrue(result['instrumented_policy_equivalence'])
        self.assertFalse(result['execution_context_update']);self.assertTrue(result['carry_reset'])

    def test_carry_reset_gate_rejects_changed_bfloat16_state(self):
        result=self._restore_report(self._subject(bad_reset=True))
        self.assertTrue(result['instrumented_policy_equivalence'])
        self.assertTrue(result['execution_context_update']);self.assertFalse(result['carry_reset'])

    def _device_subject(self):
        subject=self._subject()
        # Real device leaves make eager scalar indexing exercise the enabled
        # transfer guard; the lightweight model remains a contract fixture.
        initial=subject._initial;original=subject._original;instrument=subject._instrument
        subject._initial=lambda *args:self.jax.device_put(initial(*args))
        subject._original=lambda *args:self.jax.device_put(original(*args))
        subject._instrument=lambda *args:self.jax.device_put(instrument(*args))
        subject.reset(123)
        return subject

    def test_transfer_guard_preflight_and_policy_reads_use_explicit_transfers(self):
        with self.jax.transfer_guard('disallow'):
            action=self.jax.device_put(np.asarray([2],np.int32))
            # This is the exact old preflight expression and must stay blocked.
            with self.assertRaisesRegex(Exception,'Disallowed host-to-device transfer'):
                self.jax.device_get(action[0])
            self.assertEqual(int(self.jax.device_get(action)[0]),2)
            subject=self._device_subject();result=self._restore_report(subject)
            self.assertTrue(result['instrumented_policy_equivalence'])
            self.assertTrue(result['execution_context_update']);self.assertTrue(result['carry_reset'])
            self.assertFalse(result['production_checkpoint_verified'])
            before=subject.carry_fingerprint()
            target=subject.policy_reference_action(np.full((64,64,3),2,np.uint8))
            self.assertEqual(target,0);self.assertEqual(before,subject.carry_fingerprint())
            self.assertEqual(self.jax.config.jax_transfer_guard,'disallow')

    def test_transfer_guard_gradient_stages_scalars_and_preserves_context(self):
        import jax.numpy as jnp
        subject=self._device_subject();seen_types=[]
        def gradient(image,params,seed,carry,target,is_first,kind,magnitude):
            seen_types.append((str(target.dtype),target.aval.weak_type,str(is_first.dtype),is_first.aval.weak_type))
            return jnp.ones_like(image)*(target+jnp.where(is_first,1,2))
        subject._gradient=self.jax.jit(gradient,static_argnums=(6,7))
        expected_target=self.jax.core.get_aval(2);expected_first=self.jax.core.get_aval(True)
        image=np.full((64,64,3),2,np.uint8)
        with self.jax.transfer_guard('disallow'):
            before=subject.carry_fingerprint()
            explicit=subject.policy_gradient(image,target_action=2)
            self.assertTrue(np.array_equal(explicit,np.full(image.shape,3,np.float32)))
            automatic=subject.policy_gradient(image)
            self.assertTrue(np.array_equal(automatic,np.full(image.shape,1,np.float32)))
            self.assertEqual(before,subject.carry_fingerprint())
            subject.act(image,is_first=True);subject.observe_executed_action(3)
            recurrent_before=subject.carry_fingerprint()
            recurrent=subject.policy_gradient(image,target_action=2)
            self.assertTrue(np.array_equal(recurrent,np.full(image.shape,4,np.float32)))
            self.assertEqual(recurrent_before,subject.carry_fingerprint())
            self.assertEqual(self.jax.config.jax_transfer_guard,'disallow')
        self.assertEqual(seen_types,[(str(expected_target.dtype),expected_target.weak_type,
                                     str(expected_first.dtype),expected_first.weak_type)])

    def test_bfloat16_native_import_and_both_existing_cache_paths_preserve_exact_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);config=folder/'config.yaml';config.write_text('agent: example\n')
            checkpoint=folder/'checkpoint';checkpoint.mkdir();(checkpoint/'done').write_bytes(b'')
            params={'enc/a':np.asarray([0,-0.,.5,-2,1e20],self.bfloat16),
                    'dyn/a':np.asarray([[.25,.75]],self.bfloat16),'pol/a':np.asarray([1,2],np.float32)}
            value={'params':params,'counters':{'updates':1,'actions':2,'batches':1}}
            with (checkpoint/'agent.pkl').open('wb') as stream:pickle.dump(value,stream,protocol=5)
            files=[config,checkpoint/'done',checkpoint/'agent.pkl']
            staged={'config_path':str(config),'checkpoint_dir':str(checkpoint),'artifact_id':'bf16_contract_fixture',
                    'files':[{'path':str(p),'sha256':_hash_bytes(p),'size_bytes':p.stat().st_size} for p in files]}
            settings={'backend':{'inference_cache_dir':str(folder/'cache')}}
            imported,metadata,reused=_export_inference_cache(staged,settings,None)
            self.assertFalse(reused)
            cache_dir=folder/'cache'/staged['artifact_id'];weights=cache_dir/'acting.npz'
            cache_hash=_hash_bytes(weights)
            with np.load(weights,allow_pickle=False) as arrays:self.assertEqual(arrays['enc/a'].dtype,np.dtype('V2'))
            with patch('crafter_revision.dreamer.read_agent_checkpoint',side_effect=AssertionError('No repeated native load')):
                warmed,warm_metadata,warm_reused=_export_inference_cache(staged,settings,None)
                recovery={'inference_only':True,'inference_cache_manifest':str(cache_dir/'manifest.json'),
                          'config_path':str(config),'artifact_id':staged['artifact_id']}
                recovered,recovered_metadata,recovered_reused=_export_inference_cache(recovery,{},None)
            self.assertTrue(warm_reused);self.assertTrue(recovered_reused)
            self.assertEqual(metadata,warm_metadata);self.assertEqual(metadata,recovered_metadata)
            self.assertEqual(cache_hash,_hash_bytes(weights))
            for actual in (imported,warmed,recovered):
                for name,original in params.items():
                    self.assertEqual(actual[name].dtype,original.dtype)
                    self.assertEqual(_tensor_hash(actual[name]),_tensor_hash(original))
            # The existing device gate remains an independent exact check.
            subject=DreamerSubject.__new__(DreamerSubject);subject.jax=self.jax
            subject._install_params(recovered,recovered_metadata)
            self.assertEqual(subject.tensor_identity,metadata['tensor_identity'])
            incorrect=copy.deepcopy(metadata);incorrect['tensor_descriptors']['enc/a']['sha256']='0'*64
            incorrect['tensor_identity']=_json_hash(incorrect['tensor_descriptors'])
            other=DreamerSubject.__new__(DreamerSubject);other.jax=self.jax
            with self.assertRaises(CheckpointEvidenceError):other._install_params(recovered,incorrect)

    def test_bfloat16_cache_decoder_rejects_malformed_or_unauthorized_descriptors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'acting.npz';value=np.asarray([1,2],self.bfloat16);np.savez(path,**{'enc/a':value})
            descriptor={'shape':[2],'dtype':'bfloat16','sha256':_tensor_hash(value)}
            variants=[{'enc/a':{**descriptor,'shape':[1,2]}},
                      {'enc/a':{**descriptor,'dtype':'float16'}},
                      {'enc/a':{**descriptor,'dtype':'|V2'}},
                      {'enc/a':{**descriptor,'sha256':'invalid'}},
                      {'enc/a':{'shape':[2],'dtype':'bfloat16'}},
                      {'other_key':descriptor}]
            for descriptors in variants:
                with self.subTest(descriptors=descriptors):
                    metadata={'tensor_descriptors':descriptors,'tensor_identity':_json_hash(descriptors)}
                    with self.assertRaises(CheckpointEvidenceError):_read_inference_arrays(path,metadata)
            metadata={'tensor_descriptors':{'enc/a':descriptor},'tensor_identity':'wrong_identity'}
            with self.assertRaises(CheckpointEvidenceError):_read_inference_arrays(path,metadata)


if __name__=='__main__':unittest.main()
