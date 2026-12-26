"""Verified, inference-only DreamerV3 bridge for author commit cdf57090.

No agent is initialized as a replacement for missing weights. A raw author model
is constructed without the author's full learner wrapper, and Ninjax runs with
create=False so a missing tensor is an error. The first real-checkpoint preflight
checks the instrumented policy against the unchanged author policy under exactly
matched carry and PRNG. Full native learning lives in native_backend.py.
"""
from __future__ import annotations

import ast
import copy
import textwrap
import hashlib
import importlib
import inspect
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

from .bootstrap import lock_profile, verify_source


_VERIFIED_CACHE_FILES = set()


class CheckpointEvidenceError(RuntimeError):
    pass


def _hash_bytes(path):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _tensor_hash(array):
    value=np.asarray(array)
    digest=hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _finite_array_allclose(expected,observed,*,rtol=1e-5,atol=1e-6):
    """Compare detached leaves without changing model or carry precision.

    NumPy 1.26 cannot promote ml_dtypes.bfloat16 with allclose's scalar
    tolerances. Float32 represents every finite BF16 value exactly, so only
    these temporary comparison arrays are widened. Shape and original dtype
    must match first; integer and boolean state must match exactly.
    """
    expected=np.asarray(expected);observed=np.asarray(observed)
    if expected.shape!=observed.shape or expected.dtype!=observed.dtype:return False
    if expected.dtype.kind in 'biu':return bool(np.array_equal(expected,observed))
    if str(expected.dtype)=='bfloat16':
        expected=expected.astype(np.float32);observed=observed.astype(np.float32)
    elif expected.dtype.kind not in 'fc':
        return False
    if not np.isfinite(expected).all() or not np.isfinite(observed).all():return False
    return bool(np.allclose(expected,observed,rtol=rtol,atol=atol,equal_nan=False))


def _finite_tree_allclose(expected,observed,tree,*,rtol=1e-5,atol=1e-6):
    """Require the entire carry/action pytree, not just its leaf count."""
    expected_leaves,expected_structure=tree.flatten(expected)
    observed_leaves,observed_structure=tree.flatten(observed)
    return bool(expected_structure==observed_structure and
                len(expected_leaves)==len(observed_leaves) and
                all(_finite_array_allclose(a,b,rtol=rtol,atol=atol)
                    for a,b in zip(expected_leaves,observed_leaves)))


def _read_inference_arrays(path,metadata):
    """Recover existing NPZ tensors, including lossless BF16 storage views.

    NumPy stores the extension dtype as raw V2 in NPY/NPZ. The source-import
    descriptors preserve its actual dtype. Reinterpret those two-byte values
    only when that exact descriptor authorizes BF16, without a numeric cast.
    _install_params still verifies every restored device tensor's exact hash.
    """
    descriptors=metadata.get('tensor_descriptors')
    if not isinstance(descriptors,dict) or not descriptors or _json_hash(descriptors)!=metadata.get('tensor_identity'):
        raise CheckpointEvidenceError('Inference cache tensor descriptors have an invalid identity.')
    with np.load(path,allow_pickle=False) as arrays:
        if len(arrays.files)!=len(descriptors) or set(arrays.files)!=set(descriptors):
            raise CheckpointEvidenceError('Inference cache tensor keys differ from source descriptors.')
        params={}
        for name in arrays.files:
            descriptor=descriptors[name]
            if (not isinstance(descriptor,dict) or set(descriptor)!={'shape','dtype','sha256'} or
                    not isinstance(descriptor['shape'],list) or
                    any(type(x) is not int or x<0 for x in descriptor['shape']) or
                    not isinstance(descriptor['dtype'],str) or
                    not isinstance(descriptor['sha256'],str) or not re.fullmatch(r'[0-9a-f]{64}',descriptor['sha256'])):
                raise CheckpointEvidenceError('Malformed inference tensor descriptor: '+name)
            value=arrays[name]
            if descriptor['dtype']=='bfloat16' and value.dtype==np.dtype('V2'):
                from ml_dtypes import bfloat16
                value=value.view(bfloat16)
            if (list(value.shape)!=descriptor['shape'] or str(value.dtype)!=descriptor['dtype'] or
                    (value.dtype.kind=='V' and str(value.dtype)!='bfloat16')):
                raise CheckpointEvidenceError('Inference cache tensor shape/dtype differs from source: '+name)
            params[name]=value
    return params


class _ArrayUnpickler(pickle.Unpickler):
    """The native author checkpoint is a dict of NumPy arrays and counters."""
    def find_class(self,module,name):
        allowed={
            ('numpy','ndarray'),('numpy','dtype'),
            ('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),
            ('numpy.core.multiarray','scalar'),('numpy._core.multiarray','scalar'),
            ('numpy.core.numeric','_frombuffer'),('numpy._core.numeric','_frombuffer'),
            ('builtins','set'),('builtins','frozenset'),('builtins','slice'),
            ('ml_dtypes','bfloat16'),('numpy','float32'),('numpy','float64'),
        }
        if (module,name) not in allowed:
            raise CheckpointEvidenceError(f'Unexpected checkpoint pickle type {module}.{name}; no fallback restore is permitted.')
        return super().find_class(module,name)


class _HashingReader:
    """Hash the same bytes the native unpickler consumes, without a second read."""
    def __init__(self,stream):self.stream=stream;self.digest=hashlib.sha256()
    def read(self,size=-1):
        data=self.stream.read(size);self.digest.update(data);return data
    def readinto(self,buffer):
        count=self.stream.readinto(buffer)
        if count:self.digest.update(memoryview(buffer)[:count])
        return count
    def readline(self,size=-1):
        data=self.stream.readline(size);self.digest.update(data);return data


def read_agent_checkpoint(directory,expected_hashes=None):
    directory=Path(directory)
    if not (directory/'done').is_file():
        raise CheckpointEvidenceError('Selected native checkpoint lacks the author done marker; it may be an interrupted save.')
    files=[directory/'agent.pkl'] if (directory/'agent.pkl').is_file() else sorted(directory.glob('agent-*.pkl'))
    if not files:
        raise CheckpointEvidenceError('No native agent.pkl or agent-*.pkl checkpoint found in the selected committed directory.')
    merged={'params':{},'counters':None}
    for path in files:
        with path.open('rb') as stream:
            reader=_HashingReader(stream) if expected_hashes is not None else stream
            data=_ArrayUnpickler(reader).load()
            if expected_hashes is not None:
                # Include any trailing bytes in file identity, even though the
                # serializer stops after the single checkpoint object.
                while reader.read(8*1024*1024):pass
                if reader.digest.hexdigest()!=expected_hashes.get(str(path.resolve())):
                    raise CheckpointEvidenceError('Native checkpoint checksum differs from the staged identity: '+path.name)
        if not isinstance(data,dict) or 'params' not in data:
            raise CheckpointEvidenceError(f'{path.name} does not match the cdf57090 params/counters checkpoint format.')
        if merged['params'].keys() & data['params'].keys():
            raise CheckpointEvidenceError('Conflicting parameter keys across checkpoint shards.')
        merged['params'].update(data['params'])
        counters=data.get('counters')
        if counters is not None:
            if merged['counters'] is not None and merged['counters']!=counters:
                raise CheckpointEvidenceError('Inconsistent counters across checkpoint shards.')
            merged['counters']=counters
    if not merged['params'] or merged['counters'] is None:
        raise CheckpointEvidenceError('Checkpoint parameter/counter evidence is incomplete.')
    return merged


def _verified_paths(staged_manifest):
    config_path=Path(staged_manifest['config_path']).resolve()
    directory=Path(staged_manifest['checkpoint_dir']).resolve()
    if not config_path.is_file() or not directory.is_dir():
        raise CheckpointEvidenceError('The staged checkpoint/configuration paths are not available.')
    indexed={str(Path(x['path']).resolve()):x for x in staged_manifest.get('files',[])}
    needed=[config_path,*sorted(directory.glob('agent*.pkl')),directory/'done']
    if not needed[1:-1]:raise CheckpointEvidenceError('Checkpoint contains no agent pickle.')
    for path in needed:
        record=indexed.get(str(path))
        if record is None or not record.get('sha256'):
            raise CheckpointEvidenceError(f'Missing staging hash for {path.name}. Inventory/stage must verify every selected input first.')
        size=record.get('size_bytes',record.get('bytes'))
        if size is not None and path.stat().st_size != int(size):
            raise CheckpointEvidenceError(f'Staged file changed size: {path.name}')
    return config_path,directory,indexed


def _load_config(path):
    from ruamel.yaml import YAML
    value=YAML(typ='safe').load(Path(path).read_text())
    if not isinstance(value,dict) or 'agent' not in value or not isinstance(value['agent'],dict):
        raise CheckpointEvidenceError('Expected native full config.yaml with an agent section; no guessed architecture defaults.')
    required=('seed','jax','batch_size','batch_length','replay_context','report_length')
    missing=[x for x in required if x not in value]
    if missing:raise CheckpointEvidenceError('Recovered config missing required native keys: '+', '.join(missing))
    return value


def acting_config_identity(raw_config):
    agent=raw_config['agent']
    keys=('enc','dyn','dec','policy','policy_dist_disc','policy_dist_cont')
    missing=[k for k in keys if k not in agent]
    if missing:raise CheckpointEvidenceError('Missing acting architecture keys: '+', '.join(missing))
    return {'agent':{k:agent[k] for k in keys},'compute_dtype':raw_config['jax'].get('compute_dtype'),
            'replay_context':raw_config['replay_context']}


def _export_inference_cache(staged, config, heartbeat):
    if staged.get('inference_only'):
        metadata_path=Path(staged['inference_cache_manifest'])
        metadata=json.loads(metadata_path.read_text())
        weights_path=Path(staged.get('inference_weights_path',metadata_path.parent/'acting.npz'))
        if metadata.get('format')!='dreamer_cdf57090_acting_npz_v1':
            raise CheckpointEvidenceError('Unknown staged inference cache format.')
        if staged.get('artifact_id') and metadata.get('artifact_id')!=staged['artifact_id']:
            raise CheckpointEvidenceError('Inference cache artifact identity mismatch.')
        size=weights_path.stat().st_size
        if size!=metadata['cache_size_bytes']:raise CheckpointEvidenceError('Incomplete staged inference weights.')
        stat=weights_path.stat();key=(str(weights_path.resolve()),size,stat.st_mtime_ns,stat.st_ctime_ns,metadata['cache_sha256'])
        if key not in _VERIFIED_CACHE_FILES:
            if _hash_bytes(weights_path)!=metadata['cache_sha256']:
                raise CheckpointEvidenceError('Staged inference weights failed recovery hash validation.')
            _VERIFIED_CACHE_FILES.add(key)
        cfg_hash=_hash_bytes(staged['config_path'])
        if cfg_hash not in metadata['source_files'].values():
            raise CheckpointEvidenceError('Staged inference configuration does not match imported original.')
        params=_read_inference_arrays(weights_path,metadata)
        return params,metadata,True
    config_path,directory,indexed=_verified_paths(staged)
    source_identity={str(p):indexed[str(p)]['sha256'] for p in [config_path,*sorted(directory.glob('agent*.pkl')),directory/'done']}
    if _hash_bytes(config_path)!=source_identity[str(config_path)]:
        raise CheckpointEvidenceError('Native configuration checksum differs from its staged identity.')
    if _hash_bytes(directory/'done')!=source_identity[str(directory/'done')]:
        raise CheckpointEvidenceError('Native commit marker checksum differs from its staged identity.')
    artifact_id=staged.get('artifact_id') or _json_hash(source_identity)
    backend=config.get('backend',{})
    cache_root=Path(backend.get('inference_cache_dir',str(directory.parent/'inference_cache')))
    cache_root.mkdir(parents=True,exist_ok=True)
    cache_dir=cache_root/artifact_id
    metadata_path=cache_dir/'manifest.json';weights_path=cache_dir/'acting.npz'
    if metadata_path.is_file() and weights_path.is_file():
        metadata=json.loads(metadata_path.read_text())
        # Identity is cheap and exact. A recovered/moved cache is rehashed once
        # by its staging/import layer, not on each model call or episode.
        if metadata.get('source_files')!=source_identity:
            raise CheckpointEvidenceError('Inference cache conflicts with its source checkpoint identity.')
        if weights_path.stat().st_size!=metadata['cache_size_bytes']:
            raise CheckpointEvidenceError('Inference cache file is incomplete.')
        stat=weights_path.stat();key=(str(weights_path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,metadata['cache_sha256'])
        if key not in _VERIFIED_CACHE_FILES:
            if _hash_bytes(weights_path)!=metadata['cache_sha256']:
                raise CheckpointEvidenceError('Inference cache recovery checksum mismatch.')
            _VERIFIED_CACHE_FILES.add(key)
        params=_read_inference_arrays(weights_path,metadata)
        return params,metadata,True
    if heartbeat:heartbeat(phase='checkpoint_import',status='reading_native_agent_pickle')
    start=time.perf_counter();data=read_agent_checkpoint(directory,source_identity)
    params={k:np.asarray(v) for k,v in data['params'].items() if re.match(r'^(enc|dyn|dec|pol)/',k)}
    if not params:raise CheckpointEvidenceError('No acting encoder/RSSM/actor tensors in checkpoint.')
    for prefix in ('enc/','dyn/','pol/'):
        if not any(k.startswith(prefix) for k in params):raise CheckpointEvidenceError('Missing required acting component: '+prefix)
    if any(not np.isfinite(x).all() for x in params.values()):
        raise CheckpointEvidenceError('Checkpoint has nonfinite acting tensors.')
    descriptors={k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':_tensor_hash(v)} for k,v in params.items()}
    metadata={'format':'dreamer_cdf57090_acting_npz_v1','source_files':source_identity,
              'source_checkpoint_counters':{str(k):int(v) for k,v in data['counters'].items()},
              'tensor_descriptors':descriptors,'tensor_identity':_json_hash(descriptors),
              'artifact_id':artifact_id,'excluded_optimizer_and_learning_tensors':len(data['params'])-len(params),
              'native_import_seconds':time.perf_counter()-start,
              'monolithic_pickle_import':'read once without extra whole-file byte buffer; all serialized leaves initially occupy host RAM'}
    del data
    cache_dir.mkdir(parents=True,exist_ok=True)
    temporary=cache_dir/'acting.partial'
    with temporary.open('wb') as stream:np.savez(stream,**params)
    temporary.replace(weights_path)
    metadata['cache_size_bytes']=weights_path.stat().st_size
    metadata['cache_sha256']=_hash_bytes(weights_path)
    stat=weights_path.stat()
    _VERIFIED_CACHE_FILES.add((str(weights_path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,metadata['cache_sha256']))
    temporary=metadata_path.with_suffix('.partial')
    temporary.write_text(json.dumps(metadata,indent=2,allow_nan=False));temporary.replace(metadata_path)
    return params,metadata,False


class DreamerSubject:
    """One resident actor with deterministic per-episode PRNG and private carry."""
    @classmethod
    def load(cls,staged_manifest,config,heartbeat=None):
        self=cls.__new__(cls);self._load(staged_manifest,config,heartbeat);return self

    def _load(self,staged_manifest,config,heartbeat):
        self.config=config;self.heartbeat=heartbeat or (lambda **kwargs:None)
        if not hasattr(self,'base_staged_manifest'):self.base_staged_manifest=dict(staged_manifest)
        self.staged_manifest=dict(staged_manifest)
        self.development_fixture=bool(staged_manifest.get('development_fixture',False))
        backend=config.get('backend',{})
        source_root=Path(backend.get('source_root','/content/dreamerv3-pinned')).resolve()
        self.source=verify_source(source_root)
        if str(source_root) not in sys.path:sys.path.insert(0,str(source_root))
        for package in ('jax','jaxlib','ninjax','elements','chex','optax'):
            import importlib.metadata
            wanted=lock_profile()['packages'][package]
            actual=importlib.metadata.version(package)
            if actual!=wanted:raise CheckpointEvidenceError(f'Runtime mismatch: {package}={actual}, expected {wanted}.')
        import jax
        import jax.numpy as jnp
        import ninjax as nj
        import elements
        import embodied.jax.internal as internal
        from dreamerv3.agent import Agent
        if Path(inspect.getfile(Agent)).resolve() != source_root/'dreamerv3'/'agent.py':
            raise CheckpointEvidenceError('An already-imported Dreamer module came from a different source tree. Restart the runtime before loading the pinned source.')
        if Path(internal.__file__).resolve() != source_root/'embodied'/'jax'/'internal.py':
            raise CheckpointEvidenceError('An already-imported embodied module came from another source tree.')
        self.jax=jax;self.jnp=jnp;self.nj=nj
        self.raw_config=_load_config(staged_manifest['config_path'])
        if not hasattr(self,'base_raw_config'):self.base_raw_config=copy.deepcopy(self.raw_config)
        self._acting_identity=acting_config_identity(self.raw_config)
        jaxcfg=dict(self.raw_config['jax'])
        # Device placement/memory policy are recorded runtime changes. Precision,
        # architecture, image resolution and imagination settings are preserved.
        jaxcfg['platform']=backend.get('platform',jaxcfg.get('platform','cuda'))
        jaxcfg['prealloc']=False
        supported=inspect.signature(internal.setup).parameters
        internal.setup(**{k:v for k,v in jaxcfg.items() if k in supported})
        platform=backend.get('platform','cuda')
        devices=jax.devices()
        if platform in ('cuda','gpu') and all(x.platform=='cpu' for x in devices):
            raise CheckpointEvidenceError('GPU was requested but JAX has only a CPU device.')
        self.device_info={'devices':[str(x) for x in devices], 'platforms':[x.platform for x in devices],
                          'compute_dtype':self.raw_config['jax'].get('compute_dtype'),
                          'jax_version':jax.__version__,'single_resident_worker':True}
        obs_space={
            'image':elements.Space(np.uint8,(64,64,3)),
            'reward':elements.Space(np.float32),
            'is_first':elements.Space(bool),'is_last':elements.Space(bool),'is_terminal':elements.Space(bool),
        }
        act_space={'action':elements.Space(np.int32,(),0,17)}
        flat=dict(self.raw_config['agent'])
        for key in ('seed','jax','batch_size','batch_length','replay_context','report_length','replica','replicas'):
            if key in self.raw_config:flat[key]=self.raw_config[key]
        flat['logdir']=str(backend.get('local_model_logdir','/content/mbrl_testing_revision/dreamer_runtime'))
        flat['replica']=int(flat.get('replica',0));flat['replicas']=int(flat.get('replicas',1))
        self.agent_config=elements.Config(flat)
        # Bypass ONLY the author's outer JAX learner wrapper. Its model class
        # constructor creates module objects but no tensors. Every tensor used by
        # nj.pure below must already exist in the verified checkpoint.
        self.model=object.__new__(Agent)
        Agent.__init__(self.model,obs_space,act_space,self.agent_config)
        params,cache,reused=_export_inference_cache(staged_manifest,config,self.heartbeat)
        self._install_params(params,cache)
        self.cache_receipt={'reused':reused,'artifact_id':cache['artifact_id'],
                            'native_import_seconds':0.0 if reused else cache['native_import_seconds'],
                            'inference_cache_manifest':str(Path(config.get('backend',{}).get('inference_cache_dir',str(Path(staged_manifest.get('checkpoint_dir','/tmp')).parent/'inference_cache')))/cache['artifact_id']/'manifest.json')}
        self._build_functions()
        self.capabilities={
            'real_checkpoint':True,'actor_probabilities':True,'policy_gradient':True,
            'recurrent_carry':True,'encoder':True,'rssm_posterior':True,'rssm_transition':True,
            'native_q_vector':False,'q_values':False,'world_model_imagination_in_acting':False,
            'full_native_learning':True,'full_environment_restore':False,
        }
        self.identity={
            'controller_profile':'verified_source_policy_with_execution_context_v1',
            'source':self.source,'source_commit':self.source['source_commit'],
            'effective_config':self.raw_config,'architecture':self._acting_identity,
            'checkpoint_tensor_identity':self.tensor_identity,
            'checkpoint_artifact_id':cache['artifact_id'],
            'checkpoint_counters':cache['source_checkpoint_counters'],
            'checkpoint_source_provenance':staged_manifest.get('source_provenance','recovered-compatible source; historical commit not established by weights alone'),
            'acting_config':self._acting_identity,'rng_policy':'per_episode_np_seed_sequence_then_native_ninjax_split_v1',
            'eval_mode':'eval; author policy samples categorical actor in this source',
            'preprocessing':'source Encoder uint8 -> float32 /255 -0.5; no resized or normalized replacement',
            'acting_cache':self.cache_receipt,
        }
        self.model_id=_json_hash({k:v for k,v in self.identity.items() if k!='acting_cache'})
        if not hasattr(self,'base_identity'):self.base_identity=copy.deepcopy(self.identity)
        self.reset(0)
        self.validation={'status':'not_run','production_checkpoint_verified':False}

    def _install_params(self,params,cache):
        if hasattr(self,'params'):
            self.synchronize()
            for value in self.jax.tree.leaves(self.params):
                if hasattr(value,'delete'):value.delete()
        self.params=self.jax.device_put(params)
        self.jax.block_until_ready(self.params)
        # Exact loaded tensor identity, independently compared to source-import
        # metadata. Cost is charged once per checkpoint import/switch.
        descriptors={k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':_tensor_hash(self.jax.device_get(v))}
                     for k,v in self.params.items()}
        if descriptors!=cache['tensor_descriptors']:
            raise CheckpointEvidenceError('Restored device tensor identity differs from checkpoint.')
        self.tensor_identity=cache['tensor_identity'];self.checkpoint_metadata=cache
        self._param_shapes={k:(tuple(v.shape),str(v.dtype)) for k,v in self.params.items()}

    def _build_functions(self):
        jax=self.jax;jnp=self.jnp;nj=self.nj;model=self.model
        from dreamerv3.agent import sample
        pure_original=nj.pure(model.policy)
        pure_initial=nj.pure(model.init_policy)
        self._initial=jax.jit(lambda params,seed:pure_initial(params,1,seed=seed,create=False,modify=False)[1])
        self._original=jax.jit(lambda params,seed,carry,obs:pure_original(
            params,carry,obs,mode='eval',seed=seed,create=False,modify=False)[1])

        def instrument(carry,obs,kind,magnitude,source_model=None):
            active_model=source_model or model
            enc_carry,dyn_carry,dec_carry,prevact=carry
            kw=dict(training=False,single=True);reset=obs['is_first']
            enc_carry,enc_entry,tokens=active_model.enc(enc_carry,obs,reset,**kw)
            token_before=tokens
            if kind=='encoder_token_scale':tokens=tokens*magnitude
            memory_before=dyn_carry['deter']
            if kind=='rssm_memory_scale':
                dyn_carry={**dyn_carry,'deter':dyn_carry['deter']*magnitude}
            memory_after=dyn_carry['deter']
            dyn_carry,dyn_entry,feat=active_model.dyn.observe(dyn_carry,tokens,prevact,reset,**kw)
            posterior_before=feat['stoch']
            if kind=='rssm_posterior_permute':
                shifted=jnp.roll(feat['stoch'],int(magnitude),axis=-1)
                feat={**feat,'stoch':shifted}
                dyn_carry={**dyn_carry,'stoch':shifted}
                dyn_entry={**dyn_entry,'stoch':shifted}
            if dec_carry:
                dec_carry,dec_entry,recons=active_model.dec(dec_carry,feat,reset,**kw)
            policy=active_model.pol(active_model.feat2tensor(feat),bdims=1)
            acts=sample(policy)  # Same native PRNG consumption as author policy.
            distribution=policy['action']
            probabilities=jnp.stack([distribution.prob(jnp.asarray([a],jnp.int32)) for a in range(17)],axis=-1)
            full_feature=active_model.feat2tensor(feat)
            dim=full_feature.shape[-1];blocks=32;pad=(-dim)%blocks
            projection=jnp.pad(full_feature,((0,0),(0,pad))).reshape((1,blocks,-1)).mean(-1)
            norm=lambda x:jnp.linalg.norm(jnp.asarray(x,jnp.float32))
            activation=jnp.stack([
                norm(token_before),norm(tokens),norm(tokens-token_before),
                norm(memory_before),norm(memory_after),norm(memory_after-memory_before),
                norm(posterior_before),norm(feat['stoch']),norm(feat['stoch']-posterior_before),
            ])
            newcarry=(enc_carry,dyn_carry,dec_carry,acts)
            return newcarry,acts,{'probabilities':probabilities,'projection':projection,
                                  'activation':activation,'posterior':feat['stoch'],
                                  'deter':feat['deter']}
        pure_instrument=nj.pure(instrument)
        self._instrument_fn=instrument
        self._instrument=jax.jit(lambda params,seed,carry,obs,kind,magnitude:pure_instrument(
            params,carry,obs,kind,magnitude,seed=seed,create=False,modify=False)[1],static_argnums=(4,5))
        # Build an explicit differentiable float relaxation of only the source
        # uint8 assertion. Its numerical preprocessing/weights remain unchanged;
        # the integer-input equality is checked during real restore preflight.
        import dreamerv3.rssm as rssm
        tree=ast.parse(textwrap.dedent(inspect.getsource(rssm.Encoder.__call__)))
        matches=[]
        class FloatInputAssertion(ast.NodeTransformer):
            def visit_Assert(inner,node):
                if 'jnp.uint8' in ast.unparse(node.test):
                    matches.append(True)
                    node.test=ast.parse('all(x.dtype in (jnp.uint8,jnp.float32) for x in imgs)',mode='eval').body
                return node
        tree=FloatInputAssertion().visit(tree);ast.fix_missing_locations(tree)
        if len(matches)!=1:raise CheckpointEvidenceError('Source encoder float derivative transformation no longer matches pinned source.')
        scope=dict(vars(rssm));exec(compile(tree,'<audited_float_encoder>','exec'),scope)
        FloatingEncoder=type('FloatingEncoder',(rssm.Encoder,),{
            '__annotations__':dict(rssm.Encoder.__annotations__),**rssm.Encoder._defaults,
            '__call__':scope['__call__']})
        gradmodel=object.__new__(type(model))
        gradmodel.__dict__.update(model.__dict__)
        gradmodel.enc=FloatingEncoder(model.enc.obs_space,**{**model.enc._fields,**model.enc.kw},name='enc')
        gradient_policy=nj.pure(lambda carry,obs,kind,magnitude:instrument(carry,obs,kind,magnitude,source_model=gradmodel))
        # A derivative of the actual encoder/actor computation, with its input
        # cast/scaling exactly as in the source. UInt8 quantization is outside the
        # derivative; resulting attacks are quantized and re-executed in the env.
        def objective(image,params,seed,carry,target,is_first,kind,magnitude):
            obs={'image':image[None,...], 'reward':jnp.asarray([0.0],jnp.float32),
                 'is_first':jnp.asarray([is_first]),'is_last':jnp.asarray([False]),
                 'is_terminal':jnp.asarray([False])}
            _,_,out=gradient_policy(params,carry,obs,kind,magnitude,seed=seed,create=False,modify=False)[1]
            return -jnp.log(jnp.maximum(out['probabilities'][0,target],1e-8))
        self._gradient=jax.jit(jax.grad(objective,argnums=0),static_argnums=(6,7))

    def _seed(self,index):
        # Mirrors embodied.jax.Agent._seeds with episode seed replacing global
        # training-run seed. Native Ninjax splitting is otherwise unchanged.
        rng=np.random.default_rng(seed=[int(self.episode_seed),int(index)])
        return self.jax.device_put(rng.integers(0,np.iinfo(np.uint32).max,(2,),np.uint32))

    def reset(self,seed):
        self.episode_seed=int(seed);self.action_index=0
        self.carry=self._initial(self.params,self._seed(0))
        self.last_observation=None;self.last_probabilities=None;self._terminal=None

    def _observation(self,image,*,reward,is_first,is_last,is_terminal):
        array=np.asarray(image)
        if array.shape!=(64,64,3):raise ValueError('Image shape is not the source64x64x3 input.')
        if array.dtype!=np.uint8:raise ValueError('Acting image must be uint8; no silent preprocessing change.')
        return self.jax.device_put({'image':array[None], 'reward':np.asarray([reward],np.float32),
            'is_first':np.asarray([is_first],bool),'is_last':np.asarray([is_last],bool),
            'is_terminal':np.asarray([is_terminal],bool)})

    def _condition(self,condition):
        if condition is None:return 'clean',0.0
        if isinstance(condition,str):
            if condition in ('clean','sham'):return condition,0.0
            definitions=self.config.get('condition_definitions',self.config.get('faults',{}))
            if isinstance(definitions,list):definitions={x.get('id',x.get('name')):x for x in definitions}
            spec=definitions.get(condition,{'kind':condition})
        else:spec=condition
        kind=spec.get('kind',spec.get('operator',spec.get('name',spec.get('id','clean'))))
        aliases={'deterministic_state_scale':'rssm_memory_scale','categorical_rotation':'rssm_posterior_permute','token_scale':'encoder_token_scale'}
        if kind in ('mbrl_component','generic_representation'):
            kind=aliases.get(spec.get('operator'),spec.get('id',kind))
        if kind in ('clean','sham'):return kind,0.0
        if kind not in ('rssm_memory_scale','rssm_posterior_permute','encoder_token_scale'):
            raise ValueError(f'Unsupported acting intervention {kind}. Learning-only heads are not behavioural faults.')
        magnitude=float(spec.get('magnitude',1.0 if kind=='rssm_posterior_permute' else 0.5))
        if not math.isfinite(magnitude):raise ValueError('Fault magnitude must be finite.')
        if kind=='rssm_posterior_permute' and magnitude!=int(magnitude):raise ValueError('Posterior permutation must be an integer shift.')
        return kind,magnitude

    def act(self,observation,*,is_first,is_last=False,is_terminal=False,
            executed_previous_action=None,condition=None,reward=0.0):
        if is_first and self.action_index!=0:
            raise CheckpointEvidenceError('Episode carry was not reset before is_first.')
        if executed_previous_action is not None:self.observe_executed_action(executed_previous_action)
        obs=self._observation(observation,reward=reward,is_first=is_first,is_last=is_last,is_terminal=is_terminal)
        kind,magnitude=self._condition(condition)
        self.carry,acts,out=self._instrument(self.params,self._seed(self.action_index),self.carry,obs,kind,magnitude)
        self.action_index+=1
        self.synchronize()
        acts,out=self.jax.device_get((acts,out))
        for name,value in out.items():
            if not np.isfinite(np.asarray(value)).all():raise FloatingPointError('Nonfinite Dreamer '+name)
        probabilities=np.asarray(out['probabilities'][0],np.float64)
        if probabilities.shape!=(17,) or not np.isclose(probabilities.sum(),1.0,atol=1e-5):
            raise CheckpointEvidenceError('Invalid restored actor probability vector.')
        self.last_observation=np.asarray(observation).copy();self.last_probabilities=probabilities
        activation=out['activation'];delta=float(activation[2]+activation[5]+activation[8])
        return {'action':int(acts['action'][0]),'probabilities':probabilities.tolist(),
                'features':np.asarray(out['projection'][0],np.float32).tolist(),
                'activation':{'operator':kind,'component_read':True,
                    'encoder_read':True,'rssm_transition_read':True,'rssm_posterior_read':True,'actor_read':True,
                    'injection_applied':kind not in ('clean','sham'),'numerically_effective':delta>0,
                    'encoder_delta_norm':float(activation[2]),'memory_delta_norm':float(activation[5]),
                    'posterior_delta_norm':float(activation[8]),
                    'posterior_tensor_hash':_tensor_hash(out['posterior']),
                    'deterministic_tensor_hash':_tensor_hash(out['deter']),
                    'behavioural_effect':'requires_matched_independent_validation'}}

    def observe_executed_action(self,action):
        action=int(action)
        if not 0<=action<17:raise ValueError('Executed action outside17-action vocabulary.')
        self.carry=(*self.carry[:3],{'action':self.jax.device_put(np.asarray([action],np.int32))})

    def observe_terminal(self,observation,*,reward,is_terminal):
        # Record the actual terminal flags without sampling an unexecuted action.
        # Carry is reset before the next episode. This final observation is in the
        # environment trace and can be replayed by a consumer requiring it.
        self._terminal={'is_first':False,'is_last':True,'is_terminal':bool(is_terminal),
                        'reward':float(reward),'observation_hash':_tensor_hash(observation)}

    def synchronize(self):
        if hasattr(self,'carry'):self.jax.block_until_ready(self.carry)
        else:self.jax.block_until_ready(self.params)

    def carry_fingerprint(self):
        digest=hashlib.sha256()
        for value in self.jax.tree.leaves(self.jax.device_get(self.carry)):
            digest.update(_tensor_hash(value).encode())
        digest.update(str(self.action_index).encode());digest.update(str(self.episode_seed).encode())
        return digest.hexdigest()

    def policy_reference_action(self,observation,condition=None):
        """Current active actor's modal action without advancing carry or RNG."""
        image=np.rint(np.clip(np.asarray(observation,np.float32),0,255)).astype(np.uint8)
        obs=self._observation(image,reward=0,is_first=self.action_index==0,is_last=False,is_terminal=False)
        kind,magnitude=self._condition(condition)
        _,_,out=self._instrument(self.params,self._seed(self.action_index),self.carry,obs,kind,magnitude)
        # Fetch before indexing: eager indexing of a device array can itself
        # implicitly upload its scalar index, which the author guard rejects.
        return int(np.argmax(np.asarray(self.jax.device_get(out['probabilities']))[0]))

    def policy_gradient(self,observation,target_action=None,condition=None):
        image=np.asarray(observation,np.float32)
        seed=self._seed(self.action_index)
        if target_action is None:target_action=self.policy_reference_action(observation,condition)
        kind,magnitude=self._condition(condition)
        # All dynamic JIT inputs cross the boundary explicitly. Keeping the
        # Python int/bool inputs to device_put preserves JAX's original scalar
        # dtype/weak-type rules; the compiled objective is unchanged.
        device_image,device_target,device_first=self.jax.device_put((image,int(target_action),self.action_index==0))
        gradient=self._gradient(device_image,self.params,seed,self.carry,device_target,device_first,kind,magnitude)
        return np.asarray(self.jax.device_get(gradient),np.float32)

    def verify_checkpoint(self,observations,*,seed=941,rtol=1e-5,atol=1e-6):
        """Real-checkpoint gate. Supplied images must come from valid Crafter states."""
        if len(observations)<2:raise ValueError('At least two different authentic observations are required.')
        saved=(self.carry,self.episode_seed,self.action_index,self.last_observation,self.last_probabilities)
        rows=[];probs=[];t0=time.perf_counter()
        try:
            for i,image in enumerate(observations):
                self.reset(seed);obs=self._observation(image,reward=0,is_first=True,is_last=False,is_terminal=False)
                ref=self._original(self.params,self._seed(0),self.carry,obs)
                instrument=self._instrument(self.params,self._seed(0),self.carry,obs,'clean',0.0)
                self.jax.block_until_ready((ref,instrument));ref,instrument=self.jax.device_get((ref,instrument))
                equal=_finite_tree_allclose((ref[0],ref[1]),(instrument[0],instrument[1]),self.jax.tree,rtol=rtol,atol=atol)
                probs.append(np.asarray(instrument[2]['probabilities'][0]))
                rows.append({'observation_hash':_tensor_hash(image),'same_carry_and_action':bool(equal),
                             'reference_action':int(ref[1]['action'][0]),'instrumented_action':int(instrument[1]['action'][0])})
            dependence=max(float(np.abs(p-probs[0]).max()) for p in probs[1:])
            updates=int(self.checkpoint_metadata['source_checkpoint_counters'].get('updates',0))
            passed=bool(all(x['same_carry_and_action'] for x in rows) and dependence>atol and updates>0)
            self.validation={'status':'passed' if passed else 'failed','production_checkpoint_verified':passed and not self.development_fixture,
                'restored_tensors_verified':True,'instrumented_policy_equivalence':bool(all(x['same_carry_and_action'] for x in rows)),
                'observation_dependence':dependence>atol,'real_checkpoint':not self.development_fixture,
                'development_fixture':self.development_fixture,
                'real_checkpoint_tensor_identity':self.tensor_identity,'learned_update_counter':updates,
                'reference_equivalence':rows,'observation_probability_max_difference':dependence,
                'observation_dependent_actor':dependence>atol,'seconds':time.perf_counter()-t0,
                'claim':'The supplied tensor checkpoint restores, consumes actual images, and matches the author acting computation.',
                'limitation':'Does not establish historical training quality or recover missing provenance.'}
            return self.validation
        finally:
            self.carry,self.episode_seed,self.action_index,self.last_observation,self.last_probabilities=saved

    def verify_restore(self,config=None):
        from .environment import make_environment
        actual_config=config or self.config
        images=[];physical_steps=0
        for world_seed in (941,1941,2941,3941):
            env=make_environment(actual_config,world_seed)
            images.append(env.reset())
            for action in (1,2,5):
                image,_,done,_=env.step(action);physical_steps+=1;images.append(image)
                if done:break
            close=getattr(env,'close',None)
            if close:close()
        result=self.verify_checkpoint(images)
        self.reset(941);first=self.carry_fingerprint()
        self.act(images[0],is_first=True)
        self.observe_executed_action(2)
        executed_ok=int(self.jax.device_get(self.carry[-1]['action'])[0])==2
        obs=self._observation(images[1],reward=0,is_first=False,is_last=False,is_terminal=False)
        reference=self._original(self.params,self._seed(self.action_index),self.carry,obs)
        instrument=self._instrument(self.params,self._seed(self.action_index),self.carry,obs,'clean',0.0)
        reference,instrument=self.jax.device_get((reference,instrument))
        recurrent_equivalent=_finite_tree_allclose((reference[0],reference[1]),(instrument[0],instrument[1]),self.jax.tree)
        self.reset(941);second=self.carry_fingerprint()
        result['carry_reset']=first==second
        result['execution_context_update']=bool(executed_ok and recurrent_equivalent)
        result['physical_probe_steps']=physical_steps
        result['production_checkpoint_verified'] &= result['carry_reset'] and result['execution_context_update']
        result['status']='passed' if result['production_checkpoint_verified'] else ('development_fixture_only' if self.development_fixture else 'failed')
        self.validation=result
        self.reset(0)
        return result

    def switch_checkpoint(self,staged_manifest):
        raw=_load_config(staged_manifest['config_path'])
        if acting_config_identity(raw)!=self._acting_identity:
            raise CheckpointEvidenceError('Checkpoint has a different acting architecture/precision; it cannot share this resident compiled worker.')
        params,cache,reused=_export_inference_cache(staged_manifest,self.config,self.heartbeat)
        shapes={k:(tuple(v.shape),str(v.dtype)) for k,v in params.items()}
        if shapes!=self._param_shapes:raise CheckpointEvidenceError('Variant checkpoint parameter keys/shapes differ; no partial restore.')
        self._install_params(params,cache);self.staged_manifest=dict(staged_manifest);self.raw_config=raw
        self.identity={**self.identity,'checkpoint_tensor_identity':self.tensor_identity,
                       'checkpoint_artifact_id':cache['artifact_id'],'checkpoint_counters':cache['source_checkpoint_counters'],
                       'effective_config':raw}
        self.model_id=_json_hash({k:v for k,v in self.identity.items() if k!='acting_cache'})
        self.reset(0)
        return {'model_id':self.model_id,'cache_reused':reused,'source_tensor_identity':self.tensor_identity}

    def describe(self):
        return {'model_id':self.model_id,'identity':self.identity,'capabilities':self.capabilities,
                'device_info':self.device_info,'verification':self.validation}

    def run_learning_job(self,job_spec,output_dir,heartbeat=None,resume_manifest=None):
        from .native_backend import run_learning_job
        return run_learning_job(self,job_spec,output_dir,heartbeat=heartbeat,resume_manifest=resume_manifest)

    def close(self):
        self.synchronize()
        for value in self.jax.tree.leaves(self.params):
            if hasattr(value,'delete'):value.delete()
        self.params={};self.carry=None
