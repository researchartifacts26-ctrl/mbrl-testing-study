"""Bounded genuine Dreamer learner execution and durable native-state snapshots.

This bridge calls the pinned author's full Agent.train, replay and stream
implementations. It does not replace world-model learning with actor-only tuning.
The new experiment makes collection deterministic and synchronous, preserves the
source batch size/sequence/imagination/train-ratio settings, and gives that
collection profile its own identity. Continuation windows load the full source
optimizer state and compatible replay, but do not claim to resume an unknown
historical process RNG state. Our own snapshots do preserve the complete state.
"""
from __future__ import annotations

import ast
import collections
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import threading
import time
import textwrap

import numpy as np

from .dreamer import CheckpointEvidenceError, _load_config, read_agent_checkpoint, _hash_bytes, _json_hash
from .environment import make_environment, image_block_features, environment_identity


_VERIFIED_NATIVE_INPUTS=set()


def _json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial');temp.write_text(json.dumps(data,indent=2,allow_nan=False));os.replace(temp,path)


def _read_manifest(value):
    if isinstance(value,dict):return value
    if isinstance(value,(str,Path)) and Path(value).is_file():return json.loads(Path(value).read_text())
    return None


def _manifest_digest(value):
    # Match the native scheduler's prospective identity, including Unicode.
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                    allow_nan=False,ensure_ascii=False).encode()).hexdigest()


def _verify_origin_manifest_identity(job,key,manifest):
    expected=job.get('scientific_identity',{}).get('origin',{}).get(key)
    if expected!={'manifest_sha256':_manifest_digest(manifest)}:
        raise CheckpointEvidenceError('The '+key+' contents differ from the prospectively identified native job origin.')


def _verify_manifest_files(manifest,required_paths):
    """Verify a full learner/replay input once when it will actually be loaded.

    Replay.load discovers every NPZ in its directory. Consequently its complete
    directory inventory, rather than a convenient subset, must be covered by the
    frozen manifest. Inference and same-job snapshot recovery skip this import.
    """
    indexed={str(Path(record['path']).resolve()):record for record in manifest.get('files',[])}
    for path in sorted({str(Path(x).resolve()) for x in required_paths}|set(indexed)):
        path=Path(path).resolve();record=indexed.get(str(path))
        if not record or not record.get('sha256'):
            raise CheckpointEvidenceError('Missing declared native input hash: '+str(path))
        if not path.is_file():raise CheckpointEvidenceError('Native input is unavailable: '+str(path))
        size=record.get('size_bytes',record.get('bytes'))
        if size is None or path.stat().st_size!=int(size):
            raise CheckpointEvidenceError('Native input size differs from the declared manifest: '+str(path))
        stat=path.stat();signature=(str(path),record['sha256'],stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if signature not in _VERIFIED_NATIVE_INPUTS:
            if _hash_bytes(path)!=record['sha256']:
                raise CheckpointEvidenceError('Native input checksum differs from the declared manifest: '+str(path))
            _VERIFIED_NATIVE_INPUTS.add(signature)


def fuzzy_reward(policy,state_features,action):
    refs=np.asarray(policy['reference_states'],np.float64)
    values=np.asarray(state_features,np.float64)
    scale=np.asarray(policy['feature_scale'],np.float64)
    if refs.ndim!=2 or refs.shape[1]!=len(values) or np.any(scale<=0):
        raise ValueError('Invalid F-Oracle reward-policy reference features/scales.')
    delta=float(policy['minimum_reference_separation'])
    if delta<=0:raise ValueError('F-Oracle reference separation must be positive.')
    distances=np.linalg.norm((refs-values)/scale,axis=1);index=int(np.argmin(distances))
    membership=max(0.0,1.0-float(distances[index])/(delta/2.0))
    action_membership=float(int(action)==int(policy['intended_actions'][index]))
    low=float(policy['reward_min']);high=float(policy['reward_max'])
    return low+(high-low)*membership*action_membership


class TransitionMutator:
    """Source-phase transition ingestion defects, separate from environment truth.

    Every mutation has an actual activation record. The clean physical successor
    and reward remain in trace evidence. M draws successor and reward separately;
    Ra draws them jointly from one previous observed tuple; R repeats the previous
    returned successor/reward. MSU freezes the current learner observation while
    the real environment continues; MTS masks true terminal flags for learning.
    """
    def __init__(self,operators,seed):
        self.operators=[x for x in operators if x['operator'] in ('RN','M','Ra','R','MTS','MSU')]
        self.rng=np.random.default_rng(seed);self.history=[];self.previous={};self.counts=collections.Counter();self.changed_counts=collections.Counter();self.examples=[]

    def apply(self,worker,old_obs,obs):
        output={k:np.asarray(v).copy() for k,v in obs.items()};real={k:np.asarray(v).copy() for k,v in obs.items()}
        for spec in self.operators:
            code=spec['operator'];probability=float(spec.get('probability',1))
            if not 0<=probability<=1:raise ValueError('Mutation probability outside[0,1].')
            if self.rng.random()>=probability:continue
            active=False
            before={k:np.asarray(v).copy() for k,v in output.items()}
            if code=='RN':
                output['reward']=np.float32(output['reward']+self.rng.normal(0,float(spec.get('std',1))))
                active=True
            elif code in ('M','Ra') and self.history:
                index=int(self.rng.integers(len(self.history)))
                reward_index=index if code=='Ra' else int(self.rng.integers(len(self.history)))
                output['image']=self.history[index]['image'].copy()
                output['reward']=np.float32(self.history[reward_index]['reward']);active=True
            elif code=='R' and worker in self.previous:
                output['image']=self.previous[worker]['image'].copy()
                output['reward']=np.float32(self.previous[worker]['reward']);active=True
            elif code=='MSU' and old_obs is not None:
                output['image']=np.asarray(old_obs['image']).copy();active=True
            elif code=='MTS':
                active=bool(output['is_terminal']);output['is_terminal']=np.bool_(False)
            if active:
                self.counts[code]+=1
                if any(not np.array_equal(before[k],output[k]) for k in before):self.changed_counts[code]+=1
                if len(self.examples)<30:
                    self.examples.append({'operator':code,'worker':worker,
                        'input_image_sha256':hashlib.sha256(before['image'].tobytes()).hexdigest(),
                        'output_image_sha256':hashlib.sha256(output['image'].tobytes()).hexdigest(),
                        'reward_before':float(before['reward']),'reward_after':float(output['reward']),
                        'terminal_before':bool(before['is_terminal']),'terminal_after':bool(output['is_terminal'])})
        # Bound metadata/memory by a declared transition reservoir. The reservoir
        # is seeded and persisted; its sampling scope is part of the operator ID.
        self.history.append({'image':real['image'].copy(),'reward':float(real['reward'])})
        if len(self.history)>2048:self.history.pop(0)
        self.previous[worker]={'image':output['image'].copy(),'reward':float(output['reward'])}
        return output


class NativeEnvironment:
    """Native observation protocol with actual executed-action feedback."""
    def __init__(self,config,job,index):
        self.config=config;self.job=job;self.index=index
        self.env=None;self.done=True;self.episode=0;self.current_case=None
        self.episodes=[];self.pending_rows=[];self.completed_rows=[]
        self.data_rng=np.random.default_rng([int(job['data_stream_seed']),index])
        self.wrapper_rng=np.random.default_rng([int(job['data_stream_seed']),index,732])
        self.last_executed=0;self.last_obs=None;self.physical_steps=0

    def step(self,action,reset=False):
        if reset or self.done:
            world_seed=int(self.data_rng.integers(0,2**31-1));self.episode+=1
            self.env=make_environment(self.config,world_seed)
            image=self.env.reset();self.done=False;self.last_executed=0
            self.current_case={'world_seed':world_seed,'agent_seed':int(self.job['seed']),
                               'training_worker_index':self.index,'training_episode_index':self.episode,
                               'env_wrapper_seed':int(self.data_rng.integers(0,2**31-1)),
                               'environment':self.job.get('environment',{}),
                               'max_steps':int(self.config.get('episode',{}).get('max_steps',540))}
            self.wrapper_rng=np.random.default_rng(self.current_case['env_wrapper_seed'])
            obs={'image':image,'reward':np.float32(0),'is_first':np.bool_(True),
                 'is_last':np.bool_(False),'is_terminal':np.bool_(False)}
            self.last_obs=obs;return obs
        old_image=self.last_obs['image'];action=int(action)
        env_variant=self.job.get('environment',{})
        reliability=float(env_variant.get('control_reliability',1.0))
        if not 0<=reliability<=1:raise ValueError('Invalid native control reliability.')
        executed=0 if reliability<1 and self.wrapper_rng.random()>reliability else action
        image,base_reward,self.done,info=self.env.step(executed)
        reward=float(base_reward)*float(env_variant.get('reward_scale',1))
        features=image_block_features(old_image)
        policy=self.job.get('reward_policy')
        if policy:
            if policy.get('kind')!='fuzzy_reference_v1':raise ValueError('Unknown F-Oracle reward policy.')
            reward=fuzzy_reward(policy,features,executed)
        terminal=bool(self.done and float(info['discount'])==0)
        obs={'image':image,'reward':np.float32(reward),'is_first':np.bool_(False),
             'is_last':np.bool_(self.done),'is_terminal':np.bool_(terminal)}
        self.pending_rows.append({'states':features,'actions':executed,'proposed_actions':action,
                                  'rewards':reward,'base_rewards':float(base_reward),
                                  'is_terminal':terminal,'is_last':self.done})
        if self.done:
            self.completed_rows.append((dict(self.current_case),self.pending_rows));self.pending_rows=[]
            self.episodes.append(dict(self.current_case))
        self.physical_steps+=1;self.last_executed=executed;self.last_obs=obs
        return obs


def _operator_configuration(raw,operators,origin):
    raw=copy.deepcopy(raw);applied=[];model_only={};optimizer_override=None;reverse_return=False
    known={'RN','M','Ra','R','MTS','MSU','SDF','NEI','SEC','SNU','SPV','PAC','ILF','POC','NR','NDF'}
    for op in operators:
        code=op['operator']
        if code not in known:raise CheckpointEvidenceError('Unsupported native operator '+code+'; missing code is not scientific inapplicability.')
        if code=='SDF':
            gamma=float(op['value'])
            if not 0<=gamma<1:raise ValueError('SDF gamma must be in[0,1).')
            raw['agent']['horizon']=1/(1-gamma)
        elif code=='NEI':
            # The workload planner already applies the fraction to step/update
            # budgets. Applying it here again would silently quarter the exposure.
            pass
        elif code=='SEC':raw['agent']['imag_loss']['actent']=float(op['value'])
        elif code=='SNU':raw['agent']['slowvalue']['every']=int(op['value'])
        elif code=='SPV':raw['agent']['slowvalue']['rate']=float(op['value'])
        elif code=='PAC':raw['agent']['policy']['act']=str(op.get('value','relu'))
        elif code=='ILF':raw['agent']['loss_scales']['policy']=float(op.get('value',-1))
        elif code=='POC':
            if origin!='from_start':
                raise CheckpointEvidenceError('POC changes optimizer state structure; its original full-training mutation requires from_start. No unannounced optimizer reset.')
            optimizer_override='sgd'
        elif code=='NDF':
            # Exactly gamma=1 at every source 1-1/horizon site. The runtime-only
            # infinity never enters JSON; the finite original config and this
            # exact transformation are preserved in the operator manifest.
            model_only['horizon']=float('inf')
        elif code=='NR':reverse_return=True
        applied.append({'operator':code,'site':('transition_ingestion' if code in ('RN','M','Ra','R','MTS','MSU') else 'original_full_learner'),
                        'specification':op})
    return raw,model_only,optimizer_override,reverse_return,applied


def _snapshot_sampler(sampler):
    from embodied.core.selectors import Uniform
    if not isinstance(sampler,Uniform):
        raise CheckpointEvidenceError('Exact native resume currently requires the source uniform replay selector. A nonuniform saved configuration is not silently replaced.')
    return {'kind':'Uniform','indices':dict(sampler.indices),'keys':list(sampler.keys),'rng':sampler.rng.bit_generator.state}


def _restore_sampler(sampler,state):
    if state['kind']!='Uniform':raise CheckpointEvidenceError('Unknown native replay sampler state.')
    sampler.indices=state['indices'];sampler.keys=state['keys'];sampler.rng.bit_generator.state=state['rng']


class NativeSnapshotStore:
    """Dirty replay chunks + full learner state + compact atomic commit pointer."""
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.chunk_files={};self.dirty=set();self.generation=0

    def mark_all(self,replay):self.dirty.update(str(x) for x in replay.chunks)

    def save(self,agent,replay,state):
        import cloudpickle
        old_previous=(json.loads((self.root/'previous.json').read_text()) if (self.root/'previous.json').exists() else None)
        self.generation+=1;folder=self.root/f'checkpoint_{self.generation:06d}'
        while folder.exists():
            self.generation+=1;folder=self.root/f'checkpoint_{self.generation:06d}'
        folder.mkdir(parents=True,exist_ok=False)
        # A chunk is copied only if newly created or changed by replay-context
        # updates. No full historical replay scan/hash on each durable boundary.
        for key,chunk in replay.chunks.items():
            keystr=str(key)
            if keystr not in self.dirty and keystr in self.chunk_files:continue
            if chunk.data is None:
                self.chunk_files[keystr]={'empty':True,'time':chunk.time,'uuid':keystr,'succ':str(chunk.succ),'length':0,'size':chunk.size};continue
            path=self.root/'replay_chunks'/keystr/f'{self.generation:06d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,**{k:v[:chunk.length] for k,v in chunk.data.items()})
            self.chunk_files[keystr]={'path':str(path),'sha256':_hash_bytes(path),'time':chunk.time,
                 'uuid':keystr,'succ':str(chunk.succ),'length':chunk.length,'size':chunk.size}
        live={str(k) for k in replay.chunks};self.chunk_files={k:v for k,v in self.chunk_files.items() if k in live}
        replay_state={k:getattr(replay,k) for k in ('refs','items','fifo','itemid','current','streams','metrics')}
        if replay.online:replay_state.update(lengths=replay.lengths,queue=replay.queue)
        replay_state['sampler']=_snapshot_sampler(replay.sampler)
        replay_state['chunk_files']=self.chunk_files
        # Native source save contains model+optimizer+slow value+normalizers+RNG
        # counters. Other mutable learner/collector/stream state is explicit.
        with (folder/'agent.pkl').open('wb') as stream:pickle.dump(agent.save(),stream,protocol=5)
        with (folder/'native_state.pkl').open('wb') as stream:cloudpickle.dump({'state':state,'replay':replay_state},stream,protocol=5)
        (folder/'done').write_bytes(b'')
        replay_paths=[x['path'] for x in self.chunk_files.values() if 'path' in x]
        _json(folder/'replay_files.json',replay_paths)
        manifest={'generation':self.generation,'checkpoint_dir':str(folder),
                  'training_instance_id':state['training_instance_id'],
                  'agent_sha256':_hash_bytes(folder/'agent.pkl'),'native_state_sha256':_hash_bytes(folder/'native_state.pkl'),
                  'physical_steps':state['physical_steps'],'optimizer_updates':state['updates'],
                  'elapsed_seconds_observed':state['elapsed_seconds_observed']}
        _json(folder/'manifest.json',manifest)
        previous=self.root/'latest.json'
        if previous.exists():shutil.copyfile(previous,self.root/'previous.json')
        _json(previous,manifest);self.dirty.clear()
        # Keep current and previous complete recovery weights. Immutable final
        # prerequisite outputs live in distinct job directories and are retained.
        if old_previous and old_previous.get('training_instance_id')==state['training_instance_id']:
            obsolete=Path(old_previous['checkpoint_dir'])
            protected={str(folder),json.loads((self.root/'previous.json').read_text())['checkpoint_dir']}
            if str(obsolete) not in protected and obsolete.parent==self.root:
                old_paths=json.loads((obsolete/'replay_files.json').read_text()) if (obsolete/'replay_files.json').exists() else []
                prior=Path(json.loads((self.root/'previous.json').read_text())['checkpoint_dir'])
                live=set(replay_paths) | set(json.loads((prior/'replay_files.json').read_text()))
                shutil.rmtree(obsolete)
                for candidate in old_paths:
                    path=Path(candidate)
                    if candidate not in live and (self.root/'replay_chunks') in path.parents:
                        path.unlink(missing_ok=True)
        return manifest

    def restore(self,agent,replay,manifest=None):
        import cloudpickle,elements
        from embodied.core.chunk import Chunk
        manifest=manifest or json.loads((self.root/'latest.json').read_text());folder=Path(manifest['checkpoint_dir'])
        if not(folder/'done').exists():raise CheckpointEvidenceError('Incomplete native learning commit.')
        for name,key in [('agent.pkl','agent_sha256'),('native_state.pkl','native_state_sha256')]:
            if _hash_bytes(folder/name)!=manifest[key]:raise CheckpointEvidenceError('Native checkpoint recovery hash mismatch.')
        agent.load(read_agent_checkpoint(folder))
        with (folder/'native_state.pkl').open('rb') as stream:saved=cloudpickle.load(stream)
        rep=saved['replay'];replay.chunks={}
        for key,record in rep['chunk_files'].items():
            chunk=Chunk(record['size']);chunk.time=record['time'];chunk.uuid=elements.UUID(key)
            chunk.succ=elements.UUID(record['succ']);chunk.length=record['length']
            if not record.get('empty'):
                path=Path(record['path'])
                if _hash_bytes(path)!=record['sha256']:raise CheckpointEvidenceError('Native replay chunk recovery hash mismatch.')
                with np.load(path,allow_pickle=False) as arrays:
                    chunk.data={k:np.zeros((chunk.size,*arrays[k].shape[1:]),arrays[k].dtype) for k in arrays.files}
                    for k in arrays.files:chunk.data[k][:chunk.length]=arrays[k]
            replay.chunks[chunk.uuid]=chunk
        for key in ('refs','items','fifo','itemid','current','streams','metrics','lengths','queue'):
            if key in rep:setattr(replay,key,rep[key])
        _restore_sampler(replay.sampler,rep['sampler'])
        self.chunk_files=rep['chunk_files'];self.generation=int(manifest['generation'])
        return saved['state']


def _pending(reason,job):
    return {'status':'pending_prerequisite','reason':reason,'training_instance_id':job['training_instance_id'],
            'blocker_attribution':'native_input_or_current_bridge_prerequisite',
            'intrinsic_framework_incompatibility_established':False,
            'optimizer_updates':0}


def run_learning_job(subject,job,output_dir,heartbeat=None,resume_manifest=None):
    """Execute exactly the bounded, already-enabled native workload descriptor."""
    heartbeat=heartbeat or (lambda **kwargs:None);output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    if int(job.get('steps',0))<=0 or int(job.get('max_updates',0))<=0:
        raise ValueError('Native learning requires explicit positive physical-step and optimizer-update caps.')
    if job.get('origin_kind') not in ('from_start','continuation'):
        raise ValueError('Native learning origin must be from_start or continuation.')
    origin=job.get('origin',{});origin_manifest=None;replay_manifest=None
    existing_snapshot=output/'state'/'latest.json'
    snapshot_manifest=(json.loads(existing_snapshot.read_text()) if existing_snapshot.is_file()
                       else _read_manifest(resume_manifest))
    # The atomic latest pointer outranks an older progress receipt after an
    # interrupted commit. An explicit complete receipt can recover a lost pointer.
    if snapshot_manifest and not all(key in snapshot_manifest for key in
            ('checkpoint_dir','agent_sha256','native_state_sha256','generation')):
        if existing_snapshot.is_file():raise CheckpointEvidenceError('Malformed native recovery pointer; refusing to silently restart learning.')
        snapshot_manifest=None
    resuming=snapshot_manifest is not None
    if resuming and snapshot_manifest.get('training_instance_id')!=job['training_instance_id']:
        raise CheckpointEvidenceError('Native resume checkpoint belongs to a different prospective learning job.')
    if job['origin_kind']=='continuation':
        origin_manifest=_read_manifest(origin.get('source_training_manifest'))
        replay_manifest=_read_manifest(origin.get('replay_manifest'))
        for key,manifest in [('source_training_manifest',origin_manifest),('replay_manifest',replay_manifest)]:
            if manifest is not None:_verify_origin_manifest_identity(job,key,manifest)
        if not resuming and (not origin_manifest or not replay_manifest):
            return _pending('Full learner and replay manifests are required for a genuine continuation window.',job)
        if not resuming and not origin_manifest.get('checkpoint_dir'):
            return _pending('The source learning manifest must point to the full native optimizer checkpoint directory.',job)
        if not resuming and not replay_manifest.get('directory'):
            return _pending('Replay manifest must name the compatible native replay chunk directory.',job)
        if not resuming:
            source_directory=Path(origin_manifest['checkpoint_dir'])
            replay_directory=Path(replay_manifest['directory'])
            if not source_directory.is_dir():return _pending('Native full learner directory unavailable.',job)
            if not replay_directory.is_dir():return _pending('Native replay directory unavailable.',job)
            source_files=([source_directory/'agent.pkl'] if (source_directory/'agent.pkl').is_file()
                          else sorted(source_directory.glob('agent-*.pkl')))
            if not source_files:return _pending('Native origin has no committed full learner weights.',job)
            _verify_manifest_files(origin_manifest,[*source_files,source_directory/'done'])
            replay_files=sorted(replay_directory.glob('*.npz'))
            if not replay_files:return _pending('Native replay manifest directory contains no source-format chunks.',job)
            _verify_manifest_files(replay_manifest,replay_files)
    raw=copy.deepcopy(subject.base_raw_config)
    raw,model_only,optimizer_override,reverse_return,applied=_operator_configuration(raw,job.get('operators',[]),job['origin_kind'])
    # Batch/sequence, source dtype, imagination length and train ratio are left
    # untouched. New collector seeds and sync scheduling are a named profile.
    raw['seed']=int(job['seed']);raw['logdir']=str(output/'source_runtime')
    raw['jax']['precompile']=False;raw['jax']['prealloc']=False
    if float(raw['replay']['fracs']['uniform'])!=1.0:
        return _pending('Nonuniform source replay requires an exact resumable selector implementation; current bridge supports source uniform replay only.',job)
    import elements,jax
    import embodied
    from embodied.jax import internal
    import dreamerv3.agent as author
    from dreamerv3.main import make_replay,make_stream
    from ruamel.yaml import YAML
    original_lambda=author.lambda_return
    if reverse_return:
        tree=ast.parse(textwrap.dedent(inspect.getsource(author.lambda_return)))
        changed=[]
        class ReverseAccumulation(ast.NodeTransformer):
            def visit_For(self,node):
                if isinstance(node.iter,ast.Call) and getattr(node.iter.func,'id',None)=='reversed':
                    node.iter=node.iter.args[0];changed.append(True)
                return node
        tree=ReverseAccumulation().visit(tree);ast.fix_missing_locations(tree)
        if len(changed)!=1:raise CheckpointEvidenceError('NR no longer matches the pinned source return-accumulation loop.')
        scope=dict(vars(author));exec(compile(tree,'<native_NR_source_transform>','exec'),scope)
        author.lambda_return=scope['lambda_return']
    flat=dict(raw['agent']);flat.update(model_only)
    for key in ('seed','jax','batch_size','batch_length','report_length','replay_context','replica','replicas','logdir'):flat[key]=raw[key]
    AgentClass=author.Agent
    if optimizer_override:
        import optax
        class SourceOptimizerMutation(author.Agent):
            def _make_opt(self,lr,**kwargs):return optax.sgd(lr)
        AgentClass=SourceOptimizerMutation
    # Free acting device arrays before constructing the one full learner. The
    # restored inference cache, not a second resident GPU model, preserves base.
    restore_manifest=dict(subject.staged_manifest);saved_config=subject.config
    saved_validation=copy.deepcopy(subject.validation)
    subject.close();agent=None;replay=None;timer_stop=threading.Event();progress={}
    def liveness():
        while not timer_stop.wait(30):
            heartbeat(phase='native_learning',**progress,liveness=True)
    timer=threading.Thread(target=liveness,daemon=True);timer.start()
    started=time.perf_counter();snapshots=NativeSnapshotStore(output/'state')
    try:
        heartbeat(phase='native_learner_initialization',training_instance_id=job['training_instance_id'])
        config=elements.Config(raw)
        agent=AgentClass(subject.model.obs_space,subject.model.act_space,elements.Config(flat))
        replay=make_replay(config,'replay');replay.save_wait=True
        stream=iter(make_stream(config,replay,'train'))
        batch_steps=int(raw['batch_size']*raw['batch_length'])
        ratio=elements.when.Ratio(float(raw['run']['train_ratio'])/batch_steps)
        env_count=int(raw['run']['envs'])
        native_environments=[NativeEnvironment(saved_config,job,i) for i in range(env_count)]
        mutator=TransitionMutator(job.get('operators',[]),int(job['seed']))
        carry_policy=agent.init_policy(env_count);carry_train=agent.init_train(raw['batch_size'])
        actions=np.zeros(env_count,np.int32);resets=np.ones(env_count,bool)
        previous_obs=[None]*env_count;source_steps=0;physical_steps=0;updates=0;elapsed_before=0.0
        learning_epochs=[];training_cases=[];last_commit=time.monotonic();imagined_steps=0
        if resuming:
            saved=snapshots.restore(agent,replay,snapshot_manifest)
            if saved['training_instance_id']!=job['training_instance_id']:raise CheckpointEvidenceError('Native resume job identity changed.')
            native_environments=saved['environments'];mutator=saved['mutator'];previous_obs=saved['previous_obs']
            carry_policy=jax.device_put(saved['carry_policy']);carry_train=internal.device_put(saved['carry_train'],agent.train_sharded)
            actions=saved['actions'];resets=saved['resets'];source_steps=saved['source_steps']
            physical_steps=saved['physical_steps'];updates=saved['updates'];imagined_steps=saved['imagined_steps']
            ratio._prev=saved['ratio_prev'];stream.index=saved['stream_index'];stream.current=saved['stream_current']
            elapsed_before=saved['elapsed_seconds_observed'];learning_epochs=saved['learning_epochs'];training_cases=saved['training_cases']
            runtime=saved['agent_runtime']
            agent.policy_params=internal.move(jax.device_put(runtime['policy_params']),agent.policy_params_sharding)
            agent.pending_sync=(internal.move(jax.device_put(runtime['pending_sync']),agent.policy_params_sharding) if runtime['pending_sync'] is not None else None)
            agent.pending_outs=jax.device_put(runtime['pending_outs']) if runtime['pending_outs'] is not None else None
            agent.pending_mets=jax.device_put(runtime['pending_mets']) if runtime['pending_mets'] is not None else None
            agent.n_batches.value=runtime['n_batches']
        elif job['origin_kind']=='continuation':
            state=read_agent_checkpoint(origin_manifest['checkpoint_dir'])
            # Full-tree restore checks optimizer/model/normalizer shape equality.
            agent.load(state);del state
            replay.load(directory=replay_manifest['directory'])
            if len(replay)<batch_steps:
                return _pending('Restored replay cannot supply the source batch/sequence initialization; no shortened surrogate learner.',job)
            snapshots.mark_all(replay)
        # Original training wrapper counters survive continuation; the following
        # counters measure this newly declared exposure only.
        initial_updates=int(agent.n_updates)
        checkpoint_seconds=float(saved_config.get('native_learning',{}).get('checkpoint_seconds',300))
        checkpoint_steps=int(saved_config.get('native_learning',{}).get('checkpoint_physical_steps',500))
        last_committed_steps=physical_steps

        def commit():
            nonlocal last_commit,last_committed_steps
            # Preserve the source policy-sync lag and asynchronous result buffers,
            # not only latest train weights; exact recovery needs both.
            state={'training_instance_id':job['training_instance_id'],'environments':native_environments,
                'mutator':mutator,'previous_obs':previous_obs,'carry_policy':jax.device_get(carry_policy),
                'carry_train':jax.device_get(carry_train),'actions':actions,'resets':resets,
                'source_steps':source_steps,'physical_steps':physical_steps,'updates':updates,
                'imagined_steps':imagined_steps,'ratio_prev':ratio._prev,'stream_index':stream.index,
                'stream_current':stream.current,'elapsed_seconds_observed':elapsed_before+time.perf_counter()-started,
                'learning_epochs':learning_epochs,'training_cases':training_cases,
                'agent_runtime':{'policy_params':jax.device_get(agent.policy_params),
                    'pending_sync':jax.device_get(agent.pending_sync),
                    'pending_outs':jax.device_get(agent.pending_outs),
                    'pending_mets':jax.device_get(agent.pending_mets),
                    'n_batches':int(agent.n_batches)}}
            manifest=snapshots.save(agent,replay,state)
            _json(output/'learning_progress.json',{'status':'running','training_instance_id':job['training_instance_id'],**manifest})
            last_commit=time.monotonic();last_committed_steps=physical_steps
            heartbeat(phase='native_checkpoint',physical_steps=physical_steps,optimizer_updates=updates,last_durable_commit=manifest['generation'])
            return manifest

        while physical_steps+env_count<=int(job['steps']) and updates<int(job['max_updates']):
            observations=[];executed=[]
            for i,env in enumerate(native_environments):
                before=env.physical_steps
                real=env.step(actions[i],bool(resets[i]));physical_steps+=env.physical_steps-before
                observations.append(mutator.apply(i,previous_obs[i],real) if not real['is_first'] else real)
                if bool(real['is_first']):training_cases.append(dict(env.current_case))
                executed.append(env.last_executed);previous_obs[i]=observations[-1]
                if env.completed_rows:
                    for case,rows in env.completed_rows:
                        filename=output/'learning_traces'/f'epoch_{len(learning_epochs)+1:07d}.npz';filename.parent.mkdir(exist_ok=True)
                        np.savez_compressed(filename,**{k:np.asarray([row[k] for row in rows]) for k in rows[0]})
                        learning_epochs.append({'path':str(filename),'sha256':_hash_bytes(filename),
                            'size_bytes':filename.stat().st_size,'case':case,'complete':True,
                            'worker':i,'epoch_unit':'actual_environment_episode'})
                        env.completed_rows=[]
            # Source carry stores the previously proposed action. Replace it with
            # the actual environment action before processing the next observation.
            carry_policy=(*carry_policy[:3],{'action':[jax.device_put(np.int32(a)) for a in executed]})
            obs={k:np.stack([x[k] for x in observations]) for k in observations[0]}
            carry_policy,acts,outs=agent.policy(carry_policy,obs,mode='train')
            mask=~obs['is_last'];acts={k:v*mask.astype(v.dtype) for k,v in acts.items()}
            actions=acts['action'];resets=obs['is_last'].copy()
            transitions={**obs,**acts,**outs}
            for i in range(env_count):
                transaction={k:np.asarray(v[i]) for k,v in transitions.items()}
                old_current=replay.current.get(i)
                replay.add(transaction,i);source_steps+=1
                if old_current:snapshots.dirty.add(str(old_current[0]))
                if i in replay.current:snapshots.dirty.add(str(replay.current[i][0]))
                if len(replay)<batch_steps:continue
                for _ in range(ratio(source_steps)):
                    if updates>=int(job['max_updates']):break
                    batch=next(stream)
                    # Synchronous equivalent of agent.stream: same source device
                    # placement, batch counter and _seeds, without hidden prefetch.
                    batch=internal.device_put(batch,agent.train_sharded)
                    counter=int(agent.n_batches);agent.n_batches.increment()
                    batch={**batch,'seed':agent._seeds(counter,agent.train_mirrored)}
                    carry_train,training_out,metrics=agent.train(carry_train,batch)
                    jax.block_until_ready(carry_train);updates+=1
                    progress.update(physical_steps=physical_steps,optimizer_updates=updates,source_observation_steps=source_steps)
                    K=min(int(raw['agent']['imag_last'] or raw['batch_length']),int(raw['batch_length']))
                    imagined_steps+=int(raw['batch_size'])*K*int(raw['agent']['imag_length'])
                    if 'replay' in training_out:
                        ids=np.asarray(training_out['replay']['stepid'])
                        for row in ids:
                            for value in row:snapshots.dirty.add(str(elements.UUID(value.tobytes()[:-4])))
                        replay.update(training_out['replay'])
            progress.update(training_instance_id=job['training_instance_id'],physical_steps=physical_steps,
                            optimizer_updates=updates,imagined_steps=imagined_steps,
                            elapsed_seconds=elapsed_before+time.perf_counter()-started)
            if time.monotonic()-last_commit>=checkpoint_seconds or physical_steps-last_committed_steps>=checkpoint_steps:
                commit()
        if updates==0:
            commit()
            return {'status':'inconclusive','reason':'Declared physical exposure ended before the source replay warmup produced any full learner update.',
                    'training_instance_id':job['training_instance_id'],'physical_steps':physical_steps,'optimizer_updates':0}
        final=commit();checkpoint_dir=Path(final['checkpoint_dir'])
        config_path=output/'config.yaml'
        with config_path.open('w') as stream_file:YAML().dump(raw,stream_file)
        files=[]
        for path in (config_path,checkpoint_dir/'agent.pkl',checkpoint_dir/'done'):
            files.append({'path':str(path),'size_bytes':path.stat().st_size,'sha256':_hash_bytes(path)})
        staged={'config_path':str(config_path),'checkpoint_dir':str(checkpoint_dir),'files':files,
                'artifact_id':job['training_instance_id'],'source_commit':subject.source['source_commit'],
                'development_fixture':bool(subject.development_fixture)}
        _json(output/'learning_trace_manifest.json',{'training_instance_id':job['training_instance_id'],
             'epochs':learning_epochs,'epoch_unit':'actual_environment_episode',
             'reward_policy':job.get('reward_policy'),'incomplete_final_episodes':len([x for x in native_environments if x.pending_rows])})
        return {'status':'completed','staged_manifest':staged,'physical_steps':physical_steps,
            'source_observation_steps':source_steps,'optimizer_updates':updates,'imagined_steps':imagined_steps,
            'training_cases':training_cases,'learning_trace_manifest':str(output/'learning_trace_manifest.json'),
            'learning_trace_manifest_sha256':_hash_bytes(output/'learning_trace_manifest.json'),
            'training_instance_id':job['training_instance_id'],'operator_activation_counts':dict(mutator.counts),
            'operator_changed_value_counts':dict(mutator.changed_counts),
            'operator_activation_examples':mutator.examples,
            'operator_sites':applied,'environment_identity':environment_identity(saved_config),
            'collector_profile':'source_full_learner_synchronous_seeded_collection_v1',
            'continuation_claim':'new explicitly seeded continuation window; not exact historical process continuation' if job['origin_kind']=='continuation' else 'source full learner from initialization',
            'elapsed_seconds_observed':elapsed_before+time.perf_counter()-started,
            'latest_native_snapshot':final,'development_fixture':bool(subject.development_fixture),
            'stop_reason':'optimizer_update_cap' if updates>=int(job['max_updates']) else 'physical_step_cap'}
    finally:
        timer_stop.set();author.lambda_return=original_lambda
        if agent is not None:
            for value in jax.tree.leaves(getattr(agent,'params',{})):
                if hasattr(value,'delete'):value.delete()
            for value in jax.tree.leaves(getattr(agent,'policy_params',{})):
                if hasattr(value,'delete'):value.delete()
        if replay is not None and getattr(replay,'workers',None):replay.workers.shutdown(wait=True)
        # Restore the one resident acting subject from its verified small cache.
        subject._load(restore_manifest,saved_config,heartbeat)
        subject.validation=saved_validation
