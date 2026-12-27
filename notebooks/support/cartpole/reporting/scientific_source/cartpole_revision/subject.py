"""Strict checkpoint restoration and isolated controllers over one resident model."""
from __future__ import annotations
import contextlib,copy,importlib.util,json,re,shutil,time,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .util import PrerequisiteBlocked,digest,read_json,sha256,write_json,plain,synchronize
from .vendor.muzero_general import models
from .vendor.muzero_general.search_reference import MCTS,Node,MinMaxStats

FAULTS={
 "clean":{"component":"none","operator":"identity","magnitude":0,"mbrl_specific":False},
 "sham":{"component":"instrumentation","operator":"identity_copy","magnitude":0,"mbrl_specific":False},
 "dynamics_action_swap":{"component":"dynamics","operator":"swap_action_one_hot_at_recurrent_input","magnitude":1,"mbrl_specific":True},
 "reward_sign":{"component":"reward","operator":"reverse_categorical_support","magnitude":-1,"mbrl_specific":True},
 "value_sign":{"component":"value","operator":"reverse_categorical_support","magnitude":-1,"mbrl_specific":False},
 "planner_discount_zero":{"component":"planner","operator":"replace_search_discount","magnitude":0,"mbrl_specific":True},
 "representation_permute":{"component":"representation","operator":"roll_latent_coordinates","magnitude":1,"mbrl_specific":False},
 "dynamics_latent_permute":{"component":"dynamics","operator":"roll_predicted_latent_coordinates","magnitude":1,"mbrl_specific":True},
}
_VERIFIED_LOCAL=set()

def locate_subject(config):
    if config.original_agents_root:
        roots=[Path(config.original_agents_root)]
    else:
        roots=[Path('/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents'),Path('/content/drive/MyDrive/agents')]
    found=[p/'muzero'/'cartpole' for p in roots if (p/'muzero'/'cartpole').is_dir()]
    if not found:raise PrerequisiteBlocked('Shared CartPole folder not visible. Expected /content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents/muzero/cartpole or /content/drive/MyDrive/agents/muzero/cartpole. Mount the executing account and set ORIGINAL_AGENTS_ROOT to the folder ending in agents.')
    # Multiple shortcut aliases can refer to identical contents. Prefer explicitly
    # specified root or first existing full-project shortcut; checkpoint hash decides.
    return found[0]

def inventory(directory):
    directory=Path(directory);rows=[]
    for p in sorted(directory.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(directory)
        if len(rel.parts)>5:continue
        if p.suffix.lower() in {'.zip','.pt','.pth','.checkpoint','.json','.yaml','.yml','.pkl','.pickle'} or 'tfevents' in p.name:
            st=p.stat();rows.append({'relative_path':str(rel),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
    return rows

def stage_checkpoint(config,directory,records):
    cache=Path(config.local_work_root)/'source_cache';cache.mkdir(parents=True,exist_ok=True)
    if config.checkpoint_path:
        candidates=[Path(config.checkpoint_path)]
    else:
        candidates=[Path(directory)/r['relative_path'] for r in records if Path(r['relative_path']).name in {'model.checkpoint','model.checkpoint.zip'}]
    if not candidates:raise PrerequisiteBlocked('No model.checkpoint or model.checkpoint.zip in the selected subject directory. Set checkpoint_path to the actual inventory entry; no filename or weights are synthesized.')
    cache_manifest=cache/'import.json';old=read_json(cache_manifest) if cache_manifest.exists() else None
    matches=[];hashes=[]
    for p in candidates:
        if not p.is_file():continue
        stat=p.stat()
        local=cache/'model.checkpoint'
        unchanged=old and old.get('source_path')==str(p) and old.get('source_bytes')==stat.st_size and old.get('source_mtime_ns')==stat.st_mtime_ns and old.get('sha256')==config.expected_checkpoint_sha256 and local.exists() and local.stat().st_size==stat.st_size
        if unchanged:
            ls=local.stat();key=(str(local),ls.st_size,ls.st_mtime_ns,old['sha256'])
            if key in _VERIFIED_LOCAL or sha256(local)==old['sha256']:
                _VERIFIED_LOCAL.add(key);return local,{**old,'reused':True}
        h=sha256(p);hashes.append({'path':str(p),'sha256':h,'bytes':stat.st_size})
        if h==config.expected_checkpoint_sha256:matches.append((p,h,stat))
    if not matches:raise PrerequisiteBlocked('Checkpoint identity differs from the supplied inventory. Inspect these exact candidates before changing expected_checkpoint_sha256: '+json.dumps(hashes))
    p,h,stat=matches[0];local=cache/'model.checkpoint';shutil.copy2(p,local)
    if sha256(local)!=h:raise IOError('Checkpoint staging checksum mismatch')
    ls=local.stat();_VERIFIED_LOCAL.add((str(local),ls.st_size,ls.st_mtime_ns,h))
    info={'source_path':str(p),'source_bytes':stat.st_size,'source_mtime_ns':stat.st_mtime_ns,'sha256':h,'local_path':str(local),'duplicate_identical_paths':[str(x[0]) for x in matches],'reused':False,'format':'torch_serialization_zip' if zipfile.is_zipfile(local) and any(n.endswith('data.pkl') for n in zipfile.ZipFile(local).namelist()) else 'torch_serialization_or_unknown'}
    write_json(cache_manifest,info);return local,info

def load_weights(path,trusted_legacy_pickle=False):
    try:payload=torch.load(path,map_location='cpu',weights_only=True)
    except Exception as e:
        if not trusted_legacy_pickle:raise PrerequisiteBlocked(f'Safe PyTorch load failed ({type(e).__name__}: {e}). File was not renamed/extracted or partially loaded. Inspect the checkpoint provenance; trusted_legacy_pickle=True is only for this verified, trusted legacy serialization.') from e
        payload=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(payload,dict) or 'weights' not in payload:raise PrerequisiteBlocked("Checkpoint must contain its actual 'weights' dictionary; random/partial fallback is prohibited")
    w=payload['weights']
    if not isinstance(w,dict) or not w:raise PrerequisiteBlocked('Empty or invalid weights')
    return w,payload

def infer_architecture(weights):
    prefixes=['representation_network','dynamics_encoded_state_network','dynamics_reward_network','prediction_policy_network','prediction_value_network']
    shapes={}
    for prefix in prefixes:
        pairs=[]
        for k,v in weights.items():
            m=re.fullmatch(re.escape(prefix)+r'\.module\.(\d+)\.weight',k)
            if m:
                if v.ndim!=2:raise PrerequisiteBlocked('Only the recovered fully connected MuZero shape is supported; convolutional checkpoints need a different subject definition')
                pairs.append((int(m.group(1)),tuple(v.shape)))
        if not pairs:raise PrerequisiteBlocked(f'Missing expected tensor namespace {prefix}. No silent key stripping or strict=False.')
        shapes[prefix]=[s for _,s in sorted(pairs)]
    rep=shapes[prefixes[0]];dyn=shapes[prefixes[1]];rew=shapes[prefixes[2]];pol=shapes[prefixes[3]];val=shapes[prefixes[4]]
    latent=rep[-1][0];support=(val[-1][0]-1)//2
    if rep[0][1]!=4 or dyn[0][1]!=latent+2 or dyn[-1][0]!=latent or pol[-1][0]!=2 or rew[-1][0]!=2*support+1 or val[-1][0]!=2*support+1:raise PrerequisiteBlocked('Checkpoint shape is incompatible with four-dimensional CartPole, two actions and one categorical support')
    cfg={'network':'fullyconnected','observation_shape':(4,1,1),'stacked_observations':0,'action_space':[0,1],'encoding_size':latent,'support_size':support,'fc_representation_layers':[s[0] for s in rep[:-1]],'fc_dynamics_layers':[s[0] for s in dyn[:-1]],'fc_reward_layers':[s[0] for s in rew[:-1]],'fc_policy_layers':[s[0] for s in pol[:-1]],'fc_value_layers':[s[0] for s in val[:-1]]}
    return cfg,shapes

class TracedModel(torch.nn.Module):
    def __init__(self,base,fault='clean'):
        super().__init__();self.base=base;self.fault=fault;self.calls={k:0 for k in ['initial','recurrent','representation','dynamics','reward','policy','value']};self.changes={};self.handles=[];self.last_initial=None
    def _hook(self,name):
        def hook(module,inputs,output):
            self.calls[name]+=1;new=output
            if (self.fault=='reward_sign' and name=='reward') or (self.fault=='value_sign' and name=='value'):new=output.flip(-1)
            elif (self.fault=='representation_permute' and name=='representation') or (self.fault=='dynamics_latent_permute' and name=='dynamics'):new=output.roll(1,-1)
            elif self.fault=='sham':new=output.clone()
            if new is not output and name not in self.changes:
                diff=(new-output).detach();self.changes[name]={'max_abs_delta':float(diff.abs().max().cpu()),'l2_delta':float(diff.square().sum().sqrt().cpu()),'changed':bool(torch.any(diff!=0).cpu())}
            return new
        return hook
    def __enter__(self):
        mapping={'representation':'representation_network','dynamics':'dynamics_encoded_state_network','reward':'dynamics_reward_network','policy':'prediction_policy_network','value':'prediction_value_network'}
        for name,attr in mapping.items():self.handles.append(getattr(self.base,attr).register_forward_hook(self._hook(name)))
        return self
    def __exit__(self,*args):
        for h in self.handles:h.remove()
        self.handles=[]
    def initial_inference(self,obs):
        self.calls['initial']+=1;self.last_initial=self.base.initial_inference(obs);return self.last_initial
    def recurrent_inference(self,latent,action):
        self.calls['recurrent']+=1
        if self.fault=='dynamics_action_swap':action=1-action;self.changes.setdefault('dynamics_action',{'changed':True,'max_abs_delta':1.0,'l2_delta':1.0})
        return self.base.recurrent_inference(latent,action)

class PrivateMCTS(MCTS):
    """Same source selection arithmetic; random draws belong to this episode."""
    def __init__(self,config,rng):super().__init__(config);self.rng=rng
    def select_child(self,node,min_max_stats):
        scores={a:self.ucb_score(node,c,min_max_stats) for a,c in node.children.items()}
        best=max(scores.values());a=int(self.rng.choice([a for a,v in scores.items() if v==best]));return a,node.children[a]

def configure_single_device(model):
    """Retain checkpoint namespaces while using the worker's explicit device.

    The reference constructor wraps each head in DataParallel. Moving tensors
    to CPU does not clear CUDA IDs discovered at construction. Empty dispatch
    IDs preserve the original .module parameters/hooks and call that module
    directly, including after a later explicit CPU/CUDA profile transition.
    """
    for module in model.modules():
        if isinstance(module,torch.nn.DataParallel):module.device_ids=[]
    return model

class Subject:
    def __init__(self,model,architecture,checkpoint_sha,planning_profile,device='cpu'):
        self.model=configure_single_device(model).to(device).eval();self.architecture=architecture;self.checkpoint_sha=checkpoint_sha;self.planning_profile=copy.deepcopy(planning_profile);self.device=str(device);self.support_size=architecture['support_size'];self.subject_id=digest({'checkpoint':checkpoint_sha,'architecture':architecture,'model_source':read_json(Path(__file__).parent/'vendor/muzero_general/SOURCE.json')})
    def clone(self):return copy.deepcopy(self.model)
    def controller_id(self,controller):return digest({'subject':self.subject_id,'controller':controller,'profile':self.planning_profile if controller!='historical_head' else {'selection':'initial_policy_logits_argmax','mcts':False},'precision':'float32'})
    @contextlib.contextmanager
    def instrument(self,fault='clean',model=None):
        if fault not in FAULTS:raise ValueError('Unknown fault '+fault)
        with TracedModel(self.model if model is None else model,fault) as traced:yield traced
    @torch.no_grad()
    def act(self,observation,controller,rng,traced,training=False,temperature=None):
        obs=torch.as_tensor(np.asarray(observation,dtype=np.float32),device=self.device).reshape(1,4,1,1)
        if controller=='historical_head':
            v,r,logits,latent=traced.initial_inference(obs);action=int(logits.argmax(1).item());value=float(models.support_to_scalar(v,self.support_size).item());visits=None;q=None;depth=0
        elif controller=='declared_mcts25':
            p={**self.planning_profile,'action_space':[0,1],'players':[0],'support_size':self.support_size}
            if traced.fault=='planner_discount_zero':p['discount']=0.0;traced.changes['planner']={'changed':self.planning_profile['discount']!=0,'max_abs_delta':self.planning_profile['discount']}
            cfg=SimpleNamespace(**p);v,r,logits,latent=traced.initial_inference(obs)
            root=Node(0);root.expand([0,1],0,float(models.support_to_scalar(r,self.support_size).item()),logits,latent)
            if training:
                noise=rng.dirichlet([cfg.root_dirichlet_alpha]*2);fraction=cfg.root_exploration_fraction
                for a,n in zip([0,1],noise):root.children[a].prior=root.children[a].prior*(1-fraction)+n*fraction
            tree=PrivateMCTS(cfg,rng);root,extra=tree.run(traced,np.asarray(observation,dtype=np.float32).reshape(4,1,1),[0,1],0,False,override_root_with=root)
            counts=np.array([root.children[a].visit_count for a in [0,1]],dtype=float)
            if int(counts.sum())!=cfg.num_simulations:raise RuntimeError('MCTS simulation accounting changed')
            visits=(counts/counts.sum()).tolist();temp=(1.0 if training else p['temperature']) if temperature is None else temperature
            if temp==0:action=int(np.argmax(counts))
            else:
                probs=counts**(1/temp);probs/=probs.sum();action=int(rng.choice([0,1],p=probs))
            # Unvisited children retain the source search's Q=0 initialization;
            # visits separately disclose which estimates have simulation support.
            value=float(root.value());q=[float(root.children[a].reward+cfg.discount*root.children[a].value()) for a in [0,1]];depth=extra['max_tree_depth']
        else:raise ValueError('Unknown controller '+controller)
        return action,{'logits':logits[0].detach().cpu().numpy().tolist(),'latent':latent[0].detach().cpu().numpy().tolist(),'value':value,'visits':visits,'q_values':q,'tree_depth':depth}

def restore_subject(config,heartbeat=None):
    start=time.monotonic()
    if heartbeat:heartbeat.update(phase='inventory_and_checkpoint_import')
    directory=locate_subject(config);records=inventory(directory);path,info=stage_checkpoint(config,directory,records)
    weights,payload=load_weights(path,config.trusted_legacy_pickle);arch,shapes=infer_architecture(weights)
    model=models.MuZeroNetwork(SimpleNamespace(**arch));model.load_state_dict(weights,strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):raise PrerequisiteBlocked('Checkpoint contains nonfinite parameters; strict shapes alone are insufficient')
    torch.set_num_threads(config.torch_threads)
    if str(config.device).startswith('cuda') and not torch.cuda.is_available():raise PrerequisiteBlocked('Requested CUDA is unavailable. Select a Colab GPU or set device=cpu.')
    subject=Subject(model,arch,info['sha256'],config.planning_profile,config.device)
    metadata={'subject_id':subject.subject_id,'directory':str(directory),'inventory':records,'import':info,'architecture':arch,'tensor_shapes':shapes,'strict_load':True,'checkpoint_keys':list(payload.keys()),'historical_path':'initial_inference_policy_argmax','historical_mcts_used':False,'original_training_source_commit':'unresolved','architecture_evidence':'tensor_shapes + source-compatible fully connected constructor; strict tensor load does not recover undocumented training settings','planning_profile_provenance':'prospective controller using reconstructed notebook candidate settings, not asserted historical training metadata','learner_state_present':{k:k in payload and payload[k] is not None for k in ['optimizer_state','optimizer_state_dict','replay_buffer','training_step']},'cold_import_seconds':time.monotonic()-start}
    del payload,weights
    return subject,metadata

