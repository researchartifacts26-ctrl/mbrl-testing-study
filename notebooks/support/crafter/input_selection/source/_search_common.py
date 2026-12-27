"""Shared execution and representation utilities; no benchmark is defined here.

Every pending execution is committed *before* it starts.  Its key and selected
input survive a runtime loss. Framework state changes are committed afterwards.
The campaign context is responsible for reusing an already committed execution
under that same key without charging it twice.
"""
from __future__ import annotations
import copy
from contextlib import nullcontext
import hashlib
import inspect
import json
import math
from pathlib import Path
import numpy as np

class ScientificPrecondition(RuntimeError):
    def __init__(self, reason, status='pending_prerequisite'):
        super().__init__(reason); self.status=status

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def settings(ctx, defaults):
    return {**defaults, **ctx.config.get('frameworks', {}).get(ctx.framework, {})}

def state_init(state, framework):
    s=copy.deepcopy(state or {})
    if s and s.get('framework') != framework:
        raise ValueError('Framework checkpoint identity mismatch')
    s.setdefault('framework',framework); s.setdefault('cursor',0)
    s.setdefault('pending',None); s.setdefault('decisions',[])
    return s

def episode_config(ctx):
    p=ctx.config.get('episode',{})
    if 'max_steps' not in p:
        raise ScientificPrecondition('Missing verified common episode horizon')
    return p

def new_case(ctx, *, prefix=True):
    p=episode_config(ctx)
    length=int(ctx.rng.integers(0,int(p.get('prefix_max_steps',32))+1)) if prefix else 0
    seeds=p.get('world_seeds')
    world=int(ctx.rng.choice(seeds)) if seeds else int(ctx.rng.integers(0,2**31-1))
    return {'world_seed':world,'agent_seed':int(ctx.rng.integers(0,2**31-1)),
            'max_steps':int(p['max_steps']),
            'action_prefix':ctx.rng.integers(0,int(p.get('action_count',17)),size=length).tolist(),
            'observation_transform':None}

def mutate_case(ctx, case, *, change_world_probability=0.0):
    """One categorical prefix edit; seed integers are never treated as distances."""
    out=copy.deepcopy(case); p=episode_config(ctx)
    a=list(out.get('action_prefix',[])); n=int(p.get('action_count',17))
    limit=int(p.get('prefix_max_steps',32))
    if ctx.rng.random()<change_world_probability:
        seeds=p.get('world_seeds')
        out['world_seed']=int(ctx.rng.choice(seeds)) if seeds else int(ctx.rng.integers(0,2**31-1))
    elif not a:
        a=[int(ctx.rng.integers(n))]
    else:
        choices=['replace','delete']+(['insert'] if len(a)<limit else [])
        operation=str(ctx.rng.choice(choices)); idx=int(ctx.rng.integers(len(a)))
        if operation=='replace':
            shift=int(ctx.rng.integers(1,n)); a[idx]=(int(a[idx])+shift)%n
        elif operation=='delete': del a[idx]
        else: a.insert(idx,int(ctx.rng.integers(n)))
    out['action_prefix']=a
    out.pop('setup_only',None); out.pop('setup_controller',None)
    return out

def case_distance(a,b):
    """Categorical edit proxy for reported input distance; not physical distance."""
    x,y=a.get('action_prefix',[]),b.get('action_prefix',[])
    distance=sum(i!=j for i,j in zip(x,y))+abs(len(x)-len(y))
    distance+=int(a['world_seed']!=b['world_seed'])
    return float(math.sqrt(distance))

def begin_evaluation(ctx,s,make_case,*,role='search',metadata=None,subject=None,parent_id=None):
    if s['pending'] is None:
        case=make_case() if callable(make_case) else copy.deepcopy(make_case)
        s['pending']={'case':case,'key':f"{s['framework']}/{s['cursor']:06d}",
                      'role':role,'metadata':copy.deepcopy(metadata or {}),
                      'subject':subject,'parent_id':parent_id}
        ctx.checkpoint(s)
    p=s['pending']
    result=ctx.evaluate(p['case'],key=p['key'],role=p['role'],metadata=p['metadata'],
                        subject=p['subject'],parent_id=p['parent_id'])
    return result,p

def finish_evaluation(ctx,s,decisions=None):
    s['cursor']+=1; s['pending']=None
    ctx.checkpoint(s,decisions=decisions)
    ctx.heartbeat(phase='testing',framework=s['framework'],completed=s['cursor'],
                  remaining=ctx.remaining)

def usable(row):
    return bool(row.get('valid')) and row.get('process_error') is None and row.get('return') is not None

def native_crash(row):
    # CureFuzz/MDPFuzz native crash remains distinct from common low achievement.
    return ('death' in row.get('failure_types',[]) or bool(row.get('death',False))
            or (row.get('final_health') is not None and float(row['final_health'])<=0))

def compact(row):
    keys=('episode_id','case_id','case','return','length','failure','failure_types',
          'achievements','coverage_features','behaviour','trace_path','valid',
          'oracle_eligible','process_error','training_identity','training_instance_id',
          'trace_sha256','prefix_steps','policy_return','final_health','setup_target_reached')
    return {k:copy.deepcopy(row[k]) for k in keys if k in row}

def read_trace(ctx,row,keys):
    """Request only required NPZ members; RGB frames remain compressed on disk.

    Legacy/development contexts may have the older one-argument loader. Inspect
    its public signature once, rather than catching TypeError from real I/O.
    """
    accepts=getattr(ctx,'_search_trace_accepts_keys',None)
    if accepts is None:
        parameters=inspect.signature(ctx.load_trace).parameters
        accepts='keys' in parameters or any(v.kind==inspect.Parameter.VAR_KEYWORD for v in parameters.values())
        ctx._search_trace_accepts_keys=accepts
    values=ctx.load_trace(row,keys=tuple(keys)) if accepts else ctx.load_trace(row)
    return {key:values[key] for key in keys if key in values}

def states(ctx,row,trace=None):
    trace=read_trace(ctx,row,('semantic_state_features',)) if trace is None else trace
    key='semantic_state_features'
    if key not in trace:
        raise ScientificPrecondition('Trace lacks semantic_state_features; trajectory algorithms require actual physical-state descriptors, not one terminal summary')
    values=np.asarray(trace[key],dtype=np.float64)
    if values.ndim!=2 or len(values)<1 or not np.isfinite(values).all():
        raise ValueError('Invalid complete semantic state trace')
    return values

def terminal(ctx,row): return states(ctx,row)[-1]

def decision(claim,*,alarm=None,rows=(),unit='episode',truth=None,reason=None,**extra):
    out={'claim':claim,'native_alarm':alarm,'unit':unit,'truth':truth,
         'evidence_episode_ids':[r['episode_id'] for r in rows],**extra}
    if reason:out['reason']=reason
    return out

def finish(ctx,s,status='completed',reason=None):
    s['final_status']=status; s['final_reason']=reason
    ctx.checkpoint(s)
    ctx.set_status(status,reason)
    return s

def require_reference(ctx,role,*,training=False,conditions=True):
    ds=ctx.reference_dataset(role,condition_specific=conditions)
    if not isinstance(ds,dict) or not ds.get('rows'):
        raise ScientificPrecondition(f'Missing nonempty {role} dataset manifest')
    if training and not ds.get('training_identity'):
        raise ScientificPrecondition(f'{role} requires genuine learning-history identity; frozen-agent calibration is not a learning history')
    if ds.get('role') in ('production','validation','held_out'):
        raise ValueError('Held-out/production observations cannot fit a tester')
    if not ctx.config.get('development_fixture',False):
        if ds.get('model_id') is None:
            raise ScientificPrecondition(f'{role} manifest lacks the model identity of the recorded data')
        if ds['model_id']!=ctx.model_id and not ds.get('declared_transfer_history'):
            raise ScientificPrecondition(f'{role} comes from another model; an explicitly identified transfer-history condition is required')
    return ds

def save_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,sort_keys=True,allow_nan=False));tmp.replace(path)

def torch_state(network,optimizer=None):
    out={'network':{k:v.detach().cpu().tolist() for k,v in network.state_dict().items()}}
    if optimizer is not None:
        out['optimizer']=[]
        for name,p in network.named_parameters():
            st=optimizer.state.get(p,{})
            out['optimizer'].append({'name':name,'values':{k:(v.detach().cpu().tolist() if hasattr(v,'detach') else v) for k,v in st.items()}})
    return out

def load_torch_state(network,s,optimizer=None):
    import torch
    original=network.state_dict()
    if set(s['network'])!=set(original):raise ValueError('Tester network schema mismatch')
    data={k:torch.as_tensor(s['network'][k],dtype=v.dtype) for k,v in original.items()}
    for k,v in data.items():
        if v.shape!=original[k].shape or not torch.isfinite(v).all():raise ValueError('Invalid tester tensor')
    network.load_state_dict(data,strict=True)
    if optimizer is not None:
        named=dict(network.named_parameters());optimizer.state.clear()
        for st in s.get('optimizer',[]):
            p=named[st['name']]
            optimizer.state[p]={k:torch.as_tensor(v,dtype=p.dtype) for k,v in st['values'].items()}

def artifact_path(result):
    return Path(result['path'] if isinstance(result,dict) else result)

def dump_network(path,network,optimizer=None,metadata=None):
    """Data-only NPZ; never serialize executable Python objects."""
    arrays={'net/'+k:v.detach().cpu().numpy() for k,v in network.state_dict().items()}
    if optimizer is not None:
        for name,p in network.named_parameters():
            for key,v in optimizer.state.get(p,{}).items():
                arrays['opt/'+name+'/'+key]=v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
    arrays['metadata_json']=np.asarray(json.dumps(metadata or {},sort_keys=True,allow_nan=False))
    np.savez_compressed(path,**arrays)

def restore_network(path,network,optimizer=None):
    import torch
    with np.load(path,allow_pickle=False) as data:
        expected=network.state_dict()
        network.load_state_dict({k:torch.as_tensor(data['net/'+k].copy(),dtype=v.dtype) for k,v in expected.items()},strict=True)
        if optimizer is not None:
            optimizer.state.clear()
            for name,p in network.named_parameters():
                prefix='opt/'+name+'/'
                saved={k[len(prefix):]:torch.as_tensor(data[k].copy(),dtype=p.dtype) for k in data.files if k.startswith(prefix)}
                if saved:optimizer.state[p]=saved
        return json.loads(str(data['metadata_json']))

class CaseCodec:
    """Declared discrete prefix encoding. Seeds are bit strings, not coordinates.

Dense uses interval encoding for each categorical action as in GMBT's text-input
mapping. One-hot uses genuine category directions for Indago saliency.
"""
    def __init__(self,ctx,one_hot=False):
        p=episode_config(ctx);self.length=int(p.get('prefix_max_steps',32));self.n=int(p.get('action_count',17))
        self.horizon=int(p['max_steps']);self.one_hot=one_hot
        self.dimension=31+self.length*(self.n+1) if one_hot else 32+self.length
    def encode(self,case):
        bits=[(int(case['world_seed'])>>i)&1 for i in range(31)]
        a=case.get('action_prefix',[])
        if len(a)>self.length:raise ValueError('Prefix exceeds declared input domain')
        if self.one_hot:
            slots=np.zeros((self.length,self.n+1),dtype=np.float32)
            for i in range(self.length):slots[i,int(a[i]) if i<len(a) else self.n]=1
            return np.concatenate([bits,slots.ravel()]).astype(np.float32)
        slots=[(int(a[i])+.5)/self.n if i<len(a) else 0.0 for i in range(self.length)]
        return np.asarray(bits+[len(a)/max(1,self.length)]+slots,dtype=np.float32)
    def decode(self,vector,agent_seed):
        v=np.clip(np.asarray(vector,dtype=np.float64),0,1)
        if v.shape!=(self.dimension,) or not np.isfinite(v).all():raise ValueError('Invalid generated input encoding')
        world=sum((int(v[i]>=.5)<<i) for i in range(31))
        if self.one_hot:
            a=[]
            for slot in v[31:].reshape(self.length,self.n+1):
                z=int(np.argmax(slot))
                if z==self.n:break
                a.append(z)
        else:
            count=min(self.length,max(0,int(np.rint(v[31]*self.length))))
            a=[min(self.n-1,max(0,int(x*self.n))) for x in v[32:32+count]]
        return {'world_seed':world,'agent_seed':int(agent_seed),'max_steps':self.horizon,'action_prefix':a,'observation_transform':None}


def cost_scope(ctx,name):
    return ctx.cost.scope(name) if hasattr(ctx,'cost') else nullcontext()


def policy_score(row):
    value=row.get('policy_return')
    if value is None:
        if row.get('case',{}).get('action_prefix') and not row.get('case',{}).get('setup_only'):
            raise ScientificPrecondition('Prepared-start episode lacks the policy-suffix return; tester rewards cannot guide the subject score')
        value=row.get('return')
    if value is None or not math.isfinite(float(value)):raise ValueError('No finite policy score')
    return float(value)
