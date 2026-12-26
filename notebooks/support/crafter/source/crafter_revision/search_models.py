"""Fitted tester models. The expensive Dreamer subject is never retrained here."""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import numpy as np
from ._search_common import *

def _mlp(dimension,seed,widths,outputs):
    import torch
    from torch import nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed));layers=[];n=dimension
        for width in widths:layers.extend([nn.Linear(n,int(width)),nn.ReLU()]);n=int(width)
        layers.append(nn.Linear(n,outputs));return nn.Sequential(*layers).cpu()

def _group_split(rows):
    # Immutable group-level split; generated/test outcomes never select the split.
    groups={}
    for row in rows:
        identity={'world_seed':row['case']['world_seed'],'prefix':row['case'].get('action_prefix',[])}
        g=digest(identity);groups.setdefault(g,[]).append(row)
    keys=sorted(groups)
    training=[];validation=[]
    for key in keys:
        (validation if int(key[:8],16)%5==0 else training).extend(groups[key])
    if not training or not validation:
        raise ScientificPrecondition('At least two nonempty configuration-group partitions required for fitted tester diagnostics')
    return training,validation

def run_indago(ctx,state=None):
    s=state_init(state,'Indago');p=settings(ctx,{'history_discard_fraction':.3,'epochs':100,'learning_rate':.0003,'hidden':32,'neighbors':10,'hc_steps':25,'batch_size':64})
    ds=require_reference(ctx,'learning_history',training=True)
    rows=sorted([r for r in ds['rows'] if usable(r) and r.get('failure') is not None],key=lambda r:r.get('training_episode_index',0))
    rows=rows[int(len(rows)*float(p['history_discard_fraction'])):]
    if len({bool(r['failure']) for r in rows})<2:
        return finish(ctx,s,'inconclusive','Genuine learning history does not contain both failure classes after the fixed filter')
    codec=CaseCodec(ctx,one_hot=True)
    train,val=_group_split(rows)
    if len({bool(r['failure']) for r in train})<2:
        return finish(ctx,s,'inconclusive','Training partition has one class; no constant predictor substitution')
    import torch
    from torch import nn
    if 'fit_seed' not in s:s['fit_seed']=int(ctx.rng.integers(2**31-1));ctx.checkpoint(s)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(s['fit_seed']))
        net=nn.Sequential(nn.Linear(codec.dimension,int(p['hidden'])),nn.BatchNorm1d(int(p['hidden'])),
                          nn.ReLU(),nn.Linear(int(p['hidden']),2)).cpu()
    def fit(out):
        rng=np.random.default_rng(s['fit_seed']);optimizer=torch.optim.Adam(net.parameters(),lr=float(p['learning_rate']),foreach=False)
        x=torch.tensor(np.stack([codec.encode(r['case']) for r in train]));y=torch.tensor([int(bool(r['failure'])) for r in train])
        xv=torch.tensor(np.stack([codec.encode(r['case']) for r in val]));yv=torch.tensor([int(bool(r['failure'])) for r in val])
        counts=torch.bincount(y,minlength=2);weights=len(y)/(2*counts.float())
        loss_fn=nn.CrossEntropyLoss(weight=weights);best=None;best_loss=math.inf
        for epoch in range(int(p['epochs'])):
            net.train()
            for batch in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/int(p['batch_size'])))):
                optimizer.zero_grad(set_to_none=True);loss=loss_fn(net(x[batch]),y[batch]);loss.backward();optimizer.step()
            net.eval()
            with torch.no_grad():v=float(loss_fn(net(xv),yv))
            if v<best_loss:best_loss=v;best={k:t.clone() for k,t in net.state_dict().items()}
            ctx.heartbeat(phase='tester_fit',framework='Indago',epoch=epoch+1,total_epochs=p['epochs'])
        net.load_state_dict(best);net.eval()
        with torch.no_grad():prob=net(xv).softmax(-1)[:,1].numpy()
        pred=prob>=.5;truth=np.asarray([bool(r['failure']) for r in val])
        report={'held_out_training_groups':len(val),'tp':int(np.sum(pred&truth)),'tn':int(np.sum(~pred&~truth)),
                'fp':int(np.sum(pred&~truth)),'fn':int(np.sum(~pred&truth)),
                'brier':float(np.mean((prob-truth.astype(float))**2)),
                'claim':'learning_history_predictor_diagnostics_not_framework_fpr',
                'training_episode_ids':[r['episode_id'] for r in train], 'validation_episode_ids':[r['episode_id'] for r in val]}
        dump_network(out/'predictor.npz',net,metadata=report);save_json(out/'diagnostics.json',report)
        return report
    identity={'run_id':ctx.run_id,'model_id':ctx.model_id,'dataset_split_id':ds['dataset_split_id'],
              'training_identity':ds['training_identity'],'parameters':p,'seed':s['fit_seed'],'codec':'onehot_prefix_v1'}
    art=ctx.prepare('indago_predictor',identity,fit);restore_network(artifact_path(art)/'predictor.npz',net);net.eval()
    s['predictor_artifact']=art
    failures=[r for r in train if r['failure']]
    while s.get('pending') is not None or not ctx.exhausted:
        def generate():
            current=copy.deepcopy(failures[int(ctx.rng.integers(len(failures)))]['case'])
            current['agent_seed']=int(ctx.rng.integers(2**31-1))
            for _ in range(int(p['hc_steps'])):
                vector=torch.tensor(codec.encode(current),requires_grad=True)
                score=net(vector[None]).softmax(-1)[0,1]
                gradient=torch.autograd.grad(score,vector)[0].detach().numpy()
                candidates=[mutate_case(ctx,current,change_world_probability=.1) for _ in range(int(p['neighbors']))]
                candidates.sort(key=lambda c:float(gradient@(codec.encode(c)-codec.encode(current))),reverse=True)
                with torch.no_grad():scores=net(torch.tensor(np.stack([codec.encode(c) for c in candidates]))).softmax(-1)[:,1].numpy()
                best=int(np.argmax(scores))
                if float(scores[best])<=float(score.detach()):break
                current=candidates[best]
            return current
        row,pending=begin_evaluation(ctx,s,generate,role='surrogate_guided_search')
        with torch.no_grad():prob=float(net(torch.tensor(codec.encode(pending['case']))[None]).softmax(-1)[0,1])
        finish_evaluation(ctx,s,[decision('indago_executed_candidate_failure',alarm=row.get('failure') if row.get('oracle_eligible') else None,rows=[row],predicted_failure_probability=prob,predictor_artifact_id=art['artifact_id'])])
    return finish(ctx,s,'budget_exhausted')

class DiffusionGenerator:
    """Author-style time-conditioned posterior-mean model with connected novelty.

The paper's sampled novelty is discrete. A likelihood-ratio gradient is used
for its expected novelty term, with observed ancestral paths held fixed.
The source artifact's detached scalar cannot update the generator; that route
is not silently described as guidance here.
"""
    def __init__(self,dimension,p,seed):
        import torch
        from torch import nn
        self.t=torch;self.dimension=dimension;self.p=p;steps=int(p['diffusion_steps'])
        self.net=_mlp(dimension,seed,[256,512,256],dimension)
        position=np.arange(steps)[:,None]/np.power(10000,2*np.arange(dimension)[None,:]/dimension)
        position[:,0::2]=np.sin(position[:,0::2]);position[:,1::2]=np.cos(position[:,1::2]);position[0]=0
        self.embedding=torch.tensor(position,dtype=torch.float32)
        self.beta=torch.tensor(np.linspace(math.sqrt(.0004),math.sqrt(.02),steps)**2,dtype=torch.float32)
        self.alpha=1-self.beta;self.bar=torch.cumprod(self.alpha,0)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=float(p['learning_rate']),foreach=False)
    def mean(self,x,t):return self.net(x+self.embedding[t])
    def sample(self,rng):
        t=self.t;z=t.tensor(rng.normal(size=self.dimension),dtype=t.float32);path=[z.numpy().copy()]
        with t.no_grad():
            for step in reversed(range(len(self.beta))):
                z=self.mean(z,step)+self.beta[step].sqrt()*t.tensor(rng.normal(size=self.dimension),dtype=t.float32)
                path.append(z.numpy().copy())
        return z.numpy(),np.stack(path)
    def denoise_fit(self,vectors,steps,rng,ctx):
        t=self.t;x=t.tensor(vectors,dtype=t.float32);losses=[]
        for iteration in range(int(steps)):
            idx=int(rng.integers(len(x)));k=int(rng.integers(1,len(self.beta)));x0=x[idx]
            xt=self.bar[k].sqrt()*x0+(1-self.bar[k]).sqrt()*t.tensor(rng.normal(size=self.dimension),dtype=t.float32)
            mean=x0*self.bar[k-1].sqrt()*self.beta[k]/(1-self.bar[k])+xt*self.alpha[k].sqrt()*(1-self.bar[k-1])/(1-self.bar[k])
            loss=(self.mean(xt,k)-mean).square().mean()
            if not t.isfinite(loss):raise ValueError('Nonfinite diffusion loss')
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(float(loss.detach()))
            if iteration%50==0:ctx.heartbeat(phase='tester_fit',framework='GMBT',optimizer_updates=iteration+1,total_updates=steps)
        return float(np.mean(losses))
    def novelty_update(self,paths,costs,coefficient):
        t=self.t
        if not paths:return {'paths':0,'gradient_norm':None,'reason':'No on-policy generated paths'}
        self.opt.zero_grad(set_to_none=True);objective=t.tensor(0.,dtype=t.float32)
        for path,cost in zip(paths,costs):
            path=t.tensor(path,dtype=t.float32);log_prob=t.tensor(0.,dtype=t.float32)
            for index,k in enumerate(reversed(range(len(self.beta)))):
                residual=path[index+1]-self.mean(path[index],k)
                log_prob+=-.5*(residual.square()/self.beta[k]+t.log(2*math.pi*self.beta[k])).sum()
            objective+=float(cost)*log_prob/len(paths)
        objective*=float(coefficient);objective.backward()
        norm=float(t.sqrt(sum(p.grad.square().sum() for p in self.net.parameters() if p.grad is not None)))
        if not math.isfinite(norm):raise ValueError('Nonfinite connected novelty gradient')
        self.opt.step()
        return {'paths':len(paths),'gradient_norm':norm,'estimator':'on_policy_score_function',
                'novelty_cost_mean':float(np.mean(costs)),'nonzero_when_cost_varies':bool(norm>0)}

def run_gmbt(ctx,state=None):
    s=state_init(state,'GMBT');p=settings(ctx,{'initialization_executions':60,'initial_fit_steps':2000,'tune_fit_steps':100,
                    'diffusion_steps':50,'learning_rate':.0003,'tuning_interval':50,'normal_refresh':20,'novelty_lambda':.1,'terminal_bins':[9,9,9,9,10,10,22,10]})
    codec=CaseCodec(ctx)
    s.setdefault('normal_cases',[]);s.setdefault('window',[]);s.setdefault('novelty_counts',{});s.setdefault('fit_version',0)
    s.setdefault('generated_since_fit',0);s.setdefault('refresh_remaining',0)
    if 'fit_seed' not in s:s['fit_seed']=int(ctx.rng.integers(2**31-1));ctx.checkpoint(s)
    generator=DiffusionGenerator(codec.dimension,p,s['fit_seed'])
    if s.get('generator_artifact'):restore_network(artifact_path(s['generator_artifact'])/'generator.npz',generator.net,generator.opt)
    while s.get('pending') is not None or not ctx.exhausted:
        initial=len(s['normal_cases'])<int(p['initialization_executions']) and not s.get('generator_artifact')
        need_fit=not initial and (not s.get('generator_artifact') or (s['generated_since_fit']>=int(p['tuning_interval']) and s['refresh_remaining']==0))
        if need_fit:
            vectors=np.stack([codec.encode(r['case']) for r in s['normal_cases']+s['window']])
            version=int(s['fit_version'])+1
            identity={'run_id':ctx.run_id,'model_id':ctx.model_id,'parameters':p,'fit_version':version,
                      'prior_artifact':s.get('generator_artifact',{}).get('artifact_id'),
                      'data_ids':[r['episode_id'] for r in s['normal_cases']+s['window']],
                      'mechanism':'posterior_mean_diffusion_connected_novelty_v1'}
            def build(out):
                rng=np.random.default_rng(s['fit_seed']+version)
                paths=[];costs=[]
                for row in s['window']:
                    if row.get('generation_path'):
                        with np.load(artifact_path(row['generation_path'])/'path.npz',allow_pickle=False) as z:paths.append(z['path'])
                        costs.append(1-float(row['novelty']))
                diagnostic=generator.novelty_update(paths,costs,p['novelty_lambda']) if s.get('generator_artifact') else {'gradient_norm':None,'reason':'Unconditional initial fit'}
                diagnostic['denoising_mse']=generator.denoise_fit(vectors,p['tune_fit_steps'] if s.get('generator_artifact') else p['initial_fit_steps'],rng,ctx)
                dump_network(out/'generator.npz',generator.net,generator.opt,diagnostic);save_json(out/'guidance_diagnostic.json',diagnostic)
                return diagnostic
            art=ctx.prepare('gmbt_generator',identity,build);restore_network(artifact_path(art)/'generator.npz',generator.net,generator.opt)
            s['generator_artifact']=art;s['fit_version']=version;s['window']=[];s['normal_cases']=[];s['novelty_counts']={};s['generated_since_fit']=0
            ctx.checkpoint(s)
        normal=initial or s['refresh_remaining']>0
        if s['pending'] is None:
            if normal:case=new_case(ctx);path_art=None
            else:
                vector,path=generator.sample(ctx.rng);case=codec.decode(vector,int(ctx.rng.integers(2**31-1)))
                path_id={'run_id':ctx.run_id,'cursor':s['cursor'],'generator_artifact':s['generator_artifact']['artifact_id'],'case':case}
                def save_path(out):np.savez_compressed(out/'path.npz',path=path);return {'shape':list(path.shape)}
                path_art=ctx.prepare('gmbt_sample_path',path_id,save_path)
            metadata={'generation_path':path_art}
        else:case=s['pending']['case'];metadata=s['pending']['metadata']
        row,pending=begin_evaluation(ctx,s,case,role='normal_initialization' if initial else 'normal_refresh' if normal else 'diffusion_generated',metadata=metadata)
        dec=[]
        if usable(row):
            vector=terminal(ctx,row);grid=tuple(min(int(b)-1,max(0,int(v*int(b)))) for b,v in zip(p['terminal_bins'],vector))
            cell=':'.join(map(str,grid));count=s['novelty_counts'].get(cell,0)+1;s['novelty_counts'][cell]=count
            novelty=math.exp(-(count-1))
            item={**compact(row),'novelty':novelty,'generation_path':pending['metadata']['generation_path']}
            (s['normal_cases'] if normal else s['window']).append(item)
            dec.append(decision('gmbt_generated_crash',alarm=native_crash(row),rows=[row],terminal_cell=cell,terminal_novelty=novelty,fit_version=s['fit_version'],native_variant='paper_objective_score_function_correction'))
        if normal and not initial:s['refresh_remaining']-=1
        if not normal:
            s['generated_since_fit']+=1
            if s['generated_since_fit']>=int(p['tuning_interval']):s['refresh_remaining']=int(p['normal_refresh'])
        finish_evaluation(ctx,s,dec)
    return finish(ctx,s,'budget_exhausted')

# DLBT: corrected finite-horizon variant, with explicit abstraction limits.
# The old stationary/unbounded extraction is deliberately not callable.
DLBT_CONTROLLER_VERSION = 'crafter_dlbt_finite_horizon_v2'
DLBT_REVIEWED_HELPER_SHA256 = '4d6e4b49c25938f8d9008600c210a743b9e6136152b8f96177d41502224b65df'
BIN_COUNTS = (3, 3, 3, 3, 4, 4, 3, 5)
TARGET_DIMENSION = {'low_health': 0, 'low_food': 1, 'low_drink': 2}
ACTION_ALPHABET = '0123456789abcdefg'
NO_ACTION = '-'
UNRESOLVED_GATES = (
    'Target labels can mix alive and dead observations; abstract safe-target probability is unverified.',
    'Coarse elapsed-time labels do not guarantee physical-clock-consistent graph transitions.',
    'The declared stop fallback restricts execution to observed model support; it is a named variant.',
    'Mechanical verification is not native-method effectiveness or full abstraction validation.',
)


def _dlbt_sha(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def _dlbt_canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _dlbt_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return value


def semantic_bins(vector):
    """The same float64 conversion, flooring and clipping as frozen source."""
    values = [float(x) for x in vector]
    if len(values) != 8 or not all(math.isfinite(x) for x in values):
        raise ValueError('DLBT requires eight finite raw semantic descriptors.')
    return [min(c - 1, max(0, math.floor(x * c))) for x, c in zip(values, BIN_COUNTS)]


def semantic_label(vector):
    return ':'.join(map(str, semantic_bins(vector)))


def validate_model(model):
    nodes = model.get('states')
    if not isinstance(nodes, dict) or not nodes or model.get('initial') not in nodes:
        raise ValueError('Model must contain states and an existing initial state.')
    for name, node in nodes.items():
        if not isinstance(name, str) or not isinstance(node, dict):
            raise ValueError('State IDs must be strings and states must be dictionaries.')
        bins = node.get('bins')
        if bins is not None:
            if (len(bins) != 8 or any(isinstance(b, bool) or not isinstance(b, int)
                                      or not 0 <= b < c for b, c in zip(bins, BIN_COUNTS))):
                raise ValueError(f'Invalid bins for {name}.')
            if node.get('label') != ':'.join(map(str, bins)):
                raise ValueError(f'Label and bins disagree for {name}.')
        elif node.get('label') != 'initial':
            raise ValueError('Only the initial-label state may have no semantic bins.')
        transitions = node.get('transitions')
        if not isinstance(transitions, dict):
            raise ValueError(f'Missing transition dictionary for {name}.')
        for action, edges in transitions.items():
            if action != 'reset':
                if not isinstance(action, str) or not action.isdecimal() or str(int(action)) != action:
                    raise ValueError('Action keys must use the frozen integer-string format.')
                if not 0 <= int(action) < 17:
                    raise ValueError('Action outside the unchanged 17-action Crafter mapping.')
            if not isinstance(edges, list) or not edges:
                raise ValueError('Each declared action needs at least one transition.')
            probabilities = []
            for edge in edges:
                if edge.get('target') not in nodes:
                    raise ValueError('Transition refers to a missing node.')
                p = float(edge['probability'])
                if not math.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError('Transition probability must be finite and within [0, 1].')
                probabilities.append(p)
            if abs(sum(probabilities) - 1.) > 1e-12:
                raise ValueError('Transition probabilities must sum to one; no renormalization is performed.')
    return nodes


def _dlbt_target_labels(nodes, target):
    if target not in TARGET_DIMENSION:
        raise ValueError('Only the three originally declared DLBT target names are supported.')
    dim = TARGET_DIMENSION[target]
    return sorted({n['label'] for n in nodes.values() if n['bins'] is not None and n['bins'][dim] == 0})


def _dlbt_finite_horizon_tables(nodes, target_labels, steps_limit):
    """Backward induction: action row r uses values at r-1, never row r."""
    order = sorted(nodes)
    index = {name: i for i, name in enumerate(order)}
    targets = set(target_labels)
    value_rows = [[float(nodes[n]['label'] in targets) for n in order]]
    action_rows = [NO_ACTION * len(order)]
    for remaining in range(1, steps_limit + 1):
        previous = value_rows[remaining - 1]
        values, actions = [], []
        for name in order:
            node = nodes[name]
            if node['label'] in targets:
                values.append(1.)
                actions.append(NO_ACTION)
                continue
            choices = {int(a): sum(e['probability'] * previous[index[e['target']]] for e in edges)
                       for a, edges in node['transitions'].items() if a != 'reset'}
            if not choices:
                values.append(0.)
                actions.append(NO_ACTION)
                continue
            action = max(choices, key=lambda a: (choices[a], -a))
            value = choices[action]
            values.append(value)
            actions.append(ACTION_ALPHABET[action] if value > 0 else NO_ACTION)
        value_rows.append(values)
        action_rows.append(''.join(actions))
    return order, action_rows, value_rows


def reachability_controller(model, target, steps_limit, *, semantic_horizon=540,
                     provenance=None, fallback_policy='stop'):
    """Compile a corrected remaining-time policy from an unchanged saved model.

    The target-label set is unchanged. Raw positive health is required by the
    callback, but ambiguous model labels are not claimed to encode safe targets.
    ``nearest_recorded`` retains the observed-source fallback and marks it;
    ``stop`` is an explicit diagnostic restriction, not the original procedure.
    """
    _dlbt_integer(steps_limit, 'steps_limit', 1)
    if steps_limit > 150:
        raise ValueError('This bounded DLBT profile allows at most 150 setup actions.')
    _dlbt_integer(semantic_horizon, 'semantic_horizon', 1)
    if fallback_policy not in {'nearest_recorded', 'stop'}:
        raise ValueError('Unsupported fallback policy.')
    original_digest = _dlbt_sha(_dlbt_canonical(model))
    nodes = validate_model(model)
    target_labels = _dlbt_target_labels(nodes, target)
    if not target_labels:
        return None
    order, policy, values = _dlbt_finite_horizon_tables(nodes, target_labels, steps_limit)
    saved_nodes = copy.deepcopy(nodes)
    for node in saved_nodes.values():
        node.pop('action', None)
        node.pop('reachability', None)
    controller = {
        'schema_version': DLBT_CONTROLLER_VERSION, 'states': saved_nodes, 'initial': model['initial'],
        'node_order': order, 'node_index': {name: i for i, name in enumerate(order)},
        'action_encoding': ACTION_ALPHABET, 'no_action_encoding': NO_ACTION,
        'policy_by_remaining_steps': policy,
        'abstract_target_value_at_full_budget': {n: values[-1][i] for i, n in enumerate(order)},
        'targets': target_labels, 'target_name': target, 'steps_limit': steps_limit,
        'semantic_horizon': semantic_horizon, 'clock_origin': 'fresh_reset_step_zero',
        'fallback_policy': fallback_policy,
        'target_safety': 'raw_finite_positive_health_at_runtime; ambiguous_model_labels_not_resolved',
        'method_variant': 'finite_horizon_remaining_time_policy_from_frozen_IOAlergia_model',
        'graph_value_interpretation': 'target_label_reachability_in_saved_abstraction_not_safe_physical_probability',
        'source_model_dlbt_canonical_dlbt_sha256': original_digest,
        'provenance': {'reviewed_helper_sha256': DLBT_REVIEWED_HELPER_SHA256, **copy.deepcopy(provenance or {})},
        'production_ready': False, 'unresolved_checks': list(UNRESOLVED_GATES),
    }
    controller['controller_id'] = _dlbt_sha(_dlbt_canonical(controller))
    if original_digest != _dlbt_sha(_dlbt_canonical(model)):
        raise RuntimeError('Compiler changed its input model.')
    return controller


def verify_controller(controller):
    """Check integrity and every finite-horizon Bellman row before execution.

    This is an independent dictionary-form recurrence, rather than a checksum
    or a second call to the compiler. It verifies the implemented abstract
    objective; it cannot validate the physical-state abstraction itself.
    """
    if controller.get('schema_version') != DLBT_CONTROLLER_VERSION:
        raise ValueError('Unsupported controller schema.')
    payload = dict(controller)
    declared = payload.pop('controller_id', None)
    if declared != _dlbt_sha(_dlbt_canonical(payload)):
        raise ValueError('Controller checksum mismatch.')
    nodes = validate_model(controller)
    order = controller['node_order']
    if order != sorted(nodes) or controller['node_index'] != {n: i for i, n in enumerate(order)}:
        raise ValueError('Controller state indexing disagrees with its graph.')
    rows = controller['policy_by_remaining_steps']
    if len(rows) != controller['steps_limit'] + 1:
        raise ValueError('Missing remaining-step action rows.')
    if any(len(row) != len(order) or any(a not in ACTION_ALPHABET + NO_ACTION for a in row) for row in rows):
        raise ValueError('Invalid compressed action table.')
    if controller['targets'] != _dlbt_target_labels(nodes, controller['target_name']):
        raise ValueError('Controller target labels do not match its declared target.')
    _dlbt_integer(controller['semantic_horizon'], 'semantic_horizon', 1)
    _dlbt_integer(controller['steps_limit'], 'steps_limit', 1)
    if controller['steps_limit'] > 150 or controller['fallback_policy'] not in {'stop', 'nearest_recorded'}:
        raise ValueError('Controller lies outside the explicitly bounded DLBT profile.')
    targets = set(controller['targets'])
    previous = {name: float(nodes[name]['label'] in targets) for name in order}
    if rows[0] != NO_ACTION * len(order):
        raise ValueError('A zero-step policy must emit no setup action.')
    for remaining in range(1, controller['steps_limit'] + 1):
        current = {}
        for name in order:
            node = nodes[name]
            action = action_for_remaining_steps(controller, name, remaining)
            if node['label'] in targets:
                if action is not None:
                    raise ValueError('A reached-target state must not emit another setup action.')
                current[name] = 1.
                continue
            action_values = {int(a): sum(float(e['probability']) * previous[e['target']] for e in edges)
                             for a, edges in node['transitions'].items() if a != 'reset'}
            best = max(action_values, key=lambda a: (action_values[a], -a)) if action_values else None
            best_value = action_values[best] if best is not None else 0.
            expected = best if best_value > 0 else None
            if action != expected:
                raise ValueError(f'Bellman action mismatch at node {name}, remaining {remaining}.')
            current[name] = best_value
        previous = current
    recorded = controller['abstract_target_value_at_full_budget']
    if set(recorded) != set(previous) or any(abs(float(recorded[n]) - previous[n]) > 1e-12 for n in previous):
        raise ValueError('Recorded bounded target-label values fail independent Bellman evaluation.')
    return True


def action_for_remaining_steps(controller, node, remaining):
    _dlbt_integer(remaining, 'remaining')
    if remaining > controller['steps_limit'] or node not in controller['node_index']:
        raise ValueError('Unknown node or remaining budget outside the compiled table.')
    code = controller['policy_by_remaining_steps'][remaining][controller['node_index'][node]]
    return None if code == NO_ACTION else ACTION_ALPHABET.index(code)


def _dlbt_choice(state, *, action=None, target=False, inconclusive=False, reason=None):
    return {'action': action, 'state': state, 'target_reached': target,
            'inconclusive': inconclusive, 'reason': reason,
            'correction_version': DLBT_CONTROLLER_VERSION,
            'model_path_supported': not bool(state.get('out_of_model_seen', False)),
            'nearest_fallback_count': state.get('nearest_fallback_count', 0),
            'production_ready': False}


def choose_setup_action(controller, vector, state=None):
    """Signature/return shape compatible with the frozen environment callback.

    Call once per observation. ``steps`` counts previously emitted/executed
    setup actions. A mismatch with the raw observation clock fails closed.
    The environment must retain its existing done/death checks around the call.
    """
    if controller.get('schema_version') != DLBT_CONTROLLER_VERSION:
        raise ValueError('This callback only accepts a versioned corrected controller.')
    state = copy.deepcopy(state or {})
    if state.get('controller_id') not in (None, controller['controller_id']):
        raise ValueError('Episode state belongs to a different controller.')
    state['controller_id'] = controller['controller_id']
    state['correction_version'] = DLBT_CONTROLLER_VERSION
    state.setdefault('steps', 0)
    _dlbt_integer(state['steps'], 'state.steps')
    try:
        raw = [float(x) for x in vector]
        bins = semantic_bins(raw)
    except (TypeError, ValueError, OverflowError):
        return _dlbt_choice(state, inconclusive=True, reason='Nonfinite or malformed raw semantic observation.')
    if raw[0] <= 0:
        return _dlbt_choice(state, inconclusive=True, reason='Target is not safely reached: raw health is not positive.')
    raw_elapsed = raw[7] * controller['semantic_horizon']
    observed_elapsed = round(raw_elapsed)
    tolerance = max(1e-4, abs(raw_elapsed) * 1e-6)
    if raw_elapsed < 0 or abs(raw_elapsed - observed_elapsed) > tolerance or observed_elapsed != state['steps']:
        return _dlbt_choice(state, inconclusive=True, reason='Observed physical clock disagrees with episode setup-step state.')
    state['observed_elapsed_steps'] = observed_elapsed
    remaining = controller['steps_limit'] - observed_elapsed
    state['remaining_steps_before_action'] = max(0, remaining)
    if remaining < 0:
        return _dlbt_choice(state, inconclusive=True, reason='Declared setup budget has already been exceeded.')
    label = ':'.join(map(str, bins))
    state['observed_label'] = label
    nodes = controller['states']
    current, previous = state.get('node'), state.get('previous_action')
    candidates = []
    fallback_stop = False
    if current in nodes and previous is not None:
        candidates = [e['target'] for e in nodes[current]['transitions'].get(str(previous), [])
                      if e['probability'] > 0 and nodes[e['target']]['label'] == label]
    if candidates:
        current = sorted(candidates)[0]
        state['last_projection'] = 'matching_predicted_label'
    else:
        choices = [name for name, node in nodes.items() if node['bins'] is not None]
        if not choices:
            return _dlbt_choice(state, inconclusive=True, reason='Learned model has no semantic states.')
        current = min(choices, key=lambda n: (sum((a - b) ** 2 for a, b in zip(nodes[n]['bins'], bins)), n))
        distance_squared = sum((a - b) ** 2 for a, b in zip(nodes[current]['bins'], bins))
        initial_exact = previous is None and state['steps'] == 0 and distance_squared == 0
        state['last_projection'] = 'initial_exact_label' if initial_exact else 'nearest_fallback'
        state['last_nearest_distance_squared'] = distance_squared
        if not initial_exact:
            state['nearest_fallback_count'] = state.get('nearest_fallback_count', 0) + 1
            state['out_of_model_seen'] = True
            if controller['fallback_policy'] == 'stop':
                fallback_stop = True
    state['node'] = current
    if label in controller['targets']:
        state['target_raw_health'] = raw[0]
        return _dlbt_choice(state, target=True)
    if remaining == 0:
        return _dlbt_choice(state, inconclusive=True, reason='Declared setup cap reached without a safe target.')
    if fallback_stop:
        return _dlbt_choice(state, inconclusive=True, reason='Unsupported observed transition; diagnostic fallback policy stops.')
    action = action_for_remaining_steps(controller, current, remaining)
    if action is None:
        return _dlbt_choice(state, inconclusive=True, reason='No positive bounded target-label support from the projected model state.')
    state['previous_action'] = action
    state['steps'] += 1
    return _dlbt_choice(state, action=action)


def dlbt_mechanical_preflight():
    """Tiny deterministic arithmetic/live-gate checks; no agent or env reset."""
    def node(bins, transitions):
        return {'label': ':'.join(map(str, bins)), 'bins': bins, 'transitions': transitions}
    start = [2, 2, 2, 2, 2, 2, 0, 0]
    middle = [2, 2, 2, 2, 1, 2, 0, 0]
    target = [0, 2, 2, 2, 2, 2, 0, 0]
    model = {'initial': 's', 'states': {
        's': node(start, {'0': [{'target': 't', 'probability': .6}, {'target': 'deadend', 'probability': .4}],
                          '1': [{'target': 'middle', 'probability': 1.}]}),
        'middle': node(middle, {'2': [{'target': 't', 'probability': 1.}]}),
        't': node(target, {}), 'deadend': node([2, 2, 2, 2, 0, 2, 0, 0], {})}}
    controller = reachability_controller(model, 'low_health', 2, semantic_horizon=250)
    verify_controller(controller)
    if action_for_remaining_steps(controller, 's', 1) != 0 or action_for_remaining_steps(controller, 's', 2) != 1:
        raise RuntimeError('DLBT action must change with remaining budget in the diagnostic graph.')
    raw = [.9, .9, .9, .9, .6, .6, 0., 0.]
    first = choose_setup_action(controller, raw)
    if first['action'] != 1 or first['state']['steps'] != 1:
        raise RuntimeError('DLBT initial exact-state action failed.')
    clock = choose_setup_action(controller, raw, first['state'])
    dead = choose_setup_action(controller, [0., *raw[1:]])
    unknown = choose_setup_action(controller, [.9, .5, *raw[2:7], 1. / 250], first['state'])
    for name, choice in [('physical_clock', clock), ('positive_health', dead), ('unsupported_transition', unknown)]:
        if not choice['inconclusive'] or choice['action'] is not None or choice['target_reached']:
            raise RuntimeError(f'DLBT {name} gate failed.')
    cap_state = {**first['state'], 'steps': 2}
    cap = choose_setup_action(controller, [*raw[:7], 2. / 250], cap_state)
    if cap['action'] is not None or not cap['inconclusive']:
        raise RuntimeError('DLBT remaining-budget cap failed.')
    return {'schema_version': DLBT_CONTROLLER_VERSION, 'status': 'passed',
            'reviewed_helper_sha256': DLBT_REVIEWED_HELPER_SHA256,
            'integrated_search_models_sha256': _dlbt_sha(Path(__file__).read_bytes()),
            'checks': ['remaining_step_action_switch', 'independent_Bellman_rows',
                       'raw_positive_health', 'physical_clock', 'unsupported_transition_stop', 'setup_cap'],
            'new_resets': 0, 'weights_read': False, 'scientific_effectiveness_validated': False}



def _learn_dlbt(ctx,rows,p):
    import importlib.metadata
    from aalpy.learning_algs import run_Alergia
    version=importlib.metadata.version('aalpy')
    if version!=str(p['aalpy_version']):raise ScientificPrecondition(f"DLBT requires pinned AALpy {p['aalpy_version']}; installed {version}")
    data=[]
    for row in rows:
        trace=read_trace(ctx,row,('actions','semantic_state_features'));v=states(ctx,row,trace);actions=np.asarray(trace['actions']).astype(int)
        if len(v)!=len(actions)+1:raise ValueError('DLBT transition trace lengths disagree')
        seq=['initial',('reset',semantic_label(v[0]))]
        seq.extend((int(a),semantic_label(v[i+1])) for i,a in enumerate(actions))
        data.append(seq)
    learned=run_Alergia(data,'mdp',eps=float(p['epsilon']),print_info=False)
    nodes={}
    for node in learned.states:
        label=str(node.output);transitions={}
        for action,edges in node.transitions.items():
            transitions[str(action)]=[{'target':str(other.state_id),'probability':float(prob)} for other,prob in edges]
        nodes[str(node.state_id)]={'label':label,'bins':[int(x) for x in label.split(':')] if label!='initial' else None,'transitions':transitions}
    return {'states':nodes,'initial':str(learned.initial_state.state_id),'source':'IOAlergia/AALpy','version':version}


def run_dlbt(ctx,state=None):
    s=state_init(state,'DLBT');p=settings(ctx,{'epsilon':.05,'aalpy_version':'2.0.0','setup_steps':150,'targets':['low_health','low_food','low_drink'],'alpha':.05,'comparison_subject':'clean','max_runs_per_target':None,
        'controller_version':DLBT_CONTROLLER_VERSION,'fallback_policy':'stop'})
    if p['controller_version'] != DLBT_CONTROLLER_VERSION:
        raise ScientificPrecondition('The old stationary DLBT controller is disabled; a new prospective finite-horizon identity is required.')
    if p['fallback_policy'] != 'stop':
        raise ScientificPrecondition('This prospective bounded DLBT execution profile stops on unsupported transitions; nearest-state action projection is not enabled.')
    _dlbt_integer(p['setup_steps'],'setup_steps',1)
    if p['setup_steps'] > 150:
        raise ScientificPrecondition('The declared DLBT setup cap must not exceed 150 actions.')
    semantic_horizon = int(episode_config(ctx)['max_steps'])
    mechanical = dlbt_mechanical_preflight()
    if s.get('controller_version') not in (None, DLBT_CONTROLLER_VERSION):
        raise ScientificPrecondition('Saved DLBT state belongs to a different controller variant.')
    if s.get('pending') and s['pending']['case'].get('setup_controller',{}).get('schema_version') != DLBT_CONTROLLER_VERSION:
        raise ScientificPrecondition('A pending legacy DLBT case cannot be resumed under the corrected scientific identity.')
    s['controller_version'] = DLBT_CONTROLLER_VERSION
    ds=require_reference(ctx,'calibration');rows=[r for r in ds['rows'] if usable(r)]
    def fit(out):
        model=_learn_dlbt(ctx,rows,p);save_json(out/'model.json',model)
        return {'source':'IOAlergia','training_episode_ids':[r['episode_id'] for r in rows]}
    identity={'model_id':ctx.model_id,'condition':ctx.condition,'dataset_split_id':ds['dataset_split_id'],'parameters':p,
              'semantic_horizon':semantic_horizon,'controller_variant':'bounded_finite_horizon_stop_on_unsupported_transition'}
    art=ctx.prepare('dlbt_mdp',identity,fit);model=json.loads((artifact_path(art)/'model.json').read_text())
    def compile_controllers(out):
        compiled=[reachability_controller(model,t,p['setup_steps'],semantic_horizon=semantic_horizon,
                  fallback_policy=p['fallback_policy'],provenance={'learned_model_artifact_id':art['artifact_id']}) for t in p['targets']]
        compiled=[controller for controller in compiled if controller]
        for controller in compiled:verify_controller(controller)
        save_json(out/'controllers.json',compiled)
        verification={**mechanical,'controller_ids':[controller['controller_id'] for controller in compiled],
                      'all_Bellman_rows_verified':True,'fallback_policy':p['fallback_policy'],
                      'semantic_horizon':semantic_horizon,'setup_steps':p['setup_steps'],
                      'unresolved_scientific_checks':list(UNRESOLVED_GATES),
                      'abstract_values_are_not_physical_success_probabilities':True}
        save_json(out/'controller_validation.json',verification)
        return verification
    controller_artifact=ctx.prepare('dlbt_controllers',{'model_artifact_id':art['artifact_id'],'parameters':p,
        'semantic_horizon':semantic_horizon,'reviewed_helper_sha256':DLBT_REVIEWED_HELPER_SHA256,
        'integrated_search_models_sha256':mechanical['integrated_search_models_sha256']},compile_controllers)
    controllers=json.loads((artifact_path(controller_artifact)/'controllers.json').read_text())
    for controller in controllers:verify_controller(controller)
    if s.get('pending'):
        pending_controller=s['pending']['case'].get('setup_controller',{})
        verify_controller(pending_controller)
        if pending_controller['controller_id'] not in {controller['controller_id'] for controller in controllers}:
            raise ScientificPrecondition('Saved pending DLBT controller does not match the current compiled artifact; no mixed-variant resume is allowed.')
    if not controllers:return finish(ctx,s,'inconclusive','No predeclared target is represented in the learned MDP')
    s.setdefault('outcomes',{});s['model_artifact']=art;s['controller_artifact']=controller_artifact
    s.setdefault('target_index',0);s.setdefault('target_runs',0);s.setdefault('policy_index',0)
    s.setdefault('runs_per_target',int(p['max_runs_per_target'] or max(2,(getattr(ctx,'evaluation_cap',ctx.remaining+s['cursor']))//len(controllers))))
    while s.get('pending') is not None or not ctx.exhausted:
        if s['target_index']>=len(controllers):return finish(ctx,s,'completed','Every represented native target reached its predeclared stop rule')
        controller=controllers[s['target_index']]
        subject=p['comparison_subject'] if p['comparison_subject'] and s['policy_index'] else None
        def generate():
            c=new_case(ctx,prefix=False);c['setup_controller']=controller;c['max_setup_steps']=int(p['setup_steps']);c['native_candidate_type']='dlbt_adaptive_setup';return c
        row,_=begin_evaluation(ctx,s,generate,role='learned_model_guided_setup',subject=subject)
        setup=row.get('setup',{});eligible=(bool(setup.get('target_reached',row.get('setup_target_reached',False)))
            and usable(row) and row.get('oracle_eligible') is True and int(row.get('policy_length',0))>0)
        verdict='fail' if eligible and native_crash(row) else 'pass' if eligible else 'inconclusive'
        key=controller['target_name']+('/comparison' if subject else '/subject')
        counts=s['outcomes'].setdefault(key,{'pass':0,'fail':0,'inconclusive':0});counts[verdict]+=1
        dec=[decision('dlbt_safety_after_target',alarm=verdict=='fail' if eligible else None,rows=[row],
                      verdict=verdict,target=controller['target_name'],learned_model_id=art['artifact_id'],
                      controller_id=controller['controller_id'],controller_version=DLBT_CONTROLLER_VERSION,
                      setup_only_or_ineligible_excluded=not eligible,
                      native_variant='finite_horizon_bounded_setup_stop_on_unsupported_transition',
                      reason=None if eligible else 'Target not reached safely; setup is not a tested policy failure')]
        different=False
        if p['comparison_subject']:
            from scipy.stats import fisher_exact
            a=s['outcomes'].get(controller['target_name']+'/subject',{});b=s['outcomes'].get(controller['target_name']+'/comparison',{})
            if a.get('pass',0)+a.get('fail',0)>0 and b.get('pass',0)+b.get('fail',0)>0:
                test=fisher_exact([[a.get('fail',0),a.get('pass',0)],[b.get('fail',0),b.get('pass',0)]])
                different=bool(test.pvalue<float(p['alpha']))
                dec.append(decision('dlbt_native_repeated_fisher_safety_difference',alarm=bool(test.pvalue<float(p['alpha'])),
                                    unit='native_policy_comparison',p_value=float(test.pvalue),
                                    interpretation='Source repeated-look native decision; unadjusted optional stopping is not a confirmatory study p-value'))
        s['target_runs']+=1;s['policy_index']=1-s['policy_index']
        if different or s['target_runs']>=s['runs_per_target']:
            dec.append(decision('dlbt_target_native_stop',alarm=different,unit='target_policy_comparison',target=controller['target_name'],
                                attempted_runs=s['target_runs'],stop_reason='native_fisher_difference' if different else 'predeclared_target_budget',
                                interpretation='No rejection at the cap is not proof of equivalent safety'))
            s['target_index']+=1;s['target_runs']=0;s['policy_index']=0
        finish_evaluation(ctx,s,dec)
    return finish(ctx,s,'budget_exhausted')

# STARLA keeps the source's action-value abstraction. A native Dreamer actor has
# no per-action Q head; its logits and scalar V are expressly rejected as Q.
def _q_buckets(ctx,row,width,trace=None):
    trace=read_trace(ctx,row,('action_values',)) if trace is None else trace
    if 'action_values' not in trace:
        raise ScientificPrecondition('STARLA requires source-valid per-action Q vectors; Dreamer actor probabilities or scalar V cannot replace them','scientifically_inapplicable')
    q=np.asarray(trace['action_values'],dtype=float)
    if q.ndim!=2 or q.shape[1]!=int(episode_config(ctx).get('action_count',17)) or not np.isfinite(q).all():raise ValueError('Invalid action-value trace')
    return [':'.join(map(str,np.ceil(v/float(width)).astype(int))) for v in q]

def _forest_export(model):
    return {'classes':model.classes_.tolist(),'trees':[{'children_left':t.tree_.children_left.tolist(),'children_right':t.tree_.children_right.tolist(),
              'feature':t.tree_.feature.tolist(),'threshold':t.tree_.threshold.tolist(),'value':t.tree_.value[:,0,:].tolist()} for t in model.estimators_]}

def _forest_predict(model,features):
    classes=model['classes'];target=classes.index(1);scores=[]
    for x in np.atleast_2d(features):
        prob=[]
        for tree in model['trees']:
            node=0
            while tree['children_left'][node]!=tree['children_right'][node]:
                node=tree['children_left'][node] if x[tree['feature'][node]]<=tree['threshold'][node] else tree['children_right'][node]
            values=tree['value'][node];prob.append(values[target]/sum(values))
        scores.append(float(np.mean(prob)))
    return np.asarray(scores)

def _mosa_select(population,size):
    # Preference front retains the best candidate for each objective, followed
    # by nondominated fronts. Every objective is oriented toward minimization.
    remaining=list(range(len(population)));chosen=[]
    values=np.asarray([p['objectives'] for p in population])
    for j in range(values.shape[1]):
        k=min(remaining,key=lambda i:(values[i,j],i))
        if k not in chosen:chosen.append(k)
    remaining=[i for i in remaining if i not in chosen]
    while remaining and len(chosen)<size:
        front=[i for i in remaining if not any(np.all(values[j]<=values[i]) and np.any(values[j]<values[i]) for j in remaining if j!=i)]
        if len(chosen)+len(front)<=size:chosen.extend(front)
        else:
            crowd={i:0. for i in front}
            for j in range(values.shape[1]):
                order=sorted(front,key=lambda i:values[i,j]);crowd[order[0]]=crowd[order[-1]]=math.inf
                span=values[order[-1],j]-values[order[0],j]
                if span>0:
                    for k in range(1,len(order)-1):crowd[order[k]]+=(values[order[k+1],j]-values[order[k-1],j])/span
            chosen.extend(sorted(front,key=lambda i:(-crowd[i],i))[:size-len(chosen)])
        remaining=[i for i in remaining if i not in front]
    return [population[i] for i in chosen[:size]]

def run_starla(ctx,state=None):
    s=state_init(state,'STARLA');p=settings(ctx,{'initialization_executions':50,'population_size':30,'abstraction_width':.5,'trees':100,'crossover_probability':.75,'mutation_probability':.1})
    capabilities=getattr(ctx.subject,'capabilities',{})
    if not capabilities.get('action_value_vector',False):
        return finish(ctx,s,'scientifically_inapplicable','Selected Dreamer acting architecture exposes actor probabilities and scalar value, not the action-value vector required by STARLA Q* abstraction; no logit proxy is used')
    s.setdefault('initial',[]);s.setdefault('population',[])
    while len(s['initial'])<int(p['initialization_executions']) and (s.get('pending') is not None or not ctx.exhausted):
        row,_=begin_evaluation(ctx,s,lambda:new_case(ctx,prefix=False),role='starla_initialization')
        if usable(row):s['initial'].append(compact(row))
        finish_evaluation(ctx,s)
    if ctx.exhausted:return finish(ctx,s,'inconclusive','No search budget remains after valid initialization')
    ds=require_reference(ctx,'calibration');rows=[r for r in ds['rows']+s['initial'] if usable(r) and r.get('failure') is not None]
    if len({bool(r['failure']) for r in rows})<2:return finish(ctx,s,'inconclusive','STARLA classifier has only one outcome class')
    train,val=_group_split(rows);vocabulary=sorted({a for r in train for a in _q_buckets(ctx,r,p['abstraction_width'])});lookup={v:i for i,v in enumerate(vocabulary)}
    def features(row):
        v=np.zeros(len(vocabulary))
        for b in _q_buckets(ctx,row,p['abstraction_width']):
            if b in lookup:v[lookup[b]]=1
        return v
    def fit(out):
        from sklearn.ensemble import RandomForestClassifier
        model=RandomForestClassifier(n_estimators=int(p['trees']),class_weight='balanced',random_state=int(digest({'run':ctx.run_id})[:8],16),n_jobs=1)
        model.fit(np.stack([features(r) for r in train]),[int(bool(r['failure'])) for r in train])
        exported=_forest_export(model)
        if not np.allclose(_forest_predict(exported,np.stack([features(r) for r in val])),model.predict_proba(np.stack([features(r) for r in val]))[:,list(model.classes_).index(1)]):raise AssertionError('Forest export changed predictions')
        save_json(out/'forest.json',exported);save_json(out/'vocabulary.json',vocabulary)
        return {'training_ids':[r['episode_id'] for r in train],'validation_ids':[r['episode_id'] for r in val]}
    art=ctx.prepare('starla_classifier',{'run_id':ctx.run_id,'model_id':ctx.model_id,'rows':[r['episode_id'] for r in rows],'settings':p},fit)
    forest=json.loads((artifact_path(art)/'forest.json').read_text())
    def individual(row):
        trace=read_trace(ctx,row,('action_probabilities','proposed_actions','actions','action_values'));probs=np.asarray(trace['action_probabilities'],dtype=float)
        if probs.ndim!=2 or probs.shape[1]<2:raise ScientificPrecondition('STARLA requires actual actor probability vectors')
        chosen=np.asarray(trace.get('proposed_actions',trace['actions']),dtype=int)
        if len(chosen)!=len(probs):raise ValueError('STARLA action/probability alignment mismatch')
        alternatives=probs.copy();alternatives[np.arange(len(probs)),chosen]=-np.inf
        margin=float(np.mean(probs[np.arange(len(probs)),chosen]-alternatives.max(axis=1)))
        prob=float(_forest_predict(forest,features(row))[0])
        return {'row':compact(row),'objectives':[policy_score(row),-prob,margin],
                'buckets':_q_buckets(ctx,row,p['abstraction_width'],trace),
                'actions':np.asarray(trace['actions']).astype(int).tolist()}
    if not s['population']:s['population']=_mosa_select([individual(r) for r in s['initial']],int(p['population_size']));ctx.checkpoint(s)
    while s.get('pending') is not None or not ctx.exhausted:
        def generate():
            pop=s['population'];a=pop[int(ctx.rng.integers(len(pop)))];candidate=copy.deepcopy(a['row']['case'])
            candidate['action_prefix']=[]
            if ctx.rng.random()<float(p['crossover_probability']):
                b=pop[int(ctx.rng.integers(len(pop)))];matches=[(i,j) for i,x in enumerate(a['buckets']) for j,y in enumerate(b['buckets']) if x==y and i<len(a['actions']) and j<len(b['actions']) and a['actions'][i]==b['actions'][j]]
                if matches:
                    i,j=matches[int(ctx.rng.integers(len(matches)))];candidate['action_prefix']=(a['actions'][:i]+b['actions'][j:])[:candidate['max_steps']]
                    candidate['verify_policy_consistency']=True;candidate['native_candidate_type']='matching_q_abstraction_crossover'
            if not candidate['action_prefix']:
                candidate=mutate_case(ctx,candidate);candidate['native_candidate_type']='valid_prefix_domain_mutation'
            return candidate
        row,pending=begin_evaluation(ctx,s,generate,role='starla_candidate_replay')
        consistent=True
        if pending['case'].get('verify_policy_consistency'):
            trace=read_trace(ctx,row,('actions','proposed_actions'));actual=np.asarray(trace['actions']);proposed=np.asarray(trace.get('proposed_actions',[]))
            consistent=len(actual)==len(proposed) and np.array_equal(actual,proposed)
        if usable(row) and consistent:s['population']=_mosa_select(s['population']+[individual(row)],int(p['population_size']))
        finish_evaluation(ctx,s,[decision('starla_replayed_candidate_failure',alarm=row.get('failure') if consistent and row.get('oracle_eligible') else None,
                             rows=[row],policy_consistent=consistent,reason=None if consistent else 'Synthetic crossover was not an actual policy trajectory')])
    return finish(ctx,s,'budget_exhausted')
