"""MAP-Elites, MDPFuzz and CureFuzz with real charged environment executions.

MDPFuzz: Pang et al. ISSTA 2022 (DOI 10.1145/3533767.3534388).
CureFuzz: He et al. ICSE 2024 (DOI 10.1145/3597503.3639149).
The eight physical-state descriptors are declared in the subject protocol.
They are coverage abstractions, never assertions of complete Markov state.
"""
from __future__ import annotations
import math
import numpy as np
from ._search_common import *

class OnlineGaussianMixture:
    """Online EM with normalized responsibilities and weighted sufficient statistics."""

    def __init__(self, means, gamma, covariance_floor):
        means = np.asarray(means, dtype=np.float64)
        if means.ndim != 2 or not np.isfinite(means).all():
            raise ValueError("Mixture means must be a finite matrix")
        self.gamma = float(gamma)
        self.covariance_floor = float(covariance_floor)
        if not 0 < self.gamma < 1 or not 0 < self.covariance_floor <= 1:
            raise ValueError("Invalid online-EM update rate or covariance floor")
        self.weights = np.full(len(means), 1.0 / len(means))
        self.first = self.weights[:, None] * means
        self.second = self.weights[:, None, None] * (
            np.einsum("ki,kj->kij", means, means) + np.eye(means.shape[1]))
        self.updates = 0
        self._refresh()

    def _refresh(self):
        if not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError("Mixture weights must be finite and strictly positive")
        self.means = self.first / self.weights[:, None]
        covariance = self.second / self.weights[:, None, None]
        covariance -= np.einsum("ki,kj->kij", self.means, self.means)
        covariance = (covariance + covariance.swapaxes(-1, -2)) / 2
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, self.covariance_floor)
        self.precisions = np.einsum("kij,kj,klj->kil", vectors, 1.0 / values, vectors)
        self.log_normalizers = (-0.5 * (self.means.shape[1] * math.log(2 * math.pi)
                                       + np.log(values).sum(axis=1)))

    def log_components(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if points.shape[1] != self.means.shape[1] or not np.isfinite(points).all():
            raise ValueError("Invalid input to mixture density")
        residual = points[:, None, :] - self.means[None, :, :]
        squared = np.einsum("nki,kij,nkj->nk", residual, self.precisions, residual)
        return np.log(self.weights)[None, :] + self.log_normalizers[None, :] - 0.5 * squared

    def log_density(self, points):
        components = self.log_components(points)
        maximum = components.max(axis=1)
        return maximum + np.log(np.exp(components - maximum[:, None]).sum(axis=1))

    def update(self, points):
        for point in np.asarray(points, dtype=np.float64):
            log_values = self.log_components(point)[0]
            responsibilities = np.exp(log_values - log_values.max())
            responsibilities /= responsibilities.sum()
            rate = self.gamma
            self.weights = (1 - rate) * self.weights + rate * responsibilities
            self.first = (1 - rate) * self.first + rate * responsibilities[:, None] * point
            self.second = ((1 - rate) * self.second
                           + rate * responsibilities[:, None, None] * np.outer(point, point))
            self.updates += 1
            self._refresh()

    def state_dict(self):
        return {
            "gamma": self.gamma, "covariance_floor": self.covariance_floor,
            "weights": self.weights.tolist(), "first": self.first.tolist(),
            "second": self.second.tolist(), "updates": self.updates,
        }

    def load_state(self, state):
        if (state["gamma"], state["covariance_floor"]) != (self.gamma, self.covariance_floor):
            raise ValueError("Mixture configuration changed")
        weights = np.asarray(state["weights"], dtype=np.float64)
        first = np.asarray(state["first"], dtype=np.float64)
        second = np.asarray(state["second"], dtype=np.float64)
        if (weights.shape, first.shape, second.shape) != (
                self.weights.shape, self.first.shape, self.second.shape):
            raise ValueError("Mixture checkpoint dimensions changed")
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("Mixture checkpoint has nonfinite sufficient statistics")
        if not math.isclose(float(weights.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("Mixture weights do not sum to one")
        self.weights, self.first, self.second = weights, first, second
        self.updates = int(state["updates"])
        self._refresh()


def sequence_log_density(states, single_model, pair_model):
    """log p(s0) + sum(log p(st,st+1) - log p(st)); densities are not capped at one."""
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        raise ValueError("Trajectory density needs an initial state and at least one transition")
    pairs = np.concatenate([states[:-1], states[1:]], axis=1)
    single = single_model.log_density(states[:-1])
    joint = pair_model.log_density(pairs)
    value = float(single[0] + np.sum(joint - single))
    if not math.isfinite(value):
        raise ValueError("Trajectory log density is not finite")
    return value, pairs


def run_qd(ctx,state=None):
    s=state_init(state,'QD-Testing');p=settings(ctx,{'initialization_executions':50,'descriptor_bins':[10,11]})
    s.setdefault('archive',{});s.setdefault('initialization',0)
    while s.get('pending') is not None or not ctx.exhausted:
        init=s['initialization']<int(p['initialization_executions']) or not s['archive']
        def generate():
            if init:return new_case(ctx)
            keys=sorted(s['archive']);parent=s['archive'][str(ctx.rng.choice(keys))]
            return mutate_case(ctx,parent['case'])
        row,pending=begin_evaluation(ctx,s,generate,role='qd_initialization' if init else 'qd_mutation')
        decisions=[]
        if usable(row):
            # Explicit task-specific behaviour space, independent of failure labels.
            vals=states(ctx,row)
            bins=p['descriptor_bins']
            health_bin=min(int(bins[0])-1,max(0,int(float(vals[-1,0])*int(bins[0]))))
            achievement_bin=min(int(bins[1])-1,max(0,int(float(vals[-1,6])*int(bins[1]))))
            cell=f'{health_bin}:{achievement_bin}'
            incumbent=s['archive'].get(cell)
            better=incumbent is None or policy_score(row)<policy_score(incumbent)
            if better:s['archive'][cell]=compact(row)
            decisions.append(decision('map_elites_low_return_elite',alarm=native_crash(row),rows=[row],
                                      descriptor_cell=cell,elite_updated=better,quality=-policy_score(row),
                                      archive_size=len(s['archive']),role=pending['role']))
        if init:s['initialization']+=1
        finish_evaluation(ctx,s,decisions)
    return finish(ctx,s,'budget_exhausted',None if s['archive'] else 'No valid initialized elite')

def _mixtures(values,p,s):
    count=min(int(p['components']),max(1,len(values)-1))
    idx=np.linspace(0,len(values)-2,count,dtype=int)
    pairs=np.concatenate([values[:-1],values[1:]],axis=1)
    single=OnlineGaussianMixture(values[idx],p['gamma'],p['covariance_floor'])
    joint=OnlineGaussianMixture(pairs[idx],p['gamma'],p['covariance_floor'])
    if s.get('single'):single.load_state(s['single']);joint.load_state(s['joint'])
    return single,joint

def run_mdpfuzz(ctx,state=None):
    s=state_init(state,'MDPFuzz')
    if state and state.get('lifecycle_schema')!='mdpfuzz_initial_admission_v2':
        raise ValueError('Changed MDPFuzz lifecycle requires a new scientific run identity; legacy state cannot resume')
    s['lifecycle_schema']='mdpfuzz_initial_admission_v2'
    p=settings(ctx,{'initialization_executions':60,'components':10,'gamma':.01,'tau':.01,'covariance_floor':.001})
    if int(p['initialization_executions'])<2:raise ValueError('Initialization must include sensitivity probes')
    s.setdefault('corpus',{});s.setdefault('probe',None);s.setdefault('initialization',0)
    mixtures=None
    while s.get('pending') is not None or not ctx.exhausted:
        probe=s['probe']; init=s['initialization']<int(p['initialization_executions'])
        if not init and not probe and not s['corpus']:
            return finish(ctx,s,'inconclusive','Initialization produced no valid probed corpus seed; no guided phase can be claimed')
        selected={}
        def generate():
            if probe:return mutate_case(ctx,probe['case'])
            if init:return new_case(ctx)
            ids=sorted(s['corpus']); energies=np.array([s['corpus'][i]['sensitivity'] for i in ids])
            prob=energies/energies.sum() if energies.sum()>0 else np.full(len(ids),1/len(ids))
            i=int(ctx.rng.choice(len(ids),p=prob));parent=s['corpus'][ids[i]]
            selected.update({'parent':parent,'selection_probability':float(prob[i])})
            return mutate_case(ctx,parent['case'])
        # Persist selected parent inside the pending transaction too.
        if s['pending'] is None:
            case=generate();meta={'parent':selected.get('parent'),'selection_probability':selected.get('selection_probability')}
        else:case=s['pending']['case'];meta=s['pending']['metadata']
        row,pending=begin_evaluation(ctx,s,case,role='sensitivity_probe' if probe else 'corpus_initialization' if init else 'corpus_mutation',metadata=meta)
        dec=[]
        if usable(row):
            vals=states(ctx,row)
            if probe:
                dist=case_distance(probe['case'],row['case'])
                if dist<=0:raise ValueError('MDPFuzz sensitivity mutation must change an input')
                sensitivity=abs(policy_score(row)-policy_score(probe))/dist
                entry={**probe,'sensitivity':sensitivity}
                s['corpus'][probe['case_id']]=entry
                dec.append(decision('mdpfuzz_sensitivity',rows=[row,probe],sensitivity=sensitivity,input_distance=dist))
            elif len(vals)>1:
                if mixtures is None:
                    if s.get('single'):
                        d=len(s['single']['first'][0]);k=len(s['single']['weights'])
                        single=OnlineGaussianMixture(np.zeros((k,d)),p['gamma'],p['covariance_floor'])
                        joint=OnlineGaussianMixture(np.zeros((k,2*d)),p['gamma'],p['covariance_floor'])
                        single.load_state(s['single']);joint.load_state(s['joint']);mixtures=(single,joint)
                    else:mixtures=_mixtures(vals,p,s)
                single,joint=mixtures;ld,pairs=sequence_log_density(vals,single,joint)
                low=ld<math.log(float(p['tau']))
                parent=pending['metadata'].get('parent')
                worse=bool(parent and policy_score(row)<policy_score(parent))
                if low:single.update(vals);joint.update(pairs)
                # Pinned MDPFuzz initialization admits valid seeds even when their rollout crashes.
                # The no-crash retention gate applies to later mutations only.
                if init or (not native_crash(row) and (low or worse)):s['probe']=compact(row)
                s['single']=single.state_dict();s['joint']=joint.state_dict()
                dec.append(decision('mdpfuzz_generated_crash',alarm=native_crash(row),rows=[row],
                                    log_density=ld,low_coverage=low,lower_return=worse,
                                    sensitivity_pending=bool(s['probe']),role=pending['role']))
        if probe:s['probe']=None
        if init:s['initialization']+=1
        finish_evaluation(ctx,s,dec)
    return finish(ctx,s,'budget_exhausted', 'A retained seed lacks its sensitivity probe at the cap' if s['probe'] else None)

class RND:
    """The source's fixed random target and sequentially updated predictor."""
    def __init__(self,dimension,p,seed):
        import torch
        from torch import nn
        self.torch=torch;self.dim=dimension;self.p=p
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            make=lambda:nn.Sequential(nn.Linear(dimension,int(p['hidden'])),nn.ReLU(),nn.Linear(int(p['hidden']),int(p['output'])))
            self.target=make().cpu();self.predictor=make().cpu()
        self.target.requires_grad_(False);self.target.eval()
        self.opt=torch.optim.Adam(self.predictor.parameters(),lr=float(p['learning_rate']),foreach=False)
        self.updates=0
    def observe(self,x,ctx):
        t=self.torch;errors=[]
        for i,v in enumerate(x):
            value=t.tensor(v,dtype=t.float32).reshape(1,self.dim)
            loss0=(self.target(value)-self.predictor(value)).square().sum()
            if not t.isfinite(loss0):raise ValueError('Nonfinite RND loss')
            errors.append(float(loss0.detach()))
            loss=loss0/int(self.p['output'])+float(self.p['l2'])*sum(a.square().sum() for a in self.predictor.parameters())
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();self.updates+=1
            if i%100==0:ctx.heartbeat(phase='tester_fit',framework='CureFuzz',optimizer_updates=self.updates)
        return float(np.mean(errors))
    def save(self):return {'target':torch_state(self.target),'predictor':torch_state(self.predictor,self.opt),'updates':self.updates,'dimension':self.dim}
    def load(self,s):
        load_torch_state(self.target,s['target']);load_torch_state(self.predictor,s['predictor'],self.opt);self.updates=int(s['updates'])

def log_energy(reward,novelty,robustness,p):
    parts=[-float(p['alpha'])*reward,float(p['beta'])*novelty]
    if robustness>0 and p['gamma']>0:parts.append(math.log(float(p['gamma'])*robustness))
    m=max(parts);return m+math.log(sum(math.exp(x-m) for x in parts))

def run_curefuzz(ctx,state=None):
    s=state_init(state,'CureFuzz')
    if state and state.get('lifecycle_schema')!='curefuzz_paper_lifecycle_v2':
        raise ValueError('Changed CureFuzz lifecycle requires a new scientific run identity; legacy state cannot resume')
    s['lifecycle_schema']='curefuzz_paper_lifecycle_v2'
    p=settings(ctx,{'initialization_executions':60,'hidden':64,'output':64,'learning_rate':.0001,'l2':.0001,
                    'alpha':.1,'beta':1.0,'gamma':1.0,'novelty_threshold':1.0})
    s.setdefault('corpus',{});s.setdefault('probe',None);s.setdefault('initialization',0)
    if 'network_seed' not in s:s['network_seed']=int(ctx.rng.integers(0,2**31-1));ctx.checkpoint(s)
    rnd=None
    if s.get('rnd'):
        rnd=RND(int(s['rnd']['dimension']),p,s['network_seed']);rnd.load(s['rnd'])
    while s.get('pending') is not None or not ctx.exhausted:
        probe=s['probe'];init=s['initialization']<int(p['initialization_executions'])
        if not init and not probe and not s['corpus']:
            return finish(ctx,s,'inconclusive','No valid probed corpus seed after declared initialization')
        selected={}
        def generate():
            if probe:return mutate_case(ctx,probe['case'])
            if init:return new_case(ctx)
            keys=sorted(s['corpus']);energies=np.array([s['corpus'][k]['log_energy'] for k in keys])
            prob=np.exp(energies-energies.max());prob/=prob.sum()
            index=int(ctx.rng.choice(len(keys),p=prob));parent=s['corpus'][keys[index]]
            selected.update({'parent':compact(parent),'selection_probability':float(prob[index])})
            return mutate_case(ctx,parent['case'])
        # Parent identity/score is part of the pending transaction, so a resumed
        # mutation uses the same lower-return comparison without reselecting.
        if s['pending'] is None:
            case=generate();meta={'parent':selected.get('parent'),'selection_probability':selected.get('selection_probability')}
        else:case=s['pending']['case'];meta=s['pending']['metadata']
        row,pending=begin_evaluation(ctx,s,case,role='robustness_probe' if probe else 'corpus_initialization' if init else 'corpus_mutation',metadata=meta)
        parent=pending['metadata'].get('parent')
        lower_return=bool(parent and usable(row) and policy_score(row)<policy_score(parent))
        dec=[]
        if usable(row):
            vals=states(ctx,row)
            if rnd is None:rnd=RND(vals.shape[1],p,s['network_seed'])
            with cost_scope(ctx,'tester_fitting'):
                novelty=rnd.observe(vals,ctx)
            if probe:
                distance=float(np.linalg.norm(np.asarray(probe['terminal_state'])-vals[-1]))
                entry={**probe,'robustness':distance,
                       'log_energy':log_energy(policy_score(probe),float(probe['novelty']),distance,p)}
                s['corpus'][entry['case_id']]=entry
                dec.append(decision('curefuzz_terminal_robustness',rows=[row,probe],robustness=distance,novelty=novelty))
            # Pinned CureFuzz initialization retains valid seeds after their robustness probes.
            # A failing rollout is not an invalid initial state.
            # Paper Algorithm 2 and Section 3.4 use novelty OR lower return.
            # Robustness remains the Algorithm 3 contribution to seed energy;
            # no new robustness-admission threshold or artifact expiry is added.
            elif init or (not native_crash(row) and (novelty>float(p['novelty_threshold']) or lower_return)):
                s['probe']={**compact(row),'terminal_state':vals[-1].tolist(),'novelty':novelty}
            dec.append(decision('curefuzz_catastrophic_failure',alarm=native_crash(row),rows=[row],
                                novelty=novelty,rnd_updates=rnd.updates,role=pending['role'],
                                lower_return=lower_return,parent_episode_id=parent.get('episode_id') if parent else None,
                                lifecycle_schema=s['lifecycle_schema']))
            s['rnd']=rnd.save()
        if probe:s['probe']=None
        if init:s['initialization']+=1
        finish_evaluation(ctx,s,dec)
    return finish(ctx,s,'budget_exhausted','Last candidate awaits robustness probe' if s['probe'] else None)
