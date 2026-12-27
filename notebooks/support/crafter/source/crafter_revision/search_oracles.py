"""Observation attacks, metamorphic oracles, and boundary-state testing.

The methods' native verdicts are separate from the study task-failure oracle.
Proof/precondition failures are recorded explicitly; sensor noise is not an
MBRL component fault and a changed screenshot is not a new physical state.
"""
from __future__ import annotations
import copy
import itertools
import math
import numpy as np
from ._search_common import *


def apply_nr_heuristic(image,transform,rng):
    """Liu et al. observation channel: magnitude × direction, valid pixels.

Work in [0,1] and report norms on that scale. The environment is untouched.
The caller owns this attack RNG, separate from the subject/environment streams.
"""
    x=np.asarray(image);normalized=x.astype(np.float32)/(255. if x.dtype==np.uint8 else 1.)
    magnitude=transform['magnitude'];epsilon=float(transform['epsilon']);direction=transform.get('direction','independent')
    if epsilon<0:raise ValueError('Attack budget cannot be negative')
    if magnitude=='random':delta=rng.uniform(-epsilon,epsilon,size=normalized.shape)
    else:
        scale=np.abs(normalized)*epsilon if magnitude=='observation' else np.full(normalized.shape,epsilon)
        if direction=='same':sign=np.sign(normalized)
        elif direction=='opposite':sign=-np.sign(normalized)
        elif direction=='shared':sign=np.full(normalized.shape,float(rng.choice([-1.,1.])))
        elif direction=='independent':sign=rng.choice([-1.,1.],size=normalized.shape)
        else:raise ValueError('Unknown native heuristic direction')
        delta=scale*sign
    attacked=np.clip(normalized+delta,0.,1.)
    return np.rint(attacked*255).astype(np.uint8) if x.dtype==np.uint8 else attacked.astype(x.dtype)

def run_nr(ctx,state=None):
    s=state_init(state,'NR-RL');p=settings(ctx,{'epsilon':[.025,.05,.1],'gradient_methods':['fgsm','pgd'],'pgd_steps':25})
    attacks=[{'kind':'nr_heuristic','magnitude':'random','direction':'independent'}]
    attacks.extend({'kind':'nr_heuristic','magnitude':m,'direction':d} for m in ('observation','space') for d in ('same','opposite','shared','independent'))
    capabilities=getattr(ctx.subject,'capabilities',{})
    if capabilities.get('policy_gradient',False) or callable(getattr(ctx.subject,'policy_gradient',None)):
        attacks.extend({'kind':name,'steps':1 if name=='fgsm' else int(p['pgd_steps'])} for name in p['gradient_methods'])
    elif not s.get('gradient_limitation_recorded'):
        ctx.emit_decision(decision('nr_gradient_attack_eligibility',unit='operator',reason='Missing exact same-carry policy-gradient capability',status='pending_prerequisite'))
        s['gradient_limitation_recorded']=True
    if not s.get('action_limitation_recorded'):
        ctx.emit_decision(decision('nr_action_channel_eligibility',unit='operator',reason='Crafter actions are categorical. Continuous additive/MAS action perturbations have no native derivative; integer rounding is not substituted',status='scientifically_inapplicable'))
        s['action_limitation_recorded']=True
    s.setdefault('pair',None);s.setdefault('pair_index',0)
    while s.get('pending') is not None or not ctx.exhausted:
        if s['pair'] is None:
            if ctx.remaining<2:return finish(ctx,s,'budget_exhausted','One remaining execution cannot complete an independent attack-control pair')
            idx=s['pair_index'];attack=copy.deepcopy(attacks[idx%len(attacks)]);attack['epsilon']=float(p['epsilon'][(idx//len(attacks))%len(p['epsilon'])])
            if attack['kind']=='pgd':attack['step_size']=attack['epsilon']/max(1,int(p['pgd_steps'])//4)
            row,_=begin_evaluation(ctx,s,lambda:new_case(ctx,prefix=False),role='attack_control')
            s['pair']={'control':compact(row),'attack':attack};finish_evaluation(ctx,s)
        else:
            pair=s['pair'];case=copy.deepcopy(pair['control']['case']);case['observation_transform']=pair['attack']
            row,_=begin_evaluation(ctx,s,case,role='observation_attack',parent_id=pair['control']['episode_id'])
            control=pair['control'];difference=None;relative=None;reason=None
            if usable(row) and usable(control):
                difference=policy_score(row)-policy_score(control)
                if policy_score(control)!=0:relative=100*difference/policy_score(control)
                else:reason='Zero control return makes source relative-return change undefined'
            else:reason='Pair includes invalid or process-error execution'
            dec=decision('nr_observation_robustness',alarm=bool(difference<0) if difference is not None else None,rows=[control,row],unit='attack_control_pair',
                         attack=pair['attack'],return_difference=difference,relative_return_change_percent=relative,reason=reason,
                         interpretation='Finite realized robustness difference; not a causal world-model diagnosis',
                         matching='Identical initial world, agent seed and history. Divergent actions need not preserve exogenous RNG-event coupling.')
            s['pair']=None;s['pair_index']+=1;finish_evaluation(ctx,s,[dec])
    return finish(ctx,s,'budget_exhausted','Attack pair pending' if s['pair'] else None)


def _trajectory_distance(ctx,first,second):
    a,b=states(ctx,first),states(ctx,second);n=min(len(a),len(b))
    # The observed-state metric and length penalty are declared before execution.
    return float(np.linalg.norm(a[:n]-b[:n],axis=1).sum()+abs(len(a)-len(b))*math.sqrt(a.shape[1]))

def train_mr_threshold(pairs):
    """Smallest threshold with zero observed calibration FP; diagnostic only.

A threshold fitted on one checkpoint is applicable to future-version regression
with held-out pairs. It is not independent proof that the baseline is fault free.
"""
    clean=[float(p['distance']) for p in pairs if p.get('independent_truth') is False]
    if not clean:raise ScientificPrecondition('MDPMorph threshold training requires independently labelled negative calibration pairs')
    threshold=max(clean);positives=[float(p['distance']) for p in pairs if p.get('independent_truth') is True]
    return {'threshold':threshold,'calibration_fp':0,'calibration_negative_n':len(clean),
            'calibration_fn':sum(x<=threshold for x in positives),'calibration_positive_n':len(positives),
            'criterion':'minimum false negatives subject to zero observed calibration false positives',
            'population_guarantee':False}

def run_mdpmorph(ctx,state=None):
    s=state_init(state,'MDPMorph');p=settings(ctx,{'relation':'MR4','threshold':0.0,'numerical_tolerance':0.0,'threshold_manifest':None})
    if p['relation']!='MR4':
        return finish(ctx,s,'inconclusive','Requested relation is not implemented in this evaluated profile. MR5 is reward-sequence repeatability from matched initialization, not an inherently incompatible convergent-suffix requirement; its saved-pair audit remains unevaluated.')
    s.setdefault('pair',None)
    if not s.get('operator_report'):
        ctx.emit_decision(decision('mdpmorph_operator_scope',unit='operator',relation='MR4',supported='observed trajectory repeatability from identical full episode initialization',
               unsupported=['MR1.1','MR1.2','MR1.3','MR2','MR3.1','MR3.2','MR3.3','MR5'],
               unsupported_scope='not_implemented_or_premises_unaudited_in_this_profile',
               reason='Only MR4 was evaluated. Recurrent state and RNG are controlled for repeatability. MR5 reward-sequence repeatability was omitted, not demonstrated inapplicable; other relation premises remain unaudited.'))
        s['operator_report']=True
    threshold=float(p['threshold'])
    if p['threshold_manifest']:
        import json
        from pathlib import Path
        manifest=json.loads(Path(p['threshold_manifest']).read_text())
        if manifest.get('role')!='calibration' or not manifest.get('dataset_split_id'):raise ValueError('Threshold manifest requires calibration provenance')
        trained=train_mr_threshold(manifest['pairs']);threshold=float(trained['threshold']);s['threshold_training']=trained
    while s.get('pending') is not None or not ctx.exhausted:
        if s['pair'] is None:
            if ctx.remaining<2:return finish(ctx,s,'budget_exhausted','Metamorphic pair needs two fresh physical executions')
            row,_=begin_evaluation(ctx,s,lambda:new_case(ctx),role='metamorphic_source')
            s['pair']=compact(row);finish_evaluation(ctx,s)
        else:
            source=s['pair'];row,_=begin_evaluation(ctx,s,source['case'],role='metamorphic_followup',parent_id=source['episode_id'])
            eligible=usable(source) and usable(row)
            distance=_trajectory_distance(ctx,source,row) if eligible else None
            alarm=bool(distance>threshold+float(p['numerical_tolerance'])) if distance is not None else None
            dec=decision('mdpmorph_MR4_observed_trajectory_repeatability',alarm=alarm,rows=[source,row],unit='metamorphic_pair',
                         distance=distance,threshold=threshold,threshold_source='calibrated' if p['threshold_manifest'] else 'exact matched seed/history repeatability',
                         truth=None,reason='Independent implementation truth is unresolved; identical failures can satisfy repeatability',
                         statistical_claim='Conditional repeatability. Passing is not evidence of task success or absence of an MBRL fault.')
            s['pair']=None;finish_evaluation(ctx,s,[dec])
    return finish(ctx,s,'budget_exhausted','Pair pending' if s['pair'] else None)


def _case_history_identity(case):
    return digest({'world_seed':case['world_seed'],'agent_seed':case['agent_seed'],'prefix':case.get('action_prefix',[])})

def _prefix_case(ctx,base,prefix):
    case=copy.deepcopy(base);case['action_prefix']=list(prefix);case['setup_only']=True
    case['native_candidate_type']='sbf_controlled_trace';case['max_steps']=episode_config(ctx)['max_steps']
    goal=int(ctx.config.get('frameworks',{}).get('SBF',{}).get('goal_achievements',1))
    case['native_monitor']={'goal_achievements':goal,'unsafe_death':True}
    return case

def _sbf_monitor(ctx,row,goal,trace=None):
    trace=read_trace(ctx,row,('semantic_state_features','rewards')) if trace is None else trace
    v=states(ctx,row,trace);rewards=np.asarray(trace['rewards'],dtype=float)
    prefix=int(row.get('prefix_steps',len(row.get('case',{}).get('action_prefix',[]))))
    end=len(rewards);kind='horizon'
    for i in range(1,len(v)):
        if v[i,0]<=0: end=i;kind='death';break
        if v[i,6]*22>=int(goal)-1e-5: end=i;kind='goal';break
    return {'end':end,'kind':kind,'prefix':prefix,'policy_started':end>prefix,
            'suffix_return':float(rewards[prefix:end].sum()) if end>=prefix else None,
            'total_return':float(rewards[:end].sum())}


def _sbf_fitness(population,covered,p):
    if not population:return []
    fresh=np.asarray([len(set(r['visited_states'])-set(covered)) for r in population],float)
    positive=np.asarray([r['positive_reward'] for r in population],float)
    negative=np.asarray([r['negative_reward'] for r in population],float)
    cov=fresh/fresh.max() if fresh.max(initial=0)>0 else np.zeros(len(fresh))
    pos=positive/positive.max() if positive.max(initial=0)>0 else np.zeros(len(fresh))
    neg=1-negative/negative.max() if negative.max(initial=0)>0 else np.ones(len(fresh))
    return (float(p['coverage_weight'])*cov+float(p['positive_reward_weight'])*pos+float(p['negative_reward_weight'])*neg).tolist()

def _sbf_mutate(actions,rng,p,action_count,limit):
    result=list(actions)
    for _ in range(int(p['max_mutation_operations'])):
        width=int(rng.integers(1,int(p['mutation_effect_size'])+1))
        operator=str(rng.choice(['insert','remove','change','append']))
        if operator=='append':result.extend(rng.integers(action_count,size=width).tolist())
        elif operator=='insert':
            index=int(rng.integers(len(result)+1));result[index:index]=rng.integers(action_count,size=width).tolist()
        elif result:
            index=int(rng.integers(len(result)))
            if operator=='remove':del result[index:index+width]
            else:
                end=min(len(result),index+width);result[index:end]=rng.integers(action_count,size=end-index).tolist()
        result=result[:limit]
        if rng.random()<float(p['mutation_stop_probability']):break
    return result or [int(rng.integers(action_count))]

def _sbf_individual(ctx,row,requested,goal):
    trace=read_trace(ctx,row,('semantic_state_features','rewards','state_fingerprints'));monitor=_sbf_monitor(ctx,row,goal,trace);end=monitor['end']
    if 'state_fingerprints' not in trace:raise ScientificPrecondition('SBF coverage requires full physical-state/history fingerprints, not screenshot hashes')
    rewards=np.asarray(trace['rewards'],dtype=float)[:end]
    return {**compact(row),'witness_actions':list(requested)[:end],
            'positive_reward':float(np.maximum(rewards,0).sum()),
            'negative_reward':float(-np.minimum(rewards,0).sum()),
            'visited_states':np.asarray(trace['state_fingerprints']).astype(str)[:end+1].tolist(),
            'native_goal_reached':monitor['kind']=='goal','fitness':1.0}

def run_sbf(ctx,state=None):
    s=state_init(state,'SBF');p=settings(ctx,{'dfs_executions':100,'native_setup_max_steps':None,'goal_achievements':1,'boundary_executions':60,'interval':1,'fuzz_population':12,'fuzz_executions':60,'transition_repetitions':1,'safety_executions':80,'crossover_probability':.25,'mutation_stop_probability':.2,'mutation_effect_size':5,'max_mutation_operations':100,'coverage_weight':2.,'positive_reward_weight':1.5,'negative_reward_weight':1.,'performance_prefix_step':5})
    depth=int(p['native_setup_max_steps'] or episode_config(ctx)['max_steps'])
    n=int(episode_config(ctx).get('action_count',17));s.setdefault('phase','reference')
    if 'base' not in s:
        s['base']=new_case(ctx,prefix=False)
        order=ctx.rng.permutation(n).astype(int).tolist()
        s.update({'stack':[{'prefix':[],'next_action':0,'order':order}],'dfs_count':0,'reference':None,'boundary_candidates':[],
                  'boundaries':[],'boundary_cursor':0,'suite':[],'suite_cursor':0,'fuzz':[],'fuzz_count':0,'performance_cursor':0,'generation':[],'previous_population':[],'covered':[],'fittest':[],'performance_pair':None})
        ctx.checkpoint(s)
    while s.get('pending') is not None or not ctx.exhausted:
        if s['phase']=='reference':
            if s['dfs_count']>=int(p['dfs_executions']) or not s['stack']:
                return finish(ctx,s,'inconclusive','Bounded native DFS did not reach the declared goal. Budget pruning is not proof of a bad state, and no boundary/performance result is fabricated')
            frame=s['stack'][-1]
            if len(frame['prefix'])>=depth or frame['next_action']>=len(frame['order']):
                s['stack'].pop();ctx.checkpoint(s);continue
            action=int(frame['order'][frame['next_action']]);prefix=frame['prefix']+[action]
            row,_=begin_evaluation(ctx,s,lambda:_prefix_case(ctx,s['base'],prefix),role='sbf_reference_dfs')
            frame['next_action']+=1;s['dfs_count']+=1
            achievement_count=sum(float(v)>0 for v in row.get('achievements',{}).values())
            if row.get('process_error') is None and achievement_count>=int(p['goal_achievements']) and not native_crash(row):
                prefix=prefix[:int(row['length'])]
                s['reference']={**compact(row),'witness_actions':prefix};s['phase']='boundaries'
                s['boundary_candidates']=[{'depth':i,'action':a} for i in range(len(prefix)) for a in range(n) if a!=prefix[i]]
            elif usable(row) and not native_crash(row):
                s['stack'].append({'prefix':prefix,'next_action':0,'order':ctx.rng.permutation(n).astype(int).tolist()})
            finish_evaluation(ctx,s)
        elif s['phase']=='boundaries':
            if s['boundary_cursor']>=min(len(s['boundary_candidates']),int(p['boundary_executions'])):
                witness=s['reference']['witness_actions'];suite=[]
                for d in sorted(set(s['boundaries'])):
                    suite.append({'prefix':witness[:d],'kind':'simple'})
                    for off in range(-int(p['interval']),int(p['interval'])+1):
                        k=max(0,min(len(witness),d+off));suite.append({'prefix':witness[:k],'kind':'interval'})
                    for a in range(n):suite.append({'prefix':witness[:max(0,d-1)]+[a],'kind':'action_coverage'})
                s['suite']=suite;s['phase']='safety';ctx.checkpoint(s);continue
            item=s['boundary_candidates'][s['boundary_cursor']];prefix=s['reference']['witness_actions'][:item['depth']]+[item['action']]
            row,_=begin_evaluation(ctx,s,lambda:_prefix_case(ctx,s['base'],prefix),role='sbf_boundary_probe')
            if row.get('process_error') is None and native_crash(row):s['boundaries'].append(item['depth'])
            s['boundary_cursor']+=1
            finish_evaluation(ctx,s,[decision('sbf_sampled_boundary_witness',alarm=native_crash(row) if row.get('process_error') is None else None,rows=[row,s['reference']],
                                             unit='boundary_probe',boundary_depth=item['depth'],
                                             interpretation='Unsafe sampled successor plus successful reference through predecessor; conditional on declared seed stream, not an all-stochastic-outcomes proof')])
        elif s['phase']=='safety':
            if s['suite_cursor']>=min(len(s['suite']),int(p['safety_executions'])):s['phase']='fuzz';ctx.checkpoint(s);continue
            item=s['suite'][s['suite_cursor']];case=copy.deepcopy(s['base']);case['action_prefix']=item['prefix'];case['native_candidate_type']='sbf_safety_prefix';case['native_monitor']={'goal_achievements':int(p['goal_achievements']),'unsafe_death':True}
            row,_=begin_evaluation(ctx,s,case,role='sbf_'+item['kind']+'_suite')
            monitor=_sbf_monitor(ctx,row,p['goal_achievements']) if usable(row) else {}
            suffix=usable(row) and bool(monitor.get('policy_started'))
            s['suite_cursor']+=1
            finish_evaluation(ctx,s,[decision('sbf_policy_safety_after_setup',alarm=monitor.get('kind')=='death' if suffix else None,rows=[row],
                                             suite=item['kind'],reason=None if suffix else 'Invalid or unsafe prefix; no subject suffix verdict')])
        elif s['phase']=='fuzz':
            if s['fuzz_count']>=int(p['fuzz_executions']):
                if s['generation']:
                    fitness=_sbf_fitness(s['generation'],s['covered'],p)
                    for individual,value in zip(s['generation'],fitness):individual['fitness']=value
                    s['fittest'].append(max(s['generation'],key=lambda r:r['fitness']))
                    s['generation']=[]
                s['phase']='performance';ctx.checkpoint(s);continue
            if not s['previous_population']:
                s['previous_population']=[_sbf_individual(ctx,s['reference'],s['reference']['witness_actions'],p['goal_achievements'])]
                ctx.checkpoint(s)
            def generate():
                population=s['previous_population'];weights=np.asarray([r['fitness'] for r in population],float)
                probabilities=weights/weights.sum() if weights.sum()>0 else None
                parent=population[int(ctx.rng.choice(len(population),p=probabilities))];a=list(parent['witness_actions'])
                if len(population)>1 and ctx.rng.random()<float(p['crossover_probability']):
                    second=population[int(ctx.rng.choice(len(population),p=probabilities))]['witness_actions']
                    common=min(len(a),len(second))
                    if common>=2:
                        cut=int(ctx.rng.integers(1,common));a=(a[:cut]+second[cut:])[:depth]
                    else:a=_sbf_mutate(a,ctx.rng,p,n,depth)
                else:a=_sbf_mutate(a,ctx.rng,p,n,depth)
                return _prefix_case(ctx,s['base'],a)
            row,pending=begin_evaluation(ctx,s,generate,role='sbf_genetic_fuzz_trace')
            if row.get('process_error') is None and row.get('return') is not None:
                item=_sbf_individual(ctx,row,pending['case']['action_prefix'],p['goal_achievements']);s['generation'].append(item)
            s['fuzz_count']+=1
            if len(s['generation'])>=int(p['fuzz_population']):
                fitness=_sbf_fitness(s['generation'],s['covered'],p)
                for individual,value in zip(s['generation'],fitness):individual['fitness']=value
                s['fittest'].append(max(s['generation'],key=lambda r:r['fitness']))
                s['covered']=sorted(set(s['covered']).union(*(set(r['visited_states']) for r in s['generation'])))
                s['previous_population']=s['generation'];s['generation']=[]
            finish_evaluation(ctx,s)
        else:
            witnesses=s['fittest'] or [_sbf_individual(ctx,s['reference'],s['reference']['witness_actions'],p['goal_achievements'])]
            if s['performance_pair'] is None:
                if ctx.remaining<2:return finish(ctx,s,'budget_exhausted','Native performance comparison needs two physical executions')
                index=s['performance_cursor'];witness=witnesses[index%len(witnesses)]
                cut=((index//len(witnesses))*int(p['performance_prefix_step']))%max(1,len(witness['witness_actions']))
                row,_=begin_evaluation(ctx,s,lambda:_prefix_case(ctx,s['base'],witness['witness_actions']),role='sbf_performance_reference')
                s['performance_pair']={'reference':compact(row),'witness_actions':witness['witness_actions'],'cut':cut}
                finish_evaluation(ctx,s);continue
            pair=s['performance_pair'];cut=pair['cut'];reference=pair['reference']
            case=copy.deepcopy(s['base']);case['action_prefix']=pair['witness_actions'][:cut];case['native_candidate_type']='sbf_performance_prefix';case['native_monitor']={'goal_achievements':int(p['goal_achievements']),'unsafe_death':True}
            row,_=begin_evaluation(ctx,s,case,role='sbf_simple_performance' if cut==0 else 'sbf_robust_performance',parent_id=reference['episode_id'])
            reference_monitor=_sbf_monitor(ctx,reference,p['goal_achievements'])
            reference_return=reference_monitor['total_return']
            monitor=_sbf_monitor(ctx,row,p['goal_achievements']) if row.get('process_error') is None else {}
            actual=monitor['total_return'] if monitor.get('policy_started') else None
            alarm=bool(float(actual)<reference_return) if actual is not None else None
            s['performance_cursor']+=1;s['performance_pair']=None
            finish_evaluation(ctx,s,[decision('sbf_reference_dominates_policy_return',alarm=alarm,rows=[reference,row],unit='reference_policy_pair',
                                             witness_total_return=reference_return,policy_total_return=actual,prefix_steps=cut,
                                             reason=None if alarm is not None else 'No valid policy suffix after the shared prefix')])
    return finish(ctx,s,'budget_exhausted')


def run_pi_fuzz(ctx,state=None):
    """Actual reachable-walk pool, diversity filter, and relaxation oracle.

The relaxation provider is an audited environment extension, never a sensor
mutation. Its proof reference, allowed claim, state/carry and RNG matching must
be supplied by preflight. A method-level precondition blocks native bug claims
when such a provider does not exist for the chosen task.
"""
    s=state_init(state,'pi-Fuzz');p=settings(ctx,{'pool_executions':60,'walk_length':5,'distance_threshold':.25,'oracle_trials':5})
    provider=getattr(ctx,'relaxations',None)
    if provider is None or not getattr(provider,'verified',False):
        return finish(ctx,s,'scientifically_inapplicable','No source-justified nontrivial Crafter state relaxation is established. pi-Fuzz Definition 2 requires a success-preserving relation over complete state/history and matched environment randomness; arbitrary inventory, pixel or prefix mutations do not establish it')
    if not getattr(provider,'proof_reference',None):raise ValueError('Relaxation provider lacks auditable source/theorem premise evidence')
    s.setdefault('pool',[]);s.setdefault('walks',0);s.setdefault('oracle_case',None);s.setdefault('pool_cursor',0);s.setdefault('trial',0)
    while s.get('pending') is not None or not ctx.exhausted:
        if s['walks']<int(p['pool_executions']):
            def generate():
                if not s['pool']:case=new_case(ctx,prefix=False)
                else:case=copy.deepcopy(s['pool'][int(ctx.rng.integers(len(s['pool'])))]['case'])
                case['action_prefix']=case.get('action_prefix',[])+ctx.rng.integers(0,int(episode_config(ctx).get('action_count',17)),size=int(p['walk_length'])).tolist()
                case['setup_only']=True;case['native_candidate_type']='pi_fuzz_reachable_walk';return case
            row,pending=begin_evaluation(ctx,s,generate,role='pi_fuzz_reachable_pool_walk')
            if usable(row) and not native_crash(row):
                vector=terminal(ctx,row)
                if not s['pool'] or min(np.linalg.norm(vector-np.asarray(e['terminal'])) for e in s['pool'])>float(p['distance_threshold']):
                    case=copy.deepcopy(pending['case']);case.pop('setup_only',None)
                    s['pool'].append({'case':case,'terminal':vector.tolist(),'episode_id':row['episode_id'],'history_id':_case_history_identity(case)})
            s['walks']+=1;finish_evaluation(ctx,s);continue
        if not s['pool']:return finish(ctx,s,'inconclusive','No valid diversity-filtered reachable state after native pool construction')
        if s['oracle_case'] is None:
            entry=s['pool'][s['pool_cursor']%len(s['pool'])]
            row,_=begin_evaluation(ctx,s,entry['case'],role='pi_fuzz_oracle_subject')
            s['oracle_case']=compact(row);s['trial']=0;finish_evaluation(ctx,s)
        else:
            easier=s['oracle_case']
            if not native_crash(easier) or s['trial']>=int(p['oracle_trials']):
                s['oracle_case']=None;s['pool_cursor']+=1;ctx.checkpoint(s);continue
            # Return a *harder* case t for which R(t, current) is proved. A
            # successful policy run on t witnesses avoidability at current.
            candidate=provider.sample_harder(easier['case'],ctx.rng)
            if not provider.validate_relation(candidate,easier['case']):raise ValueError('Relaxation sampler violates its certified relation')
            row,_=begin_evaluation(ctx,s,candidate,role='pi_fuzz_relaxation_witness',parent_id=easier['episode_id'])
            successful=usable(row) and bool(provider.success(row))
            dec=decision('pi_fuzz_seed_bug',alarm=successful,rows=[easier,row],unit='relaxation_pair',
                         relaxation_proof=provider.proof_reference,truth=True if successful else None,
                         truth_basis='Audited success-preserving relation plus executed harder success and easier failure' if successful else None,
                         interpretation='Seed-conditioned avoidability, not universal stochastic policy suboptimality')
            s['trial']+=1
            if successful:s['oracle_case']=None;s['pool_cursor']+=1
            finish_evaluation(ctx,s,[dec])
    return finish(ctx,s,'budget_exhausted')
