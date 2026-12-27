"""Crafter execution with real state evidence and explicit reproducibility profile.

The environment is never reconstructed from a screenshot. Starts are authentic
resets and, where requested, actually executed setup actions. The stable chunk
order correction is named in every environment identity; it is not the historical
controller/environment. Recovery is at committed episode boundaries.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import sys
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


_ENVIRONMENT_IDENTITY_CACHE = {}

SEMANTIC_FEATURES = (
    'health/9', 'food/9', 'drink/9', 'energy/9',
    'player_x/world_width', 'player_y/world_height',
    'distinct_achievements/22', 'elapsed_steps/declared_horizon',
)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hash_json(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _finite_float(x):
    value = float(x)
    return value if math.isfinite(value) else None


def _configuration(config):
    task = dict(config.get('task', {})) if isinstance(config.get('task'), dict) else {}
    task.update(config.get('environment', {}))
    return task


def make_environment(config, seed):
    """Create one fresh Crafter Env; never call its nonexistent ``seed()`` API."""
    import crafter
    version=importlib.metadata.version('crafter')
    expected_module={'1.2.2':'crafter.crafter','1.8.3':'crafter.env'}.get(version)
    if expected_module is None or crafter.Env.__module__ != expected_module:
        raise RuntimeError('Loaded Crafter code does not match a source-checked installed version; restart the runtime after setup.')
    if 'bool' not in np.__dict__:
        np.bool = np.bool_  # Source1.2.2 compatibility alias, same boolean dtype.
    settings = _configuration(config)
    profile = settings.get('reproducibility_profile', 'stable_chunk_order_v1')
    if profile not in ('stable_chunk_order_v1', 'historical_native'):
        raise ValueError(f'Unknown environment profile: {profile}')

    if profile == 'stable_chunk_order_v1':
        class StableCrafter(crafter.Env):
            _revision_stable_chunk_order = True
            def _balance_chunk(self, chunk, objs):
                # Crafter's native _chunks values are sets whose identity order
                # changes across process reconstruction. Preserve the original
                # world insertion order before the source balance routine samples.
                indices = {id(obj): i for i, obj in enumerate(self._world._objects)
                           if obj is not None}
                ordered = sorted(objs, key=lambda obj: indices[id(obj)])
                return super()._balance_chunk(chunk, ordered)
        constructor = StableCrafter
    else:
        constructor = crafter.Env
    size = tuple(settings.get('size', [64, 64]))
    if size != (64, 64):
        raise ValueError('The recovered subject requires 64x64 input; changed resolution needs a separate subject.')
    kwargs = dict(size=size, seed=int(seed), length=int(settings.get('native_time_limit', 10000)))
    if 'reward' in inspect.signature(crafter.Env.__init__).parameters:
        kwargs['reward'] = True
    for key in ('area', 'view'):
        if key in settings:
            kwargs[key] = tuple(settings[key])
    env = constructor(**kwargs)
    if int(env.action_space.n) != 17:
        raise ValueError('Crafter action vocabulary differs from the recovered 17-action subject.')
    return env


def environment_identity(config):
    import crafter
    settings = _configuration(config)
    cache_key=_hash_json({'settings':settings,'crafter_version':importlib.metadata.version('crafter')})
    if cache_key in _ENVIRONMENT_IDENTITY_CACHE:return _ENVIRONMENT_IDENTITY_CACHE[cache_key]
    sources = {}
    for module in (sys.modules[crafter.Env.__module__], crafter.engine, crafter.objects, crafter.worldgen):
        path = Path(module.__file__)
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assets=Path(crafter.constants.root)
    immutable_assets={str(path.relative_to(assets)):hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in [assets/'data.yaml',*sorted((assets/'assets').glob('*.png'))]}
    identity = {
        'library': 'crafter', 'version': importlib.metadata.version('crafter'),
        'source_hashes': sources,'assets_identity':_hash_json(immutable_assets),
        'area':list(settings.get('area',[64,64])), 'view':list(settings.get('view',[9,9])),
        'size': list(settings.get('size', [64, 64])),
        'native_time_limit': int(settings.get('native_time_limit', 10000)),
        'reproducibility_profile': settings.get('reproducibility_profile', 'stable_chunk_order_v1'),
        'action_mapping': list(crafter.constants.actions),
        'world_seed_rule': ('hash((constructor_seed, fresh_env_episode_1)) mod 2**32'
                            if importlib.metadata.version('crafter') == '1.2.2' else
                            'hash((constructor_seed, fresh_env_episode_1)) mod (2**31-1)'),
        'semantic_features': list(SEMANTIC_FEATURES),
        'coupling': 'same deterministic prefix only; branch-dependent RNG consumption may diverge',
    }
    identity['environment_id'] = _hash_json(identity)
    _ENVIRONMENT_IDENTITY_CACHE[cache_key]=identity
    return identity


def _info(env):
    player = env._player
    return {
        'inventory': dict(player.inventory), 'achievements': dict(player.achievements),
        'player_pos': np.asarray(player.pos, dtype=np.int32),
        'health': float(player.health),
        'discount': 0.0 if player.health <= 0 else 1.0,
    }


def semantic_features(env, horizon):
    data = _info(env)
    inv = data['inventory']
    pos = data['player_pos']
    area = env._world.area
    return np.asarray([
        data['health'] / 9.0, inv.get('food', 0) / 9.0,
        inv.get('drink', 0) / 9.0, inv.get('energy', 0) / 9.0,
        pos[0] / area[0], pos[1] / area[1],
        sum(float(v) > 0 for v in data['achievements'].values()) / 22.0,
        env._step / max(1, horizon),
    ], dtype=np.float32)


def physical_state_fingerprint(env, history_digest='', wrapper_state=None):
    """Hash the whole state, including object identities expressed as stable indices.

    This is an identity witness, not a serialization/restoration facility. Texture
    caches are deterministic render inputs and excluded; source/assets identity is
    carried by the environment manifest. Mutable world, entity, counters and RNG
    state are included. Object graph references are mapped to world indices.
    """
    world = env._world
    indices = {id(obj): i for i, obj in enumerate(world._objects) if obj is not None}
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode()); digest.update(str(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, dict):
            for k in sorted(value, key=lambda x: str(x)):
                add(str(k)); add(value[k])
        elif isinstance(value, (set, frozenset)):
            for v in sorted(value, key=lambda x: (indices.get(id(x), -1), repr(x) if id(x) not in indices else '')):
                add(v)
        elif isinstance(value, (tuple, list)):
            digest.update(str(len(value)).encode())
            for v in value: add(v)
        elif value is world:
            digest.update(b'WORLD_REFERENCE')
        elif id(value) in indices:
            add({'object_index': indices[id(value)]})
        elif isinstance(value, np.random.RandomState):
            add(value.get_state())
        elif isinstance(value, np.random.Generator):
            add(value.bit_generator.state)
        elif isinstance(value, np.generic):
            add(value.item())
        elif value is None or isinstance(value, (str, bool, int, float)):
            digest.update(json.dumps(value, allow_nan=False).encode()); digest.update(b'\0')
        else:
            raise TypeError(f'Unserialized physical state value: {type(value).__name__}')

    # Chunk traversal order affects which random draw reaches which region.
    # Preserve that dictionary order; canonicalize object order only for the
    # explicitly corrected source routine that itself uses insertion ordering.
    chunks=[(key,sorted(indices[id(x)] for x in values) if getattr(env,'_revision_stable_chunk_order',False)
             else [indices[id(x)] for x in values]) for key,values in world._chunks.items()]
    add({'mat_map': world._mat_map, 'obj_map': world._obj_map,
         'mat_names':world._mat_names,'mat_ids':world._mat_ids,'chunks_in_execution_order':chunks,
         'area':env._area,'view':env._view,'size':env._size,'length':env._length,
         'random': world.random, 'daylight': world.daylight,
         'step': env._step, 'episode': env._episode, 'seed': env._seed,
         'last_health': env._last_health, 'unlocked': env._unlocked,
         'history_digest': history_digest,'wrapper_state':wrapper_state})
    for i, obj in enumerate(world._objects):
        add(i)
        if obj is None:
            add(None); continue
        add(type(obj).__name__)
        add(vars(obj))
    return digest.hexdigest()


def image_block_features(image, grid=4):
    image = np.asarray(image, dtype=np.float32)
    h, w, c = image.shape
    if h % grid or w % grid:
        raise ValueError('Image grid must divide resolution exactly.')
    return image.reshape(grid, h // grid, grid, w // grid, c).mean((1, 3)).reshape(-1) / 255.0


def transform_observation(image, spec, subject, rng, condition=None):
    if not spec:
        return image
    kind = spec.get('kind', 'none')
    x = np.asarray(image, dtype=np.float32)
    if kind in ('none', 'identity'):
        return np.asarray(image).copy()
    if kind in ('fgsm', 'pgd'):
        # The source encoder receives uint8 and scales by 255 internally. Its
        # gradient API differentiates the equivalent pre-quantization float path.
        epsilon = float(spec.get('epsilon', 8 / 255)) * 255.0
        iterations = 1 if kind == 'fgsm' else int(spec.get('steps', 5))
        step = epsilon if kind == 'fgsm' else float(spec.get('step_size', 2 / 255)) * 255.0
        if epsilon < 0 or iterations < 1 or step <= 0:
            raise ValueError('Invalid declared observation attack bounds.')
        base = x.copy()
        target=spec.get('target_action')
        if target is None:target=subject.policy_reference_action(base,condition=condition)
        for _ in range(iterations):
            gradient = np.asarray(subject.policy_gradient(x, target_action=target, condition=condition))
            x += step * np.sign(gradient)
            x = np.clip(x, np.maximum(0, base - epsilon), np.minimum(255, base + epsilon))
    elif kind == 'nr_heuristic':
        from .search_oracles import apply_nr_heuristic
        return apply_nr_heuristic(image,spec,rng)
    elif kind == 'gaussian':
        x += rng.normal(0, float(spec.get('sigma', 2)), size=x.shape)
    elif kind == 'brightness':
        x *= float(spec['factor'])
    elif kind == 'occlusion':
        y, x0, h, w = map(int, spec['box'])
        if min(y, x0, h, w) < 0 or y + h > x.shape[0] or x0 + w > x.shape[1]:
            raise ValueError('Occlusion box outside image domain.')
        x[y:y+h, x0:x0+w] = float(spec.get('value', 0))
    else:
        raise ValueError(f'Unsupported observation transform: {kind}')
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def task_oracle(evidence, oracle_config=None):
    cfg = oracle_config or {}
    if not evidence.get('oracle_eligible', False):
        return {'failure': None, 'failure_types': [], 'reason': evidence.get('ineligible_reason', 'incomplete execution')}
    achievements = evidence['achievements']
    distinct = sum(float(v) > 0 for v in achievements.values())
    dead = evidence['final_health'] <= 0 and evidence['terminated']
    low_achievement = distinct < int(cfg.get('minimum_distinct_achievements', 1))
    tags = []
    if dead: tags.append('death')
    if low_achievement: tags.append('no_achievement' if distinct == 0 else 'achievement_below_threshold')
    if evidence['truncated']: tags.append('time_limit')
    window = int(cfg.get('stagnation_window', 200))
    if evidence['length'] >= window and evidence['length'] - evidence['last_achievement_step'] >= window:
        tags.append('achievement_stagnation')
    if evidence['return'] <= float(cfg.get('low_return_diagnostic', 3.0)):
        tags.append('low_return_diagnostic')
    return {'failure': bool(dead or low_achievement), 'failure_types': tags,
            'reason': None, 'distinct_achievements': distinct,
            'primary_failure_types': [x for x in tags if x in ('death', 'no_achievement', 'achievement_below_threshold')]}


class CrafterEpisode:
    def __init__(self, config, heartbeat=None):
        self.config = config
        self.heartbeat = heartbeat or (lambda **kwargs: None)

    def run(self, subject, case, *, condition=None, trace_path=None, on_step=None):
        config = self.config
        settings = _configuration(config)
        horizon = int(case.get('max_steps', settings.get('horizon', config.get('episode',{}).get('max_steps',config.get('horizon',540)))))
        if horizon < 1:
            raise ValueError('A production test must have a positive declared horizon.')
        prefix = [int(x) for x in case.get('action_prefix', [])]
        if any(not 0 <= x < 17 for x in prefix):
            raise ValueError('Setup prefix contains an invalid Crafter action.')
        setup_only = bool(case.get('setup_only', False))
        max_setup = int(case.get('max_setup_steps', len(prefix)))
        controller = case.get('setup_controller')
        if controller and max_setup < 1:
            raise ValueError('A setup controller needs a declared positive max_setup_steps.')
        actual_limit = max_setup + (0 if setup_only else horizon)
        env = make_environment(config, int(case['world_seed']))
        identity = environment_identity(config)
        info = {}; result = None; initial_terminal_evidence = {}
        started = time.perf_counter(); inference_time = 0.0; environment_time = 0.0
        transform_time = 0.0; persistence_time = 0.0
        actions=[]; proposed=[]; rewards=[]; probabilities=[]; latents=[]; activation_rows=[]
        images=[]; observed=[]; semantic=[]; fingerprints=[]; carry_fingerprints=[]
        inventory_rows=[]; achievement_rows=[]; positions=[]; terminals=[]; lasts=[]; phases=[]
        inventory_keys=[]; achievement_keys=[]; execution_phase='subject_reset'
        history = hashlib.sha256(); last_achievement_step = 0; last_distinct=0
        total_return = 0.0; policy_return=0.0; base_rewards=[]; done=False; terminated=False; truncated=False
        error=None; prefix_complete=False; setup_state={}; setup_used=0; setup_target_reached=not bool(controller)
        monitor=case.get('native_monitor');monitor_goal=False;monitor_stopped=False
        policy_start_achievements=None;policy_start_inventory=None;policy_start_step=None
        last_new_achievement_policy_step=0;newly_unlocked={}
        variant=dict(case.get('environment',{}))
        reliability=float(variant.get('control_reliability',1.0));reward_scale=float(variant.get('reward_scale',1.0))
        if not 0<=reliability<=1 or not math.isfinite(reward_scale):
            raise ValueError('Invalid explicit environment variation.')
        wrapper_rng=np.random.default_rng(int(case.get('env_wrapper_seed',case['world_seed'])))
        rng = np.random.default_rng(int(case.get('observation_seed', case.get('agent_seed', 0))))
        subject.reset(int(case.get('agent_seed', 0)))
        previous_reward=0.0
        try:
            execution_phase='environment_reset'
            t0=time.perf_counter(); obs=env.reset(); environment_time += time.perf_counter()-t0
            info=_info(env)
            from .fs_evidence import capture_initial_episode_status, initial_trace_fields
            initial_terminal_evidence = capture_initial_episode_status(
                info['health'], env._step, env._length)
            inventory_keys=sorted(info['inventory']); achievement_keys=sorted(info['achievements'])

            def record_state():
                data=_info(env)
                images.append(np.asarray(obs, np.uint8).copy())
                semantic.append(semantic_features(env, horizon))
                fingerprints.append(physical_state_fingerprint(env, history.hexdigest(),{
                    'environment_variation':{'control_reliability':reliability,'reward_scale':reward_scale},
                    'environment_wrapper_rng':wrapper_rng.bit_generator.state if reliability<1 else None,
                    'observation_transform':case.get('observation_transform'),
                    'observation_transform_rng':rng.bit_generator.state if (case.get('observation_transform') or {}).get('kind') in ('gaussian','nr_heuristic') else None}))
                carry_fingerprints.append(subject.carry_fingerprint() if hasattr(subject,'carry_fingerprint') else '')
                inventory_rows.append([data['inventory'][k] for k in inventory_keys])
                achievement_rows.append([data['achievements'][k] for k in achievement_keys])
                positions.append(data['player_pos'])
            record_state()
            for t in range(actual_limit + int(bool(controller) and setup_only)):
                is_setup = t < max_setup
                if controller and not setup_target_reached:
                    execution_phase='setup_controller'
                    from .search_models import choose_setup_action
                    choice = choose_setup_action(controller, semantic[-1], setup_state)
                    if isinstance(choice, tuple):
                        action, setup_state = choice
                    elif isinstance(choice, dict):
                        action = choice.get('action'); setup_state=choice.get('state', setup_state)
                        setup_target_reached=bool(choice.get('target_reached',False))
                        if choice.get('inconclusive'):break
                    else: action=choice
                    if action is None:
                        max_setup = t; is_setup=False
                        if setup_only: break
                    else:
                        if t >= max_setup:break
                        forced_action = int(action)
                elif is_setup:
                    forced_action=prefix[t]
                if not is_setup and controller and not setup_target_reached:break
                if not is_setup and t - max_setup >= horizon:
                    truncated=True; break
                if not is_setup and policy_start_achievements is None:
                    handover=_info(env);policy_start_achievements=dict(handover['achievements'])
                    policy_start_inventory=dict(handover['inventory']);policy_start_step=len(rewards)
                t0=time.perf_counter()
                execution_phase='observation_transform'
                obs_seen = transform_observation(obs, case.get('observation_transform'), subject, rng, condition)
                transform_time += time.perf_counter()-t0
                t0=time.perf_counter()
                execution_phase='policy_inference'
                proposal=subject.act(obs_seen, is_first=(t==0), is_last=False,
                                     is_terminal=False, reward=previous_reward, condition=condition)
                subject.synchronize(); inference_time += time.perf_counter()-t0
                proposed_action=int(proposal['action'])
                action=forced_action if is_setup else proposed_action
                if reliability<1.0 and wrapper_rng.random()>reliability:action=0
                if not 0 <= action < 17:
                    raise ValueError('Agent produced an invalid action.')
                execution_phase='executed_action_feedback'
                subject.observe_executed_action(action)
                observed.append(obs_seen)
                proposed.append(proposed_action); actions.append(action)
                probabilities.append(np.asarray(proposal['probabilities'], np.float32))
                latents.append(np.asarray(proposal.get('features', []), np.float32))
                activation_rows.append(_plain(proposal.get('activation', {})))
                execution_phase='environment_step'
                t0=time.perf_counter(); obs,reward,done,info=env.step(action)
                environment_time += time.perf_counter()-t0
                if not math.isfinite(float(reward)):
                    raise FloatingPointError('Nonfinite environment reward.')
                base_rewards.append(float(reward));reward=float(reward)*reward_scale
                previous_reward=float(reward); rewards.append(previous_reward); total_return += previous_reward
                if not is_setup:policy_return+=previous_reward
                history.update(np.int32(action).tobytes())
                terminated=bool(done and float(info.get('discount', 1)) == 0.0)
                truncated=bool(done and not terminated)
                if not is_setup and t - max_setup + 1 >= horizon and not terminated:
                    truncated=True
                terminals.append(terminated); lasts.append(bool(done or truncated)); phases.append('setup' if is_setup else 'test')
                setup_used += int(is_setup)
                info['health']=float(env._player.health)
                distinct=sum(float(v)>0 for v in info['achievements'].values())
                if distinct > last_distinct:
                    last_achievement_step=t+1; last_distinct=distinct
                if not is_setup:
                    current_new={k:int(v) for k,v in info['achievements'].items()
                                 if float(v)>0 and float(policy_start_achievements.get(k,0))<=0}
                    if set(current_new)!=set(newly_unlocked):last_new_achievement_policy_step=len(rewards)-policy_start_step
                    newly_unlocked=current_new
                execution_phase='trace_recording'
                record_state()
                if on_step:
                    on_step({'step':t+1,'action':action,'reward':float(reward),'info':_plain(info),
                             'phase':phases[-1],'fingerprint':fingerprints[-1]})
                if (t+1)%25==0:
                    self.heartbeat(phase='evaluation',environment_steps=t+1,
                                   physical_steps=t+1,elapsed_seconds=time.perf_counter()-started)
                if monitor and not is_setup:
                    monitor_goal=distinct>=int(monitor.get('goal_achievements',1))
                    monitor_stopped=bool(monitor_goal or (monitor.get('unsafe_death',True) and terminated))
                if done or truncated or monitor_stopped: break
            prefix_complete = setup_used >= max_setup and setup_target_reached
            if not setup_only and prefix_complete and not (terminated or truncated):
                truncated = len(actions)-setup_used >= horizon
            if hasattr(subject,'observe_terminal') and (terminated or truncated):
                execution_phase='policy_terminal_update'
                subject.observe_terminal(obs, reward=previous_reward, is_terminal=terminated)
        except (KeyboardInterrupt, SystemExit):
            # The caller records interrupted cost and restarts this uncommitted
            # episode; a Colab disconnection is never classified as a task failure.
            raise
        except Exception as exc:
            error={'type':type(exc).__name__,'message':str(exc),'phase':execution_phase,
                   'completed_physical_steps':len(rewards)}
        finally:
            final_info=_info(env) if getattr(env,'_player',None) is not None else {}
            close=getattr(env,'close',None)
            if close: close()
        eligible = bool(error is None and not setup_only and not monitor_stopped and prefix_complete and
                        (terminated or truncated))
        reason = None
        if error: reason='process_error'
        elif setup_only: reason='setup_only_not_a_completed_subject_test'
        elif monitor_stopped: reason='native_monitor_endpoint_not_common_horizon'
        elif not prefix_complete: reason='terminated_before_requested_start'
        elif not eligible: reason='incomplete_episode'
        evidence={
            'oracle_eligible':eligible,'ineligible_reason':reason,
            'return':total_return,'policy_return':policy_return,'length':len(rewards), 'test_length':len(rewards)-setup_used,
            'achievements':_plain(final_info.get('achievements',{})),
            'inventory':_plain(final_info.get('inventory',{})),
            'final_health':float(final_info.get('health',0)),
            'last_achievement_step':last_achievement_step,
            'terminated':terminated,'truncated':truncated,
        }
        policy_evidence={**evidence,'achievements':newly_unlocked,'return':policy_return,
                         'length':len(rewards)-setup_used,'last_achievement_step':last_new_achievement_policy_step}
        verdict=task_oracle(policy_evidence, config.get('oracle',{}))
        verdict['diagnostic_types']=[x for x in verdict.get('failure_types',[]) if x not in verdict.get('primary_failure_types',[])]
        verdict['failure_types']=verdict.get('primary_failure_types',[])
        raw_oracle_evidence={'valid':bool(prefix_complete and error is None),'oracle_eligible':eligible,
            'endpoint_reached':bool(terminated or truncated),'process_error':error,'return':policy_return,
            'length':len(rewards)-setup_used,'health':evidence['final_health'],
            'last_new_achievement_step':last_new_achievement_policy_step,'achievements':newly_unlocked,
            'start_achievement_count':sum(float(v)>0 for v in (policy_start_achievements or {}).values()),
            'achievement_origin':'policy_handover',
            'terminated':terminated,'truncated':truncated}
        activations={}
        for row in activation_rows:
            for key,value in row.items():
                if isinstance(value,(bool,int,float)):
                    old=activations.get(key)
                    if isinstance(value,bool): activations[key]=bool(old or value)
                    else: activations[key]=max(float(old or 0),float(value))
                elif key not in activations: activations[key]=value
        result={
            'valid':bool(prefix_complete and error is None), **evidence, **verdict,
            'case':_plain(case),'case_id':_hash_json({'case':case,'environment_id':identity['environment_id']}),
            'process_error':error,'activation':activations,'prefix_steps':setup_used,
            'setup_target_reached':setup_target_reached,'environment_variation':variant,
            'policy_start_achievements':policy_start_achievements,'policy_start_inventory':policy_start_inventory,
            'newly_unlocked_achievements':newly_unlocked,'policy_length':len(rewards)-setup_used,
            'last_new_achievement_policy_step':last_new_achievement_policy_step,
            'total_return':total_return,'total_achievements':evidence['achievements'],
            'native_monitor':{'goal_reached':monitor_goal,'death':terminated,'policy_started':len(rewards)>setup_used,'stopped':monitor_stopped} if monitor else None,
            'environment':identity,'environment_id':identity['environment_id'],
            'raw_oracle_evidence':raw_oracle_evidence,'action_sequence_hash':history.hexdigest(),
            'baseline_return':float(sum(base_rewards)),
            'initial_state_fingerprint':fingerprints[0] if fingerprints else None,
            'final_state_fingerprint':fingerprints[-1] if fingerprints else None,
            'behaviour': semantic[-1].tolist() if semantic else [],
            'coverage_features': np.mean(np.stack(latents),axis=0).tolist() if latents and latents[0].size else [],
            'cost':{'environment_steps':len(rewards),'agent_decisions':len(actions),
                    'inference_seconds':inference_time,'environment_seconds':environment_time,
                    'observation_transform_seconds':transform_time,
                    'wall_seconds':time.perf_counter()-started,
                    'imagined_steps':0,'optimizer_updates':0},
        }
        # This uses evidence already recorded for the trajectory. It makes no
        # additional environment/model calls and cannot select a different action.
        evidence_arrays={}
        try:
            from .failure_evidence import summarize_trace
            result['failure_evidence'], evidence_arrays = summarize_trace(
                inventory=inventory_rows, inventory_keys=inventory_keys,
                achievements=achievement_rows, achievement_keys=achievement_keys,
                positions=positions, actions=actions, proposed_actions=proposed,
                rewards=rewards, phases=phases, terminated=terminated,
                truncated=truncated, horizon=horizon, oracle_eligible=eligible,
                setup_target_reached=setup_target_reached, setup_only=setup_only,
                monitor_stopped=monitor_stopped, process_error=error, config=config)
        except Exception as diagnostic_error:
            # A reporting defect must be visible without replacing genuine task
            # evidence or pretending a simulator/subject failure occurred.
            result['failure_evidence'] = {
                'schema':'crafter_observed_outcomes_v2','status':'unavailable',
                'reason':'diagnostic_processing_error',
                'error_type':type(diagnostic_error).__name__,
                'error_message':str(diagnostic_error),
                'causal_claim':'no_root_cause_identified'}
        if trace_path is not None:
            path=Path(trace_path);path.parent.mkdir(parents=True,exist_ok=True)
            t0=time.perf_counter()
            # Failed action execution may leave one proposal without a transition;
            # preserve both counts rather than fabricating a matching successor.
            from .fs_evidence import initial_trace_fields
            arrays={
                'observations':np.asarray(images,np.uint8),
                'observed_observations':np.asarray(observed,np.uint8),
                'actions':np.asarray(actions,np.int32),'proposed_actions':np.asarray(proposed,np.int32),
                'rewards':np.asarray(rewards,np.float32),'base_rewards':np.asarray(base_rewards,np.float32),
                'action_probabilities':np.asarray(probabilities,np.float32),
                'latent_projection':np.asarray(latents,np.float32),
                'semantic_state_features':np.asarray(semantic,np.float32),
                'state_fingerprints':np.asarray(fingerprints,dtype='U64'),
                'carry_fingerprints':np.asarray(carry_fingerprints,dtype='U64'),
                'inventory':np.asarray(inventory_rows,np.int32),
                'achievements':np.asarray(achievement_rows,np.int32),
                'player_pos':np.asarray(positions,np.int32),
                'is_terminal':np.asarray(terminals,bool),'terminated':np.asarray(terminals,bool),
                'is_last':np.asarray(lasts,bool),
                **initial_trace_fields(initial_terminal_evidence),
                'health':np.asarray([row[0]*9 for row in semantic],np.float32),
                'phase':np.asarray(phases,dtype='U5'),'prefix_steps':np.asarray(setup_used,np.int32),
                **evidence_arrays,
            }
            np.savez_compressed(path,**arrays)
            metadata={'environment':identity,'case':case,'inventory_keys':inventory_keys if images else [],
                      'achievement_keys':achievement_keys if images else [],
                      'initial_terminal_evidence':initial_terminal_evidence,
                      'semantic_feature_names':list(SEMANTIC_FEATURES),'activation_rows':activation_rows,
                      'oracle_evidence':evidence,'raw_oracle_evidence':raw_oracle_evidence,
                      'policy_start_achievements':policy_start_achievements,'policy_start_inventory':policy_start_inventory,
                      'failure_evidence':result['failure_evidence'],
                      'newly_unlocked_achievements':newly_unlocked,'result_identities':{'case_id':result['case_id'],
                      'model_id':getattr(subject,'model_id',None)},
                      'physical_state_restore':'episode boundary only; fingerprints witness state, they cannot restore it'}
            path.with_suffix('.json').write_text(json.dumps(_plain(metadata),indent=2,allow_nan=False))
            persistence_time=time.perf_counter()-t0
            result['trace_path']=str(path)
            result['cost']['trace_persistence_seconds']=persistence_time
            result['cost']['wall_seconds']=time.perf_counter()-started
        return result


def run_episode(subject,case,config,condition=None,trace_path=None,heartbeat=None):
    return CrafterEpisode(config,heartbeat).run(subject,case,condition=condition,trace_path=trace_path)


def validate_environment_replay(config, seed=9017, actions=None):
    """Independent deterministic reconstruction check, charged as development work."""
    actions=list(actions if actions is not None else ([1,2,3,4,5]*50))
    trials=[]
    for _ in range(2):
        env=make_environment(config,seed);env.reset();history=hashlib.sha256()
        rows=[physical_state_fingerprint(env,history.hexdigest())]
        rewards=[]
        for action in actions:
            _,reward,done,_=env.step(action);history.update(np.int32(action).tobytes())
            rows.append(physical_state_fingerprint(env,history.hexdigest()));rewards.append(float(reward))
            if done:break
        trials.append({'states':rows,'rewards':rewards})
        close=getattr(env,'close',None)
        if close:close()
    return {'passed':trials[0]==trials[1], 'development_fixture':True,
            'replayed_actions':len(trials[0]['rewards']),
            'physical_probe_steps':sum(len(trial['rewards']) for trial in trials),
            'trial_action_counts':[len(trial['rewards']) for trial in trials],
            'state_trace_hashes':[_hash_json(x) for x in trials],
            'environment':environment_identity(config),
            'note':'Checks exact same action sequence; differing policies may consume random draws differently.'}
