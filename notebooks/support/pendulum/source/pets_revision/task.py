"""Legitimate Pendulum state reset, actual interaction, and separate oracles."""
from __future__ import annotations
import copy
import math
import time
import numpy as np
import torch
import gymnasium as gym
from .subject import planning_reward
from .util import digest, seed_from, EvidenceError, synchronize

HORIZON = 200
ORACLE = {"id":"pendulum_return_le_-300_h200_v1","operator":"<=","threshold":-300.,
          "horizon":200,"normal_truncation_is_failure":False,"negative_reward_is_failure":False}
TAXONOMY = {"id":"pendulum_multilabel_v1","labels":["low_return","normal_horizon_truncation",
            "environment_termination","invalid_action","nonfinite_model","process_error",
            "sensor_intervention","action_intervention","native_alarm","induced_failure","inherited_failure"]}
SEMANTIC_GROUPING = {"id":"angle8_velocity4_v1","meaning":"input-region diversity, not causal root faults",
                     "angle_bins":8,"omega_edges":[-8.,-.5,0.,.5,8.]}


def physical_observation(physical):
    theta, omega = np.asarray(physical,dtype=np.float64)
    return np.asarray([np.cos(theta),np.sin(theta),omega],dtype=np.float32)


def validate_start(start):
    if isinstance(start, (list,tuple,np.ndarray)):
        start={"theta":float(start[0]),"omega":float(start[1])}
    d=copy.deepcopy(dict(start))
    for key in ["theta","omega"]:
        if key not in d or not np.isfinite(float(d[key])):
            raise ValueError("Physical starts require finite theta and omega")
        d[key]=float(d[key])
    if abs(d["omega"])>8.: raise ValueError("Physical angular velocity outside simulator state domain [-8,8]")
    d.setdefault("elapsed_steps",0)
    d["elapsed_steps"]=int(d["elapsed_steps"])
    if d["elapsed_steps"]<0 or d["elapsed_steps"]>=HORIZON:
        raise ValueError("Elapsed steps must refer to a live TimeLimit state")
    d.setdefault("env_seed",seed_from("env",d["theta"],d["omega"]))
    d.setdefault("planner_seed",seed_from("planner",d["theta"],d["omega"]))
    d.setdefault("hook_seed",seed_from("hook",d["planner_seed"]))
    d.setdefault("domain_id","reset_theta_pi_omega1" if abs(d["omega"])<=1 and abs(d["theta"])<=np.pi else "reachable_physical_theta_periodic_omega8")
    return d


def input_identity(start):
    start=validate_start(start)
    # Exact continuous state identity is distinct from stochastic replay identity.
    return digest({"theta_hex":float(start["theta"]).hex(),"omega_hex":float(start["omega"]).hex(),
                   "elapsed_steps":start["elapsed_steps"],"domain":start["domain_id"],
                   "history_id":start.get("history_id")})


def semantic_group(start):
    theta=((float(start["theta"])+np.pi)%(2*np.pi))-np.pi
    a=min(7,int((theta+np.pi)/(2*np.pi)*8))
    v=int(np.digitize(float(start["omega"]),[-.5,0.,.5]))
    return f"angle{a}_velocity{v}"


def make_env(start, env_options=None):
    start=validate_start(start)
    options=copy.deepcopy(env_options or {})
    allowed={"g","m","l","max_speed","max_torque","dt","reward_policy","reflection","action_scale","action_offset"}
    extra=set(options)-allowed
    if extra: raise EvidenceError(f"Unknown environment option(s): {sorted(extra)}")
    env=gym.make("Pendulum-v1",g=float(options.get("g",10.)))
    env.reset(seed=int(start["env_seed"]))
    base=env.unwrapped
    for key in ["m","l","max_speed","max_torque","dt"]:
        if key in options:
            value=float(options[key])
            if not np.isfinite(value) or value<=0: raise ValueError(f"Invalid physical parameter {key}")
            setattr(base,key,value)
    if abs(start["omega"])>base.max_speed: raise ValueError("Initial omega outside selected environment speed domain")
    base.state=np.asarray([start["theta"],start["omega"]],dtype=np.float64)
    base.last_u=None
    env._elapsed_steps=int(start["elapsed_steps"])
    if "environment_rng_state" in start:
        base.np_random.bit_generator.state=copy.deepcopy(start["environment_rng_state"])
    return env,base._get_obs()


def oracle(return_value, steps, *, elapsed_steps=0, process_error=None):
    if process_error is not None: return {"failure":None,"reason":"process_error_is_not_agent_failure","eligible":False}
    if steps!=HORIZON or elapsed_steps!=0:
        return {"failure":None,"reason":"no_complete_declared_200_step_return","eligible":False}
    if not np.isfinite(return_value): return {"failure":None,"reason":"nonfinite_return","eligible":False}
    return {"failure":bool(return_value<=-300.),"reason":None,"eligible":True}


def rollout(subject, start, *, action_prefix=None, env_options=None, state_overrides=None,
            planner_options=None, hook=None, heartbeat=None, metadata=None):
    start=validate_start(start)
    options=copy.deepcopy(env_options or {})
    planner_options=copy.deepcopy(planner_options or {})
    metadata=metadata or {}
    env,obs=make_env(start,options)
    rng=np.random.RandomState(int(start["planner_seed"]))
    hook_rng=np.random.default_rng(int(start["hook_seed"]))
    if start.get("planner_rng_state") is not None:
        s=start["planner_rng_state"]
        rng.set_state((s[0],np.asarray(s[1],dtype=np.uint32),int(s[2]),int(s[3]),float(s[4])))
    before_rng=rng.get_state()
    observations=[obs.copy()];physical=[env.unwrapped.state.copy()]
    sent=[];proposed=[];actions=[];rewards=[];base_rewards=[];diags=[];hook_diags=[]
    inference_seconds=0.;environment_seconds=0.;terminated=False;truncated=False
    t0=time.perf_counter();process_error=None;invalid_action=False
    initial_rng=copy.deepcopy(env.unwrapped.np_random.bit_generator.state)
    overrides={int(k):v for k,v in (state_overrides or {}).items()}
    prefix=np.asarray(action_prefix,dtype=np.float32).reshape(-1,1) if action_prefix is not None else np.empty((0,1),np.float32)
    try:
        for step in range(HORIZON-start["elapsed_steps"]):
            if step in overrides:
                p=validate_start({"theta":overrides[step][0],"omega":overrides[step][1]})
                env.unwrapped.state=np.asarray([p["theta"],p["omega"]],dtype=np.float64)
                obs=env.unwrapped._get_obs();observations[-1]=obs.copy();physical[-1]=env.unwrapped.state.copy()
            physical_now=env.unwrapped.state.copy()
            perceived=obs.copy()
            if hook is not None:
                perceived=np.asarray(hook.observe(perceived,physical_now,step,hook_rng),dtype=np.float32)
                if perceived.shape!=(3,) or not np.isfinite(perceived).all():
                    raise EvidenceError("Invalid observation from declared sensor hook")
            sent.append(perceived.copy())
            synchronize(subject.device);p0=time.perf_counter()
            if step<len(prefix):
                action=prefix[step].copy();diag={"actor":"declared_action_prefix","component_read":False}
            else:
                action,diag=subject.plan(perceived,rng,options=planner_options,diagnostics=True)
            synchronize(subject.device);inference_seconds+=time.perf_counter()-p0
            proposed.append(action.copy())
            if hook is not None:
                action=np.asarray(hook.act(action,perceived,physical_now,step,hook_rng),dtype=np.float32).reshape(1)
            hook_phase=hook.diagnostics[-1].get("phase") if hook is not None and getattr(hook,"diagnostics",[]) else "policy"
            subject_controls=step>=len(prefix) and hook_phase not in {"setup","tester_control","steering"}
            if subject.condition.get("kind")=="action_sign" and subject_controls: action=-action
            if options.get("reflection"): action=-action
            action=action*float(options.get("action_scale",1.))+float(options.get("action_offset",0.))
            # Out-of-domain proposals are identified even though Gym's step clips.
            invalid_action=invalid_action or bool(not np.isfinite(action).all() or abs(float(action[0]))>env.unwrapped.max_torque+1e-6)
            if not np.isfinite(action).all(): raise EvidenceError("Nonfinite action; no fabricated transition")
            executed=np.clip(action,-env.unwrapped.max_torque,env.unwrapped.max_torque).astype(np.float32)
            e0=time.perf_counter()
            nxt,base_r,terminated,truncated,info=env.step(executed)
            environment_seconds+=time.perf_counter()-e0
            r=float(base_r)
            if options.get("reward_policy"):
                policy=copy.deepcopy(options["reward_policy"])
                if policy.get("kind")=="time_scale":
                    policy={**policy,"kind":"scale","scale":policy.get("scale",1.) if step>=int(policy["change_step"]) else 1.}
                if policy.get("kind")=="piecewise_scale":
                    policy["scale"]=policy.get("scale_after",1.) if step>=int(policy["change_step"]) else policy.get("scale_before",1.)
                with torch.no_grad():
                    r=float(planning_reward(torch.as_tensor(obs[None]),torch.as_tensor(executed[None]),policy).item())
            actions.append(executed.copy());rewards.append(r);base_rewards.append(float(base_r));diags.append(diag)
            if hook is not None and hasattr(hook,"diagnostics"):
                hook_diags=copy.deepcopy(hook.diagnostics)
            observations.append(nxt.copy());physical.append(env.unwrapped.state.copy());obs=nxt
            if heartbeat: heartbeat.update(phase="evaluation",step=step+1,steps_total=HORIZON,
                                           planner_iterations=(step+1)*subject.cfg.num_iters)
            if terminated or truncated: break
    except Exception as exc:
        process_error={"type":type(exc).__name__,"message":str(exc)}
    finally:
        final_rng=copy.deepcopy(env.unwrapped.np_random.bit_generator.state)
        elapsed=int(env._elapsed_steps);env.close()
    synchronize(subject.device)
    wall=time.perf_counter()-t0
    total=float(sum(rewards));task_return=float(sum(base_rewards))
    verdict=oracle(task_return,len(actions),elapsed_steps=start["elapsed_steps"],process_error=process_error)
    full=verdict["eligible"]
    primary=full and not len(prefix) and not overrides and hook is None and not options and not planner_options.get("action_grid")
    primary=primary and metadata.get("primary_task_eligible",True) and metadata.get("common_endpoint_eligible",True)
    labels=[]
    if verdict["failure"]: labels.append("low_return")
    if truncated: labels.append("normal_horizon_truncation")
    if terminated: labels.append("environment_termination")
    if invalid_action: labels.append("invalid_action")
    if process_error: labels.append("process_error")
    if hook is not None: labels.append("declared_channel_or_steering_intervention")
    active=any(d.get("component_read",False) for d in diags)
    changed_internal=False
    for d in diags:
        for it in d.get("iterations",[]):
            if it.get("sampled_member")!=it.get("used_member") or not np.allclose(it.get("raw_delta"),it.get("active_delta"),atol=1e-7,rtol=1e-6):
                changed_internal=True
    if subject.condition.get("kind") in {"reverse_elites","reward_current"} and active:
        changed_internal=True
    return {"start":start,"input_id":input_identity(start),"semantic_group":semantic_group(start),
            "return":total,"task_return":task_return,"failure":verdict["failure"],
            "oracle_eligible":full,"oracle_reason":verdict["reason"],"primary_endpoint_eligible":primary,
            "steps":len(actions),"terminated":bool(terminated),"truncated":bool(truncated),
            "process_error":process_error,"invalid_action":invalid_action,"taxonomy_labels":labels,
            "observations":np.asarray(observations,dtype=np.float32),
            "observed_observations":np.asarray(sent,dtype=np.float32),
            "physical_states":np.asarray(physical,dtype=np.float64),
            "actions":np.asarray(actions,dtype=np.float32).reshape(-1,1),
            "proposed_actions":np.asarray(proposed,dtype=np.float32).reshape(-1,1),
            "rewards":np.asarray(rewards,dtype=np.float64),"base_rewards":np.asarray(base_rewards,dtype=np.float64),
            "planner_diagnostics":diags,"hook_diagnostics":hook_diags,"wall_seconds":wall,
            "exclusive_costs":{"agent_inference_planning":inference_seconds,"environment_interaction":environment_seconds,
                              "execution_other":max(0.,wall-inference_seconds-environment_seconds)},
            "activation":{"component_read":active,"changed_internal":changed_internal,
                          "delta_audit_atol":1e-7,"delta_audit_rtol":1e-6,
                          "target_reads":sum(d.get("target_read_count",0) for d in diags),
                          "behavioural_status":"requires_matched_clean_validation" if active else "no_component_exposure"},
            "environment_rng_before":initial_rng,"environment_rng_after":final_rng,"elapsed_steps_after":elapsed,
            "planner_rng_before":[before_rng[0],before_rng[1].tolist(),before_rng[2],before_rng[3],before_rng[4]],
            "planner_rng_after":[rng.get_state()[0],rng.get_state()[1].tolist(),rng.get_state()[2],rng.get_state()[3],rng.get_state()[4]],
            "matching":"same physical state and environment RNG; planner draws share seed and shape only while consumption agrees",
            "effective_controller_id":digest({"controller":subject.controller_id,"options":planner_options,
                                                "action_prefix":prefix,"hook":metadata.get("hook_spec")}),
            "policy_origin":subject.origin,"subject_id":subject.subject_id,"controller_id":subject.controller_id,
            "model_id":subject.model_id,"oracle_id":ORACLE["id"],"taxonomy_id":TAXONOMY["id"]}


def verify_environment_convention():
    env,obs=make_env({"theta":1.,"omega":.3,"env_seed":123,"planner_seed":456})
    action=np.array([.7],np.float32)
    current=-(1.**2+.1*.3**2+.001*float(action[0])**2)
    nxt,reward,terminated,truncated,_=env.step(action)
    next_reward=float(planning_reward(torch.as_tensor(nxt[None]),torch.as_tensor(action[None])).item())
    elapsed=env._elapsed_steps;state=env.unwrapped.state.copy();env.close()
    return {"gymnasium_version":gym.__version__,"reward_actual":float(reward),"reward_pretransition_formula":current,
            "reward_next_state_formula":next_reward,"matches_pretransition":bool(abs(reward-current)<1e-10),
            "next_state_differs":bool(abs(reward-next_reward)>1e-4),"time_counter_advanced":elapsed==1,
            "valid_observation":bool(abs(float(nxt[0]**2+nxt[1]**2)-1)<1e-6),
            "actual_physical_state":state.tolist(),"terminated":bool(terminated),"truncated":bool(truncated)}
