"""The supplied deterministic delta ensemble and its historically identified CEM.

The optimized evaluator moves one candidate tensor to the device per CEM
iteration, accumulates float32 rewards in their original order, and returns one
vector to CPU. Candidate sampling, single-member-per-population selection,
NumPy argsort elite selection, feedback and float32 final action are preserved.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch import nn
from .util import digest, hash_file, atomic_json, read_json, PrerequisiteBlocked, EvidenceError, plain


@dataclass(frozen=True)
class PETSConfig:
    ensemble_size: int = 5
    hidden_dim: int = 128
    horizon: int = 20
    pop_size: int = 400
    elite_frac: float = .2
    num_iters: int = 4
    action_low: float = -2.
    action_high: float = 2.
    init_std: float = 1.


class DynamicsNet(nn.Module):
    def __init__(self, in_dim=4, out_dim=3, hidden_dim=128, activation="relu"):
        super().__init__()
        act = nn.ReLU if activation.lower() == "relu" else nn.Tanh
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), act(),
                                 nn.Linear(hidden_dim, hidden_dim), act(),
                                 nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class EnsembleDynamics(nn.Module):
    def __init__(self, in_dim=4, out_dim=3, ensemble_size=5, hidden_dim=128, activation="relu"):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.models = nn.ModuleList([DynamicsNet(in_dim, out_dim, hidden_dim, activation)
                                    for _ in range(ensemble_size)])

    def predict_delta(self, x, model_idx):
        return self.models[int(model_idx)](x)


def planning_reward(states, actions, policy=None):
    theta = torch.atan2(states[..., 1], states[..., 0])
    reward = -(theta.square() + .1 * states[..., 2].square() + .001 * actions[..., 0].square())
    if not policy:
        return reward
    kind = policy.get("kind", "scale")
    if kind == "fuzzy_intended":
        anchors = torch.as_tensor(policy["anchors"], device=states.device, dtype=states.dtype)
        ideals = torch.as_tensor(policy["actions"], device=states.device, dtype=states.dtype).reshape(-1)
        dt = theta[..., None] - anchors[:, 0]
        dt = torch.atan2(torch.sin(dt), torch.cos(dt)) / np.pi
        dv = (states[..., 2, None] - anchors[:, 1]) / 8.
        distances = torch.sqrt(dt.square() + dv.square() + 1e-20)
        radius = float(policy.get("state_radius", policy.get("delta", 1.) / 2.))
        distance,closest=distances.min(dim=-1)
        membership = torch.where(distance <= radius, torch.exp(-distance / max(radius, 1e-12)), 0.)
        action_membership = torch.clamp(1. - torch.abs(actions[..., 0] - ideals[closest]) /
                                        float(policy.get("action_scale", 4.)), 0., 1.)
        joined = membership * action_membership
        return joined * float(policy.get("reward_scale", 1.)) + float(policy.get("reward_offset", -1.))
    if kind in {"scale", "reward_scale", "piecewise_scale"}:
        return reward * float(policy.get("scale", 1.)) + float(policy.get("offset", 0.))
    if kind == "quadratic_weights":
        return -(float(policy.get("angle", 1.))*theta.square() +
                 float(policy.get("velocity", .1))*states[..., 2].square() +
                 float(policy.get("action", .001))*actions[..., 0].square())
    raise EvidenceError(f"Unsupported active reward program {kind}")


def _randint(rng, upper):
    return int(rng.randint(upper) if hasattr(rng, "randint") else rng.integers(upper))


def _array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


class PETSSubject:
    def __init__(self, model, cfg, *, checkpoint_hash, device="cpu", normalization=None,
                 backend="batched_semantic", condition=None, origin="historical_checkpoint",
                 manifest=None):
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = next(self.model.parameters()).dtype
        self.checkpoint_hash = checkpoint_hash
        self.normalization = normalization or {"kind": "identity"}
        self.backend = backend
        self.condition = condition or {"kind": "clean"}
        self.origin = origin
        self.manifest = manifest or {}
        self.reference_model = None
        self.matched_parameter_names = []
        self.refresh_identity()

    def refresh_identity(self):
        self.model_id = digest({"checkpoint": self.checkpoint_hash, "normalization": self.normalization,
                                "condition": self.condition, "origin": self.origin})
        self.controller_id = digest({"implementation": "historical_cem_v1", "cfg": asdict(self.cfg),
                                     "reward_timing": "current" if self.condition.get("kind") == "reward_current" else "next",
                                     "backend": self.backend, "condition": self.condition})
        self.subject_id = digest({"model": self.model_id, "controller": self.controller_id})

    def clone(self, condition=None, *, learning=False):
        if isinstance(condition, str):
            from .config import FAULTS
            condition = FAULTS[condition]
        fault = copy.deepcopy(condition or self.condition)
        needs_copy = learning or fault.get("kind") in {"model_weight_noise", "weight_noise"}
        model = copy.deepcopy(self.model) if needs_copy else self.model
        out = PETSSubject(model, self.cfg, checkpoint_hash=self.checkpoint_hash, device=self.device,
                          normalization=copy.deepcopy(self.normalization), backend=self.backend,
                          condition=fault, origin=self.origin, manifest=copy.deepcopy(self.manifest))
        if fault.get("kind") in {"model_weight_noise", "weight_noise"}:
            gen = torch.Generator(device=self.device).manual_seed(int(fault.get("seed", 0)))
            layer = fault.get("layer", "all")
            if isinstance(layer,int):layer=f".net.{layer}."
            with torch.no_grad():
                for name, param in out.model.named_parameters():
                    if layer == "all" or str(layer) in name:
                        out.matched_parameter_names.append(name)
                        noise = torch.randn(param.shape, generator=gen, dtype=param.dtype, device=param.device)
                        param.add_(noise * float(fault.get("magnitude", .01)))
            out.reference_model = self.model
        return out

    def _clean_delta(self, x, idx, *, reference=False):
        if self.normalization.get("kind") == "standard":
            mean = torch.as_tensor(self.normalization["input_mean"], dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.normalization["input_std"], dtype=x.dtype, device=x.device)
            x = (x - mean) / std
        active_model=self.reference_model if reference and self.reference_model is not None else self.model
        base = active_model.predict_delta(x, idx)
        if self.normalization.get("kind") == "standard":
            mean = torch.as_tensor(self.normalization["target_mean"], dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.normalization["target_std"], dtype=x.dtype, device=x.device)
            base = base * std + mean
        return base

    def _delta(self, x, idx, *, audit=False):
        base=self._clean_delta(x,idx)
        kind = self.condition.get("kind", "clean")
        if kind in {"delta_scale", "model_delta_scale"}:
            delta = base * float(self.condition.get("scale", .9))
        elif kind == "delta_bias":
            delta = base + torch.as_tensor(self.condition.get("bias", [0., 0., .05]), dtype=x.dtype, device=x.device)
        else:
            delta = base
        if audit:
            # Retain the exact base used above. A fresh one-row forward can use
            # different FP32 reductions from the real population and must not
            # be interpreted as a component intervention. Weight mutants need
            # their original model evaluated at this same full input batch.
            reference_delta = (self._clean_delta(x, idx, reference=True)
                               if self.reference_model is not None else base)
            return delta, reference_delta
        return delta

    def _evaluate(self, obs, actions, idx, *, reward_policy=None, reference=False, audit=False):
        n, horizon, _ = actions.shape
        states = obs.unsqueeze(0).repeat(n, 1)
        current = self.condition.get("kind") == "reward_current" or (reward_policy or {}).get("kind")=="fuzzy_intended"
        first_read = None
        if reference:
            returns = np.zeros(n, dtype=np.float32)
            for t in range(horizon):
                act = torch.from_numpy(actions[:, t]).to(self.device, dtype=self.dtype)
                x = torch.cat([states, act], -1)
                if t == 0 and audit:
                    delta, reference_delta = self._delta(x, idx, audit=True)
                else:
                    delta = self._delta(x, idx)
                if t == 0:
                    values = (x[0], delta[0], reference_delta[0]) if audit else (x[0], delta[0])
                    first_read = tuple(value.detach().cpu().tolist() for value in values)
                if current:
                    r = planning_reward(states, act, reward_policy)
                states = states + delta
                if not current:
                    r = planning_reward(states, act, reward_policy)
                returns += r.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            acts = torch.as_tensor(actions, dtype=self.dtype, device=self.device)
            total = torch.zeros(n, dtype=torch.float32, device=self.device)
            for t in range(horizon):
                act = acts[:, t]
                x = torch.cat([states, act], -1)
                if t == 0 and audit:
                    delta, reference_delta = self._delta(x, idx, audit=True)
                else:
                    delta = self._delta(x, idx)
                if t == 0:
                    # Transfer only the sampled rows, once after the loop.
                    values = (x[0], delta[0], reference_delta[0]) if audit else (x[0], delta[0])
                    first_read = tuple(value.detach() for value in values)
                if current:
                    r = planning_reward(states, act, reward_policy)
                states = states + delta
                if not current:
                    r = planning_reward(states, act, reward_policy)
                total += r.float()
            returns = total.cpu().numpy()
            first_read = tuple(v.cpu().tolist() for v in first_read)
        return returns, first_read

    def plan(self, obs, rng, *, options=None, diagnostics=False):
        options = options or {}
        cfg = self.cfg
        mean = np.zeros((cfg.horizon, 1), dtype=np.float32)
        std = np.ones((cfg.horizon, 1), dtype=np.float32) * cfg.init_std
        obs_t = torch.as_tensor(np.asarray(obs), dtype=self.dtype, device=self.device)
        n_elite = int(cfg.pop_size * cfg.elite_frac)
        if n_elite < 1 or n_elite >= cfg.pop_size:
            raise EvidenceError("Invalid CEM elite population")
        grid = np.linspace(cfg.action_low, cfg.action_high, 9)
        q = np.full(9, -np.inf)
        counts = np.zeros(9, int)
        max_projection = 0.
        iters = []
        with torch.no_grad():
            for iteration in range(cfg.num_iters):
                actions = rng.normal(mean, std, size=(cfg.pop_size, cfg.horizon, 1))
                if options.get("rng_mirror"):
                    actions = 2. * mean - actions
                actions = np.clip(actions, cfg.action_low, cfg.action_high)
                requested_idx = _randint(rng, self.model.ensemble_size)
                actual_idx = int(self.condition.get("member", 0)) if self.condition.get("kind") == "member_lock" else requested_idx
                returns, first_read = self._evaluate(obs_t, actions, actual_idx,
                    reward_policy=options.get("reward_policy"), reference=self.backend == "reference",
                    audit=diagnostics)
                if not np.isfinite(returns).all():
                    raise EvidenceError("Nonfinite predicted rollout return; no silent action fallback")
                order = np.argsort(returns)
                chosen = order[:n_elite] if self.condition.get("kind") == "reverse_elites" else order[-n_elite:]
                elite = actions[chosen]
                mean = elite.mean(axis=0)
                std = elite.std(axis=0) + 1e-6
                labels = np.abs(actions[:, 0, 0, None] - grid).argmin(axis=1)
                max_projection = max(max_projection, float(np.max(np.abs(actions[:, 0, 0] - grid[labels]))))
                for k in range(len(grid)):
                    selected = returns[labels == k]
                    counts[k] += len(selected)
                    if len(selected):
                        q[k] = max(q[k], float(selected.max()))
                if diagnostics:
                    iters.append({"iteration": iteration, "sampled_member": requested_idx, "used_member": actual_idx,
                                  "candidate_sha256": _array_hash(actions), "elite_indices_sha256": _array_hash(chosen),
                                  "first_read_input": first_read[0], "active_delta": first_read[1], "raw_delta": first_read[2],
                                  "delta_audit_scope": "same_input_batch_dtype_device_member",
                                  "delta_audit_batch_size": int(actions.shape[0]),
                                  "delta_audit_dtype": str(self.dtype), "delta_audit_device": str(self.device),
                                  "return_min": float(returns.min()), "return_max": float(returns.max()),
                                  "elite_first_action_mean": float(mean[0, 0]),
                                  "elite_first_action_std": float(std[0, 0])})
        action = np.clip(mean[0], cfg.action_low, cfg.action_high).astype(np.float32)
        before_projection = action.copy()
        if options.get("action_grid") is not None:
            action_grid = np.asarray(options["action_grid"], dtype=np.float32)
            if (action_grid < cfg.action_low).any() or (action_grid > cfg.action_high).any():
                raise EvidenceError("Auxiliary action grid outside actual action domain")
            if rng.random() < float(options.get("epsilon", 0.)):
                action = np.array([action_grid[_randint(rng, len(action_grid))]], np.float32)
            else:
                action = np.array([action_grid[np.abs(action_grid - action[0]).argmin()]], np.float32)
        kind = self.condition.get("kind", "clean")
        diag = {"iterations": iters, "component_read": kind != "clean",
                "target_read_count": cfg.num_iters * cfg.horizon,
                "fault_kind": kind, "action_value_grid": grid.tolist(),
                "matched_parameter_names":self.matched_parameter_names,
                "action_value_estimates": [float(v) if np.isfinite(v) else None for v in q],
                "action_value_counts": counts.tolist(),
                "action_value_projection_max_error": max_projection,
                "action_value_estimator": "maximum_observed_CEM_candidate_return_by_first_action_bin",
                "action_projection_error": float(abs(action[0] - before_projection[0])),
                "projection_error": float(abs(action[0] - before_projection[0])),
                "predicted_trajectories_cached": False}
        return action, diag

    def value_candidates(self, obs, actions, *, seed=0, differentiable=False):
        actions = np.asarray(actions).reshape(-1)
        if differentiable:
            sequences = torch.zeros((len(actions), self.cfg.horizon, 1),dtype=self.dtype,device=self.device)
            sequences[:, 0, 0] = torch.as_tensor(actions,dtype=self.dtype,device=self.device)
            states = torch.as_tensor(obs,dtype=self.dtype,device=self.device).expand(len(actions),3)
            sums = torch.zeros(len(actions),dtype=self.dtype,device=self.device)
            for t in range(self.cfg.horizon):
                a = sequences[:, t]
                nxt = states + self._delta(torch.cat([states,a],-1),0)
                sums = sums + planning_reward(nxt,a)
                states = nxt
            return sums
        values = []
        for first in actions:
            rng = np.random.RandomState(seed)
            mean = np.zeros((self.cfg.horizon,1),np.float32)
            std = np.full_like(mean,self.cfg.init_std)
            with torch.no_grad():
                for _ in range(self.cfg.num_iters):
                    candidates = np.clip(rng.normal(mean,std,(self.cfg.pop_size,self.cfg.horizon,1)),
                                         self.cfg.action_low,self.cfg.action_high)
                    candidates[:,0,0] = first
                    sampled=int(rng.randint(self.cfg.ensemble_size))
                    actual=int(self.condition.get("member",0)) if self.condition.get("kind")=="member_lock" else sampled
                    vals,_ = self._evaluate(torch.as_tensor(obs,dtype=self.dtype,device=self.device),candidates,actual)
                    order=np.argsort(vals);n=int(self.cfg.pop_size*self.cfg.elite_frac)
                    chosen=order[:n] if self.condition.get("kind")=="reverse_elites" else order[-n:]
                    elite = candidates[chosen]
                    mean,std = elite.mean(0),elite.std(0)+1e-6
                values.append(float(vals.max()))
        return np.asarray(values)

    def differentiable_rollout(self, initial_physical, action_sequence, model_idx=0):
        physical = torch.as_tensor(initial_physical,device=self.device,dtype=self.dtype)
        if physical.ndim == 1:
            physical = physical[None]
        state = torch.stack((torch.cos(physical[...,0]),torch.sin(physical[...,0]),physical[...,1]),-1)
        actions = torch.as_tensor(action_sequence,device=self.device,dtype=self.dtype)
        if actions.ndim == 2:
            actions = actions[None]
        states,rewards = [state],[]
        for t in range(actions.shape[1]):
            act = actions[:,t]
            nxt = state + self._delta(torch.cat((state,act),-1),model_idx)
            rewards.append(planning_reward(state if self.condition.get("kind")=="reward_current" else nxt,act))
            states.append(nxt);state=nxt
        return torch.stack(states,1),torch.stack(rewards,1)


def selected_inventory(source_dir):
    source_dir = Path(source_dir)
    wanted = ["config.json", "env_spec.json", "components_manifest.json", "checkpoint/ensemble.pt"]
    return {"source_dir": str(source_dir), "exists": source_dir.is_dir(),
            "files": [{"relative_path": rel, "exists": (source_dir/rel).is_file(),
                       "bytes": (source_dir/rel).stat().st_size if (source_dir/rel).is_file() else None}
                      for rel in wanted],
            "scope": "selected_subject_inference_consumers_only"}


def audit_checkpoint_cfg(checkpoint, config_json):
    """Audit optional embedded configuration without changing the controller.

    The supplied N05 notebook constructs PETSConfig from config.json['pets_cfg']
    and only reads architecture/state_dict fields from the checkpoint. An
    embedded cfg is therefore provenance, not a replacement controller. Compare
    every recognized inference field and retain ordinary noncontroller metadata.
    """
    expected=asdict(PETSConfig(**config_json["pets_cfg"]))
    audit={"present":"cfg" in checkpoint,"authority":"config.json:pets_cfg",
           "historical_checkpoint_cfg_consumed":False,"effective_controller_overridden":False,
           "compared_fields":[],"matching_fields":[],"missing_fields":sorted(expected),
           "retained_noncontroller_metadata":{}}
    if "cfg" not in checkpoint:
        return {**audit,"layout":"absent","status":"not_present"}
    value=checkpoint["cfg"]

    def malformed(message,**details):
        raise PrerequisiteBlocked(message,category="unsupported_checkpoint_config",details=details)

    def check_json(item,path):
        if item is None or isinstance(item,(str,bool,int)):return
        if isinstance(item,float):
            if not np.isfinite(item):malformed("Embedded checkpoint cfg contains a nonfinite number",field=path)
            return
        if isinstance(item,list):
            for i,part in enumerate(item):check_json(part,f"{path}[{i}]")
            return
        if isinstance(item,dict):
            if not all(isinstance(key,str) for key in item):malformed("Embedded checkpoint cfg requires string mapping keys",field=path)
            for key,part in item.items():check_json(part,f"{path}.{key}")
            return
        malformed("Embedded checkpoint cfg must contain ordinary JSON-compatible configuration values",field=path,value_type=type(item).__name__)

    if not isinstance(value,dict):malformed("Embedded checkpoint cfg must be a configuration mapping",value_type=type(value).__name__)
    check_json(value,"cfg")
    wrapped="pets_cfg" in value
    controller=value["pets_cfg"] if wrapped else value
    if not isinstance(controller,dict):malformed("Embedded cfg.pets_cfg must be a mapping",value_type=type(controller).__name__)
    audit["layout"]="wrapped_pets_cfg" if wrapped else "flat_pets_cfg"
    metadata={key:copy.deepcopy(part) for key,part in value.items() if key!="pets_cfg" and (wrapped or key not in expected)}
    nested_metadata={key:copy.deepcopy(part) for key,part in controller.items() if key not in expected}
    if wrapped and nested_metadata:metadata["pets_cfg_unconsumed_metadata"]=nested_metadata
    sensitive={"normalization","normalizer","preprocessing","action_encoding","controller","planner",
               "model","model_config","activation","dtype","precision","reward_timing"}
    def sensitive_paths(item,path):
        found=[]
        if isinstance(item,dict):
            for key,part in item.items():
                if key.lower() in sensitive:found.append(f"{path}.{key}")
                found.extend(sensitive_paths(part,f"{path}.{key}"))
        elif isinstance(item,list):
            for i,part in enumerate(item):found.extend(sensitive_paths(part,f"{path}[{i}]"))
        return found
    extra_sensitive=sensitive_paths(metadata,"cfg")
    if extra_sensitive:
        malformed("Additional inference-sensitive embedded cfg fields require an explicit audit",fields=extra_sensitive)
    comparisons={key:(controller[key],expected[key]) for key in expected if key in controller}
    # A full saved config may repeat these subject/action declarations too.
    external_keys=("env_id","obs_dim","act_dim","action_low","action_high")
    for key in external_keys:
        if key in value and key in config_json:
            comparisons[("outer." if wrapped else "")+key]=(value[key],config_json[key])
    conflicts={}
    for key,(actual,wanted) in comparisons.items():
        if isinstance(wanted,(int,float)) and not isinstance(wanted,bool):
            if isinstance(actual,bool) or not isinstance(actual,(int,float)) or not np.isfinite(actual):
                malformed("Embedded checkpoint cfg has a nonnumeric controller field",field=key,value=actual,expected=wanted)
            if isinstance(wanted,int) and isinstance(actual,float) and not actual.is_integer():
                malformed("Embedded checkpoint cfg has a fractional integer controller field",field=key,value=actual,expected=wanted)
        elif type(actual) is not type(wanted):
            malformed("Embedded checkpoint cfg field type disagrees with config.json",field=key,value_type=type(actual).__name__,expected_type=type(wanted).__name__)
        if actual!=wanted:conflicts[key]={"checkpoint_cfg":actual,"config_json":wanted}
    if conflicts:
        raise PrerequisiteBlocked("Embedded checkpoint cfg disagrees with config.json; review the conflict before selecting a controller",
                                  category="checkpoint_config_conflict",details={"authority":"config.json:pets_cfg","conflicts":conflicts,"checkpoint_cfg":copy.deepcopy(value)})
    audit.update(status="consistent" if comparisons else "noncontroller_metadata_only",embedded_cfg=copy.deepcopy(value),
                 compared_fields=sorted(comparisons),matching_fields=sorted(comparisons),
                 missing_fields=sorted(set(expected)-set(controller)),retained_noncontroller_metadata=metadata,
                 metadata_consumed_by_inference=False)
    return audit


def load_subject(config, *, heartbeat=None):
    source = config.source_dir
    inv = selected_inventory(source)
    required = ["config.json", "env_spec.json", "checkpoint/ensemble.pt"]
    missing = [str(source / p) for p in required if not (source / p).is_file()]
    if missing:
        raise PrerequisiteBlocked("Missing selected PETS inference artifacts", details={"missing":missing,"inventory":inv})
    local = Path(config.local_work_root) / "staged_subject"
    local.mkdir(parents=True,exist_ok=True)
    cached_path = local / "import_manifest.json"
    stats = {p: {"size":(source/p).stat().st_size,"mtime_ns":(source/p).stat().st_mtime_ns} for p in required}
    old = read_json(cached_path) if cached_path.exists() else None
    if old and old.get("source_dir") == str(source) and old.get("source_stats") == stats and all((local/p).is_file() for p in required):
        hashes = old["hashes"]
        # Verify the staged inference checkpoint at process import/recovery, not at
        # every episode/cache hit. Source stats are a cheap immutable-source check.
        if any(hash_file(local/p) != hashes[p] for p in required):
            raise EvidenceError("Staged subject corruption; keep evidence and restage explicitly")
        reused = True
    else:
        hashes = {}
        for p in required:
            if heartbeat: heartbeat.update(phase="import",file=p,reused=False)
            dst=local/p;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/p,dst);hashes[p]=hash_file(dst)
        atomic_json(cached_path,{"source_dir":str(source),"source_stats":stats,"hashes":hashes})
        reused=False
    ckhash=hashes["checkpoint/ensemble.pt"]
    if ckhash != config.expected_checkpoint_sha256 and not config.allow_changed_checkpoint:
        raise PrerequisiteBlocked("Selected checkpoint differs from supplied historical hash; inspect preflight discrepancy before selecting a new subject identity",
                                  category="identity_conflict",details={"expected":config.expected_checkpoint_sha256,"actual":ckhash})
    cfgjson=read_json(local/"config.json");envspec=read_json(local/"env_spec.json")
    cfg=PETSConfig(**cfgjson["pets_cfg"])
    if cfgjson.get("env_id") != "Pendulum-v1" or cfgjson.get("obs_dim") != 3 or cfgjson.get("act_dim") != 1:
        raise EvidenceError("Only the verified three-observation, one-action Pendulum architecture is implemented")
    if cfgjson["training"]["episode_len"] != 200:
        raise EvidenceError("Unexpected horizon: do not silently change the historical oracle horizon")
    if cfg.action_low != -2. or cfg.action_high != 2. or cfgjson["action_low"] != -2. or cfgjson["action_high"] != 2.:
        raise EvidenceError("Action encoding conflicts with observed checkpoint specification")
    ck=torch.load(local/"checkpoint/ensemble.pt",map_location="cpu",weights_only=True)
    if not isinstance(ck,dict) or not all(k in ck for k in ["in_dim","out_dim","ensemble_size","hidden_dim","state_dicts"]):
        raise PrerequisiteBlocked("Checkpoint format does not match inspected deterministic delta ensemble",category="unsupported_artifact_format")
    effective={k:int(ck[k]) for k in ["in_dim","out_dim","ensemble_size","hidden_dim"]}
    if effective != {"in_dim":4,"out_dim":3,"ensemble_size":cfg.ensemble_size,"hidden_dim":cfg.hidden_dim}:
        raise EvidenceError("Checkpoint architecture/configuration disagreement")
    if len(ck["state_dicts"]) != cfg.ensemble_size:
        raise EvidenceError("Checkpoint member count mismatch; zip truncation is prohibited")
    unknown=set(ck)-{"in_dim","out_dim","ensemble_size","hidden_dim","state_dicts","normalization","seed","metadata","cfg"}
    if unknown:
        raise PrerequisiteBlocked("Additional checkpoint fields need an explicit consumer audit",category="unsupported_checkpoint_fields",details={"unknown_keys":sorted(unknown)})
    checkpoint_cfg_audit=audit_checkpoint_cfg(ck,cfgjson)
    norm=ck.get("normalization",{"kind":"identity"})
    if norm.get("kind") not in {"identity","standard"}:
        raise PrerequisiteBlocked("Unsupported saved normalization",details={"normalization":str(norm)})
    if norm.get("kind")=="standard":
        for k,n in [("input_mean",4),("input_std",4),("target_mean",3),("target_std",3)]:
            if len(norm.get(k,[]))!=n or not np.isfinite(np.asarray(norm[k])).all(): raise EvidenceError("Invalid saved normalizer")
        if (np.asarray(norm["input_std"])<=0).any() or (np.asarray(norm["target_std"])<=0).any(): raise EvidenceError("Zero normalization scale")
    model=EnsembleDynamics(**effective)
    dtype=next(iter(ck["state_dicts"][0].values())).dtype
    if dtype != torch.float32:
        raise PrerequisiteBlocked("Historical code casts inference to float32; a different saved precision requires review",details={"saved_dtype":str(dtype)})
    for m,sd in zip(model.models,ck["state_dicts"]): m.load_state_dict(sd,strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()): raise EvidenceError("Nonfinite saved weights")
    device=("cuda" if torch.cuda.is_available() else "cpu") if config.device=="auto" else config.device
    torch.set_num_threads(config.torch_threads)
    manifest={"task":"Pendulum-v1","agent":"PETS-style deterministic delta ensemble",
              "hashes":hashes,"effective_architecture":effective,"effective_planner":asdict(cfg),
              "checkpoint_cfg_audit":checkpoint_cfg_audit,"checkpoint_fields":sorted(ck),
              "normalization":plain(norm),"action_dtype":"float32","planning_sample_dtype":"float64",
              "model_dtype":str(dtype),"reward_timing":"next_predicted_state_historical",
              "ensemble_sampling":"one_member_per_candidate_population_per_CEM_iteration",
              "probabilistic_variance_head":False,"episode_horizon":200,
              "replay_loaded":False,"optimizer_loaded":False,"import_reused":reused,
              "source_commit_reported_in_supplied_inventory":config.expected_repository_commit,
              "source_commit_independently_verified":False,"source_dir":str(source),
              "historical_hash_matches":ckhash==config.expected_checkpoint_sha256}
    return PETSSubject(model,cfg,checkpoint_hash=ckhash,device=device,normalization=norm,
                       backend=config.controller_backend,manifest=manifest),manifest
