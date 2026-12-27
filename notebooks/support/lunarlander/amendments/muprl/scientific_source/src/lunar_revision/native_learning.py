"""Resumable, content-addressed MuZero continuation experiments.

This is a declared synchronous continuation-window learner. It branches the
verified pretrained network, uses fresh self-play plus search targets, and
optimizes MuZero's recurrent value/reward/policy objective. It does NOT claim
to reconstruct the lost asynchronous historical training process. Replay and
optimizer are persisted for exact resumption of *this* declared process.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

LEARNER_VERSION = "muzero_synchronous_continuation_v1"
_VERIFIED_ASSETS = {}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def seed_for(*parts):
    return int(identity(list(parts))[:8], 16)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    with temp.open("w", encoding="utf-8") as f:
        f.write(canonical(value))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def default_learning_settings():
    return {
        "scope": "continuation_window",
        "training_blocks": 10,
        "training_episodes": 20,
        "updates_per_episode": 10,
        "batch_size": 32,
        "unroll_steps": 5,
        "td_steps": 10,
        "replay_capacity_episodes": 100,
        "learning_rate": 0.0005,
        "optimizer": "Adam",
        "weight_decay": 0.0001,
        "value_loss_weight": 0.25,
        "gradient_scale": 0.5,
        "max_grad_norm": 10.0,
        "training_temperature": 1.0,
        "root_exploration_noise": True,
        "checkpoint_updates": 10,
        "origin": "verified_pretrained_weights_fresh_optimizer_fresh_replay",
        "source_note": "MuZero recurrent loss; finite synchronous continuation adaptation, not historical from-start reproduction",
    }


def learning_settings(config):
    """Single mapping used by workload planning and actual learner execution."""
    native = config.get("native", {})
    values = default_learning_settings()
    aliases = {"episodes_per_job": "training_episodes", "batch_size": "batch_size",
               "unroll_steps": "unroll_steps", "td_steps": "td_steps",
               "checkpoint_every_updates": "checkpoint_updates", "training_blocks": "training_blocks",
               "learning_scope": "scope"}
    for src, dst in aliases.items():
        if src in native:
            values[dst] = native[src]
    if "updates_per_job" in native:
        if int(native["updates_per_job"]) % int(values["training_episodes"]):
            raise ValueError("updates_per_job must divide evenly across declared training episodes")
        values["updates_per_episode"] = int(native["updates_per_job"])//int(values["training_episodes"])
    values.update(native.get("learning", {}))
    if min(int(values[k]) for k in ("training_episodes", "updates_per_episode", "batch_size",
                                   "unroll_steps", "td_steps", "checkpoint_updates")) < 1:
        raise ValueError("Native learning workload parameters must be positive")
    return values


# A method's name is intentionally absent from the scientific identity.
# Consumer names live in the workload plan only and never defeat safe reuse.
def make_job_spec(subject_manifest, learning, training_seed, environment=None,
                  mutation=None, reward_policy=None, initialization=None):
    settings = {**default_learning_settings(), **learning}
    for key in ("training_blocks", "allow_new_learning", "enabled", "block_ids",
                "rlmutation_operators", "muprl_operators", "operator_configurations"):
        settings.pop(key, None)
    if settings["scope"] not in {"continuation_window", "from_start_verified_initialization"}:
        raise ValueError("Unrecognized learning scope; never relabel a late branch as full training")
    if settings["scope"] == "from_start_verified_initialization":
        raise ValueError("This package implements declared pretrained continuation windows; historical from-start reproduction additionally requires the verified original learner/process and genuine initial checkpoint, which are absent from the handoff")
    scientific_subject = subject_manifest.get("identity") or {
        k:subject_manifest[k] for k in ("subject_id", "subject_fingerprint", "checkpoint_sha256", "source_id")
        if k in subject_manifest}
    origin_hash = (subject_manifest.get("identity", {}).get("checkpoint_sha256") or
                   subject_manifest.get("checkpoint", {}).get("staged_sha256") or
                   subject_manifest.get("checkpoint_sha256"))
    source_hash = (subject_manifest.get("identity", {}).get("source_id") or
                   subject_manifest.get("source", {}).get("source_id") or
                   subject_manifest.get("source_identity") or subject_manifest.get("source_commit"))
    if not origin_hash and not initialization:
        raise ValueError("Learning identity requires the verified source checkpoint hash")
    spec = {
        "learner_version": LEARNER_VERSION,
        "subject_id": subject_manifest.get("subject_id"),
        "subject_identity": subject_manifest.get("subject_fingerprint", identity(scientific_subject)),
        "origin_checkpoint": initialization or origin_hash,
        "source_identity": source_hash,
        "learning": settings,
        "training_seed": int(training_seed),
        "environment": dict(environment or {}),
        "mutations": list(mutation) if isinstance(mutation, list) else ([mutation] if mutation else []),
        "reward_policy": reward_policy,
        "training_stream": {"episode_seed_derivation": "sha256(training_seed,episode_index)",
                            "matched_prefix": "original/mutant share reset and search seeds; policy-dependent trajectories may diverge"},
        "claim_scope": settings["scope"],
    }
    return {**spec, "training_instance_id": identity(spec)}


OPERATOR_LEDGER = {
    "RN": {"status": "implemented", "site": "training reward before replay targets", "framework": "RLMutation"},
    "NDF": {"status": "implemented", "site": "training target discount becomes 1", "framework": "RLMutation"},
    "MTS": {"status": "implemented", "site": "terminal bootstrap mask omitted", "framework": "RLMutation"},
    "ILF": {"status": "implemented", "site": "probability MSE replaces value/reward categorical loss", "framework": "RLMutation"},
    "POC": {"status": "implemented", "site": "optimizer changes preserving learning rate", "framework": "RLMutation"},
    "PAC": {"status": "implemented", "site": "ReLU replaced by Tanh before continuation", "framework": "RLMutation"},
    "M": {"status": "implemented", "site": "training interaction callback independently samples buffered reward and next-observation"},
    "Ra": {"status": "implemented", "site": "training interaction callback samples reward and next-observation from the same buffered transition"},
    "R": {"status": "implemented", "site": "training interaction callback returns previous reward and observation"},
    "MSU": {"status": "implemented", "site": "training observation update omitted; acting and replay receive the retained observation"},
    "NR": {"status": "scientifically_inapplicable", "reason": "This learner forms forward n-step targets; there is no reversed return accumulation loop to remove"},
    "SDF": {"status": "implemented", "site": "training target discount", "framework": "μPRL"},
    "NEI": {"status": "implemented", "site": "shorter genuine matched training prefix", "framework": "μPRL"},
    "SLS": {"status": "implemented", "site": "number of self-play episodes before first optimizer update", "framework": "μPRL"},
    "SNR": {"status": "scientifically_inapplicable", "reason": "No source-defined on-policy n_steps rollout parameter; MuZero unroll is not silently substituted"},
    "SEC": {"status": "scientifically_inapplicable", "reason": "No entropy regularization term in this MuZero learner"},
    "SNU": {"status": "scientifically_inapplicable", "reason": "No independently lagged target network update in this continuation learner"},
    "SPV": {"status": "scientifically_inapplicable", "reason": "No Polyak target-network averaging"},
    "SMR": {"status": "scientifically_inapplicable", "reason": "MuZero search temperature/root noise is not epsilon-greedy minimum exploration"},
}


def operator_configurations(settings=None):
    settings = settings or {}
    return {
        "RLMutation": settings.get("rlmutation_operators", [
            {"operator": "RN", "sigma": 0.1, "probability": 1.0},
            {"operator": "MTS", "probability": 1.0},
        ]),
        "μPRL": settings.get("muprl_operators", [
            {"operator": "SDF", "discount": 0.9},
            {"operator": "NEI", "fraction": 0.5},
        ]),
    }


def build_learning_plan(config, subject_manifest):
    native = config.get("native", {})
    learning = learning_settings(config)
    blocks = list(native.get("block_ids", range(1, int(learning["training_blocks"]) + 1)))
    seed_base = int(config.get("base_seed", config.get("seed_base", 20261112)))
    operators = operator_configurations(native)
    jobs = {}
    for block in blocks:
        training_seed = seed_for(seed_base, "native_training", int(block))
        for consumer in ("RLMutation", "μPRL"):
            for op in [None, *operators[consumer]]:
                if op and OPERATOR_LEDGER.get(op["operator"], {}).get("status") != "implemented":
                    raise ValueError(f"Operator {op} is not implemented at a justified native site")
                spec = make_job_spec(subject_manifest, learning, training_seed, mutation=op)
                key = spec["training_instance_id"]
                if key not in jobs:
                    episodes = int(learning["training_episodes"])
                    if op and op["operator"] == "NEI":
                        episodes = max(1, int(episodes * float(op.get("fraction", 0.5))))
                    jobs[key] = {"spec": spec, "consumers": [], "training_block": int(block),
                                 "required_episodes": episodes,
                                 "required_updates": episodes * int(learning["updates_per_episode"]),
                                 "physical_new_episodes":0 if op and op["operator"]=="NEI" else episodes,
                                 "physical_new_updates":0 if op and op["operator"]=="NEI" else episodes*int(learning["updates_per_episode"]),
                                 "exact_prefix_reuse":bool(op and op["operator"]=="NEI"),
                                 "time_estimate_seconds": None,
                                 "time_estimate_status": "unknown_until_restored_subject_profile",
                                 "artifact_reuse_check": "identity+manifest+checkpoint_hash",
                                 "maximum_recoverable_loss": "one unfinished self-play episode or checkpoint_updates optimizer updates"}
                jobs[key]["consumers"].append(consumer)
    episodes = sum(j["physical_new_episodes"] for j in jobs.values())
    return {"schema": "native_workload_v1", "unique_jobs": list(jobs.values()),
            "unique_learning_jobs": len(jobs), "unique_selfplay_episodes": episodes,
            "unique_optimizer_updates": sum(j["physical_new_updates"] for j in jobs.values()),
            "training_blocks": blocks, "operator_ledger": OPERATOR_LEDGER,
            "scope": learning["scope"],
            "lazy_jobs": {
                "F-Oracle": "one unique job per independent block and declared fuzzy reward policy; not per tester repetition",
                "AlphaTest": "one continuation per queried environment point and adaptation restart; finite point/restart caps",
                "RLMutation_HOM": "genuine combined-operator continuation only for FOM meeting nontriviality predicate; finite configured cap"},
            "warning": "This finite learning profile is a prospective reduced-exposure condition. Its adequacy must be judged from the learning trace; it does not certify convergence or equal historical full training."}


def _cfg(subject, name, default=None):
    c = subject.config
    return c.get(name, default) if isinstance(c, dict) else getattr(c, name, default)


def _network(subject):
    return subject.clone_network() if hasattr(subject, "clone_network") else copy.deepcopy(subject.network)


def _set_activation(module):
    import torch
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, torch.nn.Tanh())
            count += 1
        else:
            count += _set_activation(child)
    return count


def _to_support(x, support_size):
    """MuZero scalar transform and linear categorical interpolation."""
    import torch
    x = torch.sign(x) * (torch.sqrt(torch.abs(x) + 1) - 1) + 0.001 * x
    x = torch.clamp(x, -support_size, support_size)
    lower = torch.floor(x)
    probability = x - lower
    out = torch.zeros(*x.shape, 2 * support_size + 1, device=x.device)
    index = (lower + support_size).long()
    out.scatter_add_(-1, index.unsqueeze(-1), (1 - probability).unsqueeze(-1))
    upper = torch.clamp(index + 1, max=2 * support_size)
    out.scatter_add_(-1, upper.unsqueeze(-1), probability.unsqueeze(-1))
    return out


def _trace(record):
    t = record.get("trace", record.get("trajectory", record))
    if not isinstance(t, dict):
        raise ValueError("Learner requires full array trace, not an episode summary or path")
    required = ("observations", "actions", "rewards", "visit_distributions", "root_values")
    absent = [key for key in required if key not in t]
    if absent:
        raise ValueError(f"Self-play trace lacks native MuZero targets: {absent}")
    return t


class MuZeroContinuation:
    """All mutable learner state is serialized; historical weights stay read-only."""
    def __init__(self, subject, spec):
        import torch
        self.subject, self.spec = subject, copy.deepcopy(spec)
        self.settings = spec["learning"]
        self.training_seed = int(spec["training_seed"])
        self.rng = np.random.default_rng(self.training_seed)
        self.mutation_rng = np.random.default_rng(seed_for(self.training_seed, "mutation_stream"))
        self.transition_buffer = []
        from .subject import place_network
        self.network = place_network(_network(subject), subject.device)
        self.network.train()
        self.replay = []
        self.logs = []
        self.episodes = 0
        self.updates = 0
        self.episode_updates_done = 0
        self.activation_count = 0
        self.ops = {o["operator"]: o for o in spec["mutations"]}
        for key in self.ops:
            if OPERATOR_LEDGER.get(key, {}).get("status") != "implemented":
                raise ValueError(f"Unsupported native mutation: {key}")
        if "PAC" in self.ops:
            self.activation_count = _set_activation(self.network)
            if not self.activation_count:
                raise ValueError("PAC requested but no active ReLU site exists")
        optimizer = self.ops.get("POC", {}).get("optimizer", self.settings["optimizer"])
        kwargs = {"lr": float(self.settings["learning_rate"]),
                  "weight_decay": float(self.settings["weight_decay"])}
        if optimizer == "Adam":
            self.optimizer = torch.optim.Adam(self.network.parameters(), **kwargs)
        elif optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.network.parameters(), momentum=0.9, **kwargs)
        elif optimizer == "RMSprop":
            self.optimizer = torch.optim.RMSprop(self.network.parameters(), **kwargs)
        else:
            raise ValueError(f"Unsupported optimizer {optimizer}")
        self.discount = float(self.ops.get("SDF", {}).get("discount", _cfg(subject, "discount", 0.997)))
        if "NDF" in self.ops:
            self.discount = 1.0
        if not 0 <= self.discount <= 1:
            raise ValueError("Invalid target discount")
        self.expected_episodes = int(self.settings["training_episodes"])
        if "NEI" in self.ops:
            self.expected_episodes = max(1, int(self.expected_episodes * float(self.ops["NEI"].get("fraction", 0.5))))
        self.learning_start = int(self.ops.get("SLS", {}).get("episodes", 1))
        if self.learning_start < 1:
            raise ValueError("Learning must start after at least one recorded episode")
        self.support_size = int(_cfg(subject, "support_size", 10))
        self.n_actions = len(_cfg(subject, "action_space", [0, 1, 2, 3]))
        self.wall_seconds = 0.0
        self.timing_incomplete = False

    def observation_tensor(self, observations):
        import torch
        x = np.asarray(observations, dtype=np.float32)
        shape = tuple(_cfg(self.subject, "observation_shape", (1, 1, 8)))
        stacked = int(_cfg(self.subject, "stacked_observations", 0))
        if stacked:
            raise ValueError("This continuation profile requires saved history stacking implementation; stacked_observations must be 0")
        x = x.reshape((len(x),) + shape)
        return torch.tensor(x, dtype=torch.float32, device=self.subject.device)

    def collect_episode(self, progress=None):
        index = self.episodes
        case = {"seed": seed_for(self.training_seed, index), "parameters": self.spec["environment"]}
        callback = {"pending_observation": None, "previous_transition": None, "last_observed": None,
                    "activations": {}, "effects": {}}
        reward_scale = getattr(self.subject,"training_reward_scale",None)
        observation_ops = set(self.ops)&{"M","Ra","R","MSU"}
        if (observation_ops or "RN" in self.ops) and reward_scale is None:
            raise ValueError("Native interaction mutation needs the verified Game.step reward scale")
        def reward_transform(state,action,next_state,raw_reward):
            value=float(raw_reward)*float(reward_scale if reward_scale is not None else 1.0)
            if self.spec["reward_policy"] is not None:
                value=float(fuzzy_reward_values(np.asarray(state).reshape(1,8),[action],self.spec["reward_policy"])[0])
            actual=(value,np.asarray(next_state).copy())
            callback["pending_observation"]=actual[1].copy()
            for name,op in self.ops.items():
                if name not in {"RN","M","Ra","R"}:continue
                if self.mutation_rng.random()>=float(op.get("probability",1.0)):continue
                callback["activations"][name]=callback["activations"].get(name,0)+1
                if name=="RN":value+=float(self.mutation_rng.normal(0,float(op["sigma"])))
                elif name in {"M","Ra"} and self.transition_buffer:
                    first=self.transition_buffer[int(self.mutation_rng.integers(len(self.transition_buffer)))]
                    second=self.transition_buffer[int(self.mutation_rng.integers(len(self.transition_buffer)))] if name=="M" else first
                    value=float(first[0]);callback["pending_observation"]=np.asarray(second[1]).copy()
                elif name=="R" and callback["previous_transition"] is not None:
                    value=float(callback["previous_transition"][0]);callback["pending_observation"]=np.asarray(callback["previous_transition"][1]).copy()
                changed=(value!=actual[0] or not np.array_equal(callback["pending_observation"],actual[1]))
                callback["effects"][name]=callback["effects"].get(name,0)+int(changed)
            callback["previous_transition"]=actual
            self.transition_buffer.append(actual)
            self.transition_buffer=self.transition_buffer[-1000:]
            return value
        def observation_transform(observation,step):
            out=np.asarray(observation).copy()
            if step and callback["pending_observation"] is not None:
                out=callback["pending_observation"].copy()
            if "MSU" in self.ops and step and self.mutation_rng.random()<float(self.ops["MSU"].get("probability",1.0)):
                callback["activations"]["MSU"]=callback["activations"].get("MSU",0)+1
                callback["effects"]["MSU"]=callback["effects"].get("MSU",0)+int(not np.array_equal(out,callback["last_observed"]))
                out=callback["last_observed"].copy()
            callback["last_observed"]=out.copy()
            return out
        self.network.eval()
        record = self.subject.run_episode(case, condition="clean",
                    policy_seed=seed_for(self.training_seed, "search", index), network=self.network,
                    training=True, temperature=float(self.settings["training_temperature"]),
                    add_exploration_noise=bool(self.settings["root_exploration_noise"]), progress=progress,
                    reward_transform=reward_transform if (observation_ops or "RN" in self.ops or self.spec["reward_policy"]) else None,
                    observation_transform=observation_transform if observation_ops else None)
        if record.get("process_error"):
            raise RuntimeError(f"Native self-play process error: {record['process_error']}")
        trace = copy.deepcopy(_trace(record))
        observations = np.asarray(trace["observations"], np.float32).reshape(-1, 8)
        actions = np.asarray(trace["actions"], np.int64)
        rewards = np.asarray(trace["rewards"], np.float64)
        if len(observations) != len(actions) + 1:
            raise ValueError("Self-play must retain the final observation for terminal/truncation targets")
        policies = np.asarray(trace["visit_distributions"], np.float32)
        values = np.asarray(trace["root_values"], np.float32)
        if policies.shape != (len(actions), self.n_actions) or len(values) != len(actions):
            raise ValueError("Search targets do not align with actual executed actions")
        if not np.allclose(policies.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Saved visit distributions are not probability targets")
        # The final inference is an actual bootstrap from the terminal state.
        # It is used for truncation and deliberately (incorrectly) by MTS.
        import torch
        with torch.no_grad():
            final_logits = self.network.initial_inference(self.observation_tensor(observations[-1:]))[0]
            from_logits = getattr(self.subject.models, "support_to_scalar", None)
            if from_logits is None:
                raise ValueError("Pinned model source lacks support_to_scalar")
            final_value = float(from_logits(final_logits, self.support_size).item())
        terminal = bool(record.get("terminated", record.get("outcome", {}).get("terminated", False)))
        actual_case = copy.deepcopy(case)
        for force in record.get("reset_evidence", {}).get("initial_force") or []:
            actual_case["parameters"][force["axis"]] = float(force["applied"])
        replay = {"episode_index": index, "observations": observations, "actions": actions, "rewards": rewards.astype(np.float32),
                  "policies": policies, "values": values, "terminal": terminal,
                  "final_value": final_value, "episode_seed": case["seed"],
                  "episode_id": record.get("episode_id"), "case": case,
                  "base_rewards": np.asarray(trace.get("base_rewards",trace["rewards"]), np.float32),
                  "trace": trace, "outcome": record.get("outcome", record.get("oracle", {}))}
        self.replay.append(replay)
        self.replay = self.replay[-int(self.settings["replay_capacity_episodes"]):]
        if self.spec["reward_policy"]:
            state_membership, step_membership = fuzzy_membership(observations[:-1], actions, self.spec["reward_policy"])
            selector = state_membership >= float(self.spec["reward_policy"].get("state_threshold", 0.1))
            compliance = float(step_membership[selector].mean()) if selector.any() else 0.0
        else:
            compliance = None
        self.logs.append({"episode": index, "case": actual_case, "training_return": float(rewards.sum()),
                          "original_reward_return": float(np.sum(trace.get("base_rewards",trace["rewards"]))),
                          "steps": len(actions), "compliance": compliance,
                          "selected_fuzzy_steps": int(selector.sum()) if self.spec["reward_policy"] else None,
                          "mutation_activations":callback["activations"],"mutation_effects":callback["effects"],
                          "observed_training_updates_before_episode": self.updates})
        self.episodes += 1
        self.episode_updates_done = 0
        self.network.train()

    def _target(self, game, index):
        n = len(game["actions"])
        if index >= n:
            return 0.0, np.ones(self.n_actions, np.float32) / self.n_actions
        horizon = min(n, index + int(self.settings["td_steps"]))
        total = sum((self.discount ** (j - index)) * float(game["rewards"][j]) for j in range(index, horizon))
        if horizon < n:
            total += self.discount ** (horizon - index) * float(game["values"][horizon])
        elif not game["terminal"] or "MTS" in self.ops:
            total += self.discount ** (horizon - index) * float(game["final_value"])
        return total, game["policies"][index]

    def update(self):
        import torch
        import torch.nn.functional as F
        if not self.replay:
            raise ValueError("Cannot train without genuine self-play")
        batch = int(self.settings["batch_size"])
        K = int(self.settings["unroll_steps"])
        games = [self.replay[int(self.rng.integers(len(self.replay)))] for _ in range(batch)]
        positions = [int(self.rng.integers(len(g["actions"]))) for g in games]
        observations = [g["observations"][p] for g, p in zip(games, positions)]
        values, rewards, policies, hidden = self.network.initial_inference(self.observation_tensor(observations))
        loss = torch.zeros((), device=self.subject.device)
        parts = {"value": 0.0, "reward": 0.0, "policy": 0.0}
        for k in range(K + 1):
            if k:
                actions = [int(g["actions"][p + k - 1]) if p + k - 1 < len(g["actions"]) else
                           int(self.rng.integers(self.n_actions)) for g, p in zip(games, positions)]
                values, rewards, policies, hidden = self.network.recurrent_inference(
                    hidden, torch.tensor(actions, device=self.subject.device).long().unsqueeze(-1))
                if hidden.requires_grad:
                    hidden.register_hook(lambda grad: grad * float(self.settings["gradient_scale"]))
            targets = [self._target(g, p + k) for g, p in zip(games, positions)]
            tv = torch.tensor([x[0] for x in targets], device=self.subject.device, dtype=torch.float32)
            tp = torch.tensor(np.asarray([x[1] for x in targets]), device=self.subject.device)
            tr = torch.tensor([float(g["rewards"][p+k-1]) if 0 <= p+k-1 < len(g["rewards"]) else 0.0
                               for g, p in zip(games, positions)], device=self.subject.device)
            sv, sr = _to_support(tv, self.support_size), _to_support(tr, self.support_size)
            if "ILF" in self.ops:
                vloss = F.mse_loss(F.softmax(values, -1), sv, reduction="none").sum(-1)
                rloss = F.mse_loss(F.softmax(rewards, -1), sr, reduction="none").sum(-1)
            else:
                vloss = -(sv * F.log_softmax(values, -1)).sum(-1)
                rloss = -(sr * F.log_softmax(rewards, -1)).sum(-1)
            ploss = -(tp * F.log_softmax(policies, -1)).sum(-1)
            active = torch.tensor([p+k < len(g["actions"]) for g, p in zip(games, positions)],
                                  dtype=torch.float32, device=self.subject.device)
            # Absorbing policy/value targets are retained, as in MuZero-General;
            # recurrent reward targets are zero after the real trajectory ends.
            step_loss = float(self.settings["value_loss_weight"]) * vloss + ploss
            if k:
                step_loss += rloss
            scale = 1.0 if k == 0 else 1.0 / max(K, 1)
            loss = loss + scale * step_loss.mean()
            parts["value"] += float(vloss.detach().mean())
            parts["policy"] += float(ploss.detach().mean())
            parts["reward"] += float(rloss.detach().mean()) if k else 0.0
        if not torch.isfinite(loss):
            raise FloatingPointError("Native learning objective became nonfinite; no silent checkpoint replacement")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), float(self.settings["max_grad_norm"]))
        if not torch.isfinite(norm):
            raise FloatingPointError("Native learning gradients became nonfinite")
        self.optimizer.step()
        self.updates += 1
        self.episode_updates_done += 1
        return {"update": self.updates, "loss": float(loss.detach()), "gradient_norm": float(norm), **parts}

    def state_dict(self):
        import torch
        return {"spec": self.spec, "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(), "replay": self.replay, "logs": self.logs,
                "episodes": self.episodes, "updates": self.updates,
                "episode_updates_done": self.episode_updates_done,
                "rng": self.rng.bit_generator.state, "mutation_rng": self.mutation_rng.bit_generator.state,
                "transition_buffer":self.transition_buffer,
                "python_rng": random.getstate(),
                "torch_rng": torch.random.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "wall_seconds": self.wall_seconds, "timing_incomplete": self.timing_incomplete}

    def load_state_dict(self, state):
        import torch
        if state["spec"] != self.spec:
            raise ValueError("Incompatible native learner resume identity")
        self.network.load_state_dict(state["network"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay, self.logs = state["replay"], state["logs"]
        for key in ("episodes", "updates", "episode_updates_done"):
            setattr(self, key, int(state[key]))
        self.rng.bit_generator.state = state["rng"]
        self.mutation_rng.bit_generator.state = state.get("mutation_rng",self.mutation_rng.bit_generator.state)
        self.transition_buffer=state.get("transition_buffer",[])
        random.setstate(state["python_rng"])
        torch.random.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        self.wall_seconds = float(state.get("wall_seconds", 0))
        self.timing_incomplete = bool(state.get("timing_incomplete", False))


def fuzzy_membership(states, actions, policy):
    states = np.asarray(states, float).reshape(-1, 8)
    refs = np.asarray(policy["reference_states"], float).reshape(-1, 8)
    labels = np.asarray(policy["intended_actions"], int)
    scales = np.asarray(policy["scales"], float)
    if len(refs) < 2 or len(labels) != len(refs) or np.any(scales <= 0):
        raise ValueError("Fuzzy policy needs separated reference states and positive declared scales")
    distances = np.linalg.norm((states[:, None] - refs[None]) / scales, axis=2)
    between = np.linalg.norm((refs[:, None] - refs[None]) / scales, axis=2)
    np.fill_diagonal(between, np.inf)
    delta = float(between.min())
    if not delta > 0 or not np.isfinite(delta):
        raise ValueError("Fuzzy reference states must be distinct")
    nearest = np.argmin(distances, axis=1)
    d = distances[np.arange(len(states)), nearest]
    state_membership = np.where(d <= delta / 2, np.maximum(0, 1 - 2 * d / delta), 0)
    # Discrete actions are categories, not an ordinal engine-strength scale.
    action_membership = (np.asarray(actions, int) == labels[nearest]).astype(float)
    return state_membership, state_membership * action_membership


def fuzzy_reward_values(states, actions, policy):
    _, membership = fuzzy_membership(states, actions, policy)
    return float(policy.get("reward_scale", 1.0)) * membership


def ensure_learning_asset(subject, spec, asset_root, progress=None, stop_after_updates=None,
                          allow_new_learning=False):
    """Reuse verified completed assets; otherwise continue one finite declared job.

    Durable snapshots are immutable. A commit references a complete hashed
    snapshot and a prior commit. A killed runtime can lose at most one current
    episode or the configured update checkpoint interval, never a whole block.
    """
    import torch
    root = Path(asset_root) / spec["training_instance_id"]
    manifest_path = root / "complete.json"
    if manifest_path.exists():
        value = json.loads(manifest_path.read_text())
        if value["spec"] != spec:
            raise ValueError("Conflicting training-instance identity")
        p = root / value["checkpoint"]
        if not p.exists():
            raise ValueError("Completed native checkpoint missing")
        cache_key=(str(p),p.stat().st_size,p.stat().st_mtime_ns,value["checkpoint_sha256"])
        if cache_key not in _VERIFIED_ASSETS and file_hash(p) != value["checkpoint_sha256"]:
            raise ValueError("Completed native checkpoint missing or corrupted")
        _VERIFIED_ASSETS[cache_key]=True
        return {**value, "root": str(root), "reused": True}
    root.mkdir(parents=True, exist_ok=True)
    # NEI alone changes only the stopping time. A saved genuine original prefix
    # is exactly the intended mutant, so no extra self-play/updates are needed.
    if len(spec["mutations"])==1 and spec["mutations"][0]["operator"]=="NEI":
        base_spec={k:copy.deepcopy(v) for k,v in spec.items() if k!="training_instance_id"}
        base_spec["mutations"]=[];base_spec["training_instance_id"]=identity(base_spec)
        base_root=Path(asset_root)/base_spec["training_instance_id"]
        base_complete=base_root/"complete.json";boundaries_path=base_root/"episode_boundaries.json"
        k=max(1,int(int(spec["learning"]["training_episodes"])*float(spec["mutations"][0].get("fraction",0.5))))
        if base_complete.exists() and boundaries_path.exists():
            base_manifest=json.loads(base_complete.read_text());boundaries=json.loads(boundaries_path.read_text())
            if str(k) in boundaries:
                boundary=boundaries[str(k)];source=base_root/boundary["checkpoint"]
                if file_hash(source)!=boundary["checkpoint_sha256"]:
                    raise ValueError("NEI original-prefix checkpoint integrity failure")
                prefix=torch.load(source,map_location="cpu",weights_only=False)
                prefix["spec"]=spec
                prefix["replay_references"]=[{**r,"file":str(Path("..")/base_spec["training_instance_id"]/r["file"])}
                                              for r in prefix.get("replay_references",[])]
                target=root/"checkpoint_prefix.pt";torch.save(prefix,target)
                weights=root/"inference_weights.pt";torch.save(prefix["network"],weights)
                value={"status":"complete","spec":spec,"training_instance_id":spec["training_instance_id"],
                       "checkpoint":target.name,"checkpoint_sha256":file_hash(target),
                       "inference_weights":weights.name,"inference_weights_sha256":file_hash(weights),
                       "episodes":k,"updates":prefix["updates"],"learning_logs":prefix["logs"],
                       "training_environment_inputs":[x["case"] for x in prefix["logs"]],
                       "prefix_reused_from":base_spec["training_instance_id"],
                       "additional_native_training_seconds":0.0,
                       "observed_seconds_lower_bound":prefix["wall_seconds"],
                       "cost_attribution":"all prefix physical training charged once to original; mutant incurs only import/persistence",
                       "replay_episodes_retained":len(prefix.get("replay_references",[])),
                       "timing_incomplete":prefix.get("timing_incomplete",False)}
                atomic_json(manifest_path,value)
                return {**value,"root":str(root),"reused":True}
    if not allow_new_learning:
        return {"status": "pending_workload_review", "training_instance_id": spec["training_instance_id"],
                "spec": spec, "root": str(root), "required_action": "Freeze inspected native workload then enable allow_new_learning"}
    commit_path = root / "commit.json"
    learner = MuZeroContinuation(subject, spec)
    previous = None
    if commit_path.exists():
        previous = json.loads(commit_path.read_text())
        path = root / previous["checkpoint"]
        if file_hash(path) != previous["checkpoint_sha256"]:
            raise ValueError("Native resume checkpoint hash mismatch; previous immutable commit is retained")
        restored = torch.load(path, map_location=subject.device, weights_only=False)
        if "replay_references" in restored:
            restored["replay"] = []
            for ref in restored.pop("replay_references"):
                replay_path = root/ref["file"]
                if file_hash(replay_path)!=ref["sha256"]:
                    raise ValueError("Native replay artifact failed integrity validation")
                restored["replay"].append(torch.load(replay_path,map_location="cpu",weights_only=False))
        learner.load_state_dict(restored)
        learner.timing_incomplete = True  # discarded invocation time is not reconstructed
    clock = time.perf_counter()
    segment_start = learner.wall_seconds
    commits = int(previous.get("sequence", 0)) if previous else 0

    def save(phase):
        nonlocal commits, previous
        if torch.cuda.is_available() and str(subject.device).startswith("cuda"):
            torch.cuda.synchronize()
        learner.wall_seconds = segment_start + time.perf_counter() - clock
        commits += 1
        target = root / f"checkpoint_{commits:06d}.pt"
        temp = root / f"checkpoint_{commits:06d}.writing"
        state=learner.state_dict()
        references=[]
        for game in state.pop("replay"):
            rp=root/f"selfplay_{int(game['episode_index']):06d}.pt"
            receipt=rp.with_suffix(".json")
            if receipt.exists():
                ref=json.loads(receipt.read_text())
            else:
                rt=rp.with_suffix(".writing")
                torch.save(game,rt);os.replace(rt,rp)
                ref={"file":rp.name,"sha256":file_hash(rp)}
                atomic_json(receipt,ref)
            references.append(ref)
        state["replay_references"]=references
        torch.save(state, temp)
        os.replace(temp, target)
        manifest = {"schema": "native_training_commit_v1", "training_instance_id": spec["training_instance_id"],
                    "sequence": commits, "checkpoint": target.name,
                    "checkpoint_sha256": file_hash(target), "phase": phase,
                    "episodes": learner.episodes, "updates": learner.updates,
                    "previous_commit": previous, "observed_seconds_lower_bound": learner.wall_seconds,
                    "timing_incomplete": learner.timing_incomplete}
        # Keep only the previous commit identity, not recursively growing history.
        if previous:
            manifest["previous_commit"] = {k: previous[k] for k in ("sequence", "checkpoint", "checkpoint_sha256")}
        atomic_json(root / f"commit_{commits:06d}.json", manifest)
        atomic_json(commit_path, manifest)
        if phase=="episode_and_updates_committed":
            boundaries_path=root/"episode_boundaries.json"
            boundaries=json.loads(boundaries_path.read_text()) if boundaries_path.exists() else {}
            boundaries[str(learner.episodes)]={k:manifest[k] for k in ("checkpoint","checkpoint_sha256","episodes","updates")}
            atomic_json(boundaries_path,boundaries)
        previous = manifest
        if progress:
            progress(phase="native_training", training_instance_id=spec["training_instance_id"],
                     episode=learner.episodes, update=learner.updates, durable_commit=commits,
                     observed_seconds=learner.wall_seconds)

    while learner.episodes < learner.expected_episodes or learner.episode_updates_done < int(learner.settings["updates_per_episode"]):
        need_episode = learner.episodes == 0 or learner.episode_updates_done >= int(learner.settings["updates_per_episode"])
        if need_episode:
            if learner.episodes >= learner.expected_episodes:
                break
            learner.collect_episode(progress=progress)
            save("selfplay_committed")
        if learner.episodes < learner.learning_start:
            learner.episode_updates_done = int(learner.settings["updates_per_episode"])
            save("warmup_no_updates")
            continue
        while learner.episode_updates_done < int(learner.settings["updates_per_episode"]):
            learner.update()
            if learner.updates % int(learner.settings["checkpoint_updates"]) == 0:
                save("optimizer_checkpoint")
            if stop_after_updates is not None and learner.updates >= int(stop_after_updates):
                save("bounded_probe_stop")
                return {"status": "incomplete_bounded_probe", "spec": spec, "root": str(root), **previous}
        save("episode_and_updates_committed")
    save("complete")
    inference_weights=root/"inference_weights.pt"
    torch.save({k:v.detach().cpu() for k,v in learner.network.state_dict().items()},inference_weights)
    manifest = {"status": "complete", "spec": spec, **previous,
                "inference_weights":inference_weights.name,"inference_weights_sha256":file_hash(inference_weights),
                "learning_logs": learner.logs, "replay_episodes_retained": len(learner.replay),
                "training_environment_inputs": [x["case"] for x in learner.logs],
                "origin": learner.settings["origin"], "activation_replacements": learner.activation_count,
                "completed_at_unix": time.time()}
    atomic_json(manifest_path, manifest)
    return {**manifest, "root": str(root), "reused": False}


def load_asset_network(subject, asset):
    import torch
    if asset.get("status") != "complete":
        raise ValueError("Cannot evaluate an unfinished native learned artifact")
    from .subject import place_network
    network = place_network(_network(subject), subject.device)
    if any(op["operator"] == "PAC" for op in asset["spec"]["mutations"]):
        _set_activation(network)
    path = Path(asset["root"]) / asset["inference_weights"]
    cache_key=(str(path),path.stat().st_size,path.stat().st_mtime_ns,asset["inference_weights_sha256"])
    if cache_key not in _VERIFIED_ASSETS and file_hash(path)!=asset["inference_weights_sha256"]:
        raise ValueError("Native inference weight hash mismatch")
    _VERIFIED_ASSETS[cache_key]=True
    # Inference consumers load weights only, never replay/optimizer snapshots.
    weights = torch.load(path, map_location=subject.device, weights_only=True)
    network.load_state_dict(weights, strict=True)
    network.eval()
    return network


def prepare_native(subject, store, config, block_ids=None, progress=None):
    manifest = subject.subject_manifest
    plan = build_learning_plan(config, manifest)
    requested = set(block_ids or config.get("native", {}).get("block_ids", [1]))
    root = Path(store) if isinstance(store, (str, Path)) else Path(store.root) / "native_assets"
    results = []
    owns_learning=int(config.get("worker_count",1))==1 or int(config.get("worker_index",0))==int(config.get("native",{}).get("learning_owner_index",0))
    for job in plan["unique_jobs"]:
        if job["training_block"] not in requested:
            continue
        if config.get("frameworks") and not set(job["consumers"]).intersection(config["frameworks"]):
            continue
        asset = ensure_learning_asset(subject, job["spec"], root, progress,
                    allow_new_learning=bool(config.get("profile_frozen",False) and config.get("allow_native_learning", False) and owns_learning))
        results.append({"consumers": job["consumers"], "training_block": job["training_block"], **asset})
    return {"plan": plan, "assets": results, "training_blocks_requested": sorted(requested)}
