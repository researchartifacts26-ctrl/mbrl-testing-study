"""Genuine, bounded MuZero continuation with reusable training identities.

This is a NEW weights-only continuation program. It is not exact resumption of
an unidentified historical trainer. The original checkpoint is never mutated.
MuZero targets use real self-play MCTS visits, recurrent unrolls, distributional
reward/value losses, and prioritized replay. See docs/learning_evidence.md.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field, asdict, replace
from hashlib import sha256
from pathlib import Path
import gzip
import json
import math
import os
import random
import time
from uuid import uuid4
from typing import Any, Callable

import numpy as np


PROGRAM_VERSION = "cartpole-muzero-continuation-1.0.1"


class SessionBudgetReached(RuntimeError):
    """Normal control pause after committed native evidence, not agent failure."""
    def __init__(self, message="Native session budget reached at a durable boundary", **details):
        super().__init__(message)
        self.details = details



def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(jsonable(value), f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class LearningSpec:
    checkpoint_sha256: str
    controller_id: str
    source_hash: str
    seed: int
    episodes: int = 100
    updates_per_episode: int = 10
    batch_size: int = 32
    unroll_steps: int = 5
    td_steps: int = 10
    gamma: float = 0.99
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    value_loss_weight: float = 0.25
    replay_max_episodes: int = 200
    support_size: int = 10
    per_alpha: float = 0.6
    per_beta: float = 1.0
    min_replay_episodes: int = 4
    env_parameters: dict = field(default_factory=dict)
    reward_policy: dict | None = None
    operators: tuple = ()
    # An operator active from the beginning of this continuation is not an
    # operator active from the beginning of the historical base training.
    origin: str = "weights_only_continuation"
    exposure_window: str = "entire_declared_continuation"
    program_version: str = PROGRAM_VERSION
    checkpoint_every_updates: int = 20
    checkpoint_every_seconds: float = 180.0

    def __post_init__(self):
        for k in ("episodes", "updates_per_episode", "batch_size", "unroll_steps", "td_steps", "replay_max_episodes", "min_replay_episodes"):
            if isinstance(getattr(self, k), bool) or int(getattr(self, k)) != getattr(self, k) or getattr(self, k) <= 0:
                raise ValueError(f"LearningSpec.{k} must be a positive integer")
        if self.origin != "weights_only_continuation":
            raise ValueError("This learner does not claim historical optimizer/replay resumption")
        if not self.checkpoint_sha256 or not self.controller_id or not self.source_hash:
            raise ValueError("Training requires identified source checkpoint/controller/program")
        if not 0 <= self.gamma <= 1 or self.learning_rate <= 0 or self.support_size < 1:
            raise ValueError("Invalid discount, learning rate or distributional support")
        if not 0 <= self.per_alpha <= 1 or not 0 <= self.per_beta <= 1:
            raise ValueError("PER alpha/beta must lie in [0,1]")
        valid = {"RN", "NDF", "MTS", "ILF", "PAC", "POC", "SDF", "NEI", "SLS"}
        for op in self.operators:
            if op["name"] not in valid:
                raise ValueError(f"Unsupported native-learning operator: {op['name']}")

    @property
    def identity(self):
        # Requesting framework/repetition deliberately excluded. Identical
        # scientific jobs can be shared without creating false independence.
        return {**asdict(self), "schema_version": 1}

    @property
    def training_id(self):
        return digest(self.identity)


def scalar_transform(x):
    import torch
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1) - 1) + 0.001 * x


def scalar_to_support(x, support_size):
    import torch
    value = scalar_transform(x).clamp(-support_size, support_size)
    low = value.floor()
    high = (low + 1).clamp(max=support_size)
    high_weight = value - low
    low_weight = 1 - high_weight
    out = torch.zeros((*x.shape, 2 * support_size + 1), device=x.device, dtype=x.dtype)
    out.scatter_add_(-1, (low + support_size).long().unsqueeze(-1), low_weight.unsqueeze(-1))
    out.scatter_add_(-1, (high + support_size).long().unsqueeze(-1), high_weight.unsqueeze(-1))
    return out


def support_to_scalar(logits, support_size):
    import torch
    support = torch.arange(-support_size, support_size + 1, device=logits.device, dtype=logits.dtype)
    value = (logits.softmax(-1) * support).sum(-1)
    return torch.sign(value) * (((torch.sqrt(1 + 4 * 0.001 * (torch.abs(value) + 1 + 0.001)) - 1) / (2 * 0.001)) ** 2 - 1)


def _flags(value, length):
    if np.isscalar(value):
        out = np.zeros(length, dtype=bool)
        if length:
            out[-1] = bool(value)
        return out
    out = np.asarray(value, dtype=bool)
    if out.shape != (length,):
        raise ValueError("Termination flags must be scalar-final or per-transition")
    return out


def normalize_episode(raw, seed):
    states = np.asarray(raw["states"], dtype=np.float32)
    actions = np.asarray(raw["actions"], dtype=np.int64)
    rewards = np.asarray(raw["rewards"], dtype=np.float64)
    policies = np.asarray(raw.get("policies", raw.get("policy_targets")), dtype=np.float64)
    values = np.asarray(raw["values"], dtype=np.float64)
    n = len(actions)
    if n < 1 or states.shape != (n + 1, 4) or rewards.shape != (n,) or policies.shape != (n, 2) or values.shape != (n,):
        raise ValueError("Self-play must return states[T+1,4], actions/rewards/values[T], MCTS policies[T,2]")
    if not all(np.isfinite(v).all() for v in (states, rewards, policies, values)):
        raise ValueError("Nonfinite self-play evidence")
    if np.any((actions < 0) | (actions > 1)) or np.any(policies < 0) or not np.allclose(policies.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid action or non-normalized actual MCTS visit target")
    terminal = _flags(raw.get("terminated", False), n)
    truncated = _flags(raw.get("truncated", False), n)
    if terminal[:-1].any() or truncated[:-1].any():
        raise ValueError("One self-play episode cannot cross a reset")
    bootstrap = float(raw.get("bootstrap_value", 0.0))
    if truncated[-1] and not terminal[-1] and "bootstrap_value" not in raw:
        raise ValueError("Time-limited self-play needs a real final-state bootstrap value")
    if terminal[-1]:
        bootstrap = 0.0
    return {"states": states, "actions": actions, "rewards": rewards, "policies": policies,
            "values": values, "terminated": terminal, "truncated": truncated,
            "bootstrap_value": bootstrap, "seed": int(seed),
            "start": raw.get("start", states[0].tolist()), "native_training": True,
            "environment_rewards": np.asarray(raw["environment_rewards"], float) if raw.get("environment_rewards") is not None else None}


def apply_transition_mutations(episode, operators, rng, replay):
    """Mutation sites are actual learning data, never acting-time impostors."""
    ep = deepcopy(episode)
    n = len(ep["actions"])
    exposure = []
    for op in operators:
        name = op["name"]
        if name not in {"RN", "M", "Ra", "R", "MTS", "NR", "MSU"}:
            continue  # Config-only operators MUST NOT consume replay RNG.
        mask = rng.random(n) < float(op.get("probability", 1.0))
        if name == "RN":
            noise = rng.normal(0, float(op.get("std", 1.0)), n)
            ep["rewards"][mask] += noise[mask]
        elif name == "NR":
            ep["rewards"] = ep["rewards"][::-1].copy()
        elif name == "MTS":
            ep["terminated"][mask] = False
            if mask[-1] and episode["terminated"][-1]:
                ep["bootstrap_value"] = float(episode.get("counterfactual_terminal_value", 0.0))
        elif name == "MSU":
            # Training representations see the prior state. The full true
            # source trajectory stays in the immutable episode evidence.
            original = ep["states"].copy()
            for t in np.flatnonzero(mask):
                ep["states"][t + 1] = original[t]
        elif name == "R":
            original_states, original_rewards = ep["states"].copy(), ep["rewards"].copy()
            for t in np.flatnonzero(mask):
                if t:
                    ep["states"][t + 1] = original_states[t]
                    ep["rewards"][t] = original_rewards[t - 1]
        elif name in {"M", "Ra"}:
            pool = [e for e in replay if len(e["actions"])] or [episode]
            for t in np.flatnonzero(mask):
                source = pool[int(rng.integers(len(pool)))]
                j = int(rng.integers(len(source["actions"])))
                ep["states"][t + 1] = source["states"][j + 1]
                if name == "M":
                    other = pool[int(rng.integers(len(pool)))]
                    k = int(rng.integers(len(other["actions"])))
                    ep["rewards"][t] = other["rewards"][k]
                else:
                    ep["rewards"][t] = source["rewards"][j]
        else:
            continue
        exposure.append({"operator": name, "eligible_transitions": n, "selected_transitions": int(mask.sum()),
                         "changed_states": int(np.any(ep["states"] != episode["states"], axis=1).sum()),
                         "changed_rewards": int(np.count_nonzero(ep["rewards"] != episode["rewards"])),
                         "changed_terminal_flags": int(np.count_nonzero(ep["terminated"] != episode["terminated"])),
                         "bootstrap_value_changed": ep["bootstrap_value"] != episode["bootstrap_value"]})
    ep["mutation_exposure"] = exposure
    return ep


def td_target(ep, index, gamma, steps):
    n = len(ep["actions"])
    if index == n:
        return 0.0 if bool(ep["terminated"][-1]) else float(ep["bootstrap_value"])
    if index > n:
        return 0.0
    value = 0.0
    for k in range(steps):
        t = index + k
        if t >= n:
            return value + gamma ** k * ep["bootstrap_value"]
        value += gamma ** k * float(ep["rewards"][t])
        if ep["terminated"][t]:
            return value
    at = index + steps
    bootstrap = float(ep["values"][at]) if at < n else ep["bootstrap_value"]
    return value + gamma ** steps * bootstrap



def execution_fingerprint(model):
    """Numerical execution identity required for unfinished optimizer resume."""
    import platform
    import torch
    parameter=next(model.parameters())
    device=parameter.device
    result={"device_type":device.type,"dtype":str(parameter.dtype),"torch_version":str(torch.__version__),
            "torch_threads":torch.get_num_threads(),"deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
            "machine":platform.machine()}
    if device.type=="cuda":
        props=torch.cuda.get_device_properties(device)
        result.update(accelerator=props.name,compute_capability=[props.major,props.minor],
                      cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
                      cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
                      matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                      cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    else:
        result["cpu_capability"]=torch.backends.cpu.get_cpu_capability()
        cpuinfo=Path("/proc/cpuinfo")
        result["processor"]=next((line.split(":",1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")),platform.processor()) if cpuinfo.exists() else platform.processor()
    return result

def _replace_relu(module):
    """PAC on the actual policy head (vendor MLPs use ELU, not ReLU)."""
    import torch
    target = getattr(module, "prediction_policy_network", None)
    if target is None:
        raise ValueError("PAC requires the verified MuZero prediction policy head")
    changed = 0
    def walk(parent):
        nonlocal changed
        for name, child in parent.named_children():
            if isinstance(child, (torch.nn.ReLU, torch.nn.ELU)):
                setattr(parent, name, torch.nn.Tanh())
                changed += 1
            else:
                walk(child)
    walk(target)
    if not changed:
        raise ValueError("PAC has no active ELU/ReLU site in the verified policy head")
    return changed


class MuZeroContinuation:
    """One resident cloned learner; complete serializable episode-boundary state."""

    def __init__(self, spec, initial_model, self_play, resume=None, progress=None, deadline=None):
        import torch
        self.spec, self.self_play = spec, self_play
        self.deadline = deadline
        self.progress = progress or (lambda **kwargs: None)
        self.model = deepcopy(initial_model)
        self.device = next(self.model.parameters()).device
        self.model.eval()
        self.rng = np.random.default_rng(spec.seed)
        random.seed(spec.seed)
        np.random.seed(spec.seed % (2 ** 32))
        torch.manual_seed(spec.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(spec.seed)
        self.effective_gamma = spec.gamma
        self.learning_start = spec.min_replay_episodes
        self.update_stride = 1
        self.effective_episodes = spec.episodes
        self.replay_max = spec.replay_max_episodes
        optimizer = "Adam"
        self.incorrect_loss = False
        for op in spec.operators:
            if op["name"] == "PAC":
                _replace_relu(self.model)
            elif op["name"] == "POC":
                optimizer = str(op.get("optimizer", "SGD"))
            elif op["name"] == "NDF":
                self.effective_gamma = 1.0
            elif op["name"] == "SDF":
                self.effective_gamma = float(op["value"])
            elif op["name"] == "NEI":
                self.effective_episodes = int(op["episodes"])
            elif op["name"] == "SLS":
                self.learning_start = int(op["episodes"])
            elif op["name"] == "SNU":
                self.update_stride = int(op["stride"])
            elif op["name"] == "SBS":
                self.replay_max = int(op["episodes"])
            elif op["name"] == "ILF":
                self.incorrect_loss = True
        if not 1 <= self.effective_episodes <= spec.episodes or min(self.learning_start, self.update_stride, self.replay_max) < 1:
            raise ValueError("Invalid bounded mutation configuration")
        cls = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD}.get(optimizer)
        if cls is None:
            raise ValueError("Only explicit Adam/SGD optimizer mutation supported")
        self.optimizer = cls(self.model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
        self.replay, self.priorities, self.episode_seeds, self.episode_summaries = [], [], [], []
        self.completed_episodes = self.completed_updates = self.environment_steps = 0
        self.pending_updates = 0
        self.exclusive_cost = {"self_play": 0.0, "optimization": 0.0}
        self.last_loss = None
        self.recovery_receipts = []
        self.last_checkpoint_time = time.monotonic()
        if resume is not None:
            self.load_state_dict(resume)

    def _batch(self):
        import torch
        lengths = np.asarray([len(e["actions"]) for e in self.replay], dtype=int)
        offsets = np.r_[0, np.cumsum(lengths)]
        priority = np.concatenate(self.priorities)
        probability = np.maximum(priority, 1e-6) ** self.spec.per_alpha
        probability /= probability.sum()
        positions = self.rng.choice(len(priority), self.spec.batch_size, replace=True, p=probability)
        importance = (len(priority) * probability[positions]) ** (-self.spec.per_beta)
        importance /= importance.max()
        batch = []
        for pos in positions:
            epidx = int(np.searchsorted(offsets[1:], pos, side="right"))
            start = int(pos - offsets[epidx])
            ep = self.replay[epidx]
            actions, values, rewards, policies, masks = [], [], [], [], []
            policy_masks, reward_masks = [], []
            for k in range(self.spec.unroll_steps + 1):
                t = start + k
                n = len(ep["actions"])
                values.append(td_target(ep, t, self.effective_gamma, self.spec.td_steps))
                policies.append(ep["policies"][t] if t < n else np.array([0.5, 0.5]))
                rewards.append(ep["rewards"][t - 1] if k and t - 1 < n else 0.0)
                masks.append(float(t <= n))
                policy_masks.append(float(t < n))
                reward_masks.append(float(k > 0 and t - 1 < n))
                if k:
                    actions.append(int(ep["actions"][t - 1]) if t - 1 < n else int(self.rng.integers(2)))
            batch.append((ep["states"][start], actions, values, rewards, policies, masks, epidx, start, policy_masks, reward_masks))
        def tensor(items, dtype=torch.float32):
            return torch.as_tensor(np.asarray(items), dtype=dtype, device=self.device)
        return {"obs": tensor([b[0] for b in batch]).reshape(-1, 4, 1, 1),
                "actions": tensor([b[1] for b in batch], torch.long),
                "values": tensor([b[2] for b in batch]), "rewards": tensor([b[3] for b in batch]),
                "policies": tensor([b[4] for b in batch]), "masks": tensor([b[5] for b in batch]),
                "value_masks": tensor([b[5] for b in batch]), "policy_masks": tensor([b[8] for b in batch]),
                "reward_masks": tensor([b[9] for b in batch]),
                "importance": tensor(importance), "indices": [(b[6], b[7]) for b in batch]}

    def update(self):
        import torch
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        self.model.train()
        batch = self._batch()
        target_value = scalar_to_support(batch["values"], self.spec.support_size)
        target_reward = scalar_to_support(batch["rewards"], self.spec.support_size)
        v, r, p, hidden = self.model.initial_inference(batch["obs"])
        initial_values = support_to_scalar(v.detach(), self.spec.support_size)
        loss_per = torch.zeros(self.spec.batch_size, device=self.device)
        def head_loss(logits, target):
            if self.incorrect_loss:
                return (logits.softmax(-1) - target).square().mean(-1)
            return -(target * torch.log_softmax(logits, dim=-1)).sum(-1)
        for k in range(self.spec.unroll_steps + 1):
            if k:
                v, r, p, hidden = self.model.recurrent_inference(hidden, batch["actions"][:, k - 1:k])
            head = (self.spec.value_loss_weight * head_loss(v, target_value[:, k]) * batch["value_masks"][:, k]
                    + head_loss(p, batch["policies"][:, k]) * batch["policy_masks"][:, k])
            if k:
                head = head + head_loss(r, target_reward[:, k]) * batch["reward_masks"][:, k]
                head.register_hook(lambda grad: grad / self.spec.unroll_steps)
            loss_per = loss_per + head
            if hidden.requires_grad:
                hidden.register_hook(lambda grad: grad * 0.5)
        loss = (loss_per * batch["importance"]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite genuine learner loss; stop without committing completion")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # This is an explicit continuation stability choice, not recovered
        # historical training metadata. Record it in program_version identity.
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()
        errors = (initial_values - batch["values"][:, 0]).abs().detach().cpu().numpy()
        for (ei, pi), error in zip(batch["indices"], errors):
            self.priorities[ei][pi] = max(1e-6, float(error))
        self.model.eval()
        self.completed_updates += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.exclusive_cost["optimization"] += time.perf_counter() - started
        self.last_loss = {"total": float(loss.detach().cpu()), "gradient_norm": float(grad_norm.detach().cpu())}
        self.progress(phase="native_optimization", training_id=self.spec.training_id, completed_episodes=self.completed_episodes,
                      completed_updates=self.completed_updates, completed_steps=self.environment_steps)

    def state_dict(self):
        import torch
        return {"training_id": self.spec.training_id, "spec": self.spec.identity,
                "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "replay": deepcopy(self.replay), "priorities": deepcopy(self.priorities),
                "rng": deepcopy(self.rng.bit_generator.state), "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                "device_type": self.device.type, "parameter_dtype": str(next(self.model.parameters()).dtype),
                "execution_fingerprint": execution_fingerprint(self.model),
                "completed_episodes": self.completed_episodes, "completed_updates": self.completed_updates,
                "pending_updates": self.pending_updates, "environment_steps": self.environment_steps,
                "episode_seeds": self.episode_seeds, "episode_summaries": self.episode_summaries,
                "exclusive_cost": self.exclusive_cost, "last_loss": self.last_loss,
                "recovery_receipts": self.recovery_receipts,
                "recovery_boundary": "episode_or_completed_optimizer_update"}

    def load_state_dict(self, state):
        import torch
        if state["training_id"] != self.spec.training_id:
            raise ValueError("Native training identity differs; cannot resume")
        unfinished = state["completed_episodes"] < self.effective_episodes or bool(state["pending_updates"])
        if unfinished and state.get("execution_fingerprint", execution_fingerprint(self.model)) != execution_fingerprint(self.model):
            raise ValueError("Unfinished native learner execution fingerprint changed (accelerator, libraries, precision, or deterministic settings); restore the matching runtime or declare a distinct validated continuation condition")
        if unfinished and (state.get("device_type", self.device.type) != self.device.type or state.get("parameter_dtype", str(next(self.model.parameters()).dtype)) != str(next(self.model.parameters()).dtype)):
            raise ValueError("Exact native learner resumption requires the same device type and precision; keep prior evidence and select a separate condition for a change")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay, self.priorities = deepcopy(state["replay"]), deepcopy(state["priorities"])
        self.rng.bit_generator.state = deepcopy(state["rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] and unfinished:
            if not torch.cuda.is_available():
                raise ValueError("CUDA learner continuation must resume on a compatible CUDA runtime")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        for key in ("completed_episodes", "completed_updates", "pending_updates", "environment_steps", "episode_seeds", "episode_summaries", "exclusive_cost", "last_loss"):
            setattr(self, key, deepcopy(state[key]))
        self.recovery_receipts = list(state.get("recovery_receipts", []))
        if state.get("_recovery_receipt"):
            self.recovery_receipts.append(state["_recovery_receipt"])
        self.model.eval()

    def run(self, checkpoint, record_episode=None, reward_policy=None):
        """Complete only this declared finite job; return final state/summary.

        checkpoint(state) must durably commit before returning. A disconnected
        episode is repeated from the previous RNG/model boundary. Committed
        updates are not repeated. Every self-play trace can be saved once by
        record_episode(index, true_episode, mutated_training_episode).
        """
        while self.completed_episodes < self.effective_episodes or self.pending_updates:
            if self.deadline is not None and time.monotonic() >= float(self.deadline):
                checkpoint(self.state_dict())
                raise SessionBudgetReached(training_id=self.spec.training_id,
                    completed_episodes=self.completed_episodes, completed_updates=self.completed_updates,
                    pending_updates=self.pending_updates, boundary="committed_episode_or_optimizer_update")
            if self.pending_updates:
                self.update()
                self.pending_updates -= 1
                if (self.pending_updates == 0 or self.completed_updates % self.spec.checkpoint_every_updates == 0 or
                    time.monotonic() - self.last_checkpoint_time >= self.spec.checkpoint_every_seconds):
                    checkpoint(self.state_dict())
                    self.last_checkpoint_time = time.monotonic()
                continue
            # Episode seeds are an exogenous stream independent of mutation and
            # replay consumption, keeping matched original/mutant reset streams.
            ep_seed = int(np.random.SeedSequence([self.spec.seed, self.completed_episodes, 13811]).generate_state(1)[0])
            before = time.perf_counter()
            raw = self.self_play(self.model, ep_seed, self.spec.env_parameters, reward_policy)
            true_episode = normalize_episode(raw, ep_seed)
            true_episode["policy_provenance"] = {"training_instance_id": self.spec.training_id, "completed_updates_before_episode": self.completed_updates, "episode": self.completed_episodes, "origin_checkpoint_sha256": self.spec.checkpoint_sha256, "identity_role": "deterministic_learning_lineage_not_a_per_episode_weights_hash"}
            if any(op["name"] == "MTS" for op in self.spec.operators):
                import torch
                with torch.no_grad():
                    final_obs = torch.as_tensor(true_episode["states"][-1], dtype=torch.float32, device=self.device).reshape(1, 4, 1, 1)
                    final_value = self.model.initial_inference(final_obs)[0]
                    true_episode["counterfactual_terminal_value"] = float(support_to_scalar(final_value, self.spec.support_size).item())
            mutated = apply_transition_mutations(true_episode, self.spec.operators, self.rng, self.replay)
            self.exclusive_cost["self_play"] += time.perf_counter() - before
            if record_episode:
                record_episode(self.completed_episodes, true_episode, mutated)
            self.replay.append(mutated)
            self.priorities.append(np.full(len(mutated["actions"]), max([float(p.max()) for p in self.priorities] or [1.0])))
            if len(self.replay) > self.replay_max:
                self.replay.pop(0)
                self.priorities.pop(0)
            self.environment_steps += len(mutated["actions"])
            self.episode_seeds.append(ep_seed)
            self.episode_summaries.append({"episode": self.completed_episodes, "seed": ep_seed, "steps": len(mutated["actions"]),
                                           "source_return": float(true_episode["rewards"].sum()),
                                           "learning_return": float(mutated["rewards"].sum()),
                                           "environment_return": float(true_episode["environment_rewards"].sum()) if true_episode["environment_rewards"] is not None else None,
                                           "start": jsonable(true_episode["start"]), "mutation_exposure": mutated["mutation_exposure"]})
            self.completed_episodes += 1
            if self.completed_episodes >= self.learning_start and self.completed_episodes % self.update_stride == 0:
                self.pending_updates = self.spec.updates_per_episode
            checkpoint(self.state_dict())
            self.last_checkpoint_time = time.monotonic()
            self.progress(phase="native_self_play", training_id=self.spec.training_id, completed_episodes=self.completed_episodes,
                          completed_updates=self.completed_updates, completed_steps=self.environment_steps)
        final = self.state_dict()
        checkpoint(final)
        return {"training_id": self.spec.training_id, "complete": True, "model": self.model,
                "completed_episodes": self.completed_episodes, "completed_updates": self.completed_updates,
                "environment_steps": self.environment_steps, "episode_seeds": list(self.episode_seeds),
                "episode_summaries": deepcopy(self.episode_summaries), "exclusive_cost": deepcopy(self.exclusive_cost),
                "origin": self.spec.origin, "exposure_window": self.spec.exposure_window,
                "recovery_receipts": self.recovery_receipts, "timing_complete": not bool(self.recovery_receipts)}


class NativeJobRunner:
    """Content-identified cache with immutable traces and two valid checkpoints.

    Stored checkpoints are trusted artifacts produced by this program. They
    contain optimizer/RNG Python objects, so loading them is explicit. No
    arbitrary uploaded pickle is automatically loaded by this runner.
    """
    def __init__(self, adapter, artifact_root, progress=None):
        self.adapter, self.root = adapter, Path(artifact_root)
        self.progress = progress or (lambda **kwargs: None)
        self.root.mkdir(parents=True, exist_ok=True)

    def _cost_snapshot(self, directory, payload=None, complete=False, reused=False):
        context = getattr(self, "_cost_context", None)
        if context is None:
            return None
        record = {"cost_segment_id": context["id"], "training_id": context["training_id"],
                  "complete": bool(complete), "reused": bool(reused),
                  "observed_wall_seconds_lower_bound": time.perf_counter() - context["started"],
                  "missing_active_time_possible": not bool(complete),
                  "persistence_seconds_observed": context["persistence"],
                  "load_prepare_seconds_observed": context["prepare"],
                  "cost_hierarchy": "wall is the parent; load, learning and persistence are children; do not sum parent and children"}
        if payload is not None:
            record.update(completed_episodes=payload["completed_episodes"], completed_updates=payload["completed_updates"],
                          learning_seconds_observed={k: payload["exclusive_cost"][k] - context["learning_before"].get(k, 0.0)
                                                     for k in payload["exclusive_cost"]})
        path = directory / "cost_segments" / (context["id"] + ".json")
        atomic_json(path, record)
        atomic_json(directory / "latest_invocation.json", {**record, "cost_segment_file": str(path)})
        return record

    def _load(self, directory, spec):
        import torch
        manifest_path = directory / "commit.json"
        if not manifest_path.exists():
            return None
        manifest = json.loads(manifest_path.read_text())
        if manifest["training_id"] != spec.training_id:
            raise ValueError("Native artifact identity conflict")
        rejected = []
        for position, entry in enumerate((manifest.get("current"), manifest.get("previous"))):
            if not entry:
                continue
            p = directory / entry["file"]
            observed = sha256(p.read_bytes()).hexdigest() if p.exists() else None
            if observed == entry["sha256"]:
                payload = torch.load(p, map_location=next(self.adapter.model.parameters()).device, weights_only=False)
                if rejected:
                    receipt = {"training_id": spec.training_id, "recovered_from_previous": True,
                               "rejected_checkpoints": rejected, "recovered_file": entry["file"],
                               "recovered_sha256": observed, "recovered_episodes": payload["completed_episodes"],
                               "recovered_updates": payload["completed_updates"],
                               "repeat_boundary": "resume pending updates and repeat any episode after this valid checkpoint",
                               "observed_active_seconds_lower_bound": sum(payload["exclusive_cost"].values()),
                               "timing_gap": True, "missing_active_seconds": None,
                               "reason": "current checkpoint unavailable or hash mismatch; timing after previous valid boundary is unknown"}
                    receipt_path = directory / "recovery" / ("receipt_" + uuid4().hex + ".json")
                    atomic_json(receipt_path, receipt)
                    protected_path = directory / "recovery" / "protected_checkpoints.json"
                    protected = json.loads(protected_path.read_text()) if protected_path.exists() else []
                    protected = sorted(set(protected + [r["file"] for r in rejected]))
                    atomic_json(protected_path, protected)
                    payload["_recovery_receipt"] = str(receipt_path)
                    self._resume_valid_entry = deepcopy(entry)
                return payload
            rejected.append({"file": entry["file"], "expected_sha256": entry["sha256"],
                             "observed_sha256": observed, "reason": "missing" if observed is None else "hash_mismatch"})
        atomic_json(directory / "recovery" / ("blocked_" + uuid4().hex + ".json"),
                    {"training_id": spec.training_id, "recovered_from_previous": False,
                     "rejected_checkpoints": rejected, "status": "no_valid_checkpoint",
                     "timing_gap": True, "missing_active_seconds": None})
        raise ValueError("Neither native checkpoint is valid; preserve directory for recovery")

    def _checkpoint(self, directory, spec, payload):
        started_persistence = time.perf_counter()
        import torch
        sequence = payload["completed_episodes"] * (spec.updates_per_episode + 1) + payload["completed_updates"]
        name = f"checkpoint_{sequence:09d}_{uuid4().hex[:8]}.pt"
        path = directory / name
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        with temporary.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(temporary, path)
        current = {"file": name, "sha256": sha256(path.read_bytes()).hexdigest(),
                   "episodes": payload["completed_episodes"], "updates": payload["completed_updates"]}
        old = json.loads((directory / "commit.json").read_text()) if (directory / "commit.json").exists() else {}
        previous = getattr(self, "_resume_valid_entry", None) or old.get("current")
        self._resume_valid_entry = None
        if previous and previous["file"] == name:
            previous = old.get("previous")
        atomic_json(directory / "commit.json", {"training_id": spec.training_id, "current": current, "previous": previous,
                    "last_durable_commit": current["sha256"], "complete": payload["completed_episodes"] >= self._effective_episodes(spec) and payload["pending_updates"] == 0})
        # Retain all true/mutated traces, but only the current and preceding
        # learner states. Deleting older generated checkpoint files never
        # touches the shared historical source checkpoint.
        keep = {name, previous["file"] if previous else ""}
        protected_path = directory / "recovery" / "protected_checkpoints.json"
        if protected_path.exists():
            keep.update(json.loads(protected_path.read_text()))
        for obsolete in directory.glob("checkpoint_*.pt"):
            if obsolete.name not in keep:
                obsolete.unlink()
        if not spec.operators and payload["pending_updates"] == 0 and payload["completed_episodes"] in {max(1, spec.episodes // 4), max(1, spec.episodes // 2)}:
            import shutil
            prefix_name = f"prefix_{payload['completed_episodes']:06d}.pt"
            prefix_path = directory / prefix_name
            if not prefix_path.exists():
                shutil.copyfile(path, prefix_path)
                atomic_json(directory / (prefix_name + ".json"), {"file": prefix_name, "sha256": sha256(prefix_path.read_bytes()).hexdigest(), "training_id": spec.training_id, "episodes": payload["completed_episodes"], "prefix_identical": True})
        if getattr(self, "_cost_context", None) is not None:
            self._cost_context["persistence"] += time.perf_counter() - started_persistence
            self._cost_snapshot(directory, payload)
        self.progress(phase="native_checkpoint", training_id=spec.training_id, completed_episodes=payload["completed_episodes"],
                      completed_updates=payload["completed_updates"], last_durable_commit=current["sha256"])

    @staticmethod
    def _effective_episodes(spec):
        return min([spec.episodes] + [int(op["episodes"]) for op in spec.operators if op["name"] == "NEI"])

    def run(self, spec, reward_policy=None):
        directory = self.root / spec.training_id
        directory.mkdir(parents=True, exist_ok=True)
        latest_path = directory / "latest_invocation.json"
        preceding_invocation = json.loads(latest_path.read_text()) if latest_path.exists() else None
        self._resume_valid_entry = None
        self._cost_context = {"id": uuid4().hex, "training_id": spec.training_id, "started": time.perf_counter(),
                              "persistence": 0.0, "prepare": 0.0, "learning_before": {"self_play": 0.0, "optimization": 0.0}}
        atomic_json(directory / "spec.json", spec.identity)
        completed_path = directory / "completed.json"
        final_weights = directory / "final_weights.pt"
        if completed_path.exists() and final_weights.exists():
            import torch
            metadata = json.loads(completed_path.read_text())
            if metadata.get("training_id") != spec.training_id:
                raise ValueError("Finished training metadata has a different identity")
            if sha256(final_weights.read_bytes()).hexdigest() != metadata.get("final_weights_sha256"):
                raise ValueError("Finished inference weights failed verification")
            model = deepcopy(self.adapter.model)
            if any(op["name"] == "PAC" for op in spec.operators):
                _replace_relu(model)
            model.load_state_dict(torch.load(final_weights, map_location=next(model.parameters()).device, weights_only=True), strict=True)
            model.eval()
            self._cost_context["prepare"] = time.perf_counter() - self._cost_context["started"]
            invocation_cost = self._cost_snapshot(directory, complete=True, reused=True)
            return {**metadata, "model": model, "reused": True, "invocation_cost": invocation_cost,
                    "physical_training_cost_this_invocation": {"self_play": 0.0, "optimization": 0.0},
                    "reuse_route": "inference_weights_only_no_optimizer_or_replay_load"}
        state = self._load(directory, spec)
        if preceding_invocation and not preceding_invocation.get("complete", False) and state is not None:
            receipt_path = directory / "recovery" / ("interrupted_" + uuid4().hex + ".json")
            atomic_json(receipt_path, {"training_id": spec.training_id, "recovered_from_previous": False,
                "reason": "preceding invocation was not finalized; resumed last valid durable learner state",
                "preceding_cost_segment": preceding_invocation.get("cost_segment_file"),
                "observed_active_seconds_lower_bound": preceding_invocation.get("observed_wall_seconds_lower_bound"),
                "timing_gap": True, "missing_active_seconds": None,
                "recovered_episodes": state["completed_episodes"], "recovered_updates": state["completed_updates"],
                "repeat_boundary": "uncommitted episode/update work after the durable boundary may repeat"})
            state.setdefault("recovery_receipts", []).append(str(receipt_path))
        prefix_reuse = None
        if state is None and len(spec.operators) == 1 and spec.operators[0]["name"] == "NEI":
            import torch
            original = replace(spec, operators=())
            prefix_name = f"prefix_{self._effective_episodes(spec):06d}.pt"
            prefix = self.root / original.training_id / prefix_name
            prefix_manifest = prefix.with_name(prefix.name + ".json")
            if prefix.exists() and prefix_manifest.exists():
                receipt = json.loads(prefix_manifest.read_text())
                if receipt["training_id"] != original.training_id or sha256(prefix.read_bytes()).hexdigest() != receipt["sha256"]:
                    raise ValueError("Matched NEI prefix failed identity/hash verification")
                state = torch.load(prefix, map_location=next(self.adapter.model.parameters()).device, weights_only=False)
                if state["pending_updates"] or state["completed_episodes"] != self._effective_episodes(spec):
                    raise ValueError("NEI prefix is not an exact completed learning boundary")
                state["training_id"], state["spec"] = spec.training_id, spec.identity
                prefix_reuse = {"original_training_id": original.training_id, "prefix_sha256": receipt["sha256"], "exact_prefix": True}
        reused = bool(state is not None and state["completed_episodes"] >= self._effective_episodes(spec) and not state["pending_updates"])
        def save_episode(index, true_ep, train_ep):
            path = directory / f"episode_{index:06d}.json.gz"
            value = {"training_id": spec.training_id, "episode": index, "true": jsonable(true_ep), "training": jsonable(train_ep)}
            encoded = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
            if path.exists():
                if gzip.decompress(path.read_bytes()) != encoded:
                    raise ValueError("Conflicting native episode history; refusing overwrite")
                return
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(gzip.compress(encoded, mtime=0))
            os.replace(temporary, path)
        previous_cost = deepcopy(state["exclusive_cost"]) if state else {"self_play": 0.0, "optimization": 0.0}
        self._cost_context["learning_before"] = deepcopy(previous_cost)
        learner = MuZeroContinuation(spec, self.adapter.model, self.adapter.self_play, resume=state, progress=self.progress, deadline=getattr(self.adapter, "deadline", None))
        self._cost_context["prepare"] = time.perf_counter() - self._cost_context["started"]
        self._cost_snapshot(directory)
        try:
            result = learner.run(lambda p: self._checkpoint(directory, spec, p), save_episode, reward_policy)
        except SessionBudgetReached as pause:
            cost = self._cost_snapshot(directory, learner.state_dict(), complete=True, reused=False)
            atomic_json(directory / "session_pause.json", {"status": "paused_session_budget", "training_id": spec.training_id,
                "boundary": pause.details, "cost_segment": cost, "last_durable_commit": json.loads((directory / "commit.json").read_text())["current"]["sha256"],
                "timing_gap": False, "resume": "same configuration; pending work remains explicit"})
            pause.details.update(training_directory=str(directory), pause_receipt=str(directory / "session_pause.json"))
            raise
        result.update(directory=str(directory), reused=reused, prefix_reuse=prefix_reuse)
        import torch
        weights_tmp = directory / "final_weights.tmp"
        torch.save(result["model"].state_dict(), weights_tmp)
        os.replace(weights_tmp, directory / "final_weights.pt")
        result["final_weights_sha256"] = sha256((directory / "final_weights.pt").read_bytes()).hexdigest()
        result["physical_training_cost_this_invocation"] = {k: result["exclusive_cost"][k] - previous_cost.get(k, 0.0) for k in result["exclusive_cost"]}
        result["invocation_cost"] = self._cost_snapshot(directory, learner.state_dict(), complete=True, reused=reused)
        result["hardware"] = {"device": str(learner.device), "dtype": str(next(learner.model.parameters()).dtype), "torch_threads": torch.get_num_threads()}
        atomic_json(directory / "completed.json", {k: v for k, v in result.items() if k != "model"})
        return result

    def traces(self, training_id):
        directory = self.root / training_id
        commit = json.loads((directory / "commit.json").read_text())
        completed_episodes = int(commit["current"]["episodes"])
        for p in sorted(directory.glob("episode_*.json.gz")):
            index = int(p.stem.split("_")[-1].split(".")[0])
            if index >= completed_episodes:
                continue
            record = json.loads(gzip.decompress(p.read_bytes()))
            if record["training_id"] != training_id or record["episode"] != index:
                raise ValueError("Native trace identity conflict")
            yield record

    def training_history(self, training_id):
        """Export genuine clean continuation lineage for an explicitly named use.

        This does not certify suitability for guiding the historical checkpoint.
        A caller must identify continuation-subject or transfer-guidance scope.
        The source_checkpoint field denotes initialization ONLY; each row's
        update count locates the actual learning state used by that episode.
        """
        directory = self.root / training_id
        spec = json.loads((directory / "spec.json").read_text())
        if spec["operators"] or spec["reward_policy"] is not None or spec["env_parameters"]:
            raise ValueError("Only unmodified clean continuation histories enter this export")
        completed = json.loads((directory / "completed.json").read_text()) if (directory / "completed.json").exists() else {}
        rows = []
        for record in self.traces(training_id):
            ep = record["true"]
            provenance = ep.get("policy_provenance", {})
            rows.append({"start": ep["start"], "failure": bool(ep["terminated"][-1]),
                         "training_episode": record["episode"], "training_instance_id": training_id,
                         "source_checkpoint": spec["checkpoint_sha256"],
                         "source_checkpoint_role": "initialization_lineage_only_not_episode_weights",
                         "completed_updates_before_episode": provenance.get("completed_updates_before_episode"),
                         "seed": ep["seed"], "return": float(sum(ep["rewards"])),
                         "origin": "genuine_clean_weights_only_continuation"})
        return {"kind": "continuation_training_history", "training_instance_id": training_id,
                "origin_checkpoint_sha256": spec["checkpoint_sha256"],
                "final_weights_sha256": completed.get("final_weights_sha256"),
                "controller_id": spec["controller_id"], "rows": rows,
                "scope_gate": "must declare final-continuation-subject or transfer-guidance; not historical checkpoint training history",
                "per_episode_final_weights_claim": False}
