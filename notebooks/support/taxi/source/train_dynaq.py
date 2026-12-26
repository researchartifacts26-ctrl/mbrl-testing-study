"""Corrected Dyna-Q training with an observed model and episode checkpoints.

This creates a new identified subject. It never replaces the published Q-table.
Only real Taxi transitions populate the model; the environment's P table is not
read. Restarts occur between episodes, from an immutable committed batch.
"""

import argparse
import gzip
import importlib.metadata
import io
import json
import os
import platform
import re
import uuid
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np

from study_io import (BatchJournal, digest, file_hash, freeze_manifest, json_bytes,
                      stable_seed, utc_now, write_json)


CONTRACT = "dynaq-taxi-corrected-training-v1"
N_STATES, N_ACTIONS = 500, 6


def default_training_config():
    """Parameters recovered from the supplied baseline trainer, not its outcomes."""
    return {
        "training_id": "taxi_dynaq_retrained_v1",
        "environment": "Taxi-v3", "episodes": 8000, "horizon": 200,
        "alpha": 0.1, "gamma": 0.99, "planning_steps": 20,
        "epsilon_start": 1.0, "epsilon_end": 0.01, "epsilon_decay_episodes": 4000,
        "q_initial_value": 0.0, "q_dtype": "float32",
        "training_seeds": [42] + [stable_seed(42, "dynaq_training", i) for i in range(2, 11)],
        "checkpoint_every": 25, "checkpoint_seconds": 60,
    }


def validate_config(config):
    expected = set(default_training_config())
    if set(config) != expected:
        raise ValueError(f"Training configuration fields must be {sorted(expected)}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config["training_id"]):
        raise ValueError("training_id must contain only letters, digits, underscores and hyphens")
    if config["environment"] != "Taxi-v3" or config["q_dtype"] != "float32":
        raise ValueError("This trainer is defined for Taxi-v3 with float32 Q values")
    for key in ("episodes", "horizon", "epsilon_decay_episodes", "checkpoint_every", "checkpoint_seconds"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    n = config["planning_steps"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("planning_steps must be a nonnegative integer")
    for key in ("alpha", "gamma", "epsilon_start", "epsilon_end", "q_initial_value"):
        if isinstance(config[key], bool) or not isinstance(config[key], (int, float)) or not np.isfinite(config[key]):
            raise ValueError(f"{key} must be a finite number")
    if not 0 < config["alpha"] <= 1 or not 0 <= config["gamma"] < 1:
        raise ValueError("Require 0 < alpha <= 1 and 0 <= gamma < 1")
    if not 0 < config["epsilon_end"] <= config["epsilon_start"] <= 1:
        raise ValueError("Require 0 < epsilon_end <= epsilon_start <= 1")
    if config["q_initial_value"] != 0:
        raise ValueError("This identified training condition uses the source's zero initialization")
    seeds = config["training_seeds"]
    if (not isinstance(seeds, list) or not seeds or len(seeds) != len(set(seeds)) or
            any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32 for s in seeds)):
        raise ValueError("training_seeds must contain distinct nonnegative 32-bit integers")


def q_update(q, state, action, reward, next_state, terminated, alpha, gamma):
    """Use the same terminal-aware one-step target for real and modeled experience."""
    before = float(q[state, action])
    target = float(reward) if terminated else float(reward) + gamma * float(np.max(q[next_state]))
    error = target - before
    q[state, action] = before + alpha * error
    return {"q_before": before, "td_target": target, "td_error": error,
            "q_after_direct_update": float(q[state, action])}


class DynaQTrainer:
    def __init__(self, config, seed):
        validate_config(config)
        if seed not in config["training_seeds"]:
            raise ValueError("The run seed is absent from the declared training population")
        self.config = deepcopy(config)
        self.seed = int(seed)
        self.q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float32)
        self.model_next_state = np.full((N_STATES, N_ACTIONS), -1, dtype=np.int16)
        self.model_reward = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.model_terminated = np.zeros((N_STATES, N_ACTIONS), dtype=bool)
        self.observation_counts = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
        self.planning_counts = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
        self.observed_pairs = []
        self.action_rng = np.random.default_rng(stable_seed(seed, "dynaq_acting"))
        self.planning_rng = np.random.default_rng(stable_seed(seed, "dynaq_planning"))
        self.epsilon = float(config["epsilon_start"])
        self.epsilon_decay = (config["epsilon_end"] / config["epsilon_start"]) ** (1 / config["epsilon_decay_episodes"])
        self.completed_episodes = 0
        self.real_steps = 0
        self.planning_updates = 0
        self.planning_terminal_updates = 0
        self.episode_active = False
        self.env = gym.make(config["environment"], max_episode_steps=config["horizon"])
        if (self.env.observation_space.n, self.env.action_space.n) != (N_STATES, N_ACTIONS):
            self.env.close()
            raise ValueError("The Taxi observation/action domain has changed")
        observation, _ = self.env.reset(seed=self.seed)
        self.environment_boundary = self._boundary(observation, 0, None, False, False)

    def _boundary(self, observation, steps, action, terminated, truncated):
        return {"observation": int(observation), "elapsed_steps": int(steps),
                "last_action": action, "terminated": bool(terminated), "truncated": bool(truncated),
                "rng_state": deepcopy(self.env.unwrapped.np_random.bit_generator.state),
                "next_episode_resets_with_explicit_seed": True}

    def observe(self, state, action, reward, next_state, terminated):
        """Learn from one supplied real transition; truncation is not a model terminal."""
        outcome = q_update(self.q, state, action, reward, next_state, terminated,
                           self.config["alpha"], self.config["gamma"])
        if self.observation_counts[state, action] == 0:
            self.observed_pairs.append(int(state * N_ACTIONS + action))
        self.model_next_state[state, action] = next_state
        self.model_reward[state, action] = reward
        self.model_terminated[state, action] = terminated
        self.observation_counts[state, action] += 1
        self.real_steps += 1
        return outcome

    def plan(self, updates=None):
        """Read the learned model for uniformly sampled previously observed pairs."""
        updates = self.config["planning_steps"] if updates is None else updates
        if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
            raise ValueError("Planning updates must be a nonnegative integer")
        if not self.observed_pairs:
            return
        for _ in range(updates):
            pair = self.observed_pairs[int(self.planning_rng.integers(len(self.observed_pairs)))]
            state, action = divmod(pair, N_ACTIONS)
            terminated = bool(self.model_terminated[state, action])
            q_update(self.q, state, action, float(self.model_reward[state, action]),
                     int(self.model_next_state[state, action]), terminated,
                     self.config["alpha"], self.config["gamma"])
            self.planning_counts[state, action] += 1
            self.planning_updates += 1
            self.planning_terminal_updates += int(terminated)

    def train_episode(self):
        if self.episode_active:
            raise RuntimeError("An interrupted episode must be discarded; reload the last checkpoint")
        if self.completed_episodes >= self.config["episodes"]:
            raise StopIteration("Training is complete")
        self.episode_active = True
        started, cpu_started = perf_counter(), process_time()
        episode = self.completed_episodes
        reset_seed = self.seed + episode
        state, _ = self.env.reset(seed=reset_seed)
        initial_state = int(state)
        epsilon = self.epsilon
        planning_before = self.planning_updates
        terminal_planning_before = self.planning_terminal_updates
        trace = []
        for _ in range(self.config["horizon"]):
            state = int(state)
            explore = self.action_rng.random() < epsilon
            action = int(self.action_rng.integers(N_ACTIONS)) if explore else int(np.argmax(self.q[state]))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            update = self.observe(state, action, float(reward), int(next_state), bool(terminated))
            self.plan()
            trace.append({"state": state, "action": action, "next_state": int(next_state),
                          "reward": float(reward), "terminated": bool(terminated),
                          "truncated": bool(truncated), "exploratory_action": bool(explore), **update})
            state = int(next_state)
            if terminated or truncated:
                break
        self.completed_episodes += 1
        self.epsilon = max(self.config["epsilon_end"], self.epsilon * self.epsilon_decay)
        self.environment_boundary = self._boundary(state, len(trace), action, terminated, truncated)
        self.episode_active = False
        return {"execution_index": episode, "training_episode": episode + 1,
                "record_scope": "corrected_agent_training_not_framework_evaluation",
                "seed": self.seed, "reset_seed": reset_seed,
                "initial_state": initial_state, "end_state": int(state),
                "epsilon": epsilon, "epsilon_next": self.epsilon,
                "return": float(sum(t["reward"] for t in trace)), "steps": len(trace),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "trajectory": trace, "observed_model_pairs": len(self.observed_pairs),
                "planning_updates": self.planning_updates - planning_before,
                "planning_terminal_updates": self.planning_terminal_updates - terminal_planning_before,
                "training_seconds": perf_counter() - started,
                "training_cpu_seconds": process_time() - cpu_started}

    def state_dict(self):
        if self.episode_active:
            raise RuntimeError("Only completed episode boundaries can be checkpointed")
        return {"schema_version": 1, "contract": CONTRACT, "config": deepcopy(self.config),
                "seed": self.seed, "phase": "between_episodes",
                "q": self.q.tolist(), "model_next_state": self.model_next_state.tolist(),
                "model_reward": self.model_reward.tolist(),
                "model_terminated": self.model_terminated.tolist(),
                "observation_counts": self.observation_counts.tolist(),
                "planning_counts": self.planning_counts.tolist(),
                "observed_pairs": list(self.observed_pairs),
                "completed_episodes": self.completed_episodes, "epsilon": self.epsilon,
                "real_steps": self.real_steps, "planning_updates": self.planning_updates,
                "planning_terminal_updates": self.planning_terminal_updates,
                "action_rng": deepcopy(self.action_rng.bit_generator.state),
                "planning_rng": deepcopy(self.planning_rng.bit_generator.state),
                "environment_boundary": deepcopy(self.environment_boundary),
                "next_reset_seed": self.seed + self.completed_episodes}

    def load_state(self, state):
        if (state.get("schema_version"), state.get("contract"), state.get("phase")) != (1, CONTRACT, "between_episodes"):
            raise ValueError("Unsupported Dyna-Q checkpoint contract or boundary")
        if state["config"] != self.config or state["seed"] != self.seed:
            raise ValueError("Checkpoint settings or seed differ from this training run")
        arrays = {}
        types = {"q": np.float32, "model_next_state": np.int16, "model_reward": np.float64,
                 "model_terminated": bool, "observation_counts": np.int64, "planning_counts": np.int64}
        for name, dtype in types.items():
            raw = np.asarray(state[name])
            if raw.shape != (N_STATES, N_ACTIONS) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid checkpoint array: {name}")
            if name in {"model_next_state", "observation_counts", "planning_counts"}:
                if not np.issubdtype(raw.dtype, np.integer):
                    raise ValueError(f"Checkpoint {name} must contain integers")
            if name == "model_terminated" and raw.dtype != np.dtype(bool):
                raise ValueError("Checkpoint terminal flags must be boolean")
            if name == "model_next_state" and (np.any(raw < -1) or np.any(raw >= N_STATES)):
                raise ValueError("Checkpoint next states are outside the Taxi domain")
            if name in {"observation_counts", "planning_counts"} and (
                    np.any(raw < 0) or np.any(raw > np.iinfo(np.int64).max)):
                raise ValueError("Checkpoint counts are out of range")
            arrays[name] = raw.astype(dtype)
            if not np.isfinite(arrays[name]).all():
                raise ValueError(f"Checkpoint {name} is not representable in its declared dtype")
        counts, planning = arrays["observation_counts"], arrays["planning_counts"]
        seen = counts > 0
        pairs = state["observed_pairs"]
        if (np.any(counts < 0) or np.any(planning < 0) or
                any(isinstance(p, bool) or not isinstance(p, int) for p in pairs) or
                len(pairs) != len(set(pairs)) or set(pairs) != set(np.flatnonzero(seen))):
            raise ValueError("Checkpoint observed-pair registry or counts are inconsistent")
        next_states = arrays["model_next_state"]
        if (np.any(next_states[~seen] != -1) or np.any(next_states[seen] < 0) or
                np.any(next_states[seen] >= N_STATES) or np.any(planning[~seen])):
            raise ValueError("Checkpoint model contains an unknown or out-of-domain transition")
        for key in ("completed_episodes", "real_steps", "planning_updates", "planning_terminal_updates"):
            if isinstance(state[key], bool) or not isinstance(state[key], int) or state[key] < 0:
                raise ValueError(f"Invalid training progress: {key}")
        if (state["completed_episodes"] > self.config["episodes"] or
                state["real_steps"] != int(counts.sum()) or
                state["planning_updates"] != int(planning.sum()) or
                state["planning_terminal_updates"] > state["planning_updates"] or
                state["next_reset_seed"] != self.seed + state["completed_episodes"]):
            raise ValueError("Checkpoint progress does not match its learned state")
        epsilon = state["epsilon"]
        if not np.isfinite(epsilon) or not self.config["epsilon_end"] <= epsilon <= self.config["epsilon_start"]:
            raise ValueError("Invalid saved exploration state")
        for name, value in arrays.items():
            setattr(self, name, value)
        self.observed_pairs = list(pairs)
        for key in ("completed_episodes", "real_steps", "planning_updates", "planning_terminal_updates", "epsilon"):
            setattr(self, key, state[key])
        self.action_rng.bit_generator.state = deepcopy(state["action_rng"])
        self.planning_rng.bit_generator.state = deepcopy(state["planning_rng"])
        self.environment_boundary = deepcopy(state["environment_boundary"])
        # No step is taken from the last episode: train_episode resets with the
        # explicit next seed. Save/restore the environment RNG for provenance.
        self.env.unwrapped.np_random.bit_generator.state = deepcopy(self.environment_boundary["rng_state"])
        self.episode_active = False

    def close(self):
        self.env.close()


def training_runtime():
    hardware = {"machine": platform.machine(), "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "threads": {key: os.environ.get(key) for key in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        hardware["processor"] = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                                      if line.startswith("model name")), hardware["processor"])
    return {"python": platform.python_version(), "hardware": hardware, "hardware_id": digest(hardware),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "gymnasium")}}


def guard_original_folder(original, output):
    original, output = Path(original).resolve(), Path(output).resolve()
    if original == output or original in output.parents or output in original.parents:
        raise ValueError("Training outputs must be separate from the original-agent folder")


def prepare_training(project, config):
    validate_config(config)
    project = Path(project)
    original = project / "agents/dynaq/taxi/original"
    q_path = original / "dynaq_q.npy"
    if not q_path.is_file():
        raise FileNotFoundError("Copy and inventory the published agent before creating a new training condition")
    config_destination = project / "configs" / f"{config['training_id']}.json"
    guard_original_folder(original, config_destination)
    if config_destination.exists() and json.loads(config_destination.read_text()) != config:
        raise FileExistsError("A different configuration already uses this training ID; choose a new ID")
    config_path = original / "dynaq_config.json"
    original_config = json.loads(config_path.read_text()) if config_path.exists() else None
    runtime = training_runtime()
    definition = {"schema_version": 1, "contract": CONTRACT, "config": deepcopy(config),
                  "python": runtime["python"], "packages": runtime["packages"],
                  "published_q_sha256": file_hash(q_path),
                  "published_config_sha256": file_hash(config_path) if config_path.exists() else None,
                  "published_config": original_config,
                  "source_hashes": {name: file_hash(Path(__file__).parent / name)
                                    for name in ("train_dynaq.py", "study_io.py")},
                  "model_source": "Only observed real Taxi transitions; last observed deterministic outcome",
                  "planning_sampling": "Uniform over previously observed state-action pairs",
                  "termination": "No bootstrap on terminated; bootstrap on externally truncated transitions",
                  "inference": "Unmasked argmax, first-index tie breaking; training adds epsilon exploration",
                  "subject_relationship": "New corrected training subject; published Q is provenance only",
                  "checkpoint_boundary": "Between episodes; unfinished batches are replayed",
                  "unit": "Independently trained agent, distinct from a tester repetition"}
    root = project / "results/training/taxi/dynaq" / config["training_id"]
    target = project / "agents/dynaq/taxi/retrained" / config["training_id"]
    guard_original_folder(original, root)
    guard_original_folder(original, target)
    manifest = freeze_manifest(root / "manifest.json", definition)
    snapshot = project / "artifacts/source" / manifest["fingerprint"]
    guard_original_folder(original, snapshot)
    for name, expected in definition["source_hashes"].items():
        write_verified_file(snapshot / name, (Path(__file__).parent / name).read_bytes())
        if file_hash(snapshot / name) != expected:
            raise ValueError("Training source changed during its snapshot")
    write_json(config_destination, config)
    return root, target, manifest, runtime


def write_verified_file(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"A different immutable training artifact exists: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if path.read_bytes() != data:
        raise OSError(f"Training artifact verification failed: {path}")


def export_agent(target, manifest, run, journal):
    """Export a completed learned subject; the journal remains the restart record."""
    if not journal.complete:
        raise ValueError("Only a completed training run is exported as a trained agent")
    target = Path(target) / f"run_{run:02d}"
    payload = {"schema_version": 1, "training_fingerprint": manifest["fingerprint"],
               "run": run, "last_training_batch_sha256": journal.previous_hash,
               "state": journal.last_state}
    checkpoint = gzip.compress(json_bytes({"sha256": digest(payload), "payload": payload}), mtime=0)
    write_verified_file(target / "dynaq_checkpoint.json.gz", checkpoint)
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(journal.last_state["q"], dtype=np.float32), allow_pickle=False)
    write_verified_file(target / "dynaq_q.npy", buffer.getvalue())
    configuration = {"training_fingerprint": manifest["fingerprint"], "run": run,
                     "seed": journal.last_state["seed"], "config": journal.last_state["config"],
                     "completed_episodes": journal.next_index,
                     "mean_train_return_last_100": float(np.mean([e["return"] for e in journal.events()[-100:]])),
                     "planning_updates": journal.last_state["planning_updates"],
                     "model_observed_pairs": len(journal.last_state["observed_pairs"])}
    write_verified_file(target / "dynaq_config.json", json_bytes(configuration))
    exports = {name: file_hash(target / name)
               for name in ("dynaq_checkpoint.json.gz", "dynaq_q.npy", "dynaq_config.json")}
    write_verified_file(target / "agent_manifest.json", json_bytes({
        "training_fingerprint": manifest["fingerprint"], "files": exports,
        "published_checkpoint_replaced": False,
        "scope": "New trained Q and learned model; this is not an internal-fault experiment."}))
    return target


def read_checkpoint(path):
    """Read the data-only complete checkpoint; no pickle or executable object loads."""
    envelope = json.loads(gzip.decompress(Path(path).read_bytes()))
    payload = envelope["payload"]
    if envelope["sha256"] != digest(payload) or payload.get("schema_version") != 1:
        raise ValueError("Invalid or corrupted Dyna-Q checkpoint")
    state = payload["state"]
    trainer = DynaQTrainer(state["config"], state["seed"])
    try:
        trainer.load_state(state)
    finally:
        trainer.close()
    return payload


def run_training_run(root, target, manifest, runtime, run, max_new_episodes=None):
    config = manifest["definition"]["config"]
    if isinstance(run, bool) or not isinstance(run, int) or not 1 <= run <= len(config["training_seeds"]):
        raise ValueError("run must identify one of the configured training seeds")
    if max_new_episodes is not None and (isinstance(max_new_episodes, bool) or
            not isinstance(max_new_episodes, int) or max_new_episodes <= 0):
        raise ValueError("max_new_episodes must be a positive integer or None")
    seed = config["training_seeds"][run - 1]
    identity = {"fingerprint": manifest["fingerprint"], "run": run, "seed": seed,
                "condition": "retrained_corrected", "record_unit": "training_episode"}
    directory = Path(root) / f"run_{run:02d}"
    started, cpu_started = perf_counter(), process_time()
    invocation_id = uuid.uuid4().hex
    invocation = directory / "invocations" / invocation_id
    write_json(invocation.with_suffix(".started.json"), {
        "identity": identity, "started_at": utc_now(), "runtime": runtime})
    journal = None
    trainer = None
    pending = []
    status, error = "error", None
    before = 0
    save_seconds = 0.0
    try:
        journal = BatchJournal(directory, identity)
        before = journal.next_index
        if before > config["episodes"] or (before == config["episodes"] and not journal.complete):
            raise ValueError("Training episode count and completion marker are inconsistent")
        if journal.complete:
            if before != config["episodes"]:
                raise ValueError("A complete training checkpoint has the wrong episode count")
            artifact = export_agent(target, manifest, run, journal)
            status = "complete"
            return {"run": run, "seed": seed, "status": status, "completed_episodes": before,
                    "new_episodes": 0, "agent_directory": str(artifact)}
        trainer = DynaQTrainer(config, seed)
        if journal.last_state is not None:
            trainer.load_state(journal.last_state)
        if trainer.completed_episodes != journal.next_index:
            raise ValueError("Training records and saved model progress disagree")
        last_save = perf_counter()
        while trainer.completed_episodes < config["episodes"]:
            pending.append(trainer.train_episode())
            reached_limit = (max_new_episodes is not None and
                             trainer.completed_episodes - before >= max_new_episodes)
            complete = trainer.completed_episodes == config["episodes"]
            if (len(pending) >= config["checkpoint_every"] or complete or reached_limit or
                    perf_counter() - last_save >= config["checkpoint_seconds"]):
                saving = perf_counter()
                journal.commit(pending, trainer.state_dict(), complete,
                               "configured_training_complete" if complete else None,
                               invocation_id, runtime["hardware_id"])
                save_seconds += perf_counter() - saving
                pending = []
                last_save = perf_counter()
                if complete or reached_limit or journal.next_index % (10 * config["checkpoint_every"]) == 0:
                    print(f"Training run {run:02d}, seed {seed}: {journal.next_index}/{config['episodes']} episodes saved", flush=True)
            if reached_limit:
                break
        status = "complete" if journal.complete else "paused"
        artifact = export_agent(target, manifest, run, journal) if journal.complete else None
        return {"run": run, "seed": seed, "status": status,
                "completed_episodes": journal.next_index, "new_episodes": journal.next_index - before,
                "agent_directory": str(artifact) if artifact else None}
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if trainer is not None:
            trainer.close()
        committed = journal.next_index if journal is not None else before
        completed = trainer.completed_episodes if trainer is not None else committed
        write_json(invocation.with_suffix(".finished.json"), {
            "identity": identity, "finished_at": utc_now(), "status": status, "error": error,
            "hardware_id": runtime["hardware_id"], "committed_before": before,
            "committed_after": committed, "uncommitted_completed_episodes": max(0, completed - committed),
            "episode_was_interrupted": bool(trainer is not None and trainer.episode_active),
            "wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_started,
            "checkpoint_seconds": save_seconds, "timing_complete": status in {"complete", "paused"}})


def train_campaign(project, config, max_new_episodes=None, run=None):
    root, target, manifest, runtime = prepare_training(project, config)
    q_path = Path(project) / "agents/dynaq/taxi/original/dynaq_q.npy"
    config_path = q_path.with_name("dynaq_config.json")
    original_hashes = {p: file_hash(p) for p in (q_path, config_path) if p.exists()}
    results = []
    remaining = max_new_episodes
    runs = [run] if run is not None else range(1, len(config["training_seeds"]) + 1)
    try:
        for index in runs:
            result = run_training_run(root, target, manifest, runtime, index, remaining)
            results.append(result)
            if remaining is not None:
                remaining -= result["new_episodes"]
                if remaining <= 0:
                    break
    finally:
        if any(file_hash(path) != expected for path, expected in original_hashes.items()):
            raise RuntimeError("The original-agent files changed during training; preserve both conditions")
    write_json(root / "last_invocation_summary.json", {
        "training_fingerprint": manifest["fingerprint"], "finished_at": utc_now(), "runs": results,
        "scope": "New corrected training population; no framework detection or injected-fault results."})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-config", "train"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--max-new-episodes", type=int)
    parser.add_argument("--run", type=int, help="One configured training repetition; omit for all seeds")
    args = parser.parse_args()
    if args.command == "write-config":
        config = default_training_config()
        path = args.config or args.project / "configs" / f"{config['training_id']}.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError("A different training configuration already exists; choose another file or training ID")
        write_json(path, config)
        print("Training configuration saved:", path)
        return
    if args.config is None:
        parser.error("train requires --config")
    config = json.loads(args.config.read_text())
    result = train_campaign(args.project, config, args.max_new_episodes, args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
