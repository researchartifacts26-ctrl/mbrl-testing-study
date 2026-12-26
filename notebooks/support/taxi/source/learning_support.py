"""Actual Dyna-Q learning, source-defined mutations and resumable data collection.

The published checkpoint is never modified. A new learner's transition model
is populated only by real simulator experience (or by an explicitly recorded
training mutation). Full arrays, random states and episode progress are saved.
"""

import gzip
import io
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from experiment_core import environment_settings, transformed_reward
from study_io import BatchJournal, digest, json_bytes, stable_seed, write_json
from taxi_task import classify
from train_dynaq import DynaQTrainer, default_training_config, write_verified_file


TRAINING_OPERATORS = ("reward_noise", "mangled", "random_transition", "repeat_transition",
                      "no_discount", "missing_terminal", "missing_state_update",
                      "model_transition_repeat", "model_reward_sign", "model_premature_terminal",
                      "model_missed_terminal", "planner_successor_min")


def select_action(q, state, epsilon, rng, return_explored=False):
    """Epsilon-greedy action selection used by training and FS policy checks."""
    explore = bool(rng.random() < epsilon)
    action = int(rng.integers(6)) if explore else int(np.argmax(q[state]))
    return (action, explore) if return_explored else action


def subject_q_update(q, state, action, reward, next_state, terminated, alpha, gamma,
                     mutation=None, planning=False):
    """The learner's actual update, also called by the independent FS assay."""
    operator = (mutation or {}).get("operator")
    factor = 1.0 if operator == "no_discount" else gamma
    terminal = False if operator == "missing_terminal" else bool(terminated)
    before = float(q[state, action])
    reduce = np.min if planning and operator == "planner_successor_min" else np.max
    target = float(reward) if terminal else float(reward) + factor * float(reduce(q[next_state]))
    error = target - before
    q[state, action] = before + alpha * error
    return {"q_before": before, "td_target": target, "td_error": error,
            "q_after_direct_update": float(q[state, action])}


class StudyLearner(DynaQTrainer):
    def __init__(self, config, seed, mutation=None, environment=None, reward_policy=None):
        super().__init__(config, seed)
        self.mutation = deepcopy(mutation or {})
        operator = self.mutation.get("operator")
        if operator is not None and operator not in TRAINING_OPERATORS:
            raise ValueError(f"Unknown training mutation: {operator}")
        self.environment = environment_settings(environment)
        self.reward_policy = deepcopy(reward_policy)
        if reward_policy is not None:
            if reward_policy.get("kind") != "table":
                raise ValueError("F-Oracle reward policies must be explicit state-action tables")
            table = np.asarray(reward_policy["values"], dtype=float)
            if table.shape != (500, 6) or not np.isfinite(table).all():
                raise ValueError("Reward table must have shape (500,6) and finite entries")
            self.reward_table = table
        else:
            self.reward_table = None
        self.mutation_rng = np.random.default_rng(stable_seed(seed, "training_mutation"))
        self.environment_rng = np.random.default_rng(stable_seed(seed, "training_environment"))
        self.transition_buffer = []
        self.previous_transition = None
        self.mutation_activations = self.mutation_effects = 0
        self.planning_mutation_activations = self.planning_mutation_effects = 0
        self.snapshot_every = 400

    def observe(self, state, action, reward, next_state, terminated):
        actual = (float(reward), int(next_state), bool(terminated))
        learned_reward, learned_next, learned_terminal = actual
        operator = self.mutation.get("operator")
        probability = float(self.mutation.get("probability", 1.0))
        if not 0 <= probability <= 1:
            raise ValueError("Mutation probability must lie in [0, 1]")
        active = (operator is not None and operator != "planner_successor_min" and
                  self.mutation_rng.random() < probability)
        if active:
            self.mutation_activations += 1
            if operator == "reward_noise":
                learned_reward += float(self.mutation_rng.normal(0, abs(reward) *
                                        float(self.mutation.get("sigma_fraction", 0.1))))
            elif operator in {"mangled", "random_transition"} and self.transition_buffer:
                # Both fields are from the same buffered transition only for Ra.
                first = self.transition_buffer[int(self.mutation_rng.integers(len(self.transition_buffer)))]
                second = (self.transition_buffer[int(self.mutation_rng.integers(len(self.transition_buffer)))]
                          if operator == "mangled" else first)
                learned_reward, learned_next = first[0], second[1]
            elif operator == "repeat_transition" and self.previous_transition is not None:
                learned_reward, learned_next = self.previous_transition[:2]
            elif operator == "missing_terminal":
                learned_terminal = False
            elif operator == "missing_state_update":
                learned_next = int(state)
        used_mutation = self.mutation if active else None
        correct_target = actual[0] if actual[2] else actual[0] + self.config["gamma"] * float(np.max(self.q[actual[1]]))
        correct_after = float(np.float32(float(self.q[state, action]) + self.config["alpha"] *
                                        (correct_target - float(self.q[state, action]))))
        update = subject_q_update(self.q, state, action, learned_reward, learned_next, learned_terminal,
                                  self.config["alpha"], self.config["gamma"], mutation=used_mutation)
        if self.observation_counts[state, action] == 0:
            self.observed_pairs.append(int(state * 6 + action))
        model_next, model_reward, model_terminal = learned_next, learned_reward, learned_terminal
        # MBRL-specific faults affect the learned model only. Direct TD updates
        # above still use real experience, so the affected component is isolated.
        if active:
            if operator == "model_transition_repeat" and not terminated:
                model_next = int(state)
            elif operator == "model_reward_sign":
                model_reward = -float(learned_reward)
            elif operator == "model_premature_terminal" and not terminated:
                model_terminal = True
            elif operator == "model_missed_terminal":
                model_terminal = False
        self.model_next_state[state, action] = model_next
        self.model_reward[state, action] = model_reward
        self.model_terminated[state, action] = model_terminal
        self.observation_counts[state, action] += 1
        self.real_steps += 1
        different = (learned_reward, learned_next, learned_terminal) != actual or (
            model_reward, model_next, model_terminal) != actual
        self.mutation_effects += int(different or update["q_after_direct_update"] != correct_after)
        self.previous_transition = actual
        self.transition_buffer.append(list(actual))
        limit = int(self.mutation.get("buffer_size", 1000))
        if len(self.transition_buffer) > limit:
            self.transition_buffer.pop(0)
        return {**update, "learning_reward": learned_reward, "learning_next_state": learned_next,
                "learning_terminated": learned_terminal, "model_next_state_written": model_next,
                "model_reward_written": model_reward, "model_terminated_written": model_terminal,
                "mutation_activated": active, "mutation_changed_experience": bool(different),
                "correct_direct_target_at_same_q": correct_target,
                "direct_float32_update_changed": update["q_after_direct_update"] != correct_after}

    def plan(self, updates=None):
        updates = self.config["planning_steps"] if updates is None else updates
        if not self.observed_pairs:
            return
        for _ in range(updates):
            pair = self.observed_pairs[int(self.planning_rng.integers(len(self.observed_pairs)))]
            state, action = divmod(pair, 6)
            terminal = bool(self.model_terminated[state, action])
            operator = self.mutation.get("operator")
            update_operator = operator in {"no_discount", "missing_terminal", "planner_successor_min"}
            active = (update_operator and self.mutation_rng.random() < float(self.mutation.get("probability", 1.0)))
            correct_target = float(self.model_reward[state, action])
            if not terminal:
                correct_target += self.config["gamma"] * float(np.max(self.q[self.model_next_state[state, action]]))
            old = float(self.q[state, action])
            correct_after = float(np.float32(old + self.config["alpha"] * (correct_target - old)))
            subject_q_update(self.q, state, action, float(self.model_reward[state, action]),
                             int(self.model_next_state[state, action]), terminal,
                             self.config["alpha"], self.config["gamma"], self.mutation if active else None, planning=True)
            self.planning_mutation_activations += int(active and (operator != "planner_successor_min" or not terminal))
            self.planning_mutation_effects += int(active and float(self.q[state, action]) != correct_after)
            self.planning_counts[state, action] += 1
            self.planning_updates += 1
            self.planning_terminal_updates += int(terminal)

    def train_episode(self):
        if self.episode_active:
            raise RuntimeError("Reload the committed checkpoint after an interrupted episode")
        if self.completed_episodes >= self.config["episodes"]:
            raise StopIteration
        self.episode_active = True
        started, cpu = perf_counter(), process_time()
        episode, epsilon = self.completed_episodes, self.epsilon
        reset_seed = (self.seed + episode) % (2**32)
        state, _ = self.env.reset(seed=reset_seed)
        start = int(state)
        planning_before, activations_before = self.planning_updates, self.mutation_activations
        trace = []
        for _ in range(self.config["horizon"]):
            state = int(state)
            action, explore = select_action(self.q, state, epsilon, self.action_rng, return_explored=True)
            executed_action = action
            if self.environment_rng.random() < self.environment["slip_probability"]:
                executed_action = int(self.environment_rng.integers(6))
            successor, base_reward, terminated, truncated, _ = self.env.step(executed_action)
            environment_reward = transformed_reward(base_reward, self.environment)
            learning_reward = (float(self.reward_table[state, action]) if self.reward_table is not None
                               else environment_reward)
            update = self.observe(state, action, learning_reward, int(successor), bool(terminated))
            self.plan()
            trace.append({"state": state, "action": int(executed_action), "selected_action": action,
                          "next_state": int(successor), "reward": float(base_reward),
                          "training_reward": learning_reward, "environment_reward": environment_reward,
                          "terminated": bool(terminated), "truncated": bool(truncated),
                          "exploratory_action": bool(explore), **update})
            state = int(successor)
            if terminated or truncated:
                break
        self.completed_episodes += 1
        self.epsilon = max(self.config["epsilon_end"], epsilon * self.epsilon_decay)
        self.environment_boundary = self._boundary(state, len(trace), executed_action, terminated, truncated)
        self.episode_active = False
        outcome = classify(trace, "policy_episode", self.config["horizon"])
        return {"execution_index": episode, "training_episode": episode, "initial_state": start,
                "start_state": start, "end_state": state, "seed": self.seed, "reset_seed": reset_seed,
                "epsilon": epsilon, "epsilon_next": self.epsilon, "steps": len(trace),
                "return": float(sum(t["reward"] for t in trace)),
                "training_return": float(sum(t["training_reward"] for t in trace)),
                "trajectory": trace, "outcome": outcome, "record_type": "training_episode",
                "terminated": bool(terminated), "truncated": bool(truncated),
                "planning_updates": self.planning_updates - planning_before,
                "mutation_activations": self.mutation_activations - activations_before,
                "training_seconds": perf_counter() - started, "training_cpu_seconds": process_time() - cpu}

    def state_dict(self):
        state = super().state_dict()
        state["study_learner"] = {"mutation": deepcopy(self.mutation), "environment": self.environment,
                                 "reward_policy": self.reward_policy,
                                 "mutation_rng": deepcopy(self.mutation_rng.bit_generator.state),
                                 "environment_rng": deepcopy(self.environment_rng.bit_generator.state),
                                 "transition_buffer": self.transition_buffer,
                                 "previous_transition": self.previous_transition,
                                 "mutation_activations": self.mutation_activations,
                                 "mutation_effects": self.mutation_effects,
                                 "planning_mutation_activations": self.planning_mutation_activations,
                                 "planning_mutation_effects": self.planning_mutation_effects}
        return state

    def load_state(self, state):
        super().load_state(state)
        extra = state["study_learner"]
        if (extra["mutation"], extra["environment"], extra["reward_policy"]) != (
                self.mutation, self.environment, self.reward_policy):
            raise ValueError("The restored learner has different interventions")
        self.mutation_rng.bit_generator.state = deepcopy(extra["mutation_rng"])
        self.environment_rng.bit_generator.state = deepcopy(extra["environment_rng"])
        self.transition_buffer = deepcopy(extra["transition_buffer"])
        self.previous_transition = extra["previous_transition"]
        self.mutation_activations, self.mutation_effects = extra["mutation_activations"], extra["mutation_effects"]
        self.planning_mutation_activations = extra.get("planning_mutation_activations", 0)
        self.planning_mutation_effects = extra.get("planning_mutation_effects", 0)

    def initialize_from(self, state):
        # Continuation starts from the full learned subject, but the new trial
        # has its own episode count and RNGs. Provenance retains both identities.
        for name in ("q", "model_next_state", "model_reward", "model_terminated",
                     "observation_counts", "planning_counts"):
            destination = getattr(self, name)
            value = np.asarray(state[name], dtype=destination.dtype)
            if value.shape != destination.shape:
                raise ValueError("Continuation checkpoint array has the wrong shape")
            destination[:] = value
        self.observed_pairs = list(state["observed_pairs"])
        self.real_steps = int(self.observation_counts.sum())
        self.planning_updates = int(self.planning_counts.sum())
        self.planning_terminal_updates = int(state.get("planning_terminal_updates", 0))


def _metadata_free(state):
    return {k: v for k, v in state.items() if not k.startswith("_")}


def train(ctx, key, config=None, seed=None, initial_state=None, mutation=None,
          environment=None, reward_policy=None):
    """Train or resume one identified subject; return data-only full state.

`config` contains overrides. The episode count means additional episodes for
continuation. Identical training requests share one artifact across frameworks;
evaluation runs stay separate and costs record reuse explicitly.
"""
    configuration = default_training_config()
    configuration.update({"episodes": ctx.config.get("training_episodes", 8000)})
    configuration["epsilon_decay_episodes"] = ctx.config.get("training_epsilon_decay_episodes", 4000)
    configuration.update(config or {})
    seed = int(seed if seed is not None else stable_seed(ctx.config["master_seed"], ctx.run, "training"))
    configuration["training_seeds"] = [seed]
    configuration["training_id"] = "taxi_complete_training"
    # Preserve source epsilon schedule unless explicitly changed for an assay.
    env_spec = environment_settings(environment)
    prior = _metadata_free(initial_state) if initial_state is not None else None
    definition = {"config": configuration, "seed": seed, "mutation": mutation or {},
                  "environment": env_spec, "reward_policy": reward_policy,
                  "initial_state_sha256": digest(prior) if prior else None,
                  "implementation": ctx.config.get("source_fingerprint", "development")}
    identifier = digest(definition)
    directory = ctx.project / "agents/dynaq/taxi/complete_training" / identifier
    identity = {"training_id": identifier, "seed": seed, "definition": definition}
    began, cpu = perf_counter(), process_time()
    journal = BatchJournal(directory / "journal", identity)
    previously_completed = journal.next_index
    already_complete = journal.complete
    snapshots_path = directory / "snapshots"
    snapshots_path.mkdir(parents=True, exist_ok=True)
    learner = StudyLearner(configuration, seed, mutation, env_spec, reward_policy)
    snapshot_every = int(ctx.config.get("training_snapshot_every", 400))
    # A runtime may die after journal commit but before writing the derived
    # snapshot. The committed learner state is authoritative, so repair those
    # exports before advancing. No new learning or fabricated epoch is needed.
    for payload in journal.payloads:
        boundary = payload["end_index"]
        if boundary % snapshot_every == 0 or boundary == configuration["episodes"]:
            path = snapshots_path / f"epoch_{boundary:06d}.npz"
            if not path.exists():
                values = io.BytesIO()
                saved_state = payload["method_state"]
                np.savez_compressed(values, q=np.asarray(saved_state["q"], dtype=np.float32),
                                    episode=boundary, epsilon=saved_state["epsilon"], seed=seed)
                write_verified_file(path, values.getvalue())
    try:
        if journal.last_state is not None:
            learner.load_state(journal.last_state)
        elif prior is not None:
            learner.initialize_from(prior)
        pending = []
        last_save = perf_counter()
        while learner.completed_episodes < configuration["episodes"]:
            record = learner.train_episode()
            record["source_training_id"] = identifier
            pending.append(record)
            done = learner.completed_episodes == configuration["episodes"]
            snapshot = learner.completed_episodes % snapshot_every == 0 or done
            if (len(pending) >= configuration["checkpoint_every"] or
                    perf_counter() - last_save >= configuration["checkpoint_seconds"] or snapshot):
                journal.commit(pending, learner.state_dict(), done,
                               "configured_training_complete" if done else None,
                               ctx.session_id, ctx.runtime["hardware_id"])
                pending = []
                if snapshot:
                    values = io.BytesIO()
                    np.savez_compressed(values, q=learner.q, episode=learner.completed_episodes,
                                        epsilon=learner.epsilon, seed=seed)
                    write_verified_file(snapshots_path / f"epoch_{learner.completed_episodes:06d}.npz", values.getvalue())
                last_save = perf_counter()
                if done or learner.completed_episodes % 1000 == 0:
                    print(f"  Training {key}: {learner.completed_episodes}/{configuration['episodes']} saved", flush=True)
        state = learner.state_dict()
    finally:
        learner.close()
    elapsed = perf_counter() - began
    ctx.training_seconds += elapsed
    ctx.note_cost("training/" + str(key), "training", elapsed, process_time() - cpu,
                  {"training_id": identifier, "reused_completed_artifact": already_complete,
                   "episodes": configuration["episodes"], "new_episodes": journal.next_index - previously_completed,
                   "mutation": mutation, "directory": str(directory)})
    # Published full states do not contain executable objects or pickle data.
    envelope = {"sha256": digest(state), "state": state}
    write_verified_file(directory / "checkpoint.json.gz", gzip.compress(json_bytes(envelope), mtime=0))
    qbytes = io.BytesIO()
    np.save(qbytes, np.asarray(state["q"], dtype=np.float32), allow_pickle=False)
    write_verified_file(directory / "q.npy", qbytes.getvalue())
    write_json(directory / "definition.json", definition)
    records = journal.events()
    snapshots = []
    for path in sorted(snapshots_path.glob("epoch_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            snapshots.append({"training_episode": int(data["episode"]), "q": data["q"].tolist(),
                              "epsilon": float(data["epsilon"]), "path": str(path)})
    return {**state, "_records": records, "_snapshots": snapshots, "_training_id": identifier,
            "_directory": str(directory), "_mutation": mutation, "_environment": env_spec,
            "_reward_policy": reward_policy, "_lineage": definition["initial_state_sha256"]}


def iter_training_records(ctx, key):
    """Read an identified shared-training journal; never infer missing traces."""
    directory = ctx.project / "agents/dynaq/taxi/complete_training" / str(key)
    definition = json.loads((directory / "definition.json").read_text())
    journal = BatchJournal(directory / "journal", {"training_id": str(key), "seed": definition["seed"],
                                                   "definition": definition})
    yield from journal.events()
