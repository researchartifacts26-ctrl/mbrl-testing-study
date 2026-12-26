"""Frozen Dyna-Q policy and semantic Taxi-v3 episode records.

The task specification follows Gymnasium 0.29.1 Taxi-v3.  No action mask,
training update, fallback policy, or reward shaping is applied to the agent.
"""

from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np


LOCATIONS = ((0, 0), (0, 4), (4, 0), (4, 3))
ORACLE_VERSION = "taxi-delivery-and-legal-actions-v1"


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode(state):
    state = int(state)
    if not 0 <= state < 500:
        raise ValueError(f"Invalid Taxi state: {state}")
    destination = state % 4
    state //= 4
    passenger = state % 5
    state //= 5
    return [state // 5, state % 5, passenger, destination]


def encode(row, column, passenger, destination):
    values = (row, column, passenger, destination)
    if any(int(v) != v for v in values):
        raise ValueError("Taxi coordinates must be integers")
    if not (0 <= row < 5 and 0 <= column < 5 and
            0 <= passenger < 5 and 0 <= destination < 4):
        raise ValueError(f"Invalid Taxi coordinates: {values}")
    return int(((row * 5 + column) * 5 + passenger) * 4 + destination)


def task_specification():
    env = gym.make("Taxi-v3")
    try:
        starts = np.flatnonzero(env.unwrapped.initial_state_distrib > 0).tolist()
        if len(starts) != 300:
            raise RuntimeError("The pinned Taxi reset domain has changed")
        return {
            "task": "taxi", "environment": "Taxi-v3", "horizon": 200,
            "oracle_version": ORACLE_VERSION, "valid_starts": starts,
            "primary_requirement": "delivery within 200 steps without illegal pickup/dropoff",
            "blocked_movement_is_primary_failure": False,
            "reference": "https://gymnasium.farama.org/v0.29.0/environments/toy_text/taxi/",
        }
    finally:
        env.close()


def load_q(path):
    q = np.load(Path(path), allow_pickle=False)
    if q.shape != (500, 6) or not np.issubdtype(q.dtype, np.floating):
        raise ValueError("Expected a floating-point Q-table of shape (500, 6)")
    if not np.isfinite(q).all():
        raise ValueError("Q-table contains a nonfinite value")
    q.flags.writeable = False
    return q


def semantic_events(transition):
    """Judge actions from task semantics, independently of reward thresholds."""
    row, col, passenger, destination = decode(transition["state"])
    next_row, next_col, next_passenger, next_destination = decode(transition["next_state"])
    action = transition["action"]
    at_pickup = passenger < 4 and (row, col) == LOCATIONS[passenger]
    at_landmark = (row, col) in LOCATIONS
    illegal_pickup = action == 4 and not at_pickup
    illegal_dropoff = action == 5 and not (passenger == 4 and at_landmark)
    pickup = action == 4 and at_pickup and next_passenger == 4
    delivered = (action == 5 and passenger == 4 and
                 (row, col) == LOCATIONS[destination] and
                 next_passenger == destination and bool(transition["terminated"]))
    blocked = action < 4 and (row, col) == (next_row, next_col)
    if destination != next_destination:
        raise RuntimeError("Destination changed in an unmodified Taxi episode")
    return {"illegal_pickup": illegal_pickup, "illegal_dropoff": illegal_dropoff,
            "pickup": pickup, "delivered": delivered, "blocked_movement": blocked}


def classify(trajectory, evaluation_kind, horizon=200):
    events = [semantic_events(t) for t in trajectory]
    delivered = any(e["delivered"] for e in events)
    illegal_pickup = sum(e["illegal_pickup"] for e in events)
    illegal_dropoff = sum(e["illegal_dropoff"] for e in events)
    blocked = sum(e["blocked_movement"] for e in events)
    pickup_step = next((i + 1 for i, e in enumerate(events) if e["pickup"]), None)
    total = float(sum(t["reward"] for t in trajectory))
    complete_policy_episode = evaluation_kind == "policy_episode"
    timeout = complete_policy_episode and not delivered and len(trajectory) >= horizon
    illegal = illegal_pickup + illegal_dropoff > 0
    failure = (not delivered or illegal) if complete_policy_episode else None
    return {
        "delivered": bool(delivered),
        "success": bool(delivered and not illegal) if complete_policy_episode else None,
        "failure": bool(failure) if failure is not None else None,
        "timeout": bool(timeout), "illegal_pickup": int(illegal_pickup),
        "illegal_dropoff": int(illegal_dropoff), "blocked_movement": int(blocked),
        "pickup_step": pickup_step,
        "steps_after_pickup": len(trajectory) - pickup_step if pickup_step is not None else None,
        "legacy_failure": bool(total <= 0 or illegal) if complete_policy_episode else None,
        "source_qd_violation": bool(illegal or blocked) if complete_policy_episode else None,
        "failure_types": (["timeout"] if timeout else []) +
                         (["illegal_pickup"] if illegal_pickup else []) +
                         (["illegal_dropoff"] if illegal_dropoff else []),
        "oracle_version": ORACLE_VERSION,
    }


def execute_case(q, case, environment_seed, valid_states, horizon=200):
    """Execute exactly the requested start; auxiliary walks have no task verdict."""
    start = case["start_state"]
    if isinstance(start, bool) or int(start) != start or int(start) not in valid_states:
        raise ValueError(f"Start is outside the declared common domain: {start}")
    kind = case.get("evaluation_kind", "policy_episode")
    action_mode = case.get("action_mode", "policy")
    limit = case.get("max_steps", horizon)
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)):
        raise ValueError("Execution length must be an integer")
    limit = int(limit)
    if kind not in {"policy_episode", "auxiliary_walk"}:
        raise ValueError(f"Unknown execution kind: {kind}")
    if action_mode not in {"policy", "random"}:
        raise ValueError(f"Unknown action mode: {action_mode}")
    if kind == "policy_episode" and (limit != horizon or action_mode != "policy"):
        raise ValueError("Subject evaluation must use the frozen policy and full horizon")
    if not 0 <= limit <= horizon:
        raise ValueError("Walk length is outside the declared horizon")

    cpu_start = process_time()
    started = perf_counter()
    phase_start = perf_counter()
    env = gym.make("Taxi-v3", max_episode_steps=horizon)
    reset_seed = int(case.get("environment_seed", environment_seed))
    rng = np.random.default_rng(reset_seed)
    env.reset(seed=reset_seed)
    env.unwrapped.s = int(start)
    env.unwrapped.lastaction = None
    if int(env.unwrapped.s) != start:
        raise RuntimeError("Requested start was not installed")
    environment_seconds = perf_counter() - phase_start
    inference_seconds = 0.0
    trace = []
    state = int(start)
    try:
        for step in range(limit):
            phase_start = perf_counter()
            action = int(np.argmax(q[state])) if action_mode == "policy" else int(rng.integers(6))
            inference_seconds += perf_counter() - phase_start
            phase_start = perf_counter()
            next_state, reward, terminated, truncated, _ = env.step(action)
            environment_seconds += perf_counter() - phase_start
            trace.append({"state": state, "action": action, "next_state": int(next_state),
                          "reward": float(reward), "terminated": bool(terminated),
                          "truncated": bool(truncated)})
            state = int(next_state)
            if terminated or truncated:
                break
        phase_start = perf_counter()
        # The environment model is used only after execution to validate logging.
        # It is not a learned Dyna-Q model and is not passed to a test generator.
        for t in trace:
            expected = env.unwrapped.P[t["state"]][t["action"]]
            if len(expected) != 1 or expected[0][0] != 1.0:
                raise RuntimeError("Unexpected stochastic Taxi transition")
            _, next_s, reward, terminal = expected[0]
            if (int(next_s), float(reward), bool(terminal)) != (
                t["next_state"], t["reward"], t["terminated"]):
                raise RuntimeError("Trace does not match the executed Taxi transition")
        validation_seconds = perf_counter() - phase_start
        phase_start = perf_counter()
        labels = classify(trace, kind, horizon)
        oracle_seconds = perf_counter() - phase_start
        record = {
            "start_state": int(start), "observed_start": int(start), "end_state": state,
            "scenario_id": f"taxi-default-{int(start):03d}",
            "environment_seed": reset_seed, "evaluation_kind": kind,
            "action_mode": action_mode, "role": case.get("role", "evaluation"),
            "metadata": case.get("metadata", {}), "return": float(sum(t["reward"] for t in trace)),
            "steps": len(trace), "trajectory": trace,
            "features": [decode(start)] + [decode(t["next_state"]) for t in trace],
            "terminated": bool(trace[-1]["terminated"]) if trace else False,
            "truncated": bool(trace[-1]["truncated"]) if trace else False,
            "tester_stopped": (kind == "auxiliary_walk" and
                               not (trace and (trace[-1]["terminated"] or trace[-1]["truncated"]))),
            "native_alarm": None, "injected_fault_id": None, "internal_fault_type": None,
            "environment_seconds": environment_seconds,
            "inference_seconds": inference_seconds, "oracle_seconds": oracle_seconds,
            "trace_validation_seconds": validation_seconds, **labels,
        }
    finally:
        phase_start = perf_counter()
        env.close()
        environment_seconds += perf_counter() - phase_start
    record["environment_seconds"] = environment_seconds
    record["subject_seconds"] = perf_counter() - started
    record["subject_cpu_seconds"] = process_time() - cpu_start
    return record
