"""Independent trace evidence for the pinned Gymnasium 0.29.1 Taxi task.

The reference uses explicit grid edges and transport rules. It never reads the
simulator's P table, a learned model, or an existing oracle/alarm label. Only
the census executor reads Q, to run the subject's unmasked greedy policy.

Specification: https://gymnasium.farama.org/v0.29.0/environments/toy_text/taxi/
The pinned simulator is cross-checked exhaustively in test_taxi_reference.py.
"""

from collections import deque
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from numbers import Integral, Real
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np


REFERENCE_VERSION = "taxi-independent-reference-v1"
SIMULATOR_VERSION = "0.29.1"
LANDMARKS = ((0, 0), (0, 4), (4, 0), (4, 3))
# A pair (row, left_column) blocks the edge to the adjacent column on its right.
HORIZONTAL_BARRIERS = frozenset(((0, 1), (1, 1), (3, 0), (3, 2), (4, 0), (4, 2)))
MOVEMENT = ((1, 0), (-1, 0), (0, 1), (0, -1))  # south, north, east, west


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return value


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def reference_decode(state):
    """Decode the specified mixed-radix observation, without simulator access."""
    state = _integer(state, "state", 0, 499)
    position, passenger_destination = divmod(state, 20)
    row, column = divmod(position, 5)
    passenger, destination = divmod(passenger_destination, 4)
    return row, column, passenger, destination


def reference_encode(row, column, passenger, destination):
    values = [_integer(value, name, 0, maximum) for value, name, maximum in
              ((row, "row", 4), (column, "column", 4),
               (passenger, "passenger", 4), (destination, "destination", 3))]
    row, column, passenger, destination = values
    return 100 * row + 20 * column + 4 * passenger + destination


def reference_starts():
    """The 300 reset states: passenger at a landmark different from its goal."""
    return [reference_encode(row, column, passenger, destination)
            for row in range(5) for column in range(5)
            for passenger in range(4) for destination in range(4)
            if passenger != destination]


VALID_STARTS = frozenset(reference_starts())


def _start(value):
    value = _integer(value, "start_state", 0, 499)
    if value not in VALID_STARTS:
        raise ValueError("start_state is outside the declared 300-state reset domain")
    return value


def reference_step(state, action):
    """Apply one map/transport transition; time limits belong to the episode."""
    row, column, passenger, destination = reference_decode(state)
    action = _integer(action, "action", 0, 5)
    next_row, next_column, next_passenger = row, column, passenger
    illegal_pickup = illegal_dropoff = blocked = pickup = delivered = False
    reward = -1.0
    if action < 4:
        dr, dc = MOVEMENT[action]
        candidate = row + dr, column + dc
        inside = 0 <= candidate[0] < 5 and 0 <= candidate[1] < 5
        wall = dc != 0 and (row, min(column, candidate[1])) in HORIZONTAL_BARRIERS
        blocked = not inside or wall
        if not blocked:
            next_row, next_column = candidate
    elif action == 4:
        pickup = passenger < 4 and (row, column) == LANDMARKS[passenger]
        illegal_pickup = not pickup
        if pickup:
            next_passenger = 4
        else:
            reward = -10.0
    else:
        legal = passenger == 4 and (row, column) in LANDMARKS
        illegal_dropoff = not legal
        if legal:
            next_passenger = LANDMARKS.index((row, column))
            delivered = next_passenger == destination
            if delivered:
                reward = 20.0
        else:
            reward = -10.0
    return {"next_state": reference_encode(next_row, next_column, next_passenger, destination),
            "reward": reward, "terminated": delivered,
            "illegal_pickup": illegal_pickup, "illegal_dropoff": illegal_dropoff,
            "blocked_movement": blocked, "delivered": delivered, "pickup": pickup}


@lru_cache(maxsize=300)
def _safe_witness(start):
    frontier = deque([start])
    previous = {start: None}
    while frontier:
        state = frontier.popleft()
        for action in range(6):
            transition = reference_step(state, action)
            if transition["illegal_pickup"] or transition["illegal_dropoff"] or transition["blocked_movement"]:
                continue
            if transition["delivered"]:
                actions = [action]
                while previous[state] is not None:
                    state, earlier_action = previous[state]
                    actions.append(earlier_action)
                return tuple(reversed(actions))
            successor = transition["next_state"]
            if successor not in previous:
                previous[successor] = state, action
                frontier.append(successor)
    raise RuntimeError("No safe delivery witness exists in the declared Taxi graph")


def shortest_safe_witness(start):
    """Return a fresh action list from BFS; no subject information guides it."""
    return list(_safe_witness(_start(start)))


def _invalid(reason):
    return {"reference_version": REFERENCE_VERSION, "validation_status": "invalid",
            "validation_reason": reason, "primary_failure": None,
            "delivery_failure": None, "source_qd_violation": None,
            "complete_policy_episode": False, "solvable": None,
            "failure_types": [], "source_qd_failure_types": [],
            "delivered": None, "safe_delivery_observed": None,
            "safe_witness_actions": None, "safe_witness_steps": None}


def validate_episode(record, horizon=200):
    """Relabel verified evidence, without trusting its saved outcome/alarm labels.

    A valid auxiliary/action walk has event evidence but no full policy verdict.
    A purported policy episode that stops before delivery or its horizon is
    invalid evidence. Policy action consistency is checked within the trace;
    matching those actions to a particular Q artifact is the caller's separate
    provenance/replay responsibility.
    """
    try:
        horizon = _integer(horizon, "horizon", 1, 2**31 - 1)
        if not isinstance(record, dict):
            raise ValueError("Episode evidence must be a dictionary")
        start = _start(record["start_state"])
        if "observed_start" in record and _integer(record["observed_start"], "observed_start", 0, 499) != start:
            raise ValueError("The observed start differs from the requested start")
        kind, mode = record["evaluation_kind"], record["action_mode"]
        if kind not in ("policy_episode", "auxiliary_walk", "action_walk"):
            raise ValueError("Unknown evaluation_kind")
        if mode not in ("policy", "random") or (kind == "policy_episode" and mode != "policy"):
            raise ValueError("The declared action mode is inconsistent with the episode kind")
        trajectory = record["trajectory"]
        if not isinstance(trajectory, list):
            raise ValueError("trajectory must be a list of transition dictionaries")
        steps = _integer(record["steps"], "steps", 0, horizon)
        if steps != len(trajectory):
            raise ValueError("steps does not match the recorded trajectory length")
        if "horizon" in record and _integer(record["horizon"], "record horizon", 1, 2**31 - 1) != horizon:
            raise ValueError("The recorded horizon differs from the validation horizon")

        state, total, stopped = start, 0.0, False
        counts = {"illegal_pickup": 0, "illegal_dropoff": 0, "blocked_movement": 0}
        features = [reference_decode(start)]
        policy_actions = {}
        delivered, last_terminated, last_truncated, pickup_step = False, False, False, None
        for index, transition in enumerate(trajectory):
            if stopped:
                raise ValueError(f"Transition {index} occurs after termination or truncation")
            if not isinstance(transition, dict):
                raise ValueError(f"Transition {index} is not a dictionary")
            current = _integer(transition["state"], f"Transition {index} state", 0, 499)
            action = _integer(transition["action"], f"Transition {index} action", 0, 5)
            successor = _integer(transition["next_state"], f"Transition {index} next_state", 0, 499)
            if current != state:
                raise ValueError(f"Transition {index} breaks the recorded state sequence")
            if mode == "policy" and current in policy_actions and policy_actions[current] != action:
                raise ValueError(f"Transition {index} conflicts with a frozen deterministic policy action")
            policy_actions[current] = action
            expected = reference_step(current, action)
            reward = _number(transition["reward"], f"Transition {index} reward")
            terminated = _boolean(transition["terminated"], f"Transition {index} terminated")
            truncated = _boolean(transition["truncated"], f"Transition {index} truncated")
            if successor != expected["next_state"] or reward != expected["reward"] or terminated != expected["terminated"]:
                raise ValueError(f"Transition {index} disagrees with the pinned Taxi transition")
            if truncated != (index + 1 == horizon):
                raise ValueError(f"Transition {index} has an inconsistent time-limit flag")
            for name in counts:
                counts[name] += int(expected[name])
            if expected["pickup"] and pickup_step is None:
                pickup_step = index + 1
            delivered = delivered or expected["delivered"]
            state, total = successor, total + reward
            last_terminated, last_truncated = terminated, truncated
            stopped = terminated or truncated
            features.append(reference_decode(state))

        complete_policy = kind == "policy_episode"
        if complete_policy and not stopped:
            raise ValueError("A policy episode ended before delivery or the declared horizon")
        if _integer(record["end_state"], "end_state", 0, 499) != state:
            raise ValueError("end_state does not match the final recorded observation")
        if _number(record["return"], "return") != total:
            raise ValueError("return does not match the recorded rewards")
        if (_boolean(record["terminated"], "episode terminated") != last_terminated or
                _boolean(record["truncated"], "episode truncated") != last_truncated):
            raise ValueError("Episode completion flags do not match the final transition")
        if "tester_stopped" in record and _boolean(record["tester_stopped"], "tester_stopped") != (not complete_policy and not stopped):
            raise ValueError("tester_stopped does not match the episode boundary")
        if "features" in record:
            supplied = record["features"]
            if not isinstance(supplied, list) or len(supplied) != len(features):
                raise ValueError("features does not contain every recorded state")
            for index, (value, expected) in enumerate(zip(supplied, features)):
                if not isinstance(value, (list, tuple)) or len(value) != 4:
                    raise ValueError(f"Feature {index} is not a Taxi coordinate tuple")
                if reference_decode(reference_encode(*value)) != expected:
                    raise ValueError(f"Feature {index} disagrees with its recorded state")

        witness = shortest_safe_witness(start)
        illegal = counts["illegal_pickup"] + counts["illegal_dropoff"] > 0
        timeout = complete_policy and not delivered
        failures = (["timeout"] if timeout else []) + [name for name in
                    ("illegal_pickup", "illegal_dropoff") if counts[name]]
        source_failures = [name for name in counts if counts[name]]
        return {"reference_version": REFERENCE_VERSION, "validation_status": "valid",
                "validation_reason": ("Complete policy episode independently verified" if complete_policy else
                                      "Auxiliary walk verified; a full policy verdict is unavailable"),
                "primary_failure": bool(not delivered or illegal) if complete_policy else None,
                "delivery_failure": bool(not delivered) if complete_policy else None,
                "source_qd_violation": bool(illegal or counts["blocked_movement"]) if complete_policy else None,
                "complete_policy_episode": complete_policy, "solvable": len(witness) <= horizon,
                "safe_witness_actions": witness, "safe_witness_steps": len(witness),
                "delivered": bool(delivered), "safe_delivery_observed": bool(delivered and not illegal),
                "timeout": timeout, "failure_types": failures, "source_qd_failure_types": source_failures,
                "pickup_step": pickup_step,
                "steps_after_pickup": steps - pickup_step if pickup_step is not None else None,
                **counts}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return _invalid(f"{type(exc).__name__}: {exc}")


def _checked_q(q):
    q = np.asarray(q)
    if q.shape != (500, 6) or not np.issubdtype(q.dtype, np.floating) or not np.isfinite(q).all():
        raise ValueError("A finite floating-point Q-table of shape (500, 6) is required")
    return q


def execute_reference_case(q, start, horizon=200):
    """Execute one frozen-Q episode in the real simulator, then validate it."""
    q = _checked_q(q)
    start = _start(start)
    horizon = _integer(horizon, "horizon", 1, 2**31 - 1)
    if gym.__version__ != SIMULATOR_VERSION:
        raise RuntimeError(f"The reference census requires Gymnasium {SIMULATOR_VERSION}")
    started, cpu_started = perf_counter(), process_time()
    environment_seconds = inference_seconds = 0.0
    phase = perf_counter()
    env = gym.make("Taxi-v3", max_episode_steps=horizon)
    try:
        env.reset(seed=0)
        env.unwrapped.s = start
        env.unwrapped.lastaction = None
        if (env.observation_space.n, env.action_space.n) != (500, 6) or int(env.unwrapped.s) != start:
            raise RuntimeError("The pinned Taxi domain or requested start changed")
        environment_seconds += perf_counter() - phase
        state, trajectory = start, []
        for _ in range(horizon):
            phase = perf_counter()
            action = int(np.argmax(q[state]))
            inference_seconds += perf_counter() - phase
            phase = perf_counter()
            successor, reward, terminated, truncated, _ = env.step(action)
            environment_seconds += perf_counter() - phase
            trajectory.append({"state": state, "action": action, "next_state": int(successor),
                               "reward": float(reward), "terminated": bool(terminated),
                               "truncated": bool(truncated)})
            state = int(successor)
            if terminated or truncated:
                break
    finally:
        phase = perf_counter()
        env.close()
        environment_seconds += perf_counter() - phase
    record = {"start_state": start, "observed_start": start, "end_state": state,
              "scenario_id": f"taxi-default-{start:03d}", "environment_seed": 0,
              "evaluation_kind": "policy_episode", "action_mode": "policy",
              "role": "independent_reference_census", "record_scope": "reference_validation_not_tester_discovery",
              "horizon": horizon, "steps": len(trajectory), "trajectory": trajectory,
              "return": float(sum(step["reward"] for step in trajectory)),
              "features": [list(reference_decode(start))] +
                          [list(reference_decode(step["next_state"])) for step in trajectory],
              "terminated": bool(trajectory[-1]["terminated"]),
              "truncated": bool(trajectory[-1]["truncated"]), "tester_stopped": False,
              "policy_rule": "unmasked_argmax_first_index", "q_dtype": str(q.dtype),
              "q_values_sha256": sha256(q.tobytes(order="C")).hexdigest(),
              "simulator_version": SIMULATOR_VERSION, "reference_version": REFERENCE_VERSION}
    phase = perf_counter()
    reference = validate_episode(record, horizon)
    validation_seconds = perf_counter() - phase
    if reference["validation_status"] != "valid":
        raise RuntimeError(f"Reference census evidence failed validation: {reference['validation_reason']}")
    record.update(reference=reference, primary_failure=reference["primary_failure"],
                  failure=reference["primary_failure"], success=not reference["primary_failure"],
                  delivery_failure=reference["delivery_failure"], delivered=reference["delivered"],
                  source_qd_violation=reference["source_qd_violation"],
                  failure_types=reference["failure_types"], timeout=reference["timeout"],
                  illegal_pickup=reference["illegal_pickup"], illegal_dropoff=reference["illegal_dropoff"],
                  blocked_movement=reference["blocked_movement"],
                  environment_seconds=environment_seconds, inference_seconds=inference_seconds,
                  trace_validation_seconds=validation_seconds, oracle_seconds=0.0,
                  subject_seconds=perf_counter() - started, subject_cpu_seconds=process_time() - cpu_started)
    return record


def run_census(q, horizon=200):
    """Return all 300 real episodes; the campaign runner owns durable saving."""
    q = _checked_q(q)
    return [execute_reference_case(q, start, horizon) for start in reference_starts()]
