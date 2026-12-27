import random, time
from collections import Counter
from typing import Dict, List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
MASTER_SEED = 42
MAX_STEPS = 20
EPSILON = 0.05
FR_ROWS = 11
FR_COLS = 11
FR_N_STATES = 121
FR_N_ACTIONS = 4
FR_GOAL = (0, 10)
FR_GOAL_STATE = 10
N_STATES = 121
N_ACTIONS = 4


class FourRoomsEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self):

        super().__init__()

        self.rows = FR_ROWS
        self.cols = FR_COLS

        self.action_space = spaces.Discrete(
            FR_N_ACTIONS
        )

        self.observation_space = spaces.Discrete(
            FR_N_STATES
        )

        self.walls = set()

        for r in range(self.rows):
            self.walls.add((r, 5))

        for c in range(self.cols):
            self.walls.add((5, c))

        for d in [
            (5, 1),
            (5, 9),
            (1, 5),
            (9, 5),
        ]:
            self.walls.discard(d)

        self.goal = FR_GOAL

        self.state = None

    @property
    def valid_states(self):

        return [
            r * self.cols + c
            for r in range(self.rows)
            for c in range(self.cols)
            if (
                (r, c) not in self.walls
                and
                (r, c) != self.goal
            )
        ]

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        rng = np.random.default_rng(seed)

        valid = self.valid_states

        idx = int(
            rng.integers(
                0,
                len(valid),
            )
        )

        pos = self._from_state(valid[idx])

        self.state = pos

        return self._to_state(pos), {}

    def step(self, action):

        r, c = self.state

        if action == 0:
            r -= 1
        elif action == 1:
            c += 1
        elif action == 2:
            r += 1
        elif action == 3:
            c -= 1

        r = int(np.clip(r, 0, self.rows - 1))
        c = int(np.clip(c, 0, self.cols - 1))

        if (r, c) in self.walls:
            r, c = self.state

        self.state = (r, c)

        if self.state == self.goal:

            return (
                self._to_state(self.state),
                1.0,
                True,
                False,
                {},
            )

        return (
            self._to_state(self.state),
            -0.01,
            False,
            False,
            {},
        )

    def _to_state(self, pos):

        return pos[0] * self.cols + pos[1]

    def _from_state(self, state):

        return (
            state // self.cols,
            state % self.cols,
        )

def make_fourrooms():
    return FourRoomsEnv()

def fr_decode(s: int) -> Tuple[int, int]:
    return (int(s) // FR_COLS, int(s) % FR_COLS)

def fr_encode(row: int, col: int) -> int:
    return int(row) * FR_COLS + int(col)

def fr_random_valid_state(rng: np.random.Generator) -> int:
    idx = int(rng.integers(0, len(VALID_STATES)))
    return VALID_STATES[idx]

def run_episode(initial_state,seed,epsilon=EPSILON,):
    env = make_fourrooms()
    env.reset(seed=int(seed))
    env.state = fr_decode(int(initial_state))

    rng = np.random.default_rng(int(seed))
    state = int(initial_state)
    done = False
    steps = 0
    total_reward = 0.0

    t0 = time.perf_counter()

    while not done and steps < MAX_STEPS:
        if rng.random() < epsilon:
            action = int(rng.integers(0, N_ACTIONS))
        else:
            action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated
        total_reward += float(reward)
        state = int(next_state)
        steps += 1

    env.close()

    success = bool(state == FR_GOAL_STATE)
    failure = int(not success)

    return {
        "return": float(total_reward),
        "success": int(success),
        "failure": int(failure),
        "steps": int(steps),
        "time": float(time.perf_counter() - t0),
    }

def _softmax(q_values: np.ndarray, tau: float = 1.0) -> np.ndarray:
    q = q_values / tau
    q = q - np.max(q)
    e = np.exp(q)
    return e / np.sum(e)

def annotate_pool_returns(pool):

    annotated = []

    for t in pool:

        res = run_episode(
            initial_state=int(
                t["initial_state"]
            ),
            seed=int(
                t["seed"]
            ),
            epsilon=0.0,
        )

        annotated.append({
            **t,
            "return": float(
                res["return"]
            )
        })

    return annotated

def tcp_fifo(pool, **_):

    return sorted(pool, key=lambda x: x["episode_id"])

def tcp_random(pool, seed=MASTER_SEED, **_):

    rng = np.random.default_rng(seed)

    shuffled = pool.copy()

    rng.shuffle(shuffled)

    return shuffled

def tcp_entropy(pool, Q, tau=1.0, **_):

    scored = []

    for t in pool:

        probs = _softmax(Q[int(t["initial_state"])], tau)

        ent = float(
            -np.sum(probs * np.log(probs + 1e-12))
        )

        scored.append({**t, "score": ent})

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True
    )

def tcp_margin(pool, Q, **_):

    scored = []

    for t in pool:

        q_sorted = np.sort(
            Q[int(t["initial_state"])]
        )[::-1]

        margin = float(q_sorted[0] - q_sorted[1])

        scored.append({**t, "score": margin})

    return sorted(
        scored,
        key=lambda x: x["score"]
    )

def tcp_confidence(pool, Q, tau=1.0, **_):

    scored = []

    for t in pool:

        probs = _softmax(Q[int(t["initial_state"])], tau)

        conf = float(np.max(probs))

        scored.append({**t, "score": conf})

    return sorted(
        scored,
        key=lambda x: x["score"]
    )

def tcp_value_return_gap(pool, Q, **_):

    pool = annotate_pool_returns(pool)

    scored = []

    for t in pool:

        s = int(t["initial_state"])

        pred = float(np.max(Q[s]))

        obs = float(t["return"])

        gap = abs(pred - obs)

        scored.append({**t, "score": gap})

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True
    )

def tcp_q_variance(pool, Q, **_):

    scored = []

    for t in pool:

        var = float(
            np.var(Q[int(t["initial_state"])])
        )

        scored.append({**t, "score": var})

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True
    )

def tcp_state_novelty(pool, **_):

    counts = Counter(
        int(t["initial_state"])
        for t in pool
    )

    scored = []

    for t in pool:

        novelty = 1.0 / counts[int(t["initial_state"])]

        scored.append({
            **t,
            "score": novelty
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True
    )

class SlipActionMutant(gym.Wrapper):
    def __init__(self, env, p=0.20):
        super().__init__(env)
        self.p = p

    def step(self, action):
        if np.random.rand() < self.p:
            action = int(np.random.choice([0, 1, 2, 3]))
        return self.env.step(action)

class DoorBlockMutant(gym.Wrapper):

    def __init__(self, env, blocked_door=(1, 5)):
        super().__init__(env)
        self.blocked_door = blocked_door
        self.env.unwrapped.walls.add(blocked_door)

    @property
    def valid_states(self):
        return [
            s for s in self.env.unwrapped.valid_states
            if fr_decode(s) != self.blocked_door
        ]

class StepPenaltyMutant(gym.Wrapper):
    def step(self, action):
        ns, r, term, trunc, info = self.env.step(action)
        if not term:
            r = -0.05
        return ns, r, term, trunc, info

class GoalRewardNoiseMutant(gym.Wrapper):
    def __init__(self, env, sigma=0.15):
        super().__init__(env)
        self.sigma = sigma

    def step(self, action):
        ns, r, term, trunc, info = self.env.step(action)
        if term and r > 0:
            r = float(r + np.random.normal(0.0, self.sigma))
        return ns, r, term, trunc, info

def _make_rlmutation_env(tag: str):
    base = make_fourrooms()

    if tag == "SlipAction":
        return SlipActionMutant(base, p=0.20)

    if tag == "DoorBlock":
        return DoorBlockMutant(base, blocked_door=(1, 5))

    if tag == "StepPenalty":
        return StepPenaltyMutant(base)

    if tag == "GoalRewardNoise":
        return GoalRewardNoiseMutant(base, sigma=0.15)

    return base

def _run_episode_mutant_fr(env, Q, initial_state, seed, epsilon=0.0):
    env.reset(seed=int(seed))
    env.unwrapped.state = fr_decode(int(initial_state))

    rng = np.random.default_rng(int(seed))
    state = int(initial_state)
    done = False
    steps = 0
    total_reward = 0.0

    t0 = time.perf_counter()

    while not done and steps < MAX_STEPS:
        if rng.random() < epsilon:
            action = int(rng.integers(0, N_ACTIONS))
        else:
            action = int(np.argmax(Q[state]))

        ns, reward, term, trunc, _ = env.step(action)

        done = term or trunc
        total_reward += float(reward)
        state = int(ns)
        steps += 1

    success = bool(state == FR_GOAL_STATE)

    return {
        "return": float(total_reward),
        "success": int(success),
        "failure": int(not success),
        "steps": int(steps),
        "time": float(time.perf_counter() - t0),
    }

_tmp = make_fourrooms()
VALID_STATES = _tmp.valid_states
_tmp.close()
