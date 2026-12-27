import random, time
from collections import Counter
from typing import Dict, List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
MASTER_SEED = 42
MAX_STEPS = 35
EPSILON = 0.01
SW_ROWS = 7
SW_COLS = 10
SW_N_STATES = 70
SW_N_ACTIONS = 4
SW_GOAL = (3, 7)
SW_GOAL_STATE = 37
N_STATES = 70
N_ACTIONS = 4
SW_WIND = np.array([0,0,0,1,1,1,2,2,1,0], dtype=int)


class StochasticWindyGridworldEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self):

        super().__init__()

        self.rows = SW_ROWS
        self.cols = SW_COLS

        self.wind = SW_WIND.copy()

        self.goal = SW_GOAL

        self.action_space = spaces.Discrete(
            SW_N_ACTIONS
        )

        self.observation_space = spaces.Discrete(
            SW_N_STATES
        )

        self.state = (0, 0)

        self._np_rng = np.random.default_rng(0)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        if seed is not None:
            self._np_rng = np.random.default_rng(seed)

        while True:

            r = int(
                self._np_rng.integers(0, SW_ROWS)
            )

            c = int(
                self._np_rng.integers(0, SW_COLS)
            )

            if (r, c) != self.goal:
                break

        self.state = (r, c)

        return self._encode(self.state), {}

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

        r = int(np.clip(r, 0, SW_ROWS - 1))
        c = int(np.clip(c, 0, SW_COLS - 1))

        wind_noise = int(
            self._np_rng.choice([-1, 0, 1])
        )

        wind_push = int(
            max(0, self.wind[c] + wind_noise)
        )

        r = int(
            np.clip(
                r - wind_push,
                0,
                SW_ROWS - 1,
            )
        )

        self.state = (r, c)

        if self.state == self.goal:

            return (
                self._encode(self.state),
                0.0,
                True,
                False,
                {},
            )

        return (
            self._encode(self.state),
            -1.0,
            False,
            False,
            {},
        )

    def _encode(self, pos):

        return (
            pos[0] * SW_COLS
            + pos[1]
        )

def make_windy():

    return StochasticWindyGridworldEnv()

def sw_encode(row, col):

    return row * SW_COLS + col

def sw_decode(state):

    return (
        state // SW_COLS,
        state % SW_COLS,
    )

def sw_random_state(rng):

    while True:

        row = int(
            rng.integers(0, SW_ROWS)
        )

        col = int(
            rng.integers(0, SW_COLS)
        )

        if (row, col) != SW_GOAL:

            return sw_encode(
                row,
                col,
            )

def run_episode(
    initial_state,
    seed,
    epsilon=EPSILON,
):

    env = make_windy()

    env.reset(seed=int(seed))

    env.state = (
        initial_state // SW_COLS,
        initial_state % SW_COLS,
    )

    rng = np.random.default_rng(seed)

    state = int(initial_state)

    total = 0.0
    steps = 0

    done = False

    t0 = time.perf_counter()

    while not done and steps < MAX_STEPS:

        if rng.random() < epsilon:

            action = int(
                rng.integers(
                    0,
                    SW_N_ACTIONS,
                )
            )

        else:

            action = int(
                np.argmax(Q[state])
            )

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        total += float(reward)

        state = int(next_state)

        steps += 1

    elapsed = time.perf_counter() - t0

    env.close()

    return {
        "return": float(total),
        "failure": int(not done),
        "steps": int(steps),
        "time": float(elapsed),
    }

def softmax(q, tau=1.0):

    q = q / tau

    q = q - np.max(q)

    e = np.exp(q)

    return e / np.sum(e)

def annotate_pool_returns(pool):

    annotated = []

    for t in pool:

        res = run_episode(
            initial_state=int(t["initial_state"]),
            seed=int(t["seed"]),
            epsilon=0.0,
        )

        annotated.append({
            **t,
            "return": float(res["return"]),
        })

    return annotated

def tcp_fifo(pool, **_):
    return sorted(pool, key=lambda x: x["episode_id"])

def tcp_random(pool, seed=MASTER_SEED, **_):

    rng = np.random.default_rng(seed)

    shuffled = pool.copy()

    rng.shuffle(shuffled)

    return shuffled

def tcp_entropy(pool, Q, **_):

    scored = []

    for t in pool:

        probs = softmax(
            Q[int(t["initial_state"])]
        )

        entropy = float(
            -np.sum(
                probs * np.log(
                    probs + 1e-12
                )
            )
        )

        scored.append({
            **t,
            "score": entropy,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True,
    )

def tcp_margin(pool, Q, **_):

    scored = []

    for t in pool:

        q_sorted = np.sort(
            Q[int(t["initial_state"])]
        )[::-1]

        margin = float(
            q_sorted[0] - q_sorted[1]
        )

        scored.append({
            **t,
            "score": margin,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
    )

def tcp_confidence(pool, Q, **_):

    scored = []

    for t in pool:

        probs = softmax(
            Q[int(t["initial_state"])]
        )

        confidence = float(
            np.max(probs)
        )

        scored.append({
            **t,
            "score": confidence,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
    )

def tcp_value_return_gap(pool, Q, **_):

    pool = annotate_pool_returns(
        pool
    )

    scored = []

    for t in pool:

        s = int(t["initial_state"])

        predicted = float(
            np.max(Q[s])
        )

        observed = float(
            t["return"]
        )

        gap = abs(
            predicted - observed
        )

        scored.append({
            **t,
            "score": gap,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True,
    )

def tcp_q_variance(pool, Q, **_):

    scored = []

    for t in pool:

        variance = float(
            np.var(
                Q[int(t["initial_state"])]
            )
        )

        scored.append({
            **t,
            "score": variance,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True,
    )

def tcp_state_novelty(pool, **_):

    counts = Counter(
        int(t["initial_state"])
        for t in pool
    )

    scored = []

    for t in pool:

        novelty = (
            1.0 /
            counts[
                int(t["initial_state"])
            ]
        )

        scored.append({
            **t,
            "score": novelty,
        })

    return sorted(
        scored,
        key=lambda x: x["score"],
        reverse=True,
    )

class WindScaleMutant(gym.Wrapper):
    def step(self, action):
        r, c = self.env.unwrapped.state

        if action == 0: r -= 1
        elif action == 1: c += 1
        elif action == 2: r += 1
        elif action == 3: c -= 1

        r = int(np.clip(r, 0, SW_ROWS - 1))
        c = int(np.clip(c, 0, SW_COLS - 1))

        wind_noise = int(self.env.unwrapped._np_rng.choice([-1, 0, 1]))
        wind_push = int(max(0, 2 * SW_WIND[c] + wind_noise))
        r = int(np.clip(r - wind_push, 0, SW_ROWS - 1))

        self.env.unwrapped.state = (r, c)

        if self.env.unwrapped.state == SW_GOAL:
            return sw_encode(r, c), 0.0, True, False, {}

        return sw_encode(r, c), -1.0, False, False, {}

class WindNoiseMutant(gym.Wrapper):
    def step(self, action):
        r, c = self.env.unwrapped.state

        if action == 0: r -= 1
        elif action == 1: c += 1
        elif action == 2: r += 1
        elif action == 3: c -= 1

        r = int(np.clip(r, 0, SW_ROWS - 1))
        c = int(np.clip(c, 0, SW_COLS - 1))

        wind_noise = int(self.env.unwrapped._np_rng.choice([-2, -1, 0, 1, 2]))
        wind_push = int(max(0, SW_WIND[c] + wind_noise))
        r = int(np.clip(r - wind_push, 0, SW_ROWS - 1))

        self.env.unwrapped.state = (r, c)

        if self.env.unwrapped.state == SW_GOAL:
            return sw_encode(r, c), 0.0, True, False, {}

        return sw_encode(r, c), -1.0, False, False, {}

class SlipActionMutant(gym.Wrapper):
    def __init__(self, env, p=0.20):
        super().__init__(env)
        self.p = p

    def step(self, action):
        if np.random.rand() < self.p:
            action = int(np.random.choice([0, 1, 2, 3]))
        return self.env.step(action)

class StepPenaltyMutant(gym.Wrapper):
    def step(self, action):
        ns, r, term, trunc, info = self.env.step(action)
        if not term:
            r = -2.0
        return ns, r, term, trunc, info

def _make_rlmutation_env(tag: str):
    base = make_windy()

    if tag == "WindScale":
        return WindScaleMutant(base)

    if tag == "WindNoise":
        return WindNoiseMutant(base)

    if tag == "SlipAction":
        return SlipActionMutant(base, p=0.20)

    if tag == "StepPenalty":
        return StepPenaltyMutant(base)

    return base

def _run_episode_mutant(env, Q, initial_state, seed, epsilon=0.0):
    env.reset(seed=int(seed))
    env.unwrapped.state = sw_decode(int(initial_state))

    rng = np.random.default_rng(int(seed))
    state = int(initial_state)
    done = False
    total = 0.0
    steps = 0

    t0 = time.perf_counter()

    while not done and steps < MAX_STEPS:
        if rng.random() < epsilon:
            action = int(rng.integers(0, N_ACTIONS))
        else:
            action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated
        total += float(reward)
        state = int(next_state)
        steps += 1

    return {
        "return": float(total),
        "failure": int(not done),
        "steps": int(steps),
        "time": float(time.perf_counter() - t0),
    }
