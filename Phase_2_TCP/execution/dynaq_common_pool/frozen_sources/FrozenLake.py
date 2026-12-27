import random, time
from collections import Counter
from typing import Dict, List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
MASTER_SEED = 42
ENV_NAME = 'FrozenLake-v1'
FL_MAP = '4x4'
FL_SLIPPERY = True
GRID_SIZE = 4
N_STATES = 16
N_ACTIONS = 4
MAX_STEPS = 300
EPSILON = 0.01
FL_GOAL = 15
FL_HOLES = [5, 7, 11, 12]


def fl_decode(state):

    return divmod(
        int(state),
        GRID_SIZE,
    )

def fl_encode(row, col):

    return (
        int(row) * GRID_SIZE
        + int(col)
    )

def fl_random_state(rng):

    return int(
        rng.integers(
            0,
            N_STATES,
        )
    )

def run_episode(
    initial_state,
    seed,
    epsilon=EPSILON,
):

    env = gym.make(
        ENV_NAME,
        map_name=FL_MAP,
        is_slippery=FL_SLIPPERY,
    )

    env.reset(seed=int(seed))

    env.unwrapped.s = int(
        initial_state
    )

    state = int(initial_state)

    rng = np.random.default_rng(seed)

    done = False
    reward = 0.0
    total_reward = 0.0
    steps = 0

    t0 = time.perf_counter()

    while (
        not done
        and steps < MAX_STEPS
    ):

        if rng.random() < epsilon:

            action = int(
                rng.integers(
                    0,
                    N_ACTIONS,
                )
            )

        else:

            action = int(
                np.argmax(Q[state])
            )

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        total_reward += float(reward)

        state = int(next_state)

        steps += 1

    elapsed = time.perf_counter() - t0

    env.close()

    failure = not (
        done
        and reward == 1
    )

    return {
        "return": float(total_reward),
        "failure": int(failure),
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
            ),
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

    pool = annotate_pool_returns(pool)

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

class RewardNoiseMutant(gym.Wrapper):
    def __init__(self, env, sigma=0.20):
        super().__init__(env)
        self.sigma = sigma

    def step(self, action):
        ns, r, term, trunc, info = self.env.step(action)

        if term and r > 0:
            r = float(r + np.random.normal(0.0, self.sigma))

        return ns, r, term, trunc, info

class RandomActionMutant(gym.Wrapper):
    def __init__(self, env, p=0.15):
        super().__init__(env)
        self.p = p

    def step(self, action):
        if np.random.rand() < self.p:
            action = int(np.random.randint(0, N_ACTIONS))

        return self.env.step(action)

class ObservationRepeatMutant(gym.Wrapper):
    def __init__(self, env, p=0.20):
        super().__init__(env)
        self.p = p
        self.prev = None

    def reset(self, **kwargs):
        self.prev = None
        return self.env.reset(**kwargs)

    def step(self, action):
        out = self.env.step(action)

        if self.prev is not None and np.random.rand() < self.p:
            returned = self.prev
        else:
            returned = out

        self.prev = out
        return returned

class ObservationMangleMutant(gym.Wrapper):
    def __init__(self, env, p=0.20):
        super().__init__(env)
        self.p = p
        self.buf = []

    def reset(self, **kwargs):
        self.buf.clear()
        return self.env.reset(**kwargs)

    def step(self, action):
        out = self.env.step(action)
        self.buf.append(out)

        if self.buf and np.random.rand() < self.p:
            return random.choice(self.buf)

        return out

def _make_rlmutation_env_fl(tag: str):
    base = gym.make(ENV_NAME, map_name=FL_MAP, is_slippery=FL_SLIPPERY)

    if tag == "RewardNoise":
        return RewardNoiseMutant(base, sigma=0.20)

    if tag == "RandomAction":
        return RandomActionMutant(base, p=0.15)

    if tag == "ObservationRepeat":
        return ObservationRepeatMutant(base, p=0.20)

    if tag == "ObservationMangle":
        return ObservationMangleMutant(base, p=0.20)

    return base

def _run_episode_mutant_fl(env, Q, initial_state, seed, epsilon=0.0):
    env.reset(seed=int(seed))
    env.unwrapped.s = int(initial_state)

    rng = np.random.default_rng(int(seed))
    state = int(initial_state)
    done = False
    steps = 0
    total_reward = 0.0
    reward = 0.0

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

    return {
        "return": float(total_reward),
        "failure": int(not (done and reward == 1)),
        "steps": int(steps),
        "time": float(time.perf_counter() - t0),
    }
