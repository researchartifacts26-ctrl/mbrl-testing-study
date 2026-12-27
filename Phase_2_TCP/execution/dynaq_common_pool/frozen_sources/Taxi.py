import random, time
from collections import Counter
from typing import Dict, List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
MASTER_SEED = 42
ENV_NAME = 'Taxi-v4'
MAX_STEPS = 200
EPSILON = 0.01
N_STATES = 500
N_ACTIONS = 6


def decode_taxi(state: int):

    state = int(state)

    d = state % 4
    state //= 4

    p = state % 5
    state //= 5

    c = state % 5
    state //= 5

    r = state

    return r, c, p, d

def encode_taxi(r, c, p, d):

    return int(
        ((r * 5 + c) * 5 + p) * 4 + d
    )

def run_episode(
    initial_state,
    seed,
    epsilon=EPSILON,
):

    env = gym.make(ENV_NAME)

    env.reset(seed=int(seed))
    env.unwrapped.s = int(initial_state)

    state = int(initial_state)

    rng = np.random.default_rng(seed)

    total_reward = 0.0
    steps = 0

    done = False

    t0 = time.perf_counter()

    while not done and steps < MAX_STEPS:

        if rng.random() < epsilon:
            action = int(rng.integers(0, N_ACTIONS))
        else:
            action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        total_reward += reward
        state = int(next_state)

        steps += 1

    elapsed = time.perf_counter() - t0

    env.close()

    return {
        "return": float(total_reward),
        "failure": int(total_reward < 0),
        "steps": int(steps),
        "time": float(elapsed),
    }

def softmax(q):

    q = q - np.max(q)

    e = np.exp(q)

    return e / np.sum(e)

def extract_tcp_signals(test):

    s = int(test["initial_state"])

    q = Q[s]

    probs = softmax(q)

    entropy = float(
        -np.sum(
            probs * np.log(probs + 1e-12)
        )
    )

    confidence = float(np.max(probs))

    q_sorted = np.sort(q)[::-1]

    margin = (
        float(q_sorted[0] - q_sorted[1])
        if len(q_sorted) >= 2
        else 0.0
    )

    q_variance = float(np.var(q))

    value_return_gap = abs(
        float(np.max(q))
        - float(test["return"])
    )

    return {
        "Entropy": entropy,
        "Confidence": confidence,
        "Margin": margin,
        "QVariance": q_variance,
        "ValueReturnGap": value_return_gap,
    }

def attach_signals(pool):

    for t in pool:
        t.update(
            extract_tcp_signals(t)
        )

    counts = Counter(
        int(t["initial_state"])
        for t in pool
    )

    for t in pool:

        s = int(t["initial_state"])

        t["StateNovelty"] = 1.0 / counts[s]

    return pool

def tcp_fifo(pool):
    return sorted(pool, key=lambda x: x["episode_id"])

def tcp_random(pool, seed):

    pool = pool.copy()

    rng = np.random.default_rng(seed)

    rng.shuffle(pool)

    return pool

def tcp_entropy(pool):
    return sorted(pool, key=lambda x: x["Entropy"], reverse=True)

def tcp_margin(pool):
    return sorted(pool, key=lambda x: x["Margin"])

def tcp_confidence(pool):
    return sorted(pool, key=lambda x: x["Confidence"])

def tcp_value_return_gap(pool):
    return sorted(pool, key=lambda x: x["ValueReturnGap"], reverse=True)

def tcp_q_variance(pool):
    return sorted(pool, key=lambda x: x["QVariance"], reverse=True)

def tcp_state_novelty(pool):
    return sorted(pool, key=lambda x: x["StateNovelty"], reverse=True)

class _RN_RewardNoise(gym.Wrapper):
    """Corruption: add Gaussian noise to positive rewards."""
    def __init__(self, env, p: float = 0.2, sigma: float = 0.5):
        super().__init__(env)
        self.p     = p
        self.sigma = sigma

    def step(self, a):
        s2, r, term, trunc, info = self.env.step(a)
        if r > 0 and np.random.rand() < self.p:
            r = float(r + np.random.normal(0.0, self.sigma))
        return s2, r, term, trunc, info

class _M_MangledObs(gym.Wrapper):
    """Corruption: randomly replay a past observation."""
    def __init__(self, env, p: float = 0.2):
        super().__init__(env)
        self.p   = p
        self.buf : List = []

    def reset(self, **kw):
        self.buf.clear()
        return self.env.reset(**kw)

    def step(self, a):
        out = self.env.step(a)
        self.buf.append(out)
        if self.p > 0 and self.buf and np.random.rand() < self.p:
            out = random.choice(self.buf)
        return out

class _R_RepeatObs(gym.Wrapper):
    """Corruption: repeat previous observation with probability p."""
    def __init__(self, env, p: float = 0.2):
        super().__init__(env)
        self.p    = p
        self.prev = None

    def reset(self, **kw):
        self.prev = None
        return self.env.reset(**kw)

    def step(self, a):
        out = self.env.step(a)
        if self.prev is not None and np.random.rand() < self.p:
            out = self.prev
        self.prev = out
        return out

def _run_episode_on_wrapped(env, seed: int, initial_state: int) -> Dict:
    env.reset(seed=int(seed))
    env.unwrapped.s = int(initial_state)
    state           = int(initial_state)
    total           = 0.0
    steps           = 0
    done            = False
    t0              = time.perf_counter()

    while not done and steps < MAX_STEPS:
        action = int(np.argmax(Q[state]))
        out    = env.step(action)
        if len(out) == 5:
            next_s, r, term, trunc, _ = out
            done = term or trunc
        else:
            next_s, r, done, _ = out

        total += r
        state  = int(next_s)
        steps += 1

    return {
        "return" : float(total),
        "failure": int(total < 0),
        "steps"  : int(steps),
        "time"   : float(time.perf_counter() - t0),
    }
