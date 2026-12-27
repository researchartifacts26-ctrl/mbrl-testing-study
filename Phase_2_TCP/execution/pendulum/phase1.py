"""PETS Pendulum phase1 execution."""
from pathlib import Path

ROOT = Path(globals().get('ROOT', Path(__file__).resolve().parents[3]))
TCP_ROOT = ROOT / 'Phase_2_TCP'
RUN_OUTPUT = Path(globals().get('RUN_OUTPUT', TCP_ROOT / 'runs/Pendulum/phase1'))
if RUN_OUTPUT.exists() and any(RUN_OUTPUT.iterdir()):
    raise FileExistsError(f'Choose an empty output directory: {RUN_OUTPUT}')

import os, sys, json, time, random, warnings

from dataclasses import dataclass

from pathlib import Path

from typing import Dict, List, Tuple, Any, Optional

import numpy as np

import pandas as pd

from tqdm import trange, tqdm

import torch

import torch.nn as nn

import gymnasium as gym

try:
    from sklearn.ensemble import RandomForestClassifier
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False
    print("[warn] scikit-learn not found — Indago will use proxy scoring.")

MASTER_SEED     = 42

EPISODE_BUDGET  = 500

NUM_RUNS        = 10

BASE_SEED_START = 5000

R_FAIL_PEND = -350.0

COS_BOUNDS   = (-1.0,  1.0)

SIN_BOUNDS   = (-1.0,  1.0)

THDOT_BOUNDS = (-8.0,  8.0)

NR_RL_SIGMA_ACTION = 0.3

random.seed(MASTER_SEED)

np.random.seed(MASTER_SEED)

DRIVE_ROOT = ROOT

AGENT_ROOT  = DRIVE_ROOT / "agents" / "pets" / "pendulum" / "pets_pendulum_base"

RESULTS_DIR = RUN_OUTPUT

FIGS_DIR    = RESULTS_DIR / "figs"

TABLES_DIR  = RESULTS_DIR / "tables"

RAW_DIR     = RESULTS_DIR / "raw"

for _d in [RESULTS_DIR, FIGS_DIR, TABLES_DIR, RAW_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

print("Paths ready.")

print("  AGENT_ROOT :", AGENT_ROOT)

print("  RESULTS_DIR:", RESULTS_DIR)

import pickle

def _slug(s: str) -> str:
    return s.replace("/", "_").replace(" ", "_").replace(":", "_")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

assert AGENT_ROOT.is_dir(), f"Agent bundle not found at {AGENT_ROOT}"

CKPT_DIR = AGENT_ROOT / "checkpoint"

assert CKPT_DIR.is_dir(), f"Checkpoint directory not found at {CKPT_DIR}"

with open(AGENT_ROOT / "config.json", "r") as _f:
    CONFIG_JSON = json.load(_f)

OBS_DIM  = CONFIG_JSON["obs_dim"]

ACT_DIM  = CONFIG_JSON["act_dim"]

ACT_LOW  = float(CONFIG_JSON["action_low"])

ACT_HIGH = float(CONFIG_JSON["action_high"])

PEND_MAX_STEPS = CONFIG_JSON["training"]["episode_len"]

@dataclass
class PETSConfig:
    ensemble_size : int
    hidden_dim    : int
    horizon       : int
    pop_size      : int
    elite_frac    : float
    num_iters     : int
    action_low    : float
    action_high   : float
    init_std      : float

PETS_CFG = PETSConfig(**CONFIG_JSON["pets_cfg"])

class DynamicsNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class EnsembleDynamics(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, ensemble_size: int, hidden_dim: int):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.models = nn.ModuleList([
            DynamicsNet(in_dim, out_dim, hidden_dim)
            for _ in range(ensemble_size)
        ])

    def predict_delta(self, x: torch.Tensor, model_idx: Optional[int] = None) -> torch.Tensor:


        if model_idx is not None:
            return self.models[model_idx](x)
        return torch.stack([m(x) for m in self.models], dim=0)

_ckpt = torch.load(CKPT_DIR / "ensemble.pt", map_location=device)

MODEL = EnsembleDynamics(
    _ckpt["in_dim"],
    _ckpt["out_dim"],
    _ckpt["ensemble_size"],
    _ckpt["hidden_dim"],
).to(device)

for _m, _sd in zip(MODEL.models, _ckpt["state_dicts"]):
    _m.load_state_dict(_sd)

MODEL.eval()

print(f"PETS ensemble loaded: {_ckpt['ensemble_size']} models, device={device}")

def make_env(seed: Optional[int] = None) -> gym.Env:
    env = gym.make("Pendulum-v1")
    if seed is not None:
        env.reset(seed=int(seed))
    return env

def reset_env(env: gym.Env, seed: Optional[int] = None) -> np.ndarray:
    obs, _ = env.reset(seed=int(seed)) if seed is not None else env.reset()
    return obs.astype(np.float32)

def step_env(env: gym.Env, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
    obs, rew, terminated, truncated, info = env.step(action)
    return obs.astype(np.float32), float(rew), bool(terminated or truncated), info

def pendulum_reward_torch(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:

    cos_th, sin_th, thdot = state[..., 0], state[..., 1], state[..., 2]
    theta = torch.atan2(sin_th, cos_th)
    cost  = theta**2 + 0.1 * thdot**2 + 0.001 * (action[..., 0]**2)
    return -cost

def clamp_obs(obs: np.ndarray) -> np.ndarray:

    obs    = obs.copy().astype(np.float32)
    obs[0] = np.clip(obs[0], *COS_BOUNDS)
    obs[1] = np.clip(obs[1], *SIN_BOUNDS)
    obs[2] = np.clip(obs[2], *THDOT_BOUNDS)
    return obs

def obs_from_seed(seed: int) -> np.ndarray:

    env = make_env()
    obs = reset_env(env, seed=int(seed))
    env.close()
    return obs

class PETSController:


    def __init__(self, model: EnsembleDynamics, cfg: PETSConfig,
                 obs_dim: int, act_dim: int):
        self.model   = model
        self.cfg     = cfg
        self.obs_dim = obs_dim
        self.act_dim = act_dim

    def plan(self, obs_np: np.ndarray) -> np.ndarray:

        cfg        = self.cfg
        horizon    = cfg.horizon
        pop_size   = cfg.pop_size
        elite_size = int(pop_size * cfg.elite_frac)

        mean = np.zeros((horizon, self.act_dim), dtype=np.float32)
        std  = np.ones((horizon, self.act_dim), dtype=np.float32) * cfg.init_std
        obs_t = torch.from_numpy(obs_np).float().to(device)

        self.model.eval()
        with torch.no_grad():
            for _ in range(cfg.num_iters):
                actions = np.random.normal(mean, std,
                                           size=(pop_size, horizon, self.act_dim))
                actions = np.clip(actions, cfg.action_low, cfg.action_high)
                returns = self._evaluate(obs_t, actions)
                elite   = actions[np.argsort(returns)[-elite_size:]]
                mean    = elite.mean(axis=0)
                std     = elite.std(axis=0) + 1e-6

        return np.clip(mean[0], cfg.action_low, cfg.action_high).astype(np.float32)

    def plan_with_cem_distribution(
        self,
        obs_np: np.ndarray
    ):

        cfg        = self.cfg
        horizon    = cfg.horizon
        pop_size   = cfg.pop_size
        elite_size = int(pop_size * cfg.elite_frac)

        mean = np.zeros(
            (horizon, self.act_dim),
            dtype=np.float32
        )

        std = np.ones(
            (horizon, self.act_dim),
            dtype=np.float32
        ) * cfg.init_std

        obs_t = torch.from_numpy(
            obs_np
        ).float().to(device)

        self.model.eval()

        with torch.no_grad():

            for _ in range(cfg.num_iters):

                actions = np.random.normal(
                    mean,
                    std,
                    size=(pop_size, horizon, self.act_dim)
                )

                actions = np.clip(
                    actions,
                    cfg.action_low,
                    cfg.action_high
                )

                returns = self._evaluate(
                    obs_t,
                    actions
                )

                elite = actions[
                    np.argsort(returns)[-elite_size:]
                ]

                mean = elite.mean(axis=0)

                std = elite.std(axis=0) + 1e-6

        action = np.clip(
            mean[0],
            cfg.action_low,
            cfg.action_high
        ).astype(np.float32)


        return action, mean, std

    def _evaluate(
        self, obs_t: torch.Tensor, actions_np: np.ndarray
    ) -> np.ndarray:
        pop_size, horizon, _ = actions_np.shape
        returns = np.zeros(pop_size, dtype=np.float32)
        model_idx = np.random.randint(self.model.ensemble_size)
        states    = obs_t.unsqueeze(0).repeat(pop_size, 1)

        with torch.no_grad():
            for t in range(horizon):
                act_t  = torch.from_numpy(actions_np[:, t]).float().to(device)
                x      = torch.cat([states, act_t], dim=-1)
                delta  = self.model.predict_delta(x, model_idx)
                states = states + delta
                returns += pendulum_reward_torch(states, act_t).cpu().numpy()

        return returns

CONTROLLER = PETSController(MODEL, PETS_CFG, OBS_DIM, ACT_DIM)

def compute_ensemble_variance(
    obs_np: np.ndarray
) -> float:

    obs = torch.from_numpy(
        obs_np.astype(np.float32)
    ).float().to(device)


    _, cem_mean, _ = (
        CONTROLLER.plan_with_cem_distribution(obs_np)
    )

    horizon = PETS_CFG.horizon

    ensemble_predictions = []

    with torch.no_grad():

        for model_idx in range(MODEL.ensemble_size):

            state = obs.unsqueeze(0)

            traj = []

            for t in range(horizon):

                action_t = torch.from_numpy(
                    cem_mean[t].reshape(1, -1)
                ).float().to(device)

                x = torch.cat(
                    [state, action_t],
                    dim=-1
                )

                delta = MODEL.predict_delta(
                    x,
                    model_idx=model_idx
                )

                state = state + delta

                traj.append(
                    state.squeeze(0)
                )

            traj = torch.stack(
                traj,
                dim=0
            )

            ensemble_predictions.append(traj)

    ensemble_predictions = torch.stack(
        ensemble_predictions,
        dim=0
    )

    variance = torch.var(
        ensemble_predictions,
        dim=0,
        unbiased=False
    ).mean()

    return float(variance.item())

def compute_cem_entropy(
    obs_np: np.ndarray
) -> float:

    obs_np = obs_np.astype(np.float32)

    _, final_mean_all_steps, final_std_all_steps = (
        CONTROLLER.plan_with_cem_distribution(obs_np)
    )

    entropy = 0.5 * np.log(
        2.0 * np.pi * np.e *
        (final_std_all_steps ** 2 + 1e-12)
    )

    cem_entropy = float(
        np.mean(entropy)
    )

    return cem_entropy

def compute_state_centroid(
    test_pool: List[Dict]
) -> np.ndarray:

    obs_list = []

    for t in test_pool:

        if "_obs_override" in t:
            obs = np.asarray(
                t["_obs_override"],
                dtype=np.float32,
            )
        else:
            obs = obs_from_seed(
                int(t["seed"])
            )

        obs_list.append(obs)

    return np.mean(obs_list, axis=0)

def attach_state_novelty(
    test_pool: List[Dict]
) -> List[Dict]:

    centroid = compute_state_centroid(test_pool)

    for t in test_pool:

        if "_obs_override" in t:
            obs = np.asarray(
                t["_obs_override"],
                dtype=np.float32,
            )
        else:
            obs = obs_from_seed(
                int(t["seed"])
            )

        novelty = np.linalg.norm(
            obs - centroid
        )

        t["StateNovelty"] = float(novelty)

    return test_pool

def compute_model_error(
    obs_np: np.ndarray,
) -> float:

    env = make_env()

    state = pendulum_state_from_obs(obs_np)

    env.reset()

    env.unwrapped.state = state.copy()

    obs_real = np.array(
        [
            np.cos(state[0]),
            np.sin(state[0]),
            state[1],
        ],
        dtype=np.float32,
    )


    action = CONTROLLER.plan(obs_real)


    next_obs_real, _, _, _ = step_env(
        env,
        action,
    )

    env.close()


    x_np = np.concatenate(
        [obs_real, action]
    )[None, ...]

    x = torch.from_numpy(
        x_np.astype(np.float32)
    ).float().to(device)

    with torch.no_grad():


        pred_delta = MODEL.predict_delta(
            x
        ).mean(dim=0)

    pred_next = (
        torch.from_numpy(obs_real)
        .float()
        .to(device)
        + pred_delta
    )

    pred_next = (
        pred_next
        .squeeze(0)
        .cpu()
        .numpy()
    )

    error = np.mean(
        (pred_next - next_obs_real) ** 2
    )

    return float(error)

def compute_reward_anomaly(
    obs_np: np.ndarray,
) -> float:

    env = make_env()

    state = pendulum_state_from_obs(obs_np)

    env.reset()

    env.unwrapped.state = state.copy()

    obs_real = np.array(
        [
            np.cos(state[0]),
            np.sin(state[0]),
            state[1],
        ],
        dtype=np.float32,
    )


    action = CONTROLLER.plan(obs_real)


    next_obs_real, reward_real, _, _ = step_env(
        env,
        action,
    )

    env.close()


    x_np = np.concatenate(
        [obs_real, action]
    )[None, ...]

    x = torch.from_numpy(
        x_np.astype(np.float32)
    ).float().to(device)

    with torch.no_grad():

        pred_delta = MODEL.predict_delta(
            x
        ).mean(dim=0)

    pred_next = (
        torch.from_numpy(obs_real)
        .float()
        .to(device)
        + pred_delta
    )

    pred_next = pred_next.squeeze(0)

    action_t = torch.from_numpy(
        action
    ).float().unsqueeze(0).to(device)

    pred_reward = pendulum_reward_torch(
        pred_next.unsqueeze(0),
        action_t,
    ).item()

    anomaly = abs(
        reward_real - pred_reward
    )

    return float(anomaly)

def extract_signals(
    obs_np: np.ndarray
) -> Dict[str, float]:

    (
        action,
        final_mean_all_steps,
        final_std_all_steps
    ) = CONTROLLER.plan_with_cem_distribution(obs_np)


    ens_var = compute_ensemble_variance(
        obs_np
    )


    entropy = 0.5 * np.log(
        2.0 * np.pi * np.e *
        (final_std_all_steps ** 2 + 1e-12)
    )

    cem_entropy = float(
        np.mean(entropy)
    )


    model_error = compute_model_error(obs_np)


    reward_anomaly = compute_reward_anomaly(obs_np)


    state_novelty = float(
        np.linalg.norm(obs_np)
    )

    return {

        "EnsembleVariance": float(ens_var),

        "CEMEntropy": float(cem_entropy),

        "ModelError": float(model_error),

        "RewardAnomaly": float(reward_anomaly),

        "StateNovelty": float(state_novelty),
    }

def attach_signals(test_pool: List[Dict]) -> List[Dict]:


    for t in tqdm(test_pool, desc="Extracting TCP signals", leave=True):
        if "_obs_override" in t:
            obs = np.asarray(t["_obs_override"], dtype=np.float32)
        else:
            obs = obs_from_seed(int(t["seed"]))

        sig = extract_signals(obs)
        t.update(sig)

    return test_pool

def run_episode(
    seed        : int,
    action_noise: float = 0.0,
    rng         : Optional[np.random.Generator] = None,
) -> Dict[str, Any]:


    env = make_env(seed=int(seed))
    obs = reset_env(env, seed=int(seed))

    cum_reward = 0.0
    steps      = 0
    t0         = time.perf_counter()

    while True:
        action = CONTROLLER.plan(obs)


        if action_noise > 0.0 and rng is not None:
            noise  = rng.normal(0.0, action_noise, size=action.shape).astype(np.float32)
            action = np.clip(action + noise, ACT_LOW, ACT_HIGH).astype(np.float32)

        obs, rew, done, _ = step_env(env, action)
        cum_reward += rew
        steps      += 1

        if done or steps >= PEND_MAX_STEPS:
            break

    elapsed = time.perf_counter() - t0
    env.close()

    return {
        "initial_state": int(seed),
        "return"       : float(cum_reward),
        "failure"      : int(cum_reward <= R_FAIL_PEND),
        "steps"        : int(steps),
        "time"         : float(elapsed),
    }

def pendulum_state_from_obs(obs_np: np.ndarray) -> np.ndarray:


    obs_np = np.asarray(obs_np, dtype=np.float32)
    theta = float(np.arctan2(obs_np[1], obs_np[0]))
    theta_dot = float(np.clip(obs_np[2], *THDOT_BOUNDS))
    return np.array([theta, theta_dot], dtype=np.float32)

def reset_env_with_optional_obs(seed: int, obs_override: Optional[np.ndarray] = None):


    env = make_env(seed=seed)
    obs = reset_env(env, seed=seed)

    if obs_override is not None:
        state = pendulum_state_from_obs(obs_override)
        env.unwrapped.state = state.copy()
        obs = np.array(
            [np.cos(state[0]), np.sin(state[0]), state[1]],
            dtype=np.float32
        )

    return env, obs.astype(np.float32)

def execute_test_once(test: Dict, framework: str) -> Dict[str, Any]:


    seed = int(test["seed"])
    obs_override = test.get("_obs_override", None)

    env, obs = reset_env_with_optional_obs(seed, obs_override)

    rng = np.random.default_rng(seed + 99999)

    cum_reward = 0.0
    steps = 0
    t0 = time.perf_counter()

    while True:
        action = CONTROLLER.plan(obs)


        if framework == "NR-RL":
            noise = rng.normal(0.0, NR_RL_SIGMA_ACTION, size=action.shape).astype(np.float32)
            action = np.clip(action + noise, ACT_LOW, ACT_HIGH).astype(np.float32)


        if framework == "RLMutation":
            tag = test.get("mutant", "NONE")
            sigma_rw = 5.0
            sigma_an = 0.3
            sigma_on = 0.02
            p_ad = 0.15

            if tag == "AN":
                action = np.clip(
                    action + rng.normal(0.0, sigma_an, size=action.shape).astype(np.float32),
                    ACT_LOW, ACT_HIGH
                ).astype(np.float32)

            elif tag == "AD":
                if rng.random() < p_ad:
                    action = np.zeros_like(action)

            next_obs, rew, done, _ = step_env(env, action)

            if tag == "RW":

                rew = rew + float(rng.normal(0.0, sigma_rw))

            elif tag == "ON":
                noise = rng.normal(0.0, sigma_on, size=next_obs.shape).astype(np.float32)
                next_obs = clamp_obs(next_obs + noise)

        else:
            next_obs, rew, done, _ = step_env(env, action)

        cum_reward += float(rew)
        obs = next_obs.astype(np.float32)
        steps += 1

        if done or steps >= PEND_MAX_STEPS:
            break

    elapsed = time.perf_counter() - t0
    env.close()

    return {
        "return": float(cum_reward),
        "failure": int(cum_reward <= R_FAIL_PEND),
        "steps": int(steps),
        "time": float(elapsed),
    }

def execute_pool_once(test_pool: List[Dict], framework: str) -> List[Dict]:


    for t in tqdm(test_pool, desc=f"Executing pool once [{framework}]", leave=True):
        outcome = execute_test_once(t, framework)
        t.update(outcome)
    return test_pool

def compute_metrics(results_df: pd.DataFrame, tcp_time: float = 0.0) -> Dict:


    failures = results_df["failure"].values.astype(int)
    times    = results_df["time"].values.astype(float)

    n              = len(failures)
    total_failures = int(np.sum(failures))

    FR = total_failures / n if n > 0 else np.nan

    if total_failures > 0:
        first_idx = int(np.where(failures == 1)[0][0])
        TTF_tests = first_idx + 1
        TTF_time  = float(np.sum(times[: first_idx + 1]))
    else:
        TTF_tests = np.nan
        TTF_time  = np.nan

    if total_failures > 0:
        positions = np.where(failures == 1)[0] + 1
        APFD      = float(
            1.0 - (np.sum(positions) / (n * total_failures)) + (1.0 / (2.0 * n))
        )
    else:
        APFD = np.nan

    if total_failures > 0:
        cum_time   = np.cumsum(times)
        fail_times = cum_time[np.where(failures == 1)[0]]
        total_time = cum_time[-1]
        APFD_time  = float(
            1.0 - (np.sum(fail_times) / (total_time * total_failures))
            + (1.0 / (2.0 * total_time))
        ) if total_time > 0 else np.nan
    else:
        APFD_time = np.nan

    Per_test_overhead = float(tcp_time / n) if n > 0 else np.nan

    return {
        "FR"               : float(FR),
        "TTF_tests"        : float(TTF_tests) if not np.isnan(TTF_tests) else np.nan,
        "TTF_time"         : float(TTF_time)  if not np.isnan(TTF_time)  else np.nan,
        "APFD"             : float(APFD)      if not np.isnan(APFD)      else np.nan,
        "APFD_time"        : float(APFD_time) if not np.isnan(APFD_time) else np.nan,
        "TCP_time"         : float(tcp_time),
        "Per_test_overhead": float(Per_test_overhead) if not np.isnan(Per_test_overhead) else np.nan,
    }

def tcp_fifo(test_pool: List[Dict], **_) -> List[Dict]:
    return sorted(test_pool, key=lambda x: x["episode_id"])

def tcp_random(test_pool: List[Dict], seed: int = MASTER_SEED, **_) -> List[Dict]:
    rng = np.random.default_rng(seed)
    shuffled = test_pool.copy()
    rng.shuffle(shuffled)
    return shuffled

def tcp_ensemble_variance(test_pool: List[Dict], **_) -> List[Dict]:
    return sorted(
        test_pool,
        key=lambda x: float(x.get("EnsembleVariance", 0.0)),
        reverse=True
    )

def tcp_cem_entropy(test_pool: List[Dict], **_) -> List[Dict]:
    return sorted(
        test_pool,
        key=lambda x: float(x.get("CEMEntropy", 0.0)),
        reverse=True
    )

def tcp_state_novelty(pool, **_):

    return sorted(
        pool,
        key=lambda x: x["StateNovelty"],
        reverse=True,
    )

def tcp_model_error(pool, **_):

    return sorted(
        pool,
        key=lambda x: x["ModelError"],
        reverse=True,
    )

def tcp_reward_anomaly(pool, **_):

    return sorted(
        pool,
        key=lambda x: x["RewardAnomaly"],
        reverse=True,
    )

TCP_REGISTRY = {
    "FIFO": tcp_fifo,
    "Random": tcp_random,
    "EnsembleVariance": tcp_ensemble_variance,
    "CEMEntropy": tcp_cem_entropy,
    "ModelError": tcp_model_error,
    "RewardAnomaly": tcp_reward_anomaly,
    "StateNovelty": tcp_state_novelty,
}

TCP_ORDER = ["FIFO", "Random", "EnsembleVariance", "CEMEntropy", "ModelError", "RewardAnomaly", "StateNovelty"]

def apply_tcp(
    test_pool: List[Dict],
    tcp_name: str,
    run_seed: int = MASTER_SEED,
) -> Tuple[List[Dict], float]:

    func = TCP_REGISTRY[tcp_name]

    t0 = time.perf_counter()
    if tcp_name == "Random":
        ordered = func(test_pool, seed=run_seed)
    else:
        ordered = func(test_pool)
    tcp_time = time.perf_counter() - t0

    return ordered, tcp_time

def evaluate_ordered_pool(
    ordered_pool: List[Dict],
    tcp_time: float,
) -> Tuple[pd.DataFrame, Dict]:


    rows = []

    for t in ordered_pool:
        rows.append({
            "failure": int(t["failure"]),
            "time": float(t["time"]),
            "return": float(t.get("return", np.nan)),
            "steps": int(t.get("steps", -1)),
            "seed": int(t["seed"]),
            "episode_id": int(t["episode_id"]),
        })

    df = pd.DataFrame(rows)
    metrics = compute_metrics(df, tcp_time=tcp_time)
    return df, metrics

def generate_deterministic_pool(
    base_seed : int,
    size      : int = EPISODE_BUDGET,
) -> List[Dict]:

    pool = []
    for i in range(size):
        seed = int(base_seed + i)
        pool.append({
            "episode_id"   : i,
            "seed"         : seed,
            "initial_state": seed,
        })
    return pool

def generate_random_pool(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
):

    pool = []

    for i in range(budget):

        seed = int(base_seed + i)

        pool.append({
            "episode_id": i,
            "seed": seed,
            "initial_state": seed,
        })

    return pool

def run_single_experiment(
    base_seed: int,
    run_id: int,
):

    print(f"\nGenerating random pool ...")

    test_pool = generate_random_pool(
        base_seed=base_seed,
        budget=EPISODE_BUDGET,
    )


    test_pool = attach_signals(test_pool)


    test_pool = execute_pool_once(
        test_pool,
        framework="PETS",
    )

    fr = np.mean([
        t["failure"]
        for t in test_pool
    ])

    returns = [
        t["return"]
        for t in test_pool
    ]

    print(
        f"Pool ready: "
        f"{len(test_pool)} eps | "
        f"FR={fr:.3f} | "
        f"return=[{min(returns):.1f}, {max(returns):.1f}]"
    )

    rows = []

    for tcp_name in TCP_REGISTRY:

        ordered, tcp_time = apply_tcp(
            test_pool,
            tcp_name,
            run_seed=base_seed,
        )

        df, metrics = evaluate_ordered_pool(
            ordered,
            tcp_time,
        )

        csv_path = (
            RAW_DIR /
            f"{_slug(tcp_name)}_run{run_id}.csv"
        )

        df.to_csv(csv_path, index=False)

        row = {
            "run_id": run_id,
            "TCP": tcp_name,
        }

        row.update(metrics)

        rows.append(row)

        print(
            f"{tcp_name:20s}: "
            f"APFD={metrics['APFD']:.4f}"
        )

    return rows

def run_full_experiment(
    num_runs: int = NUM_RUNS,
):


    results_path = RAW_DIR / "results_all_runs.csv"

    if results_path.exists():

        existing = pd.read_csv(results_path)

        all_rows = existing.to_dict("records")

        completed_runs = sorted(
            existing["run_id"].unique()
        )

        print(
            f"Found existing results: "
            f"{len(existing)} rows"
        )

        print(
            f"Completed runs: "
            f"{completed_runs}"
        )

    else:
        all_rows = []
        completed_runs = []


    for run_id in range(num_runs):


        if run_id in completed_runs:

            print(
                f"Skipping completed run {run_id}"
            )

            continue

        base_seed = (
            BASE_SEED_START
            + run_id * 10_000
        )


        print(
            f"RUN {run_id+1}/{num_runs} "
            f"(base_seed={base_seed})"
        )


        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)

        rows = run_single_experiment(
            base_seed=base_seed,
            run_id=run_id,
        )

        all_rows.extend(rows)


        ckpt = pd.DataFrame(all_rows)

        ckpt.to_csv(
            RAW_DIR / "results_checkpoint.csv",
            index=False,
        )

        ckpt.to_csv(
            RAW_DIR / "results_all_runs.csv",
            index=False,
        )

        print(
            f"Checkpoint saved "
            f"(run {run_id})"
        )


    results = pd.DataFrame(all_rows)

    results.to_csv(
        RAW_DIR / "results_all_runs.csv",
        index=False,
    )

    print(
        f"\nDone. Final shape: "
        f"{results.shape}"
    )

    return results


def main():
    return run_full_experiment(num_runs=NUM_RUNS)
