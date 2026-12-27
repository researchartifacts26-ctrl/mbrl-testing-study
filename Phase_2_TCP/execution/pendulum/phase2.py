"""PETS Pendulum phase2 execution."""
from pathlib import Path

ROOT = Path(globals().get('ROOT', Path(__file__).resolve().parents[3]))
TCP_ROOT = ROOT / 'Phase_2_TCP'
RUN_OUTPUT = Path(globals().get('RUN_OUTPUT', TCP_ROOT / 'runs/Pendulum/phase2'))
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

EPISODE_BUDGET  = 1500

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

POOLS_DIR = RAW_DIR / "pools"

SIGNALS_DIR = RAW_DIR / "signals"

EXEC_DIR = RAW_DIR / "executed"

DONE_DIR = RAW_DIR / "done_flags"

for _d in [POOLS_DIR, SIGNALS_DIR, EXEC_DIR, DONE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

def save_pickle(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def flag_path(run_id, fw_name, stage):
    return DONE_DIR / f"run{run_id}_{_slug(fw_name)}_{stage}.done"

def is_done(run_id, fw_name, stage):
    return flag_path(run_id, fw_name, stage).exists()

def mark_done(run_id, fw_name, stage):
    flag_path(run_id, fw_name, stage).write_text("done")

def pool_path(run_id, fw_name):
    return POOLS_DIR / f"run{run_id}_{_slug(fw_name)}_pool.pkl"

def signal_path(run_id, fw_name):
    return SIGNALS_DIR / f"run{run_id}_{_slug(fw_name)}_signals.pkl"

def executed_path(run_id, fw_name):
    return EXEC_DIR / f"run{run_id}_{_slug(fw_name)}_executed.pkl"

def summary_path(run_id, fw_name):
    return RAW_DIR / f"summary_run{run_id}_{_slug(fw_name)}.csv"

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
        self, obs_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:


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

        action = np.clip(mean[0], cfg.action_low, cfg.action_high).astype(np.float32)
        return action, mean[0], std[0]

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

def compute_ensemble_variance(obs_np: np.ndarray, action_np: Optional[np.ndarray] = None) -> float:


    obs_np = obs_np.astype(np.float32)

    if action_np is None:
        action_np = CONTROLLER.plan(obs_np)

    action_np = np.asarray(action_np, dtype=np.float32).reshape(-1)

    x_np = np.concatenate([obs_np, action_np])[None, ...].astype(np.float32)
    x = torch.from_numpy(x_np).float().to(device)

    with torch.no_grad():
        deltas = MODEL.predict_delta(x)
        deltas = deltas.squeeze(1)
        var = torch.var(deltas, dim=0, unbiased=False).mean().item()

    return float(var)

def compute_cem_entropy(obs_np: np.ndarray) -> float:


    obs_np = obs_np.astype(np.float32)

    _, _, final_std = CONTROLLER.plan_with_cem_distribution(obs_np)

    final_std = np.asarray(final_std, dtype=np.float32)
    entropy = 0.5 * np.log(2.0 * np.pi * np.e * (final_std ** 2 + 1e-12))

    return float(np.mean(entropy))

def extract_signals(obs_np: np.ndarray) -> Dict[str, float]:


    action, _, final_std = CONTROLLER.plan_with_cem_distribution(obs_np)

    ens_var = compute_ensemble_variance(obs_np, action_np=action)

    entropy = 0.5 * np.log(2.0 * np.pi * np.e * (final_std ** 2 + 1e-12))
    cem_entropy = float(np.mean(entropy))

    return {
        "EnsembleVariance": float(ens_var),
        "CEMEntropy": float(cem_entropy),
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

TCP_REGISTRY = {
    "FIFO": tcp_fifo,
    "Random": tcp_random,
    "EnsembleVariance": tcp_ensemble_variance,
    "CEMEntropy": tcp_cem_entropy,
}

TCP_ORDER = ["FIFO", "Random", "EnsembleVariance", "CEMEntropy"]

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

def _indago_features_from_obs(obs_np: np.ndarray) -> List[float]:


    obs_np = np.asarray(obs_np, dtype=np.float32)
    ens_var = compute_ensemble_variance(obs_np)

    return [
        float(obs_np[0]),
        float(obs_np[1]),
        float(obs_np[2]),
        float(ens_var),
    ]

def generate_tests_indago(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
    pool_size: Optional[int] = None,
    train_size: int = 50,
) -> List[Dict]:


    if pool_size is None:
        pool_size = max(2 * budget, budget + train_size)

    rng = np.random.default_rng(base_seed)


    candidates = []
    features = []

    print("Indago: extracting candidate features...")

    for i in tqdm(range(pool_size), leave=False):
        seed = int(base_seed + i)
        obs = obs_from_seed(seed)

        feat = _indago_features_from_obs(obs)

        candidates.append({
            "episode_id": i,
            "seed": seed,
            "initial_state": seed,
        })
        features.append(feat)

    features = np.asarray(features, dtype=np.float32)


    train_size = min(train_size, pool_size)
    train_idx = rng.choice(pool_size, size=train_size, replace=False)

    print(f"Indago: labeling {len(train_idx)} samples...")

    y_train = []
    for idx in tqdm(train_idx, leave=False):
        seed = candidates[int(idx)]["seed"]
        result = run_episode(seed=seed)
        y_train.append(result["failure"])

    y_train = np.asarray(y_train, dtype=int)


    if _SKLEARN_OK and len(np.unique(y_train)) > 1:
        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=base_seed,
            class_weight="balanced",
            n_jobs=-1,
        )
        clf.fit(features[train_idx], y_train)
        risk_scores = clf.predict_proba(features)[:, 1]
    else:
        print("[warn] Indago RF fallback → using EnsembleVariance proxy")
        risk_scores = features[:, 3]


    order = np.argsort(-risk_scores)

    n_high = int(0.50 * budget)
    n_mid = int(0.25 * budget)
    n_rand = budget - n_high - n_mid


    high_idx = list(order[:n_high])


    mid_start = int(0.35 * len(order))
    mid_end = int(0.75 * len(order))
    mid_candidates = list(order[mid_start:mid_end])
    rng.shuffle(mid_candidates)
    mid_idx = mid_candidates[:n_mid]


    used = set(high_idx + mid_idx)
    remaining = [i for i in range(pool_size) if i not in used]

    if len(remaining) < n_rand:
        rand_idx = remaining
    else:
        rand_idx = list(rng.choice(remaining, size=n_rand, replace=False))

    selected_idx = high_idx + mid_idx + rand_idx
    rng.shuffle(selected_idx)


    pool = []

    for rank, idx in enumerate(selected_idx):
        idx = int(idx)

        group = (
            "high_risk" if idx in high_idx else
            "mid_risk" if idx in mid_idx else
            "random"
        )

        t = candidates[idx].copy()
        t["episode_id"] = rank
        t["indago_risk"] = float(risk_scores[idx])
        t["indago_group"] = group

        pool.append(t)


    risks = [t["indago_risk"] for t in pool]

    print(
        f"Indago pool stats → "
        f"risk[min={np.min(risks):.3f}, mean={np.mean(risks):.3f}, max={np.max(risks):.3f}] | "
        f"group_counts={{"
        f"high:{sum(t['indago_group']=='high_risk' for t in pool)}, "
        f"mid:{sum(t['indago_group']=='mid_risk' for t in pool)}, "
        f"rand:{sum(t['indago_group']=='random' for t in pool)}}}"
    )

    return pool

def _mutate_obs(obs_np: np.ndarray, rng: np.random.Generator, sigma: float = 0.1) -> np.ndarray:


    obs_np = np.asarray(obs_np, dtype=np.float32)

    noise = rng.normal(0.0, sigma, size=obs_np.shape).astype(np.float32)
    mutated = obs_np + noise

    return clamp_obs(mutated)

def generate_tests_starla(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
    pop_size: Optional[int] = None,
    mutation_sigma: float = 0.1,
) -> List[Dict]:

    rng = np.random.default_rng(base_seed)

    if pop_size is None:
        pop_size = min(50, budget)

    gens = int(np.ceil(budget / pop_size))

    pop = []
    for i in range(pop_size):
        seed = int(base_seed + i)
        obs = obs_from_seed(seed)
        pop.append((obs, seed))

    pool = []

    for _ in trange(gens, desc="STARLA: evolving", leave=False):
        scored = []

        for obs, seed in pop:
            ens_var = compute_ensemble_variance(obs)
            scored.append((ens_var, obs, seed))

            pool.append({
                "episode_id": len(pool),
                "seed": int(seed),
                "initial_state": int(seed),
                "_obs_override": obs.copy(),
                "STARLA_fitness": float(ens_var),
            })

            if len(pool) >= budget:
                break

        if len(pool) >= budget:
            break

        scored.sort(key=lambda x: x[0], reverse=True)
        n_parents = max(1, pop_size // 2)
        parents = [(obs, seed) for _, obs, seed in scored[:n_parents]]

        offspring = []
        while len(offspring) < pop_size - n_parents:
            p_obs, p_seed = parents[int(rng.integers(0, n_parents))]
            m_obs = _mutate_obs(p_obs, rng, sigma=mutation_sigma)
            offspring.append((m_obs, p_seed))

        pop = parents + offspring

    return pool[:budget]

def _bd_pendulum(obs_np: np.ndarray) -> Tuple[int, int]:


    angle       = float(np.arctan2(obs_np[1], obs_np[0]))
    theta_dot   = float(obs_np[2])
    angle_bin   = int(np.clip((angle + np.pi) / (2 * np.pi / 5), 0, 4))
    vel_bin     = int(np.clip((theta_dot + 8.0) / (16.0 / 5), 0, 4))
    return (angle_bin, vel_bin)

def generate_tests_qd(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
    init_seeds: Optional[int] = None,
) -> List[Dict]:

    if init_seeds is None:
        init_seeds = min(50, max(budget, 2 * budget))
    """
    QD-Testing for PETS Pendulum.
    Archive maps BD cell → best (failure_flag, −steps).
    Mutation: obs perturbation with clamping.
    """
    rng     = np.random.default_rng(base_seed)
    archive : Dict[Tuple, Dict] = {}
    pool    : List[Dict]        = []

    def _score(fail: int, steps: int) -> Tuple[int, int]:
        return (int(fail), -int(steps))

    def _try_add(obs: np.ndarray, seed: int) -> None:
        ens_var = compute_ensemble_variance(obs)
        cem_ent = compute_cem_entropy(obs)
        result  = run_episode(seed=seed)
        cell    = _bd_pendulum(obs)
        sc      = _score(result["failure"], result["steps"])

        if (cell not in archive) or (sc > archive[cell]["score"]):
            archive[cell] = {"obs": obs, "seed": seed, "score": sc}

        pool.append({
            "episode_id"      : len(pool),
            "seed"            : int(seed),
            "initial_state"   : int(seed),
            "_obs_override"   : obs.copy(),
            "EnsembleVariance": ens_var,
            "CEMEntropy"      : cem_ent,
        })


    for i in trange(init_seeds, desc="QD-Testing: init", leave=False):
        seed = int(base_seed + i)
        obs  = obs_from_seed(seed)
        _try_add(obs, seed)


    while len(pool) < budget:
        if archive:
            elite   = random.choice(list(archive.values()))
            obs_new = _mutate_obs(elite["obs"], rng, sigma=0.15)
            seed    = elite["seed"]
        else:
            seed    = int(base_seed + len(pool))
            obs_new = obs_from_seed(seed)
        _try_add(obs_new, seed)

    return pool[:budget]

def generate_tests_rlmutation(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
) -> List[Dict]:


    mutants = ["RW", "AN", "ON", "AD"]
    pool = []

    for i in range(budget):
        seed = int(base_seed + i)
        tag = mutants[i % len(mutants)]

        pool.append({
            "episode_id": i,
            "seed": seed,
            "initial_state": seed,
            "mutant": tag,
        })

    return pool

def generate_tests_mdpfuzz(
    base_seed: int,
    budget: int = EPISODE_BUDGET,
    init_size: Optional[int] = None,
) -> List[Dict]:

    if init_size is None:
        init_size = min(50, max(budget, 2 * budget))
    """
    MDPFuzz for PETS Pendulum.
    Corpus = failure-producing or coverage-novel initial states.
    Coverage = unique BD cells.
    """
    rng      = np.random.default_rng(base_seed)
    corpus   : List[Tuple[np.ndarray, int]] = []
    coverage : set                           = set()
    pool     : List[Dict]                    = []

    def _fuzz_add(obs: np.ndarray, seed: int) -> None:
        ens_var = compute_ensemble_variance(obs)
        cem_ent = compute_cem_entropy(obs)
        result  = run_episode(seed=seed)
        cell    = _bd_pendulum(obs)

        if result["failure"] or cell not in coverage:
            corpus.append((obs.copy(), seed))
            coverage.add(cell)

        pool.append({
            "episode_id"      : len(pool),
            "seed"            : int(seed),
            "initial_state"   : int(seed),
            "_obs_override"   : obs.copy(),
            "EnsembleVariance": ens_var,
            "CEMEntropy"      : cem_ent,
        })


    for i in trange(init_size, desc="MDPFuzz: init", leave=False):
        seed = int(base_seed + i)
        obs  = obs_from_seed(seed)
        _fuzz_add(obs, seed)

    if not corpus:

        corpus = [(pool[i]["_obs_override"], pool[i]["seed"])
                  for i in range(min(50, len(pool)))]


    while len(pool) < budget:
        p_obs, p_seed = corpus[int(rng.integers(0, len(corpus)))]
        obs_new = _mutate_obs(p_obs, rng, sigma=0.15)

        new_seed = max(0, p_seed + int(rng.integers(-200, 200)))
        _fuzz_add(obs_new, new_seed)

    return pool[:budget]

def generate_tests_nrrl(
    base_seed : int,
    budget    : int = EPISODE_BUDGET,
) -> List[Dict]:

    pool = []
    for i in range(budget):
        seed = int(base_seed + i)
        pool.append({
            "episode_id"   : i,
            "seed"         : seed,
            "initial_state": seed,
        })
    return pool

FRAMEWORK_REGISTRY: Dict[str, Dict] = {
    "Indago": {
        "gen": generate_tests_indago,
    },
    "STARLA": {
        "gen": generate_tests_starla,
    },
    "QD-Testing": {
        "gen": generate_tests_qd,
    },
    "RLMutation": {
        "gen": generate_tests_rlmutation,
    },
    "MDPFuzz": {
        "gen": generate_tests_mdpfuzz,
    },
    "NR-RL": {
        "gen": generate_tests_nrrl,
    },
}

def run_single_experiment_resumable(base_seed: int, run_id: int) -> List[Dict]:
    rows = []

    for fw_name, fw in FRAMEWORK_REGISTRY.items():

        print(f"RUN {run_id} | FRAMEWORK: {fw_name}")


        p_pool = pool_path(run_id, fw_name)

        if p_pool.exists() and is_done(run_id, fw_name, "generated"):
            print(f"Loaded generated pool: {p_pool}")
            test_pool = load_pickle(p_pool)
            t_gen = np.nan
        else:
            print(f"Generating pool for {fw_name} ...")
            t0 = time.perf_counter()
            test_pool = fw["gen"](base_seed=base_seed, budget=EPISODE_BUDGET)
            t_gen = time.perf_counter() - t0

            assert len(test_pool) == EPISODE_BUDGET, (
                f"{fw_name}: pool size {len(test_pool)} != {EPISODE_BUDGET}"
            )

            for i, t in enumerate(test_pool):
                t["episode_id"] = i

            save_pickle(test_pool, p_pool)
            mark_done(run_id, fw_name, "generated")
            print(f"Generated and saved pool: {p_pool}")


        p_sig = signal_path(run_id, fw_name)

        if p_sig.exists() and is_done(run_id, fw_name, "signals"):
            print(f"Loaded signal-attached pool: {p_sig}")
            test_pool = load_pickle(p_sig)
        else:
            print(f"Attaching TCP signals for {fw_name} ...")
            test_pool = attach_signals(test_pool)

            save_pickle(test_pool, p_sig)
            mark_done(run_id, fw_name, "signals")
            print(f"Signals saved: {p_sig}")


        p_exec = executed_path(run_id, fw_name)

        if p_exec.exists() and is_done(run_id, fw_name, "executed"):
            print(f"Loaded executed pool: {p_exec}")
            test_pool = load_pickle(p_exec)
        else:
            print(f"Executing pool once for {fw_name} ...")
            test_pool = execute_pool_once(test_pool, framework=fw_name)

            save_pickle(test_pool, p_exec)
            mark_done(run_id, fw_name, "executed")
            print(f"Executed pool saved: {p_exec}")

        fr = np.mean([t["failure"] for t in test_pool])
        ret_min = np.min([t["return"] for t in test_pool])
        ret_max = np.max([t["return"] for t in test_pool])
        print(f"Pool summary: FR={fr:.3f}, return=[{ret_min:.1f}, {ret_max:.1f}]")


        fw_rows = []

        expected_n = len(test_pool)
        expected_fr = float(np.mean([int(t["failure"]) for t in test_pool]))

        for tcp_name in TCP_REGISTRY:
            csv_path = RAW_DIR / f"{_slug(fw_name)}_{_slug(tcp_name)}_run{run_id}.csv"

            use_existing = False

            if csv_path.exists():
                old_df = pd.read_csv(csv_path)

                old_n = len(old_df)
                old_fr = float(old_df["failure"].mean()) if "failure" in old_df.columns and old_n > 0 else np.nan

                if old_n == expected_n and np.isclose(old_fr, expected_fr, atol=1e-9):
                    use_existing = True
                    print(f"Existing valid TCP result found: {fw_name} + {tcp_name}")
                else:
                    print(
                        f"Stale TCP CSV detected for {fw_name} + {tcp_name}: "
                        f"old_n={old_n}, expected_n={expected_n}, "
                        f"old_FR={old_fr:.3f}, expected_FR={expected_fr:.3f}. Recomputing..."
                    )
                    csv_path.unlink()

            if use_existing:
                df = pd.read_csv(csv_path)
                metrics = compute_metrics(df, tcp_time=0.0)
            else:
                print(f"Applying TCP: {tcp_name}")
                ordered, tcp_time = apply_tcp(test_pool, tcp_name, run_seed=base_seed)
                df, metrics = evaluate_ordered_pool(ordered, tcp_time)
                df.to_csv(csv_path, index=False)

            row = {
                "run_id": run_id,
                "framework": fw_name,
                "tcp": tcp_name,
                "gen_time_s": float(t_gen) if not np.isnan(t_gen) else np.nan,
            }
            row.update(metrics)
            rows.append(row)
            fw_rows.append(row)

            print(
                f"  {tcp_name:18s} | "
                f"APFD={metrics['APFD']:.4f} | "
                f"TTF={metrics['TTF_tests']} | "
                f"FR={metrics['FR']:.3f}"
            )


        pd.DataFrame(fw_rows).to_csv(summary_path(run_id, fw_name), index=False)
        mark_done(run_id, fw_name, "tcp_done")

    return rows

def run_full_experiment_resumable(num_runs: int = NUM_RUNS) -> pd.DataFrame:
    all_rows = []

    for run_id in range(num_runs):
        base_seed = BASE_SEED_START + run_id * 10_000


        print(f"Run {run_id + 1}/{num_runs} | base_seed={base_seed}")


        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)

        rows = run_single_experiment_resumable(base_seed=base_seed, run_id=run_id)
        all_rows.extend(rows)


        summary_files = sorted(RAW_DIR.glob("summary_run*_*.csv"))
        ckpts = [pd.read_csv(p) for p in summary_files]

        if ckpts:
            ckpt_df = pd.concat(ckpts, ignore_index=True)
            ckpt_df.to_csv(RAW_DIR / "results_checkpoint.csv", index=False)
            print(f"Global checkpoint updated: {ckpt_df.shape}")

    summary_files = sorted(RAW_DIR.glob("summary_run*_*.csv"))

    if summary_files:
        results = pd.concat([pd.read_csv(p) for p in summary_files], ignore_index=True)
    else:
        results = pd.DataFrame(all_rows)

    results = results.drop_duplicates(
        subset=["run_id", "framework", "tcp"],
        keep="last"
    )

    results.to_csv(RAW_DIR / "results_all_runs.csv", index=False)

    print(f"\nResults shape: {results.shape}")
    print(f"Saved to: {RAW_DIR / 'results_all_runs.csv'}")

    return results


def main():
    return run_full_experiment_resumable(num_runs=NUM_RUNS)
