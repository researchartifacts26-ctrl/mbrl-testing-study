"""MuZero LunarLander episode collection, ordering, and run metrics."""

import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd

FAILURE_THRESHOLD = 30

def oracle(total_return):
    return int(total_return < FAILURE_THRESHOLD)

def support_to_scalar(logits, support_size, device):
    support = torch.arange(-support_size, support_size + 1).to(device)
    probs = torch.softmax(logits, dim=1)
    return torch.sum(probs * support, dim=1).item()

class MuZeroEpisodeRunner:

    def __init__(self, config, network, device):
        self.config = config
        self.network = network
        self.device = device
        self.support_size = config.support_size

    def run_episode(self):
        game = muzero.Game()
        observation = game.reset()
        total_reward = 0
        step_times = []
        entropy_vals = []
        margin_vals = []
        confidence_vals = []
        root_value_vals = []
        value_var_vals = []
        value_spread_vals = []
        latent_norm_vals = []
        latent_traj = []
        reward_pred_error_vals = []
        rollout_div_vals = []
        search_effort_vals = []
        done = False
        while not done:
            start = time.perf_counter()
            mcts = MCTS(self.config)
            legal_actions = game.legal_actions()
            to_play = game.to_play()
            root, info = mcts.run(self.network, observation, legal_actions, to_play, add_exploration_noise=False, override_root_with=None)
            visits = np.array([child.visit_count for child in root.children.values()])
            probs = visits / visits.sum()
            entropy_vals.append(-np.sum(probs * np.log(probs + 1e-08)))
            if len(probs) >= 2:
                top2 = np.sort(probs)[-2:]
                margin_vals.append(top2[-1] - top2[-2])
            else:
                margin_vals.append(0.0)
            confidence_vals.append(np.max(probs))
            child_values = np.array([child.value() for child in root.children.values()])
            root_value_vals.append(root.value())
            value_var_vals.append(np.var(child_values))
            value_spread_vals.append(np.max(child_values) - np.min(child_values))
            obs_tensor = torch.from_numpy(np.asarray(observation, dtype=np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                value_logits, reward_logits, policy_logits, hidden = self.network.initial_inference(obs_tensor)
            latent_norm_vals.append(torch.norm(hidden).item())
            latent_traj.append(hidden.squeeze(0).cpu().numpy())
            action = max(root.children.items(), key=lambda item: item[1].visit_count)[0]
            observation_next, reward, done = game.step(action)
            total_reward += reward
            reward_scalar = support_to_scalar(reward_logits, self.support_size, self.device)
            reward_pred_error_vals.append(abs(reward_scalar - reward))
            action_tensor = torch.tensor([[action]]).to(self.device)
            with torch.no_grad():
                value_pred2, reward_pred2, policy_pred2, next_hidden_pred = self.network.recurrent_inference(hidden, action_tensor)
            obs_next_tensor = torch.from_numpy(np.asarray(observation_next, dtype=np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                value_real2, reward_real2, policy_real2, hidden_real = self.network.initial_inference(obs_next_tensor)
            rollout_div_vals.append(torch.norm(next_hidden_pred - hidden_real).item())
            search_effort_vals.append(np.sum(visits))
            step_times.append(time.perf_counter() - start)
            observation = observation_next
        latent_traj_array = np.stack(latent_traj, axis=0)
        var_per_dim = np.var(latent_traj_array, axis=0)
        latent_variance = float(np.mean(var_per_dim))
        return {'return': total_reward, 'steps': len(entropy_vals), 'episode_time': sum(step_times), 'entropy_mean': np.mean(entropy_vals), 'margin_mean': np.mean(margin_vals), 'confidence_mean': np.mean(confidence_vals), 'value_mean': np.mean(root_value_vals), 'value_abs_mean': np.mean(np.abs(root_value_vals)), 'value_var_mean': np.mean(value_var_vals), 'value_spread_mean': np.mean(value_spread_vals), 'latent_norm_mean': np.mean(latent_norm_vals), 'latent_variance': latent_variance, 'reward_pred_error_mean': np.mean(reward_pred_error_vals), 'rollout_divergence_mean': np.mean(rollout_div_vals), 'search_effort_mean': np.mean(search_effort_vals)}

def generate_test_pool(runner, budget=300):
    rows = []
    for i in range(budget):
        out = runner.run_episode()
        rows.append({'id': i, 'return': out['return'], 'failure': oracle(out['return']), 'time': out['episode_time'], 'steps': out['steps'], 'entropy_mean': out['entropy_mean'], 'margin_mean': out['margin_mean'], 'confidence_mean': out['confidence_mean'], 'value_mean': out['value_mean'], 'value_var_mean': out['value_var_mean'], 'value_spread_mean': out['value_spread_mean'], 'value_abs_mean': out['value_abs_mean'], 'latent_norm_mean': out['latent_norm_mean'], 'latent_variance': out['latent_variance'], 'reward_pred_error_mean': out['reward_pred_error_mean'], 'rollout_divergence_mean': out['rollout_divergence_mean'], 'search_effort_mean': out['search_effort_mean']})
        if (i + 1) % 20 == 0:
            print(f'{i + 1} episodes generated...')
    return rows

def rank_random(df):
    return df.sample(frac=1).reset_index(drop=True)

def rank_fifo(df):
    return df.sort_values('id').reset_index(drop=True)

def rank_entropy(df):
    return df.sort_values('entropy_mean', ascending=False).reset_index(drop=True)

def rank_margin(df):
    return df.sort_values('margin_mean', ascending=True).reset_index(drop=True)

def rank_confidence(df):
    return df.sort_values('confidence_mean', ascending=True).reset_index(drop=True)

def rank_value_magnitude(df):
    return df.sort_values('value_abs_mean', ascending=True).reset_index(drop=True)

def rank_value_variance(df):
    return df.sort_values('value_var_mean', ascending=True).reset_index(drop=True)

def rank_value_return_gap(df):
    return df.sort_values('value_return_gap', ascending=False).reset_index(drop=True)

def rank_latent_norm(df):
    return df.sort_values('latent_norm_mean', ascending=False).reset_index(drop=True)

def rank_latent_variance(df):
    return df.sort_values('latent_variance', ascending=True).reset_index(drop=True)

def rank_reward_pred_error(df):
    return df.sort_values('reward_pred_error_mean', ascending=False).reset_index(drop=True)

def rank_rollout_divergence(df):
    return df.sort_values('rollout_divergence_mean', ascending=False).reset_index(drop=True)
tcp_methods = {'Random': rank_random, 'FIFO': rank_fifo, 'Entropy': rank_entropy, 'Margin': rank_margin, 'Confidence': rank_confidence, 'ValueMagnitude': rank_value_magnitude, 'ValueVariance': rank_value_variance, 'ValueSpread': lambda df: df.sort_values('value_spread_mean', ascending=True).reset_index(drop=True), 'LatentNorm': lambda df: df.sort_values('latent_norm_mean', ascending=False).reset_index(drop=True), 'LatentVariance': lambda df: df.sort_values('latent_variance', ascending=True).reset_index(drop=True), 'RewardPredError': lambda df: df.sort_values('reward_pred_error_mean', ascending=False).reset_index(drop=True), 'RolloutDivergence': lambda df: df.sort_values('rollout_divergence_mean', ascending=False).reset_index(drop=True), 'SearchEffort': lambda df: df.sort_values('search_effort_mean', ascending=False).reset_index(drop=True)}

def compute_metrics(results_df, tcp_time=None):
    failures = results_df['failure'].values
    times = results_df['time'].values
    n = len(failures)
    total_failures = np.sum(failures)
    FR = total_failures / n
    if total_failures > 0:
        first_fail_idx = np.where(failures == 1)[0][0]
        TTF_tests = first_fail_idx + 1
        TTF_time = np.sum(times[:first_fail_idx + 1])
    else:
        TTF_tests = np.nan
        TTF_time = np.nan
    if total_failures > 0:
        failure_positions = np.where(failures == 1)[0] + 1
        APFD = 1 - np.sum(failure_positions) / (n * total_failures) + 1 / (2 * n)
    else:
        APFD = np.nan
    cumulative_time = np.cumsum(times)
    if total_failures > 0:
        failure_times = cumulative_time[np.where(failures == 1)[0]]
        APFD_time = 1 - np.sum(failure_times) / (cumulative_time[-1] * total_failures)
    else:
        APFD_time = np.nan
    if tcp_time is not None:
        TCP_time = tcp_time
        Per_test_overhead = tcp_time / n
    else:
        TCP_time = np.nan
        Per_test_overhead = np.nan
    return {'FR': FR, 'TTF_tests': TTF_tests, 'TTF_time': TTF_time, 'APFD': APFD, 'APFD_time': APFD_time, 'TCP_time': TCP_time, 'Per_test_overhead': Per_test_overhead}


def load_runner(muzero_source, model_path):
    global muzero, MCTS, torch
    source_directory = Path(muzero_source).expanduser().resolve()
    checkpoint = Path(model_path).expanduser().resolve()
    for relative in ["muzero.py", "models.py", "self_play.py", "games/lunarlander.py"]:
        if not (source_directory / relative).is_file():
            raise FileNotFoundError(source_directory / relative)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    sys.path.insert(0, str(source_directory))
    import torch
    import ray
    from muzero import MuZero
    from models import MuZeroNetwork
    from self_play import MCTS

    ray.shutdown()
    ray.init(ignore_reinit_error=True, runtime_env={"working_dir": str(source_directory)})
    original_load = torch.load

    def load_checkpoint(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = load_checkpoint
    try:
        muzero = MuZero("lunarlander")
        muzero.load_model(str(checkpoint))
    finally:
        torch.load = original_load
    config = muzero.config
    network = MuZeroNetwork(config)
    network.set_weights(muzero.checkpoint["weights"])
    network.eval()
    config.num_simulations = 25
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network.to(device)
    network.eval()
    return MuZeroEpisodeRunner(config, network, device)


def check_saved_inputs(results_dir, n_runs, budget, base_seed):
    root = Path(results_dir)
    results = root / "raw/results_all_runs.csv"
    if results.is_file():
        frame = pd.read_csv(results)
        if frame.duplicated(["run", "TCP"]).any():
            raise ValueError("Duplicate saved run/method rows.")
        for run, group in frame.groupby("run"):
            if run not in range(n_runs) or set(group.TCP) != set(tcp_methods):
                raise ValueError(f"Incomplete or unexpected saved run: {run}")
            if not group.seed.eq(base_seed + run).all():
                raise ValueError(f"Unexpected seed in saved run: {run}")
    required = {"id", "return", "failure", "time", "steps", "entropy_mean", "margin_mean",
                "confidence_mean", "value_mean", "value_var_mean", "value_spread_mean",
                "value_abs_mean", "latent_norm_mean", "latent_variance", "reward_pred_error_mean",
                "rollout_divergence_mean", "search_effort_mean"}
    for path in (root / "raw/pools").glob("run*_pool.csv"):
        frame = pd.read_csv(path)
        if required - set(frame):
            raise ValueError(f"Missing pool columns: {path}")
        if len(frame) != budget or set(frame.id) != set(range(budget)):
            raise ValueError(f"Unexpected pool size or episode IDs: {path}")
        if not frame.failure.eq(frame["return"].lt(FAILURE_THRESHOLD).astype(int)).all():
            raise ValueError(f"Failure labels do not match the return oracle: {path}")


def run_experiments(runner, results_dir, n_runs=10, budget=200, base_seed=2026):
    global torch
    import torch
    check_saved_inputs(results_dir, n_runs, budget, base_seed)
    N_RUNS, BUDGET, BASE_SEED = n_runs, budget, base_seed
    RESULTS_DIR = str(Path(results_dir).expanduser().resolve())
    RAW_DIR = os.path.join(RESULTS_DIR, 'raw')
    POOL_DIR = os.path.join(RAW_DIR, 'pools')
    RESULTS_CSV = os.path.join(RAW_DIR, 'results_all_runs.csv')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(POOL_DIR, exist_ok=True)
    print('Results directory ready')
    print('  RESULTS_DIR:', RESULTS_DIR)
    if os.path.exists(RESULTS_CSV):
        existing = pd.read_csv(RESULTS_CSV)
        all_results = existing.to_dict('records')
        completed_runs = sorted(existing['run'].unique())
        print(f'Found existing results: {len(existing)} rows')
        print(f'Completed runs: {completed_runs}')
    else:
        all_results = []
        completed_runs = []
    for run in range(N_RUNS):
        if run in completed_runs:
            print(f'Skipping completed run {run}')
            continue
        run_seed = BASE_SEED + run
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        print('\n' + '=' * 60)
        print(f'RUN {run + 1}/{N_RUNS} | seed={run_seed}')
        print('=' * 60)
        pool_path = os.path.join(POOL_DIR, f'run{run}_pool.csv')
        if os.path.exists(pool_path):
            print(f'Loading existing pool: {pool_path}')
            df_pool = pd.read_csv(pool_path)
        else:
            print('Generating pool ...')
            pool = generate_test_pool(runner, budget=BUDGET)
            df_pool = pd.DataFrame(pool)
            df_pool.to_csv(pool_path, index=False)
            print(f'Pool saved: {pool_path}')
        print(f"Pool FR: {df_pool['failure'].mean():.3f}")
        print(f"Return range: [{df_pool['return'].min():.1f}, {df_pool['return'].max():.1f}]")
        run_rows = []
        for tcp_name, func in tcp_methods.items():
            print(f'  TCP: {tcp_name}')
            start = time.perf_counter()
            ranked = func(df_pool.copy())
            tcp_time = time.perf_counter() - start
            metrics = compute_metrics(ranked, tcp_time=tcp_time)
            row = {'TCP': tcp_name, 'run': run, 'seed': run_seed}
            row.update(metrics)
            all_results.append(row)
            run_rows.append(row)
            print(f"    APFD={metrics['APFD']:.4f} | TTF={metrics['TTF_tests']} | FR={metrics['FR']:.3f}")
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(RESULTS_CSV, index=False)
        pd.DataFrame(run_rows).to_csv(os.path.join(RAW_DIR, f'run{run}_summary.csv'), index=False)
        print(f'Run {run} checkpoint saved')
    final_df = pd.DataFrame(all_results)
    final_df.to_csv(RESULTS_CSV, index=False)
    print('\nALL RUNS COMPLETE')
    print('Final shape:', final_df.shape)
    print('Results saved to:', RESULTS_CSV)
    return final_df
