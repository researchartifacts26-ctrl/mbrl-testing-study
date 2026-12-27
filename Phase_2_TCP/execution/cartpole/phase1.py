from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pandas as pd
import torch
import gym

if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_

EPISODE_BUDGET = 1500
MAX_STEPS = 500
SEED_BASE = 2025
N_REPS = 10
R_SUCCESS = 350.0

def make_env(seed=None):
    env = gym.make('CartPole-v1')
    if seed is not None:
        env.reset(seed=seed)
    return env

def failure_oracle(return_sum, steps, done):
    if steps >= MAX_STEPS and done:
        return 0
    if done and return_sum < R_SUCCESS:
        return 1
    return 0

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

def run_tcp(df, tcp_name, tcp_func):
    start = time.time()
    ranked = tcp_func(df.copy())
    tcp_time = time.time() - start
    metrics = compute_metrics(ranked, tcp_time=tcp_time)
    metrics['TCP'] = tcp_name
    return metrics

def multi_run(tcp_dict):
    all_results = []
    for rep in range(N_REPS):
        pool = generate_pool(seed_offset=rep * 10000)
        for name, func in tcp_dict.items():
            res = run_tcp(pool, name, func)
            res['rep'] = rep
            all_results.append(res)
    return pd.DataFrame(all_results)

def run_episode_full_mbrl(seed):
    env = make_env(seed)
    out = env.reset(seed=seed)
    obs = out[0] if isinstance(out, tuple) else out
    total_return = 0
    steps = 0
    done = False
    t0 = time.time()
    entropies = []
    margins = []
    confidences = []
    values = []
    latent_norms = []
    reward_pred_errors = []
    rollout_divergences = []
    latent_trajectory = []
    while not done and steps < MAX_STEPS:
        obs_tensor = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            value, reward_pred, policy_logits, hidden = network.initial_inference(obs_tensor)
        probs = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        sorted_probs = np.sort(probs)
        margin = sorted_probs[-1] - sorted_probs[-2]
        confidence = np.max(probs)
        support_size = muz.config.support_size
        support = torch.arange(-support_size, support_size + 1).to(device)
        value_probs = torch.softmax(value, dim=1)
        value_scalar = torch.sum(value_probs * support, dim=1).item()
        latent_norm = torch.norm(hidden).item()
        latent_trajectory.append(hidden.squeeze(0).cpu().numpy())
        action = int(np.argmax(probs))
        step_out = env.step(action)
        if len(step_out) == 5:
            obs_next, reward_env, terminated, truncated, _ = step_out
            done = terminated or truncated
        else:
            obs_next, reward_env, done, _ = step_out
        total_return += reward_env
        reward_probs = torch.softmax(reward_pred, dim=1)
        reward_scalar = torch.sum(reward_probs * support, dim=1).item()
        reward_error = abs(reward_scalar - reward_env)
        reward_pred_errors.append(reward_error)
        action_tensor = torch.tensor([[action]]).to(device)
        with torch.no_grad():
            value_pred2, reward_pred2, policy_pred2, next_hidden_pred = network.recurrent_inference(hidden, action_tensor)
        obs_next_tensor = torch.from_numpy(np.asarray(obs_next, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            value_real, reward_real, policy_real, hidden_real = network.initial_inference(obs_next_tensor)
        divergence = torch.norm(next_hidden_pred - hidden_real).item()
        rollout_divergences.append(divergence)
        entropies.append(entropy)
        margins.append(margin)
        confidences.append(confidence)
        values.append(value_scalar)
        latent_norms.append(latent_norm)
        obs = obs_next
        steps += 1
    dt = time.time() - t0
    fail = failure_oracle(total_return, steps, done)
    env.close()
    latent_traj_array = np.array(latent_trajectory)
    return {'return': total_return, 'steps': steps, 'failure': fail, 'time': dt, 'entropy_mean': np.mean(entropies), 'margin_mean': np.mean(margins), 'confidence_mean': np.mean(confidences), 'value_mean': np.mean(values), 'value_abs_mean': np.mean(np.abs(values)), 'value_return_gap': abs(np.mean(values) - total_return), 'latent_norm_mean': np.mean(latent_norms), 'latent_variance': np.var(latent_traj_array), 'reward_pred_error_mean': np.mean(reward_pred_errors), 'rollout_divergence_mean': np.mean(rollout_divergences)}

def generate_pool(seed_offset=0):
    pool = []
    for i in range(EPISODE_BUDGET):
        pool.append(run_episode_full_mbrl(SEED_BASE + seed_offset + i))
    return pd.DataFrame(pool)

TCP_METHODS = {'FIFO': lambda df: df, 'Random': lambda df: df.sample(frac=1), 'Entropy': lambda df: df.sort_values('entropy_mean', ascending=False), 'Margin': lambda df: df.sort_values('margin_mean'), 'Confidence': lambda df: df.sort_values('confidence_mean'), 'ValueMagnitude': lambda df: df.sort_values('value_abs_mean'), 'ValueReturnGap': lambda df: df.sort_values('value_return_gap', ascending=False), 'LatentNorm': lambda df: df.sort_values('latent_norm_mean', ascending=False), 'LatentVariance': lambda df: df.sort_values('latent_variance', ascending=False), 'RewardPredError': lambda df: df.sort_values('reward_pred_error_mean', ascending=False), 'RolloutDivergence': lambda df: df.sort_values('rollout_divergence_mean', ascending=False)}

def run(model, model_device, config, output_dir, num_runs=10, budget=1500):
    global network, device, muz, N_REPS, EPISODE_BUDGET
    network, device = model, model_device
    muz = SimpleNamespace(config=config)
    N_REPS, EPISODE_BUDGET = num_runs, budget
    results = multi_run(TCP_METHODS).rename(columns={'rep': 'run_id'})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / 'phase1_results.csv', index=False)
    return results
