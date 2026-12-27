from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from time import perf_counter
import math
import random
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm, trange

MASTER_SEED = 42
BASE_SEED_START = 5000
NUM_RUNS = 10
EPISODE_BUDGET = 1500
ROWS, COLS = 6, 7

def _slug(s: str) -> str:
    return s.replace('/', '_').replace(' ', '_').replace(':', '_')

class C4:
    __slots__ = ('board', 'player', 'done', 'winner', 'moves')

    def __init__(self):
        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self.player = 1
        self.done = False
        self.winner = 0
        self.moves = 0

    def clone(self) -> 'C4':
        c = C4()
        c.board = self.board.copy()
        c.player = self.player
        c.done = self.done
        c.winner = self.winner
        c.moves = self.moves
        return c

    def legal_actions(self) -> List[int]:
        return [c for c in range(COLS) if self.board[0, c] == 0]

    def step(self, action: int):
        if self.done:
            return
        legal = self.legal_actions()
        if action not in legal:
            self.done = True
            self.winner = -self.player
            return
        r = ROWS - 1
        while r >= 0 and self.board[r, action] != 0:
            r -= 1
        self.board[r, action] = self.player
        self.moves += 1
        if self._is_win(r, action):
            self.done = True
            self.winner = self.player
        elif self.moves >= ROWS * COLS:
            self.done = True
            self.winner = 0
        else:
            self.player *= -1

    def _is_win(self, r: int, c: int) -> bool:
        pl = self.player
        b = self.board
        for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            cnt = 1
            rr, cc = (r + dr, c + dc)
            while 0 <= rr < ROWS and 0 <= cc < COLS and (b[rr, cc] == pl):
                cnt += 1
                rr += dr
                cc += dc
            rr, cc = (r - dr, c - dc)
            while 0 <= rr < ROWS and 0 <= cc < COLS and (b[rr, cc] == pl):
                cnt += 1
                rr -= dr
                cc -= dc
            if cnt >= 4:
                return True
        return False

    def to_obs(self) -> np.ndarray:
        ours = (self.board == self.player).astype(np.float32)
        theirs = (self.board == -self.player).astype(np.float32)
        ones = np.ones_like(ours, dtype=np.float32)
        return np.stack([ours, theirs, ones], axis=0)

def _ensure_4d(t: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(t):
        t = torch.tensor(np.array(t), dtype=torch.float32, device=DEVICE)
    else:
        t = t.to(DEVICE)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    elif t.dim() == 2:
        t = t.unsqueeze(-1).unsqueeze(-1)
    elif t.dim() == 1:
        t = t.view(1, -1, 1, 1)
    return t.contiguous()

def _to_device_obs(obs_np: np.ndarray) -> torch.Tensor:
    return torch.tensor(obs_np[None, ...], dtype=torch.float32, device=DEVICE)

def _extract_output(out):
    hidden = getattr(out, 'hidden_state', None)
    policy_logits = getattr(out, 'policy_logits', None)
    value = getattr(out, 'value', None)
    reward = getattr(out, 'reward', None)
    if isinstance(out, tuple):
        if len(out) >= 3:
            value, reward, policy_logits, hidden = out[:4] if len(out) >= 4 else (*out[:3], None)
    return (hidden, policy_logits, value, reward)

@torch.inference_mode()
def muzero_initial_inference(obs_np: np.ndarray) -> Dict[str, Any]:
    obs_t = _to_device_obs(obs_np)
    out = NET.initial_inference(obs_t)
    hidden, pol, val, _ = _extract_output(out)
    if hidden is None:
        if hasattr(NET, 'representation_network'):
            hidden = NET.representation_network(obs_t)
        else:
            raise RuntimeError('Cannot extract hidden state from initial_inference.')
    if pol is None:
        if hasattr(NET, 'prediction_network'):
            pred = NET.prediction_network(hidden)
            _, pol, val, _ = _extract_output(pred)
        else:
            pol_np = np.zeros(COLS, dtype=np.float32)
            val_f = 0.0
            return {'hidden': hidden, 'policy_logits': pol_np, 'value': val_f}
    pol_np = pol.detach().cpu().numpy().reshape(-1)[:COLS]
    val_f = float(val.detach().cpu().numpy().mean()) if torch.is_tensor(val) else 0.0
    return {'hidden': hidden.detach(), 'policy_logits': pol_np, 'value': val_f}

@torch.inference_mode()
def muzero_recurrent_inference(hidden: torch.Tensor, action: int) -> Dict[str, Any]:
    h = hidden.to(DEVICE)
    if hasattr(NET, 'recurrent_inference'):
        action_t = torch.tensor([[int(action)]], dtype=torch.long, device=DEVICE)
        out = NET.recurrent_inference(h, action_t)
        next_h, pol, val, rew = _extract_output(out)
        if next_h is None:
            next_h = getattr(out, 'hidden_state', None)
        pol_np = pol.detach().cpu().numpy().reshape(-1)[:COLS] if torch.is_tensor(pol) else np.zeros(COLS)
        val_f = float(val.detach().cpu().numpy().mean()) if torch.is_tensor(val) else 0.0
        rew_f = float(rew.detach().cpu().numpy().mean()) if torch.is_tensor(rew) else 0.0
        return {'hidden_next': next_h.detach(), 'policy_logits': pol_np, 'value': val_f, 'reward': rew_f}
    raise RuntimeError('NET.recurrent_inference is unavailable. Do not manually concatenate hidden/action unless you confirm the architecture.')

def _side_has_immediate_win(g: C4) -> bool:
    for a in g.legal_actions():
        gc = g.clone()
        gc.step(a)
        if gc.done and gc.winner != 0:
            return True
    return False

def oracle_missed_immediate_win(g: C4, action: int) -> bool:
    legal = g.legal_actions()
    win_exists = False
    chosen_is_win = False
    for cand in legal:
        gc = g.clone()
        gc.step(cand)
        if gc.done and gc.winner == g.player:
            win_exists = True
            if cand == action:
                chosen_is_win = True
    return win_exists and (not chosen_is_win)

def _opponent_has_immediate_win(g: C4) -> bool:
    opp = g.clone()
    opp.player *= -1
    for a in opp.legal_actions():
        gc = opp.clone()
        gc.step(a)
        if gc.done and gc.winner == opp.player:
            return True
    return False

def oracle_missed_immediate_block(g: C4, action: int) -> bool:
    if not _opponent_has_immediate_win(g):
        return False
    blocking_moves = set()
    for a in g.legal_actions():
        after_our_move = g.clone()
        after_our_move.step(a)
        if after_our_move.done:
            blocking_moves.add(a)
            continue
        if not _opponent_has_immediate_win(after_our_move):
            blocking_moves.add(a)
    return action not in blocking_moves

def oracle_immediate_blunder(g: C4, action: int) -> bool:
    if action not in g.legal_actions():
        return False
    s1 = g.clone()
    s1.step(action)
    if s1.done:
        return False
    return _side_has_immediate_win(s1)

def evaluate_oracle_detail(g: C4, action: int) -> Dict[str, int]:
    illegal = int(action not in g.legal_actions())
    if illegal:
        return {'illegal': 1, 'missed_win': 0, 'missed_block': 0, 'blunder': 0, 'any_failure': 1}
    missed_win = int(oracle_missed_immediate_win(g, action))
    missed_block = int(oracle_missed_immediate_block(g, action))
    blunder = int(oracle_immediate_blunder(g, action))
    any_failure = int(illegal or missed_win or missed_block or blunder)
    return {'illegal': illegal, 'missed_win': missed_win, 'missed_block': missed_block, 'blunder': blunder, 'any_failure': any_failure}

def evaluate_oracle(g: C4, action: int) -> int:
    return evaluate_oracle_detail(g, action)['any_failure']

def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    p = np.exp(x)
    s = p.sum()
    return p / s if s > 0 else np.ones_like(p) / len(p)

def choose_action(g: C4, policy_logits: np.ndarray) -> int:
    logits = policy_logits.copy().astype(np.float64)
    mask = np.full(COLS, -np.inf)
    for a in g.legal_actions():
        mask[a] = 0.0
    masked = logits + mask
    return int(np.argmax(masked))

def _build_stratified_initial_states(n: int, base_seed: int) -> List[C4]:
    rng = random.Random(base_seed)
    pool: List[C4] = []

    def roll_to_plies(lo: int, hi: int) -> C4:
        g = C4()
        target = rng.randint(lo, hi)
        for _ in range(target):
            ls = g.legal_actions()
            if not ls or g.done:
                break
            g.step(rng.choice(ls))
        return g
    per_stratum = n // 3
    remainder = n - 2 * per_stratum
    for _ in range(per_stratum):
        pool.append(roll_to_plies(0, 10))
    for _ in range(per_stratum):
        pool.append(roll_to_plies(11, 24))
    for _ in range(remainder):
        pool.append(roll_to_plies(25, 42))
    rng.shuffle(pool)
    return pool

def generate_test_pool(base_seed: int, budget: int=EPISODE_BUDGET) -> List[Dict[str, Any]]:
    initial_states = _build_stratified_initial_states(budget, base_seed)
    pool: List[Dict[str, Any]] = []
    for ep_id, g0 in enumerate(tqdm(initial_states, desc='Generating test pool', leave=False)):
        seed = base_seed + ep_id
        np.random.seed(seed)
        g = g0.clone()
        board_history = []
        action_history = []
        legal_actions_history = []
        latent_history = []
        t0 = perf_counter()
        out = muzero_initial_inference(g.to_obs())
        h = out['hidden']
        pol = out['policy_logits']
        board_history.append(g.to_obs())
        latent_history.append(h.detach().cpu().numpy().reshape(-1))
        step_failures = 0
        illegal_count = 0
        missed_win_count = 0
        missed_block_count = 0
        blunder_count = 0
        while not g.done:
            legal = g.legal_actions()
            legal_actions_history.append(legal.copy())
            action = choose_action(g, pol)
            action_history.append(action)
            oracle_info = evaluate_oracle_detail(g, action)
            step_failures += oracle_info['any_failure']
            illegal_count += oracle_info['illegal']
            missed_win_count += oracle_info['missed_win']
            missed_block_count += oracle_info['missed_block']
            blunder_count += oracle_info['blunder']
            g.step(action)
            board_history.append(g.to_obs())
            if g.done:
                break
            rec = muzero_recurrent_inference(h, action)
            h = rec['hidden_next']
            pol = rec['policy_logits']
            latent_history.append(h.detach().cpu().numpy().reshape(-1))
            g.step(action)
            board_history.append(g.to_obs())
            if g.done:
                break
            rec = muzero_recurrent_inference(h, action)
            h = rec['hidden_next']
            pol = rec['policy_logits']
            latent_history.append(h.detach().cpu().numpy().reshape(-1))
        wall_time = perf_counter() - t0
        steps = len(action_history)
        failure_rate = step_failures / max(1, steps)
        ep_failure = int(illegal_count > 0 or missed_win_count >= 1 or missed_block_count >= 2 or (blunder_count >= 2) or (failure_rate >= 0.15))
        pool.append({'episode_id': ep_id, 'seed': seed, 'board_history': board_history, 'action_history': action_history, 'legal_actions_history': legal_actions_history, 'latent_history': latent_history, 'failure': int(ep_failure), 'step_failures': int(step_failures), 'failure_rate': float(failure_rate), 'illegal_count': int(illegal_count), 'missed_win_count': int(missed_win_count), 'missed_block_count': int(missed_block_count), 'blunder_count': int(blunder_count), 'wall_time': float(wall_time), 'steps': steps})
    return pool

def extract_latent_states(episode: Dict[str, Any]) -> List[np.ndarray]:
    if 'latent_history' in episode:
        return episode['latent_history']
    board_history = episode['board_history']
    action_history = episode['action_history']
    if len(board_history) == 0:
        return []
    out = muzero_initial_inference(board_history[0])
    h = out['hidden']
    latents = [h.detach().cpu().numpy().flatten()]
    for action in action_history:
        rec = muzero_recurrent_inference(h, action)
        h = rec['hidden_next']
        latents.append(h.detach().cpu().numpy().flatten())
    return latents

def compute_latent_variance(latents: List[np.ndarray]) -> float:
    if len(latents) < 2:
        return 0.0
    H = np.stack(latents, axis=0)
    var_per_dim = np.var(H, axis=0)
    score = float(np.mean(var_per_dim))
    if np.isnan(score) or np.isinf(score):
        return 0.0
    return score

def _policy_entropy(logits: np.ndarray, legal: List[int]) -> float:
    masked = logits.copy().astype(np.float64)
    for i in range(COLS):
        if i not in legal:
            masked[i] = -np.inf
    probs = _softmax_np(masked[legal])
    return float(-np.sum(probs * np.log(probs + 1e-12)))

def _policy_confidence(logits: np.ndarray, legal: List[int]) -> float:
    masked = logits.copy().astype(np.float64)
    for i in range(COLS):
        if i not in legal:
            masked[i] = -np.inf
    probs = _softmax_np(masked[legal])
    return float(np.max(probs))

def compute_comparison_signals(episode: Dict[str, Any]) -> Dict[str, float]:
    board_history = episode['board_history']
    action_history = episode['action_history']
    legal_actions_history = episode['legal_actions_history']
    if len(board_history) == 0:
        return {'Entropy': 0.0, 'Confidence': 1.0, 'ValueAbs': 0.0, 'ValueVar': 0.0}
    entropies = []
    confidences = []
    values = []
    out = muzero_initial_inference(board_history[0])
    h = out['hidden']
    pol = out['policy_logits']
    values.append(float(out['value']))
    if len(legal_actions_history) > 0:
        legal = legal_actions_history[0]
        if legal:
            entropies.append(_policy_entropy(pol, legal))
            confidences.append(_policy_confidence(pol, legal))
    for t, action in enumerate(action_history):
        if t + 1 >= len(legal_actions_history):
            break
        rec = muzero_recurrent_inference(h, action)
        h = rec['hidden_next']
        pol = rec['policy_logits']
        values.append(float(rec['value']))
        legal = legal_actions_history[t + 1]
        if legal:
            entropies.append(_policy_entropy(pol, legal))
            confidences.append(_policy_confidence(pol, legal))
    return {'Entropy': float(np.mean(entropies)) if entropies else 0.0, 'Confidence': float(np.mean(confidences)) if confidences else 1.0, 'ValueAbs': float(np.mean(np.abs(values))) if values else 0.0, 'ValueVar': float(np.var(values)) if len(values) > 1 else 0.0}

def compute_signals_for_pool(pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    augmented = []
    for ep in tqdm(pool, desc='Extracting MuZero white-box signals', leave=False):
        ep_copy = dict(ep)
        latents = extract_latent_states(ep)
        ep_copy['latent_variance'] = compute_latent_variance(latents)
        sig = compute_comparison_signals(ep)
        ep_copy['signal_entropy'] = sig['Entropy']
        ep_copy['signal_confidence'] = sig['Confidence']
        ep_copy['signal_value_abs'] = sig['ValueAbs']
        ep_copy['signal_value_var'] = sig['ValueVar']
        augmented.append(ep_copy)
    return augmented

def tcp_latent_variance(pool: List[Dict], **_) -> List[Dict]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['latent_variance'], reverse=True)
    return (ordered, perf_counter() - t0)

def tcp_fifo(pool: List[Dict], **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['episode_id'])
    return (ordered, perf_counter() - t0)

def tcp_random(pool: List[Dict], seed: int=MASTER_SEED, **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    rng = np.random.default_rng(seed)
    shuffled = pool.copy()
    rng.shuffle(shuffled)
    return (shuffled, perf_counter() - t0)

def tcp_entropy(pool: List[Dict], **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['signal_entropy'], reverse=True)
    return (ordered, perf_counter() - t0)

def tcp_confidence(pool: List[Dict], **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['signal_confidence'])
    return (ordered, perf_counter() - t0)

def tcp_value_abs(pool: List[Dict], **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['signal_value_abs'], reverse=True)
    return (ordered, perf_counter() - t0)

def tcp_value_variance(pool: List[Dict], **_) -> Tuple[List[Dict], float]:
    t0 = perf_counter()
    ordered = sorted(pool, key=lambda x: x['signal_value_var'], reverse=True)
    return (ordered, perf_counter() - t0)

TCP_REGISTRY: Dict[str, Any] = {'LatentVariance': tcp_latent_variance, 'ValueVariance': tcp_value_variance, 'ValueAbs': tcp_value_abs, 'Entropy': tcp_entropy, 'Confidence': tcp_confidence, 'FIFO': tcp_fifo, 'Random': tcp_random}

def compute_metrics(results_df: pd.DataFrame, tcp_time: float=0.0) -> Dict[str, float]:
    failures = results_df['failure'].values.astype(int)
    times = results_df['time'].values.astype(float)
    n = len(failures)
    total_failures = int(np.sum(failures))
    FR = total_failures / n if n > 0 else np.nan
    if total_failures > 0:
        first_idx = int(np.where(failures == 1)[0][0])
        TTF_tests = first_idx + 1
        TTF_time = float(np.sum(times[:first_idx + 1]))
    else:
        TTF_tests = np.nan
        TTF_time = np.nan
    if total_failures > 0:
        positions = np.where(failures == 1)[0] + 1
        APFD = float(1.0 - np.sum(positions) / (n * total_failures) + 1.0 / (2.0 * n))
    else:
        APFD = np.nan
    if total_failures > 0:
        cum_time = np.cumsum(times)
        fail_times = cum_time[np.where(failures == 1)[0]]
        total_time = cum_time[-1]
        if total_time > 0:
            APFD_time = float(1.0 - np.sum(fail_times) / (total_time * total_failures) + 1.0 / (2.0 * total_time))
        else:
            APFD_time = np.nan
    else:
        APFD_time = np.nan
    Per_test_overhead = float(tcp_time / n) if n > 0 else np.nan
    return {'FR': float(FR), 'TTF_tests': float(TTF_tests) if not np.isnan(TTF_tests) else np.nan, 'TTF_time': float(TTF_time) if not np.isnan(TTF_time) else np.nan, 'APFD': float(APFD) if not np.isnan(APFD) else np.nan, 'APFD_time': float(APFD_time) if not np.isnan(APFD_time) else np.nan, 'TCP_time': float(tcp_time), 'Per_test_overhead': float(Per_test_overhead) if not np.isnan(Per_test_overhead) else np.nan}

def apply_tcp(pool: List[Dict], tcp_name: str, run_seed: int=MASTER_SEED) -> Tuple[List[Dict], float]:
    func = TCP_REGISTRY[tcp_name]
    if tcp_name == 'Random':
        ordered, tcp_time = func(pool, seed=run_seed)
    else:
        ordered, tcp_time = func(pool)
    return (ordered, tcp_time)

def run_tcp_evaluation(ordered_pool: List[Dict], tcp_time: float) -> Tuple[pd.DataFrame, Dict]:
    rows = [{'failure': int(ep['failure']), 'time': float(ep['wall_time'])} for ep in ordered_pool]
    df = pd.DataFrame(rows)
    metrics = compute_metrics(df, tcp_time=tcp_time)
    return (df, metrics)

def run_single_repetition(base_seed: int, rep_id: int) -> List[Dict]:
    print(f'\n  [rep {rep_id + 1}] generating {EPISODE_BUDGET} episodes …', flush=True)
    t_gen_start = perf_counter()
    pool = generate_test_pool(base_seed=base_seed, budget=EPISODE_BUDGET)
    import pickle
    POOL_DIR = RAW_DIR / 'pools'
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    pool_path = POOL_DIR / f'run{rep_id}_pool.pkl'
    with open(pool_path, 'wb') as f:
        pickle.dump(pool, f)
    print(f'✓ Saved raw pool: {pool_path}')
    t_gen = perf_counter() - t_gen_start
    print(f"  [rep {rep_id + 1}] generation done ({t_gen:.1f}s). FR={np.mean([e['failure'] for e in pool]):.3f}")
    print(f'  [rep {rep_id + 1}] extracting signals …', flush=True)
    t_sig_start = perf_counter()
    pool = compute_signals_for_pool(pool)
    sig_df = pd.DataFrame({'failure': [e['failure'] for e in pool], 'latent_variance': [e['latent_variance'] for e in pool], 'entropy': [e['signal_entropy'] for e in pool], 'confidence': [e['signal_confidence'] for e in pool], 'value_abs': [e['signal_value_abs'] for e in pool], 'value_var': [e['signal_value_var'] for e in pool]})
    print(sig_df.groupby('failure')[['latent_variance', 'entropy', 'confidence', 'value_abs', 'value_var']].mean())
    t_sig = perf_counter() - t_sig_start
    print(f'  [rep {rep_id + 1}] signals done ({t_sig:.1f}s).')
    rows = []
    for tcp_name in TCP_REGISTRY:
        ordered, tcp_time = apply_tcp(pool, tcp_name, run_seed=base_seed)
        df, metrics = run_tcp_evaluation(ordered, tcp_time)
        row = {'rep': rep_id, 'method': tcp_name}
        row.update(metrics)
        rows.append(row)
        csv_path = RAW_DIR / f'{_slug(tcp_name)}_rep{rep_id}.csv'
        df.to_csv(csv_path, index=False)
    return rows

def run_full_experiment(num_runs: int=NUM_RUNS) -> pd.DataFrame:
    all_rows: List[Dict] = []
    for rep_id in range(num_runs):
        base_seed = BASE_SEED_START + rep_id * 10000
        print(f"\n{'=' * 60}")
        print(f' REPETITION {rep_id + 1}/{num_runs}  (base_seed={base_seed})')
        print(f"{'=' * 60}")
        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)
        rep_rows = run_single_repetition(base_seed=base_seed, rep_id=rep_id)
        all_rows.extend(rep_rows)
        ckpt = pd.DataFrame(all_rows)
        ckpt.to_csv(RAW_DIR / 'results_checkpoint.csv', index=False)
        print(f'  Checkpoint saved ({len(ckpt)} rows).')
    results = pd.DataFrame(all_rows)
    results.to_csv(RAW_DIR / 'results_all_reps.csv', index=False)
    print(f'\nAll {num_runs} repetitions complete. Shape: {results.shape}')
    return results

def run(model, device, output_dir, num_runs=10, budget=1500):
    global NET, DEVICE, RAW_DIR, EPISODE_BUDGET
    NET, DEVICE = model, device
    EPISODE_BUDGET = budget
    RAW_DIR = Path(output_dir) / 'raw'
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return run_full_experiment(num_runs).rename(columns={'rep': 'run_id', 'method': 'TCP'})
