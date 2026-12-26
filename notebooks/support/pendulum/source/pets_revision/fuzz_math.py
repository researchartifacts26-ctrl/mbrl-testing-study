"""Numerical mechanisms for source-audited fuzz/property testers.

No environment executions or global RNG mutation occur in this module.  All
networks are tester assets, never replacements for the saved PETS ensemble.
"""
from __future__ import annotations

import copy
import math
from typing import Mapping
import numpy as np
from scipy.special import logsumexp
import torch
from torch import nn


def wrapped_angle(theta):
    return (np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi


def physical_observation(start):
    return np.array([math.cos(float(start['theta'])), math.sin(float(start['theta'])),
                     float(start['omega'])], dtype=np.float64)


def physical_distance(a, b):
    """Distance on S1 x R; not an arbitrary rounded-hash equivalence."""
    return float(np.linalg.norm([float(wrapped_angle(a['theta'] - b['theta'])),
                                 float(a['omega']) - float(b['omega'])]))


def normalized_observations(obs):
    x = np.asarray(obs, dtype=np.float64).copy()
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError('Expected finite [time,3] observations')
    x[:, 2] /= 8.0
    return x


def endpoint_cell(obs, bins=20):
    # Cos/sin avoid an artificial discontinuity at the angle branch cut.
    x = normalized_observations(np.asarray(obs).reshape(1, 3))[0]
    return tuple(np.minimum(np.floor((np.clip(x, -1, 1) + 1) * bins / 2), bins - 1).astype(int))


def mutate_start(start, rng, theta_sigma=.08, omega_sigma=.08, omega_limit=1.0):
    """Physical input mutation, keeping the observation manifold intact."""
    out = dict(start)
    out['theta'] = float(wrapped_angle(float(start['theta']) + rng.normal(0, theta_sigma)))
    out['omega'] = float(np.clip(float(start['omega']) + rng.normal(0, omega_sigma),
                                  -omega_limit, omega_limit))
    out['elapsed_steps'] = 0
    return out


def reflect_start(start):
    out = dict(start)
    out['theta'] = float(wrapped_angle(-float(start['theta'])))
    out['omega'] = -float(start['omega'])
    return out


class OnlineGMM:
    """Full-covariance Gaussian mixture with sufficient-statistic online EM.

    Implements the state and state-pair density machinery in MDPFuzz's detailed
    Algorithm 5.  Log arithmetic avoids probability-product underflow.  The
    covariance eigenvalue floor is numerical stabilization, recorded in config.
    """
    def __init__(self, points, components=10, eta=.1, covariance_floor=1e-3):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or not len(points):
            raise ValueError('GMM initialization needs a nonempty finite matrix')
        self.k, self.d = int(components), int(points.shape[1])
        self.eta, self.floor = float(eta), float(covariance_floor)
        if not (0 < self.eta <= 1 and self.floor > 0):
            raise ValueError('Invalid dynamic-EM parameters')
        means = points[np.linspace(0, len(points) - 1, self.k).astype(int)]
        self.s0 = np.full(self.k, 1 / self.k)
        self.s1 = means * self.s0[:, None]
        self.s2 = np.array([self.s0[k] * (np.eye(self.d) + np.outer(means[k], means[k]))
                            for k in range(self.k)])
        self.updates = 0
        self._parameters()

    def _parameters(self):
        self.weights = self.s0 / self.s0.sum()
        self.means = self.s1 / np.maximum(self.s0[:, None], np.finfo(float).tiny)
        self.covs = self.s2 / self.s0[:, None, None] - np.einsum('ki,kj->kij', self.means, self.means)
        self.invs, self.logdets = [], []
        for k, cov in enumerate(self.covs):
            vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
            vals = np.maximum(vals, self.floor)
            cov = (vecs * vals) @ vecs.T
            self.covs[k] = cov
            self.invs.append((vecs / vals) @ vecs.T)
            self.logdets.append(np.log(vals).sum())
        self.invs, self.logdets = np.asarray(self.invs), np.asarray(self.logdets)

    def log_components(self, points):
        x = np.atleast_2d(np.asarray(points, dtype=float))
        delta = x[:, None, :] - self.means[None, :, :]
        quad = np.einsum('nki,kij,nkj->nk', delta, self.invs, delta)
        return np.log(self.weights)[None, :] - .5 * (self.d * math.log(2 * math.pi) + self.logdets[None, :] + quad)

    def logpdf(self, points):
        return logsumexp(self.log_components(points), axis=1)

    def update(self, points):
        for x in np.atleast_2d(points):
            logw = self.log_components(x)[0]
            responsibilities = np.exp(logw - logsumexp(logw))
            eta = self.eta
            self.s0 = (1 - eta) * self.s0 + eta * responsibilities
            self.s1 = (1 - eta) * self.s1 + eta * responsibilities[:, None] * x
            self.s2 = (1 - eta) * self.s2 + eta * responsibilities[:, None, None] * np.outer(x, x)
            self.updates += 1
            self._parameters()

    def state_dict(self):
        return {'s0': self.s0, 's1': self.s1, 's2': self.s2, 'k': self.k,
                'd': self.d, 'eta': self.eta, 'floor': self.floor, 'updates': self.updates}

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        obj.__dict__.update(copy.deepcopy(state))
        obj._parameters()
        return obj


class SequenceDensity:
    def __init__(self, observations, components=10, eta=.1, covariance_floor=1e-3):
        x = normalized_observations(observations)
        if len(x) < 2:
            raise ValueError('MDPFuzz requires a trajectory with at least one transition')
        self.state = OnlineGMM(x, components, eta, covariance_floor)
        self.pair = OnlineGMM(np.concatenate([x[:-1], x[1:]], axis=1), components, eta, covariance_floor)

    def evaluate(self, observations, threshold=.1, update=True):
        x = normalized_observations(observations)
        pairs = np.concatenate([x[:-1], x[1:]], axis=1)
        marginal = self.state.logpdf(x)
        # Eq 5.2 / detailed Algorithm 5: f(s0) product f(st,st+1)/f(st).
        log_density = float(marginal[0] + np.sum(self.pair.logpdf(pairs) - marginal[:-1]))
        novel = log_density < math.log(float(threshold))
        if update and novel:
            self.state.update(x)
            self.pair.update(pairs)
        return log_density, novel

    def state_dict(self):
        return {'state': self.state.state_dict(), 'pair': self.pair.state_dict()}

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        obj.state, obj.pair = OnlineGMM.from_state(state['state']), OnlineGMM.from_state(state['pair'])
        return obj


class RandomNetworkDistillation:
    """CureFuzz Algorithm 1: fixed random target, sequential predictor updates."""
    def __init__(self, seed=0, hidden=64, output=16, learning_rate=1e-4, l2=1e-4):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            make = lambda: nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, output))
            self.target, self.predictor = make(), make()
            for m in self.target.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 1)
                    nn.init.zeros_(m.bias)
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate)
        self.l2 = float(l2)
        self.spec = {'seed': int(seed), 'hidden': hidden, 'output': output,
                     'learning_rate': learning_rate, 'l2': l2}
        self.updates = 0

    def observe(self, observations, heartbeat=None, update=True):
        x = torch.tensor(normalized_observations(observations), dtype=torch.float32)
        losses = []
        for i, state in enumerate(x):
            target = self.target(state).detach()
            prediction = self.predictor(state)
            novelty = torch.sum((target - prediction) ** 2)
            losses.append(float(novelty.detach()))
            if update:
                loss = novelty + self.l2 * sum(p.square().sum() for p in self.predictor.parameters())
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                self.updates += 1
            if heartbeat and i % 25 == 0:
                heartbeat(rnd_state=i, rnd_updates=self.updates)
        return float(np.mean(losses))

    def state_dict(self):
        return {'spec': self.spec, 'target': copy.deepcopy(self.target.state_dict()),
                'predictor': copy.deepcopy(self.predictor.state_dict()),
                'optimizer': copy.deepcopy(self.optimizer.state_dict()), 'updates': self.updates}

    @classmethod
    def from_state(cls, state):
        obj = cls(**state['spec'])
        obj.target.load_state_dict(state['target'])
        obj.predictor.load_state_dict(state['predictor'])
        obj.optimizer.load_state_dict(state['optimizer'])
        obj.updates = state['updates']
        return obj


def cure_log_energy(returns, curiosity, robustness, alpha=.005, beta=1., gamma=1.):
    terms = np.stack([-alpha * np.asarray(returns), beta * np.asarray(curiosity),
                      np.log(np.maximum(gamma * np.asarray(robustness), np.finfo(float).tiny))], axis=1)
    return logsumexp(terms, axis=1)


class DiffusionGenerator:
    """GMBT DDPM plus a score-function estimator of terminal novelty loss.

    Discrete grid membership and real environment execution are not differentiable.
    The expected loss E[lambda*(1-rho)] has gradient E[loss*grad log p(path)].
    Retaining a sampled reverse path permits that estimator without a fake
    derivative through a detached novelty scalar.  The final transition also has
    positive variance, making its density and the path-score estimator defined.
    """
    def __init__(self, seed=0, steps=50, widths=(256, 512, 256), learning_rate=1e-3):
        self.spec = {'seed': int(seed), 'steps': int(steps), 'widths': tuple(widths),
                     'learning_rate': float(learning_rate)}
        self.steps = int(steps)
        self.generator = torch.Generator(device='cpu').manual_seed(int(seed) + 100)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            layers, last = [], 4  # two physical coordinates plus sin/cos time
            for width in widths:
                layers += [nn.Linear(last, width), nn.ReLU()]
                last = width
            self.network = nn.Sequential(*layers, nn.Linear(last, 2))
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.betas = torch.linspace(1e-4, .02, self.steps)
        self.alphas = 1 - self.betas
        self.alphabars = torch.cumprod(self.alphas, 0)
        self.updates = 0

    def eps(self, x, t):
        t = torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1)
        phase = 2 * math.pi * t / max(1, self.steps - 1)
        return self.network(torch.cat([x, torch.sin(phase), torch.cos(phase)], dim=1))

    def reverse_mean(self, x, t):
        index = torch.as_tensor(t, dtype=torch.long)
        a, abar, beta = self.alphas[index], self.alphabars[index], self.betas[index]
        return (x - beta.reshape(-1, 1) / torch.sqrt(1 - abar).reshape(-1, 1) * self.eps(x, t)) / torch.sqrt(a).reshape(-1, 1)

    def denoising_loss(self, data, batch_size=64):
        x0 = torch.as_tensor(np.asarray(data), dtype=torch.float32)
        if x0.ndim != 2 or x0.shape[1] != 2 or len(x0) == 0:
            raise ValueError('DDPM requires [n,2] normalized physical training inputs')
        idx = torch.randint(len(x0), (min(batch_size, len(x0)),), generator=self.generator)
        x0 = x0[idx]
        t = torch.randint(self.steps, (len(x0),), generator=self.generator)
        noise = torch.randn(x0.shape, generator=self.generator)
        abar = self.alphabars[t, None]
        noisy = torch.sqrt(abar) * x0 + torch.sqrt(1 - abar) * noise
        # Fixed-variance DDPM noise prediction objective (source L_vlb surrogate).
        return (self.eps(noisy, t) - noise).square().mean()

    def pretrain_step(self, data, batch_size=64):
        loss = self.denoising_loss(data, batch_size)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return float(loss.detach())

    def sample_path(self):
        with torch.no_grad():
            x = torch.randn((1, 2), generator=self.generator)
            path = [x[0].clone()]
            for t in reversed(range(self.steps)):
                mean = self.reverse_mean(x, torch.tensor([t]))
                x = mean + torch.sqrt(self.betas[t]) * torch.randn(x.shape, generator=self.generator)
                path.append(x[0].clone())
        # Mapping is deterministic and physical; full unbounded latent is retained.
        z = x[0].numpy().copy()
        physical = np.array([float(wrapped_angle(z[0] * math.pi)), float(np.clip(z[1], -1, 1))])
        return physical, torch.stack(path)

    def path_log_probability(self, paths):
        paths = torch.as_tensor(paths, dtype=torch.float32).detach()
        if paths.ndim == 2:
            paths = paths.unsqueeze(0)
        if paths.shape[1:] != (self.steps + 1, 2):
            raise ValueError('Incorrect saved reverse path shape')
        x = paths[:, :-1].reshape(-1, 2)
        y = paths[:, 1:].reshape(-1, 2)
        t = torch.arange(self.steps - 1, -1, -1).repeat(len(paths))
        mean = self.reverse_mean(x, t)
        var = self.betas[t, None]
        logp = -.5 * (((y - mean).square() / var) + torch.log(2 * math.pi * var)).sum(dim=1)
        return logp.reshape(len(paths), self.steps).sum(dim=1)

    def joint_step(self, data, paths, novelties, novelty_weight=.1, baseline=0.):
        """Exactly one on-policy update for a frozen-generation batch.

        baseline must be independent of the current sampled path (previous batch
        mean is valid). Returns-to-go retain each path's effect on later novelty
        counts within the same frozen-generator batch. Paths are used once.
        """
        if len(paths) != len(novelties) or not len(paths):
            raise ValueError('One terminal novelty is required per generated path')
        logp = self.path_log_probability(torch.stack([torch.as_tensor(p) for p in paths]))
        costs = torch.as_tensor(1 - np.asarray(novelties), dtype=torch.float32)
        # Novelty memory changes across the generation batch: an early endpoint
        # changes subsequent counts. Its path score therefore receives future
        # costs too, rather than silently dropping that causal dependence.
        returns_to_go = torch.flip(torch.cumsum(torch.flip(costs, [0]), 0), [0])
        remaining = torch.arange(len(costs), 0, -1, dtype=costs.dtype)
        advantages = returns_to_go - float(baseline) * remaining
        score_loss = float(novelty_weight) * (advantages.detach() * logp).mean()
        grad = torch.autograd.grad(score_loss, tuple(self.network.parameters()), retain_graph=True)
        norm = float(torch.sqrt(sum(g.square().sum() for g in grad)).detach())
        diffusion_loss = self.denoising_loss(data)
        total = diffusion_loss + score_loss
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        if not torch.isfinite(total) or not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.network.parameters()):
            raise FloatingPointError('Non-finite DDPM joint loss/gradient; no optimizer update committed')
        self.optimizer.step()
        self.updates += 1
        return {'denoising_loss': float(diffusion_loss.detach()),
                'score_surrogate_loss': float(score_loss.detach()),
                'mean_novelty_cost': float(costs.mean()), 'novelty_gradient_norm': norm,
                'path_log_probability_finite': bool(torch.isfinite(logp).all()),
                'baseline': float(baseline), 'optimizer_updates': self.updates,
                'score_credit_assignment': 'returns_to_go_for_within_batch_novelty_memory'}

    def state_dict(self):
        return {'spec': self.spec, 'network': copy.deepcopy(self.network.state_dict()),
                'optimizer': copy.deepcopy(self.optimizer.state_dict()),
                'generator': self.generator.get_state(), 'updates': self.updates}

    @classmethod
    def from_state(cls, state):
        obj = cls(**state['spec'])
        obj.network.load_state_dict(state['network'])
        obj.optimizer.load_state_dict(state['optimizer'])
        obj.generator.set_state(state['generator'])
        obj.updates = state['updates']
        return obj


def fit_monotone_threshold(clean_scores, mutant_scores, direction='upper', margin=1e-7):
    """Exact finite-breakpoint counterpart of MDPMorph's FP=0 / min-FN loss.

    This is calibration relative to an assumed-correct reference.  It does not
    establish independent truth or a zero out-of-sample false-positive rate.
    """
    clean = np.asarray(clean_scores, dtype=float)
    mutants = np.asarray(mutant_scores, dtype=float)
    if not len(clean) or not np.all(np.isfinite(clean)) or not np.all(np.isfinite(mutants)):
        raise ValueError('Threshold fitting requires finite clean calibration scores')
    if direction == 'upper':
        threshold = float(np.max(clean) + max(margin, abs(np.max(clean)) * margin))
        clean_alarm, mutant_alarm = clean >= threshold, mutants >= threshold
    elif direction == 'lower':
        threshold = float(np.min(clean) - max(margin, abs(np.min(clean)) * margin))
        clean_alarm, mutant_alarm = clean <= threshold, mutants <= threshold
    else:
        raise ValueError(direction)
    return {'threshold': threshold, 'direction': direction,
            'calibration_reference_alarms': int(clean_alarm.sum()),
            'calibration_reference_n': len(clean),
            'calibration_mutant_alarms': int(mutant_alarm.sum()),
            'calibration_mutant_n': len(mutants),
            'objective': 'zero reference alarms, then maximum mutant alarms',
            'truth_status': 'reference correctness assumed; mutants not automatically true positives'}
