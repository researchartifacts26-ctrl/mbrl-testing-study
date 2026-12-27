"""Source-oriented numerical support for the LunarLander tester implementations.

No function here trains the expensive MuZero subject.  Networks below belong to
specific testers.  State exports contain data/tensors, never executable pickles.
The configuration domain is a genuine reset intervention: the two original
initial-force draws.  Eight observed numbers are never used as simulator state.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

OBS_SCALE = np.asarray([1.5, 1.5, 5., 5., math.pi, 5., 1., 1.])
FORCE_NAMES = ("initial_force_x", "initial_force_y")


def data_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): data_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [data_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite search state is not valid scientific evidence")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(data_json(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass
class ResetDomain:
    """Continuous input domain; terrain seeds remain categorical identities."""
    low: tuple = (-1000., -1000.)
    high: tuple = (1000., 1000.)
    sigma: float = .05

    def validate(self, case):
        if isinstance(case.get("seed"), bool) or not isinstance(case.get("seed"), (int, np.integer)):
            raise ValueError("A reset seed must be an integer")
        if not 0 <= int(case["seed"]) < 2**32:
            raise ValueError("Reset seed must be in [0, 2**32)")
        parameters = case.get("parameters", {})
        if set(parameters) - set(FORCE_NAMES):
            raise ValueError("Search force domain cannot silently change environment parameters")
        if set(parameters) != set(FORCE_NAMES):
            raise ValueError("Search requires both explicit reset forces")
        x = np.asarray([parameters[n] for n in FORCE_NAMES], float)
        if not np.isfinite(x).all() or np.any(x < self.low) or np.any(x > self.high):
            raise ValueError("Generated reset forces are outside the declared domain")
        return x

    def vector(self, case):
        x = self.validate(case)
        return 2 * (x - self.low) / (np.asarray(self.high) - self.low) - 1

    def case(self, vector, seed):
        z = np.asarray(vector, float)
        if z.shape != (2,) or not np.isfinite(z).all() or np.any(np.abs(z) > 1):
            raise ValueError("Invalid generated force vector; no random fallback")
        x = np.asarray(self.low) + (z + 1) / 2 * (np.asarray(self.high) - self.low)
        return {"seed": int(seed), "parameters": dict(zip(FORCE_NAMES, x.tolist()))}

    def sample(self, rng, seed=None):
        return self.case(rng.uniform(-1, 1, 2),
                         int(rng.integers(0, 2**32)) if seed is None else seed)

    def mutate(self, case, rng, dimension=None, direction=None):
        z = self.vector(case).copy()
        index = int(rng.integers(2)) if dimension is None else int(dimension)
        step = float(rng.normal(0, self.sigma))
        if direction is not None:
            step = abs(step) * (1 if float(direction) >= 0 else -1)
        # Reflection is a declared local-domain boundary operator.
        value = z[index] + step
        while value > 1 or value < -1:
            value = 2 - value if value > 1 else -2 - value
        z[index] = value
        return self.case(z, case["seed"])


def observations(record):
    value = record.get("trace", {}).get("physical_observations") if isinstance(record.get("trace"), dict) else None
    if value is None:
        value = record.get("observations")
    if value is None:
        trace = record.get("trace", {})
        value = trace.get("observations") if isinstance(trace, dict) else None
    if value is None:
        raise ValueError("Framework requires the saved physical observation trajectory")
    arr = np.asarray(value, float)
    if arr.ndim > 2 and int(np.prod(arr.shape[1:])) == 8:
        arr = arr.reshape(len(arr), 8)
    if arr.ndim != 2 or arr.shape[1] != 8 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Invalid eight-dimensional physical observation trace")
    return arr


def trace_field(record, key, default=None):
    value = record.get(key)
    if value is None and isinstance(record.get("trace"), dict):
        value = record["trace"].get(key)
    return default if value is None else value


def value_return(record):
    value = record.get("return", record.get("total_return"))
    if value is None:
        value = np.sum(trace_field(record, "rewards", []))
    if not math.isfinite(float(value)):
        raise ValueError("Search feedback received a nonfinite return")
    return float(value)


def functional_failure(record):
    """Physical unsafe outcomes; performance threshold is a separate label."""
    labels = record.get("labels", record.get("outcome", {}).get("labels", []))
    if isinstance(labels, dict):
        labels = [key for key, enabled in labels.items() if enabled]
    return bool(set(labels) & {"crash", "out_of_bounds", "invalid_action"})


def summarize(record, case, include_trace=False):
    out = {"episode_id": record["episode_id"], "input": deepcopy(case),
           "return": value_return(record), "failure": record.get("failure"),
           "functional_failure": functional_failure(record),
           "labels": deepcopy(record.get("labels", [])),
           "terminal": observations(record)[-1].tolist(),
           "terminated": bool(record.get("terminated", False)),
           "truncated": bool(record.get("truncated", False))}
    if include_trace:
        out.update({"observations": observations(record).tolist(),
                    "actions": data_json(trace_field(record, "actions", [])),
                    "rewards": data_json(trace_field(record, "rewards", [])),
                    "policy_features": data_json(record.get("policy_features", {}))})
    return out


def state_cell(obs, bins=10):
    """Declared behaviour grouping, never a physical state identity."""
    values = np.asarray(obs, float) / OBS_SCALE
    return ":".join(str(int(v)) for v in np.floor(values * int(bins)))


def behaviour_descriptor(record, bins=20):
    """QD descriptor: physical terminal horizontal position and vertical speed."""
    last = observations(record)[-1]
    # Overflow bins are retained, rather than clipping out-of-range failures.
    return f"{math.floor(float(last[0]) * bins)}:{math.floor(float(last[3]) * bins)}"


def softmax_logweights(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Invalid corpus energy")
    exp = np.exp(values - np.max(values))
    return exp / exp.sum()


def apply_nr_attack(vector, spec, rng, width):
    """NR-RL §3.2 numerical black-box profiles, no categorical-ID arithmetic."""
    x = np.asarray(vector, float)
    epsilon = float(spec["strength"])
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("NR-RL attack strength must be nonnegative")
    magnitude, direction = spec["magnitude"], spec.get("direction")
    width = np.broadcast_to(np.asarray(width, float), x.shape)
    if magnitude == "random":
        return x + rng.uniform(-epsilon, epsilon, x.shape)
    if magnitude not in ("value", "space") or direction not in (
            "same", "flip", "random", "random_individually"):
        raise ValueError("Unknown NR-RL profile")
    if direction in ("same", "flip"):
        sign = 1 if direction == "same" else -1
        signs = sign if magnitude == "value" else sign * np.sign(x)
    else:
        signs = rng.choice([-1, 1], size=x.shape if direction == "random_individually" else None)
    return x * (1 + epsilon * signs) if magnitude == "value" else x + width * epsilon * signs


def torch_export(network, optimizer=None):
    result = {"weights": {k: v.detach().cpu().numpy().tolist()
                           for k, v in network.state_dict().items()}}
    if optimizer is not None:
        saved = optimizer.state_dict()
        result["optimizer"] = data_json(saved)
    return result


def torch_restore(network, saved, optimizer=None):
    import torch
    current = network.state_dict()
    if set(current) != set(saved["weights"]):
        raise ValueError("Tester network architecture changed on resume")
    weights = {key: torch.as_tensor(value, dtype=current[key].dtype)
               for key, value in saved["weights"].items()}
    network.load_state_dict(weights, strict=True)
    if optimizer is not None and "optimizer" in saved:
        state = deepcopy(saved["optimizer"])
        state["state"] = {int(k): {name: (torch.as_tensor(v, dtype=torch.float32)
                                         if name in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                                         else v) for name, v in item.items()}
                          for k, item in state["state"].items()}
        optimizer.load_state_dict(state)


class FailurePredictor:
    """Indago class-weighted MLP and its actual input gradient."""
    def __init__(self, seed, saved=None, input_dim=2):
        import torch
        from torch import nn
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(),
                                     nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, foreach=False)
        self.steps = 0
        if saved:
            torch_restore(self.net, saved, self.optimizer)
            self.steps = int(saved["steps"])

    def fit(self, x, y, rng, steps=200, progress=None):
        import torch
        x = np.asarray(x, np.float32)
        y = np.asarray(y, np.int64)
        if x.ndim != 2 or len(x) != len(y) or len(np.unique(y)) != 2:
            raise ValueError("Indago failure classifier requires both genuine classes")
        weights = torch.as_tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float32)
        for index in range(int(steps)):
            inds = rng.choice(len(x), min(64, len(x)), replace=False)
            pred = self.net(torch.from_numpy(x[inds]))
            loss = torch.nn.functional.cross_entropy(pred, torch.from_numpy(y[inds]), weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Indago fit is nonfinite")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.steps += 1
            if progress is not None and index % 50 == 0:
                progress(phase="tester_fit", updates=self.steps)
        self.net.eval()

    def predict(self, x):
        import torch
        with torch.no_grad():
            return self.net(torch.as_tensor(np.asarray(x), dtype=torch.float32)).softmax(-1)[..., 1].numpy()

    def gradient(self, x):
        import torch
        v = torch.as_tensor(np.asarray(x), dtype=torch.float32).reshape(1, -1).requires_grad_()
        probability = self.net(v).softmax(-1)[0, 1]
        return torch.autograd.grad(probability, v)[0].detach().numpy()[0]

    def state(self):
        return {**torch_export(self.net, self.optimizer), "steps": self.steps}


def fit_forest(x, y, seed, trees=64):
    """Real Random Forest; portable arrays avoid deserializing model pickles."""
    from sklearn.ensemble import RandomForestClassifier
    if len(set(y)) != 2:
        raise ValueError("STARLA classifier cannot learn two classes from single-class data")
    forest = RandomForestClassifier(n_estimators=int(trees), min_samples_leaf=2,
                                    class_weight="balanced", random_state=int(seed), n_jobs=1)
    forest.fit(np.asarray(x), np.asarray(y))
    result = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        values = np.asarray(tree.value[:, 0, :], float)
        values = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-300)
        result.append({"left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
                       "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                       "probability": values[:, 1].tolist()})
    return {"trees": result, "input_dim": len(x[0]), "classes": [0, 1],
            "fitting_rows": len(x), "implementation": "sklearn.RandomForestClassifier"}


def forest_predict(forest, x):
    results = []
    for row in np.asarray(x):
        probabilities = []
        for tree in forest["trees"]:
            node = 0
            while tree["left"][node] != -1:
                node = (tree["left"][node] if row[tree["feature"][node]] <= tree["threshold"][node]
                        else tree["right"][node])
            probabilities.append(tree["probability"][node])
        results.append(float(np.mean(probabilities)))
    return np.asarray(results)


class OnlineGaussianMixture:
    """Full-covariance mixture with online sufficient-statistic EM updates.

    MDPFuzz's trajectory score uses state and adjacent-state joint densities.
    log space prevents product underflow; it does not change the density formula.
    """
    def __init__(self, x=None, components=8, gamma=.01, floor=1e-4, seed=0, saved=None):
        self.gamma, self.floor = float(gamma), float(floor)
        if not (0 < self.gamma <= 1 and self.floor > 0):
            raise ValueError("Invalid online EM settings")
        if saved is not None:
            self.weights = np.asarray(saved["weights"], float)
            self.means = np.asarray(saved["means"], float)
            self.covariances = np.asarray(saved["covariances"], float)
            self.updates = int(saved["updates"])
            return
        from sklearn.mixture import GaussianMixture
        x = np.asarray(x, float)
        if len(x) < components or len(np.unique(x, axis=0)) < components:
            raise ValueError("Insufficient distinct observations to fit MDPFuzz mixture")
        model = GaussianMixture(n_components=components, covariance_type="full", reg_covar=floor,
                                n_init=1, max_iter=100, random_state=int(seed)).fit(x)
        if not model.converged_:
            raise ValueError("MDPFuzz mixture did not converge; no fabricated density")
        self.weights = model.weights_.copy()
        self.means = model.means_.copy()
        self.covariances = model.covariances_.copy()
        self.updates = 0

    def component_logs(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        if x.shape[1] != self.means.shape[1] or not np.isfinite(x).all():
            raise ValueError("GMM input has invalid dimensions/nonfinite values")
        logs = []
        d = x.shape[1]
        for weight, mean, covariance in zip(self.weights, self.means, self.covariances):
            chol = np.linalg.cholesky(covariance)
            deviation = np.linalg.solve(chol, (x - mean).T).T
            logs.append(math.log(max(float(weight), 1e-300)) - .5 *
                        (d * math.log(2 * math.pi) + 2 * np.log(np.diag(chol)).sum()
                         + np.sum(deviation * deviation, axis=1)))
        return np.asarray(logs).T

    def logpdf(self, x):
        from scipy.special import logsumexp
        return logsumexp(self.component_logs(x), axis=1)

    def update(self, x):
        from scipy.special import softmax
        for row in np.atleast_2d(np.asarray(x, float)):
            responsibility = softmax(self.component_logs(row)[0])
            old_w = self.weights.copy()
            weights = (1 - self.gamma) * old_w + self.gamma * responsibility
            first = (1 - self.gamma) * old_w[:, None] * self.means + self.gamma * responsibility[:, None] * row
            second = ((1 - self.gamma) * old_w[:, None, None] *
                      (self.covariances + np.einsum("ki,kj->kij", self.means, self.means)) +
                      self.gamma * responsibility[:, None, None] * np.outer(row, row))
            means = first / weights[:, None]
            covariance = second / weights[:, None, None] - np.einsum("ki,kj->kij", means, means)
            covariance = (covariance + covariance.transpose(0, 2, 1)) / 2
            for i in range(len(weights)):
                eig, vec = np.linalg.eigh(covariance[i])
                covariance[i] = (vec * np.maximum(eig, self.floor)) @ vec.T
            self.weights, self.means, self.covariances = weights / weights.sum(), means, covariance
            self.updates += 1

    def state(self):
        return {"weights": self.weights.tolist(), "means": self.means.tolist(),
                "covariances": self.covariances.tolist(), "updates": self.updates,
                "gamma": self.gamma, "floor": self.floor}


def trajectory_log_density(states, state_model, joint_model):
    states = np.asarray(states, float)
    first = float(state_model.logpdf(states[:1])[0])
    if len(states) == 1:
        return first
    joint = np.concatenate([states[:-1], states[1:]], axis=1)
    return first + float(np.sum(joint_model.logpdf(joint) - state_model.logpdf(states[:-1])))


class RND:
    """CureFuzz Algorithms 1–3: fixed random target, trainable predictor."""
    def __init__(self, seed, saved=None, size=64, learning_rate=1e-4):
        import torch
        from torch import nn
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.target = nn.Sequential(nn.Linear(8, size), nn.ReLU(), nn.Linear(size, size))
            self.predictor = nn.Sequential(nn.Linear(8, size), nn.ReLU(), nn.Linear(size, size))
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate, foreach=False)
        self.updates = 0
        if saved:
            torch_restore(self.target, saved["target"])
            torch_restore(self.predictor, saved["predictor"], self.optimizer)
            self.updates = int(saved["updates"])

    def observe(self, states):
        import torch
        states = np.asarray(states, np.float32) / OBS_SCALE.astype(np.float32)
        errors = []
        for observation in states:
            x = torch.from_numpy(observation).reshape(1, -1)
            with torch.no_grad():
                target = self.target(x)
            error = (self.predictor(x) - target).square().sum()
            if not torch.isfinite(error):
                raise ValueError("RND curiosity error is nonfinite")
            errors.append(float(error.detach()))
            regularization = 1e-4 * sum(p.square().sum() for p in self.predictor.parameters())
            loss = error / target.shape[-1] + regularization
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.updates += 1
        return float(np.mean(errors))

    def state(self):
        return {"target": torch_export(self.target),
                "predictor": torch_export(self.predictor, self.optimizer), "updates": self.updates}


class GuidedDiffusion:
    """GMBT paper-objective estimator for a non-differentiable simulator.

    Denoising score matching fits normal inputs.  Novelty's gradient is a
    score-function gradient of E_theta[lambda*(1-rho)] through the stochastic
    reverse diffusion path. This is a declared study estimator, not the released
    artifact's detached scalar. Generated path batches are on-policy: no model
    update occurs between their generation and joint tuning.
    """
    def __init__(self, seed, saved=None, steps=50, learning_rate=3e-4):
        import torch
        from torch import nn
        self.steps = int(steps)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64),
                                     nn.SiLU(), nn.Linear(64, 2))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate, foreach=False)
        self.beta = torch.linspace(.0001, .02, self.steps)
        self.alpha = 1 - self.beta
        self.bar = torch.cumprod(self.alpha, dim=0)
        self.updates = 0
        if saved:
            if saved["diffusion_steps"] != self.steps:
                raise ValueError("Diffusion schedule changed")
            torch_restore(self.net, saved, self.optimizer)
            self.updates = int(saved["updates"])

    def _epsilon(self, x, t):
        import torch
        time = torch.full((len(x), 1), float(t) / max(1, self.steps - 1), dtype=x.dtype)
        return self.net(torch.cat([x, time], 1))

    def _mean(self, x, t):
        return (x - self.beta[t] / (1 - self.bar[t]).sqrt() * self._epsilon(x, t)) / self.alpha[t].sqrt()

    def sample(self, rng):
        import torch
        x = torch.as_tensor(rng.standard_normal((1, 2)), dtype=torch.float32)
        path = []
        with torch.no_grad():
            for t in range(self.steps - 1, -1, -1):
                mean = self._mean(x, t)
                # Every reverse step is stochastic, so the complete path has a
                # well-defined score even at t=0 (declared implementation choice).
                nxt = mean + self.beta[t].sqrt() * torch.as_tensor(rng.standard_normal((1, 2)), dtype=torch.float32)
                path.append({"t": t, "x": x[0].tolist(), "next": nxt[0].tolist()})
                x = nxt
        return x[0].numpy().astype(float), path

    def denoising_loss(self, x, rng):
        import torch
        x = np.asarray(x, np.float32)
        idx = rng.choice(len(x), min(64, len(x)), replace=False)
        clean = torch.from_numpy(x[idx])
        t = torch.as_tensor(rng.integers(0, self.steps, len(idx)), dtype=torch.long)
        noise = torch.as_tensor(rng.standard_normal(clean.shape), dtype=torch.float32)
        noised = self.bar[t, None].sqrt() * clean + (1 - self.bar[t, None]).sqrt() * noise
        time = t.float().reshape(-1, 1) / max(1, self.steps - 1)
        prediction = self.net(torch.cat([noised, time], 1))
        return (prediction - noise).square().mean()

    def path_log_prob(self, path):
        import torch
        result = torch.zeros(())
        for step in path:
            t = int(step["t"])
            x = torch.as_tensor(step["x"], dtype=torch.float32).reshape(1, 2)
            nxt = torch.as_tensor(step["next"], dtype=torch.float32).reshape(1, 2)
            mean = self._mean(x, t)
            result = result + (-.5 * ((nxt - mean).square() / self.beta[t]
                                      + torch.log(2 * math.pi * self.beta[t]))).sum()
        return result

    def fit_step(self, x, rng, generated=None, novelty_weight=1., baseline=0.):
        import torch
        denoising = self.denoising_loss(x, rng)
        guidance = torch.zeros(())
        if generated:
            guidance = torch.stack([(float(row["cost"]) - float(baseline)) * self.path_log_prob(row["path"])
                                    for row in generated]).mean() * float(novelty_weight)
        self.optimizer.zero_grad(set_to_none=True)
        if generated:
            gradients = torch.autograd.grad(guidance, tuple(self.net.parameters()), retain_graph=True,
                                            allow_unused=True)
            gradient_norm = float(torch.sqrt(sum((g.square().sum() for g in gradients if g is not None),
                                                torch.zeros(()))).detach())
        else:
            gradient_norm = None
        loss = denoising + guidance
        if not torch.isfinite(loss):
            raise ValueError("GMBT objective is nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.)
        self.optimizer.step()
        self.updates += 1
        return {"denoising_loss": float(denoising.detach()),
                "guidance_surrogate_loss": float(guidance.detach()),
                "novelty_gradient_norm": gradient_norm, "updates": self.updates}

    def state(self):
        return {**torch_export(self.net, self.optimizer), "updates": self.updates,
                "diffusion_steps": self.steps,
                "estimator": "on_policy_reverse_path_score_function"}


def lunar_abstract_label(observation, unsafe=False, landed=False):
    """Finite IOAlergia output abstraction, distinct from exact physics identity."""
    if unsafe:
        return "unsafe"
    if landed:
        return "landed"
    s = np.asarray(observation, float)
    x = int(np.digitize(s[0], [-.8, -.2, .2, .8]))
    height = int(np.digitize(s[1], [.1, .4, .8]))
    vertical = "down" if s[3] < -.05 else "up" if s[3] > .05 else "level"
    contacts = int(s[6] > .5) + 2 * int(s[7] > .5)
    return f"x{x}_h{height}_{vertical}_c{contacts}"


def target_match(label, target):
    if not label.startswith("x"):
        return False
    parts = label.split("_")
    x, height, vertical, contacts = int(parts[0][1:]), int(parts[1][1:]), parts[2], int(parts[3][1:])
    return {"low_descent": height <= 1 and vertical == "down",
            "left_edge": x == 0, "right_edge": x == 4,
            "leg_contact": contacts != 0}[target]


def learn_ioalergia(records, epsilon=.05):
    """Actual AALpy IOAlergia state merging and stochastic MDP extraction."""
    from aalpy.learning_algs import run_Alergia
    from importlib.metadata import version
    sequences = []
    for record in records:
        states = observations(record)
        actions = trace_field(record, "actions", [])
        if len(states) != len(actions) + 1:
            raise ValueError("DLBT traces need each successor observation")
        sequence = ["reset", ("reset", lunar_abstract_label(states[0]))]
        for i, action in enumerate(actions):
            last = i == len(actions)-1
            label = lunar_abstract_label(states[i+1],
                    unsafe=last and functional_failure(record),
                    landed=last and bool(set(record.get("labels", [])) & {"landing_success", "successful_landing", "success", "landed"}))
            sequence.append((int(action), label))
        sequences.append(sequence)
    learned = run_Alergia(sequences, automaton_type="mdp", eps=float(epsilon), print_info=False)
    states = []
    for node in learned.states:
        transitions = {}
        for action, edges in node.transitions.items():
            values = [{"target": str(target.state_id), "probability": float(probability)} for target, probability in edges]
            if not np.isclose(sum(v["probability"] for v in values), 1., atol=1e-8):
                raise ValueError("Learned MDP action probabilities are not normalized")
            transitions[str(action)] = values
        states.append({"id": str(node.state_id), "output": node.output, "transitions": transitions})
    return {"initial": str(learned.initial_state.state_id), "states": states,
            "epsilon": float(epsilon), "aalpy_version": version("aalpy"),
            "implementation": "aalpy.run_Alergia(automaton_type=mdp)",
            "training_episode_ids": [r["episode_id"] for r in records],
            "abstraction": "lunar_abstract_label_v1"}


def reachability_spec(model, target, horizon=60):
    """Finite-horizon max reachability over stochastic learned transitions."""
    nodes = model["states"]
    index = {n["id"]: i for i, n in enumerate(nodes)}
    goal = np.asarray([target_match(n["output"], target) for n in nodes], bool)
    values = np.zeros((int(horizon)+1, len(nodes)), float)
    values[:, goal] = 1.
    for h in range(1, int(horizon)+1):
        for j, node in enumerate(nodes):
            if goal[j] or node["output"] in {"unsafe", "landed"}:
                continue
            candidates = []
            for action, edges in node["transitions"].items():
                if action == "reset":
                    continue
                candidates.append(sum(edge["probability"] * values[h-1, index[edge["target"]]] for edge in edges))
            if candidates:
                values[h, j] = max(candidates)
    return {"model": model, "target": target, "horizon": int(horizon),
            "values": values.tolist(), "algorithm": "finite_horizon_stochastic_max_reachability"}


class DLBTSetupPolicy:
    """Online setup scheduler; never replaces stochastic rows by their mode.

    A belief over learned states is updated using actual observed labels after
    every action. Missing learned support causes an inconclusive setup, never a
    fabricated success. None means stop setup and hand control to subject.
    """
    def __init__(self, specification):
        self.spec = specification
        self.nodes = specification["model"]["states"]
        self.index = {row["id"]: i for i, row in enumerate(self.nodes)}
        self.values = np.asarray(specification["values"], float)
        self.belief = np.zeros(len(self.nodes), float)
        self.belief[self.index[specification["model"]["initial"]]] = 1.
        self.last_action = "reset"
        self.remaining = int(specification["horizon"])
        self.evidence = {"status": "active", "setup_steps": 0, "target": specification["target"],
                         "observed_labels": [], "actions": []}

    def act(self, observation):
        if self.evidence["status"] != "active":
            return None
        label = lunar_abstract_label(observation)
        predicted = np.zeros(len(self.nodes), float)
        for i, weight in enumerate(self.belief):
            if weight:
                for edge in self.nodes[i]["transitions"].get(str(self.last_action), []):
                    predicted[self.index[edge["target"]]] += weight * edge["probability"]
        mask = np.asarray([n["output"] == label for n in self.nodes])
        posterior = predicted * mask
        self.evidence["observed_labels"].append(label)
        if target_match(label, self.spec["target"]):
            self.evidence["status"] = "target_reached"
            self.evidence["reached_label"] = label
            return None
        if posterior.sum() <= 0:
            self.evidence["status"] = "unsupported_observed_transition"
            return None
        self.belief = posterior / posterior.sum()
        if self.remaining <= 0:
            self.evidence["status"] = "setup_horizon_exhausted"
            return None
        scores = {}
        for action in range(4):
            score, support = 0., 0.
            for i, weight in enumerate(self.belief):
                edges = self.nodes[i]["transitions"].get(str(action), [])
                if edges:
                    support += weight
                    score += weight * sum(e["probability"] * self.values[self.remaining-1, self.index[e["target"]]] for e in edges)
            # Incomplete support cannot masquerade as a reliable transition.
            if support > 1-1e-8:
                scores[action] = score
        if not scores or max(scores.values()) <= 0:
            self.evidence["status"] = "no_supported_positive_reachability_action"
            return None
        action = max(sorted(scores), key=lambda a: scores[a])
        self.remaining -= 1
        self.last_action = action
        self.evidence["setup_steps"] += 1
        self.evidence["actions"].append(action)
        return action
