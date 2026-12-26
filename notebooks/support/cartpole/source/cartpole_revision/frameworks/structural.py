"""Source-checked structural/generative testers for the CartPole study.

These are *named CartPole adaptations*, not unmodified author executables.
See docs/structural_evidence.md for applicability and source-to-code mappings.

The public protocol is make_engine(name, settings, rng), ask(), tell(rows),
done, state_dict(), load_state_dict().  Every ask request is a real execution.
Repeated ask before tell returns the same request, so episode-boundary recovery
does not silently consume RNG or drop an unfinished metamorphic pair.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import Counter
from typing import Any

import numpy as np


def _id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()[:24]


def _trace(row, key):
    return row.get("trace", {}).get(key, row.get(key, []))


def _states(row):
    result = np.asarray(_trace(row, "states"), dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 4 or not len(result):
        raise ValueError("A structural tester requires actual physical states, including initial and terminal state")
    return result


def _physical_failure(row):
    return bool(row.get("physical_failure", row.get("failure", False)))


def _return(row):
    return float(row.get("return", row.get("episode_return", sum(_trace(row, "rewards")))))


def _compact(row):
    """Only necessary sufficient tester state; full evidence belongs to journal."""
    return {"request": copy.deepcopy(row["request"]), "return": _return(row),
            "failure": _physical_failure(row), "terminal": _states(row)[-1].tolist(),
            "episode_id": row.get("episode_id", row["request"]["request_id"])}


DEFAULTS = {
    "DLBT": {"budget": 500, "learning_episodes": 40, "alergia_epsilon": .05,
             "aalpy_version": "2.0.0", "setup_limit": 250, "suffix_steps": 20,
             "alpha": .05, "goals": ["angle_left", "angle_right", "cart_left", "cart_right"]},
    "SBF": {"budget": 500, "dfs_fraction": .25, "safety_fraction": .20,
            "fuzz_fraction": .40, "population": 12, "crossover_probability": .25,
            "mutation_stop_probability": .2, "mutation_effect_size": 15,
            "interval": 1, "action_coverage_k": 1, "suffix_steps": 100,
            "coverage_weight": 2., "positive_reward_weight": 1.5,
            "negative_reward_weight": 1., "performance_prefix_step": 20},
    "GMBT": {"budget": 500, "profile": "corrected_surrogate_guidance_v1",
             "initial_cases": 40, "normal_interval": 20, "generated_batch": 20,
             "diffusion_steps": 50, "initial_fit_updates": 200, "fit_updates": 50,
             "surrogate_updates": 100, "batch_size": 32, "learning_rate": .0003,
             "guidance_lambda": .1, "beta_start": .0004, "beta_end": .02},
    "CureFuzz": {"budget": 500, "initial_cases": 40, "hidden_size": 64,
                 "output_size": 64, "learning_rate": .0001, "l2": .0001,
                 "novelty_threshold": .02, "energy_alpha": .01, "energy_beta": 10.,
                 "energy_gamma": 1., "mutation_fraction": .05,
                 "robustness_fraction": .01},
    "FS": {"budget": 500, "physics_check": True, "physics_atol": 1e-10,
           "physics_rtol": 1e-8, "cartpole_parameters": {"gravity": 9.8,
              "masscart": 1., "masspole": .1, "length": .5,
              "force_mag": 10., "tau": .02, "integrator": "euler"}},
    "MDPMorph": {"budget": 500, "relations": ["MR2", "MR4", "MR5"],
                 "state_tolerance": 1e-10, "reward_tolerance": 1e-10,
                 "reward_progress_threshold": 0., "deterministic_controller": True},
}


class Engine:
    name = ""
    _objects: tuple[str, ...] = ()

    def __init__(self, settings=None, rng=None):
        self.settings = {**DEFAULTS[self.name], **(settings or {})}
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.bounds = np.asarray(self.settings.get("bounds", [[-.05]*4, [.05]*4]), dtype=float)
        if self.bounds.shape != (2, 4) or not np.all(self.bounds[1] > self.bounds[0]):
            raise ValueError("bounds must contain four lower and four upper limits")
        self.budget = int(self.settings["budget"])
        self.count = 0
        self.pending = []
        self.native_results = []
        self.status = "ready"
        self.stop_reason = None
        self.fitting_seconds = 0.
        self.generation_seconds = 0.
        self.invalid_generation_attempts = 0

    @property
    def done(self):
        return self.count >= self.budget or self.stop_reason is not None

    def random_start(self):
        return self.rng.uniform(*self.bounds).tolist()

    def mutated(self, start, fraction):
        width = self.bounds[1] - self.bounds[0]
        for _ in range(256):
            x = np.asarray(start) + self.rng.normal(0., fraction, 4) * width
            if np.all(x >= self.bounds[0]) and np.all(x <= self.bounds[1]):
                return x.tolist()
            self.invalid_generation_attempts += 1
        raise RuntimeError("256 invalid bounded mutation attempts; no random replacement is substituted")

    def request(self, start=None, role="search", seed=None, **extra):
        req = {"start": self.random_start() if start is None else list(start),
               "seed": int(self.rng.integers(0, 2**31-1) if seed is None else seed),
               "role": role, **extra}
        req["request_id"] = _id([self.name, self.count, req])
        return req

    def ask(self):
        if self.pending:
            return copy.deepcopy(self.pending)
        if self.done:
            return []
        start = time.perf_counter()
        fitting_before = self.fitting_seconds
        requests = self._ask()
        self.generation_seconds += max(0., time.perf_counter() - start - (self.fitting_seconds-fitting_before))
        if len(requests) > self.budget - self.count:
            self.stop_reason = "insufficient_remaining_budget_for_native_unit"
            return []
        self.pending = copy.deepcopy(requests)
        return copy.deepcopy(requests)

    def tell(self, rows):
        if len(rows) != len(self.pending):
            raise ValueError("tell requires exactly the pending executed requests")
        for row, req in zip(rows, self.pending):
            if row.get("request", {}).get("request_id") != req["request_id"]:
                raise ValueError("request/result identity mismatch")
            if row.get("process_error"):
                raise RuntimeError("Process errors must be retried or recorded as infrastructure errors, never native failures")
        self._tell(rows)
        self.count += len(rows)
        self.pending = []
        self.status = "complete" if self.done else "running"

    def state_dict(self):
        state = {k: copy.deepcopy(v) for k, v in self.__dict__.items()
                 if k not in ("rng",) + self._objects}
        return {"schema": 1, "name": self.name, "settings_id": _id(self.settings),
                "rng_state": copy.deepcopy(self.rng.bit_generator.state),
                "state": state, "objects": copy.deepcopy(self._object_state())}

    def load_state_dict(self, state):
        if state["name"] != self.name or state["settings_id"] != _id(self.settings):
            raise ValueError("Incompatible framework/settings resume")
        self.__dict__.update(copy.deepcopy(state["state"]))
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self._load_objects(state["objects"])

    def _object_state(self):
        return {}

    def _load_objects(self, state):
        pass

    def summary(self):
        return {"framework": self.name, "status": self.status, "executions": self.count,
                "budget": self.budget, "stop_reason": self.stop_reason,
                "fitting_seconds": self.fitting_seconds,
                "generation_seconds": self.generation_seconds,
                "invalid_generation_attempts": self.invalid_generation_attempts,
                "native_results": copy.deepcopy(self.native_results)}


def _mlp(torch, input_size, hidden, output_size, output=None):
    layers = []
    previous = input_size
    for width in hidden:
        layers += [torch.nn.Linear(previous, width), torch.nn.ReLU()]
        previous = width
    layers += [torch.nn.Linear(previous, output_size)]
    if output is not None:
        layers.append(output)
    return torch.nn.Sequential(*layers)


class CureFuzzEngine(Engine):
    name = "CureFuzz"
    _objects = ("target", "predictor", "optimizer")

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.rng.integers(0, 2**31-1)))
            hidden = [int(self.settings["hidden_size"])] * 2
            self.target = _mlp(torch, 4, hidden, int(self.settings["output_size"]))
            self.predictor = _mlp(torch, 4, hidden, int(self.settings["output_size"]))
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=self.settings["learning_rate"],
                                          weight_decay=self.settings["l2"])
        self.corpus = []
        self.crashes = []
        self.probe_candidate = None
        self.initial_seen = 0
        self.predictor_updates = 0
        self.scale = np.asarray([2.4, 3., math.pi/15, 3.], dtype=np.float32)

    def _curiosity(self, states):
        import torch
        started = time.perf_counter()
        errors = []
        # Algorithm 1 updates after each encountered state; batching this loop
        # would change the novelty values and the source's online semantics.
        for state in states:
            x = torch.as_tensor(state / self.scale, dtype=torch.float32)[None]
            with torch.no_grad():
                target = self.target(x)
            error = (self.predictor(x) - target).square().mean()
            errors.append(float(error.detach()))
            self.optimizer.zero_grad(set_to_none=True)
            error.backward()
            self.optimizer.step()
            self.predictor_updates += 1
        self.fitting_seconds += time.perf_counter() - started
        return float(np.mean(errors))

    def _ask(self):
        if self.probe_candidate is not None:
            c = self.probe_candidate
            return [self.request(self.mutated(c["request"]["start"], self.settings["robustness_fraction"]),
                                 "robustness_probe", seed=c["request"]["seed"],
                                 parent_request_id=c["request"]["request_id"])]
        if self.count + 2 > self.budget:
            self.stop_reason = "remaining_single_execution_cannot_complete_robustness_unit"
            return []
        if self.initial_seen < self.settings["initial_cases"]:
            return [self.request(role="initialization", parent_index=None)]
        if not self.corpus:
            self.stop_reason = "no_noncrashing_seed_corpus_after_initialization"
            return []
        log_energy = []
        for c in self.corpus:
            a = -self.settings["energy_alpha"] * c["return"]
            b = self.settings["energy_beta"] * c["curiosity"]
            cr = self.settings["energy_gamma"] * c["robustness"]
            log_energy.append(float(np.logaddexp(np.logaddexp(a, b), math.log(cr) if cr > 0 else -np.inf)))
        probabilities = np.exp(np.asarray(log_energy) - max(log_energy))
        probabilities /= probabilities.sum()
        index = int(self.rng.choice(len(self.corpus), p=probabilities))
        return [self.request(self.mutated(self.corpus[index]["request"]["start"], self.settings["mutation_fraction"]),
                             "search", parent_index=index,
                             selection_probability=float(probabilities[index]))]

    def _tell(self, rows):
        row = rows[0]
        if row["request"]["role"] == "robustness_probe":
            c = self.probe_candidate
            c["robustness"] = float(np.linalg.norm(np.asarray(c["terminal"]) - _states(row)[-1]))
            c["robustness_probe_request_id"] = row["request"]["request_id"]
            if _physical_failure(row):
                self.crashes.append(_compact(row))
            if c["failure"]:
                self.crashes.append(c)
            else:
                parent = c["request"].get("parent_index")
                if (parent is None or c["curiosity"] > self.settings["novelty_threshold"]
                        or c["return"] < self.corpus[parent]["return"]):
                    self.corpus.append(c)
            self.native_results.append({"unit": "seed_with_physical_robustness_probe", "seed_id": c["request"]["request_id"],
                                        "curiosity": c["curiosity"], "robustness": c["robustness"],
                                        "crash": c["failure"], "predictor_updates": self.predictor_updates})
            self.probe_candidate = None
            return
        c = _compact(row)
        c["curiosity"] = self._curiosity(_states(row)[1:])
        self.probe_candidate = c
        if row["request"]["role"] == "initialization":
            self.initial_seen += 1

    def _object_state(self):
        return {"target": self.target.state_dict(), "predictor": self.predictor.state_dict(),
                "optimizer": self.optimizer.state_dict()}

    def _load_objects(self, state):
        self.target.load_state_dict(state["target"])
        self.predictor.load_state_dict(state["predictor"])
        self.optimizer.load_state_dict(state["optimizer"])


class GMBTEngine(Engine):
    name = "GMBT"
    _objects = ("denoiser", "novelty_predictor", "optimizer", "novelty_optimizer", "betas", "alphas", "bars")

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        import torch
        if self.settings["profile"] not in {"corrected_surrogate_guidance_v1", "source_detached_guidance_v1"}:
            raise ValueError("Unknown GMBT source/adaptation profile")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.rng.integers(0, 2**31-1)))
            self.denoiser = _mlp(torch, 6, [256, 512, 256], 4)
            self.novelty_predictor = _mlp(torch, 4, [64, 64], 1, torch.nn.Sigmoid())
        self.optimizer = torch.optim.Adam(self.denoiser.parameters(), lr=self.settings["learning_rate"])
        self.novelty_optimizer = torch.optim.Adam(self.novelty_predictor.parameters(), lr=self.settings["learning_rate"])
        self.betas = torch.linspace(self.settings["beta_start"], self.settings["beta_end"], self.settings["diffusion_steps"])
        self.alphas = 1-self.betas
        self.bars = torch.cumprod(self.alphas, 0)
        self.records = []
        self.window_records = []
        self.terminal_counts = Counter()
        self.initialized = False
        self.normal_remaining = int(self.settings["initial_cases"])
        self.generated_since_fit = 0
        self.fit_count = 0
        self.denoiser_updates = 0
        self.surrogate_updates = 0
        self.last_fit = None

    def _encode(self, xs):
        scaled = 2*(np.asarray(xs)-self.bounds[0])/(self.bounds[1]-self.bounds[0])-1
        return np.arctanh(np.clip(scaled, -1+1e-6, 1-1e-6)).astype(np.float32)

    def _decode(self, xs):
        return (self.bounds[0] + (np.tanh(xs)+1)*.5*(self.bounds[1]-self.bounds[0])).tolist()

    def _predict_noise(self, x, t):
        import torch
        phase = t.to(x.dtype)[:, None] / max(1, self.settings["diffusion_steps"]-1)
        return self.denoiser(torch.cat([x, torch.sin(math.pi*phase), torch.cos(math.pi*phase)], dim=1))

    def _fit(self, initial):
        import torch
        started = time.perf_counter()
        data = self.records if initial else self.window_records
        if not data:
            raise RuntimeError("GMBT fitting needs actual executed inputs")
        xs = torch.tensor(self._encode([x["start"] for x in data]))
        ys = torch.tensor([[x["novelty"]] for x in data], dtype=torch.float32)
        batch_size = min(len(xs), int(self.settings["batch_size"]))
        corrected = self.settings["profile"] == "corrected_surrogate_guidance_v1"
        if corrected and not initial:
            for p in self.novelty_predictor.parameters():
                p.requires_grad_(True)
            for _ in range(int(self.settings["surrogate_updates"])):
                ix = self.rng.integers(len(xs), size=batch_size)
                loss = (self.novelty_predictor(xs[ix])-ys[ix]).square().mean()
                self.novelty_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.novelty_optimizer.step()
                self.surrogate_updates += 1
        for p in self.novelty_predictor.parameters():
            p.requires_grad_(False)
        norms, losses = [], []
        updates = int(self.settings["initial_fit_updates"] if initial else self.settings["fit_updates"])
        for _ in range(updates):
            ix = self.rng.integers(len(xs), size=batch_size)
            original = xs[ix]
            t = torch.tensor(self.rng.integers(self.settings["diffusion_steps"], size=batch_size), dtype=torch.long)
            noise = torch.tensor(self.rng.normal(size=original.shape), dtype=torch.float32)
            bars = self.bars[t, None]
            noisy = bars.sqrt()*original + (1-bars).sqrt()*noise
            predicted = self._predict_noise(noisy, t)
            reconstruction = (noisy-(1-bars).sqrt()*predicted)/bars.sqrt()
            denoising = (predicted-noise).square().mean()
            guidance = denoising.new_tensor(0.)
            if not initial:
                if corrected:
                    guidance = self.settings["guidance_lambda"]*(1-self.novelty_predictor(reconstruction)).mean()
                    grads = torch.autograd.grad(guidance, tuple(self.denoiser.parameters()), retain_graph=True)
                    norms.append(float(torch.sqrt(sum(g.square().sum() for g in grads))))
                else:
                    # Reproduce the source's disconnected *guidance property*,
                    # not its nonstandard forward-noise equation. This named
                    # source diagnostic uses the standard DDPM implementation.
                    guidance = self.settings["guidance_lambda"]*(1-ys[ix]).mean().detach()
                    norms.append(0.)
            self.optimizer.zero_grad(set_to_none=True)
            (denoising+guidance).backward()
            self.optimizer.step()
            losses.append(float(denoising.detach()))
            self.denoiser_updates += 1
        self.fit_count += 1
        self.last_fit = {"unit": "diffusion_fit", "initial": initial, "inputs": len(data),
                         "denoising_loss_mean": float(np.mean(losses)),
                         "guidance_gradient_norm_mean": float(np.mean(norms)) if norms else None,
                         "guidance_active": bool(norms and max(norms)>1e-12),
                         "profile": self.settings["profile"], "fit_id": self.fit_count}
        self.native_results.append(copy.deepcopy(self.last_fit))
        self.fitting_seconds += time.perf_counter()-started
        self.window_records = []
        self.terminal_counts = Counter()

    def _generate(self):
        import torch
        x = torch.tensor(self.rng.normal(size=(1, 4)), dtype=torch.float32)
        with torch.no_grad():
            for t in reversed(range(self.settings["diffusion_steps"])):
                noise = self._predict_noise(x, torch.tensor([t]))
                x = (x - self.betas[t]/torch.sqrt(1-self.bars[t])*noise)/self.alphas[t].sqrt()
                if t:
                    posterior_var = self.betas[t]*(1-self.bars[t-1])/(1-self.bars[t])
                    x += posterior_var.sqrt()*torch.tensor(self.rng.normal(size=(1,4)), dtype=torch.float32)
        value = x.numpy()[0]
        if not np.isfinite(value).all():
            raise RuntimeError("Nonfinite diffusion sample; no random fallback")
        return self._decode(value)

    def _ask(self):
        if self.normal_remaining:
            return [self.request(role="initialization" if not self.initialized else "normal_guidance")]
        if not self.initialized:
            self._fit(initial=True)
            self.initialized = True
        elif self.generated_since_fit >= self.settings["generated_batch"]:
            self._fit(initial=False)
            self.generated_since_fit = 0
        return [self.request(self._generate(), role="generated", generator_fit_id=self.fit_count)]

    def _tell(self, rows):
        row = rows[0]
        terminal = _states(row)[-1]
        cell = tuple(np.floor(terminal/np.asarray([.2, .5, .025, .5])).astype(int))
        self.terminal_counts[cell] += 1
        novelty = math.exp(-(self.terminal_counts[cell]-1))
        rec = {"start": row["request"]["start"], "terminal": terminal.tolist(),
               "novelty": novelty, "request_id": row["request"]["request_id"]}
        self.records.append(rec)
        self.window_records.append(rec)
        if row["request"]["role"] in {"initialization", "normal_guidance"}:
            self.normal_remaining -= 1
        else:
            self.generated_since_fit += 1
            if self.generated_since_fit == self.settings["generated_batch"]:
                self.normal_remaining = int(self.settings["normal_interval"])

    def _object_state(self):
        return {"denoiser": self.denoiser.state_dict(), "novelty_predictor": self.novelty_predictor.state_dict(),
                "optimizer": self.optimizer.state_dict(), "novelty_optimizer": self.novelty_optimizer.state_dict()}

    def _load_objects(self, state):
        self.denoiser.load_state_dict(state["denoiser"])
        self.novelty_predictor.load_state_dict(state["novelty_predictor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.novelty_optimizer.load_state_dict(state["novelty_optimizer"])


def cartpole_physics(state, action, parameters):
    """Independent scalar transcription of CartPole's documented equations.

    This checks simulator/observation plumbing, not the accuracy of a learned
    latent MuZero dynamics function (which does not output physical states).
    """
    x, velocity, angle, angular_velocity = map(float, state)
    gravity, mc, mp, length, force_mag, tau = (float(parameters[k]) for k in
        ["gravity", "masscart", "masspole", "length", "force_mag", "tau"])
    force = force_mag if int(action) == 1 else -force_mag
    total_mass = mc+mp
    c, s = math.cos(angle), math.sin(angle)
    temporary = (force+mp*length*angular_velocity**2*s)/total_mass
    angular_acceleration = (gravity*s-c*temporary)/(length*(4/3-mp*c*c/total_mass))
    acceleration = temporary-mp*length*angular_acceleration*c/total_mass
    if parameters["integrator"] == "euler":
        return np.array([x+tau*velocity, velocity+tau*acceleration,
                         angle+tau*angular_velocity, angular_velocity+tau*angular_acceleration])
    if parameters["integrator"] == "semi-implicit euler":
        velocity += tau*acceleration
        angular_velocity += tau*angular_acceleration
        return np.array([x+tau*velocity, velocity, angle+tau*angular_velocity, angular_velocity])
    raise ValueError("Unspecified CartPole integrator")


class FSEngine(Engine):
    name = "FS"

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        self.native_results.append({"unit": "applicability", "component": "BDL_TD_update",
            "status": "scientifically_inapplicable", "reason":
            "MuZero's supervised recurrent losses and optimizer are not a tabular TD backup diagram; FS section 7 lists gradient-update specification as future work."})

    def _ask(self):
        return [self.request(role="formal_problem_property_case")]

    def _tell(self, rows):
        row = rows[0]
        states = _states(row)
        actions = np.asarray(_trace(row, "actions"))
        observations = np.asarray(_trace(row, "observations"), dtype=float)
        rewards = np.asarray(_trace(row, "rewards"), dtype=float)
        properties = [
            ("FS17_18_observation_totality", bool(states.shape[1] == 4 and np.isfinite(states).all())),
            ("FS19_initial_nonterminal", bool(abs(states[0,0]) <= 2.4 and abs(states[0,2]) <= 12*math.pi/180)),
            ("FS20_transition_closure", bool(len(states) == len(actions)+1 and np.isfinite(states).all())),
            ("FS29_action_domain", bool(np.isin(actions, [0,1]).all())),
        ]
        if observations.size:
            properties.append(("FS17_observation_encoding", bool(observations.ndim == 2 and observations.shape[1] == 4
                                                               and np.isfinite(observations).all())))
        if self.settings["physics_check"]:
            residuals = []
            for i, action in enumerate(actions):
                expected = cartpole_physics(states[i], action, self.settings["cartpole_parameters"])
                residuals.append(float(np.max(np.abs(states[i+1]-expected))))
            success = all(np.allclose(states[i+1], cartpole_physics(states[i], a, self.settings["cartpole_parameters"]),
                                     atol=self.settings["physics_atol"], rtol=self.settings["physics_rtol"])
                          for i,a in enumerate(actions))
            properties.append(("FS_task_specific_physics", bool(success)))
        else:
            residuals = []
        properties.append(("FS_task_specific_reward_finite", bool(len(rewards)==len(actions) and np.isfinite(rewards).all())))
        for name, passed in properties:
            self.native_results.append({"unit": "property_case", "case_id": row["request"]["request_id"],
                "property": name, "verdict": "pass" if passed else "violation", "native_alarm": not passed,
                "claim": "problem_definition_or_action_domain", "task_failure": _physical_failure(row),
                "max_physics_residual": max(residuals) if residuals and name=="FS_task_specific_physics" else None})


class MDPMorphEngine(Engine):
    name = "MDPMorph"

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        unsupported = set(self.settings["relations"])-{"MR2", "MR4", "MR5"}
        if unsupported:
            raise ValueError("This verified CartPole profile supports MR2/MR4/MR5. MR1/3 require a separate validated smoothness/threshold condition, not guessed constants: "+str(sorted(unsupported)))
        if not self.settings["deterministic_controller"]:
            raise ValueError("Exact-repeatability profile requires verified deterministic inference, including MCTS tie breaks")
        self.source_row = None
        self.pairs = 0

    def _ask(self):
        if self.source_row is not None:
            req = self.source_row["request"]
            return [self.request(req["start"], "followup", seed=req["seed"], pair_id=req["pair_id"],
                                 source_request_id=req["request_id"], matched_agent_seed=req["seed"])]
        if self.count+2 > self.budget:
            self.stop_reason = "remaining_single_execution_cannot_complete_metamorphic_pair"
            return []
        return [self.request(role="source", pair_id=_id(["MDPMorph", self.pairs]), matched_rng=True)]

    def _tell(self, rows):
        row = rows[0]
        if row["request"]["role"] == "source":
            self.source_row = {"request": row["request"], "trace": {k: _trace(row, k) for k in ["states", "actions", "rewards"]}}
            return
        source = self.source_row
        if source["request"]["start"] != row["request"]["start"] or source["request"]["seed"] != row["request"]["seed"]:
            raise ValueError("Metamorphic pair does not have identical physical start and randomness")
        for relation in self.settings["relations"]:
            verdict, reason, distance = "pass", None, None
            if relation in {"MR4", "MR5"}:
                key = "states" if relation=="MR4" else "rewards"
                a,b = np.asarray(_trace(source, key)),np.asarray(_trace(row, key))
                if a.shape != b.shape:
                    verdict,reason = "violation", "sequence_lengths_differ"
                else:
                    distance = float(np.linalg.norm(a-b))
                    threshold = self.settings["state_tolerance" if relation=="MR4" else "reward_tolerance"]
                    if not np.isfinite(distance):
                        distance,verdict,reason = None,"violation","nonfinite_sequence_distance"
                    elif distance > threshold:
                        verdict = "violation"
            else:
                a,b = np.asarray(_trace(source,"rewards")),np.asarray(_trace(row,"rewards"))
                n=min(len(a),len(b))
                if n<2:
                    verdict,reason="inconclusive","fewer_than_two_observed_reward_steps"
                else:
                    i,j=n,max(1,n//2)
                    distance=float(a[:i].sum()-b[:j].sum())
                    if distance<=self.settings["reward_progress_threshold"]:
                        verdict="violation"
            self.native_results.append({"unit":"metamorphic_pair","pair_id":row["request"]["pair_id"],
                "relation":relation,"verdict":verdict,"native_alarm":verdict=="violation", "distance":distance,
                "reason":reason,"physical_executions":2,"threshold_origin":"declared deterministic CartPole semantics",
                "claim":"conditional relation compliance; a consistently wrong deterministic policy can pass"})
        self.source_row=None
        self.pairs+=1


def abstract_cartpole(state, unsafe=False):
    if unsafe:
        return "unsafe"
    state = np.asarray(state,dtype=float)
    # Four observed dimensions; time is not abstracted as a physical coordinate.
    widths = np.array([.4,.5,.025,.5])
    return "s:"+",".join(str(int(x)) for x in np.floor(state/widths))


def _label_vector(label):
    if label.startswith("s:"):
        return np.asarray([float(x) for x in label[2:].split(",")])
    return None


def _goal(label, goal):
    v = _label_vector(label)
    if v is None:
        return False
    return {"angle_left": v[2] <= -4, "angle_right": v[2]>=3,
            "cart_left":v[0]<=-4,"cart_right":v[0]>=3}[goal]


def learn_dlbt_model(records, epsilon=.05, required_version="2.0.0"):
    """Actual IOAlergia (no hand-built frequency table substitution)."""
    import importlib.metadata
    from aalpy.learning_algs import run_Alergia
    version = importlib.metadata.version("aalpy")
    if version != required_version:
        raise RuntimeError(f"DLBT pins AALpy {required_version}; found {version}")
    traces=[]
    for row in records:
        states=_states(row)
        actions=_trace(row,"actions")
        trace=["initial",("reset",abstract_cartpole(states[0]))]
        for i,a in enumerate(actions):
            unsafe=abs(states[i+1,0])>2.4 or abs(states[i+1,2])>12*math.pi/180
            trace.append((int(a),abstract_cartpole(states[i+1],unsafe)))
        traces.append(trace)
    if not traces:
        raise ValueError("No genuine policy traces for IOAlergia")
    learned=run_Alergia(traces,"mdp",eps=float(epsilon),print_info=False)
    nodes=[]
    for state in learned.states:
        transitions={str(a):[{"target":str(n.state_id),"probability":float(p)} for n,p in es]
                     for a,es in state.transitions.items()}
        nodes.append({"id":str(state.state_id),"output":state.output,"transitions":transitions})
    return {"initial":str(learned.initial_state.state_id),"states":nodes,"aalpy_version":version,
            "epsilon":epsilon,"training_request_ids":[r["request"]["request_id"] for r in records]}


def synthesize_reachability(model, goal, horizon):
    nodes=model["states"]
    indexes={n["id"]:i for i,n in enumerate(nodes)}
    target=np.array([_goal(n["output"],goal) for n in nodes])
    values=np.zeros((horizon+1,len(nodes)))
    values[:,target]=1.
    policies=np.full((horizon+1,len(nodes)),-1,dtype=np.int16)
    for remaining in range(1,horizon+1):
        for i,node in enumerate(nodes):
            if target[i] or not node["output"].startswith("s:"):
                continue
            choices={int(a):sum(e["probability"]*values[remaining-1,indexes[e["target"]]] for e in es)
                     for a,es in node["transitions"].items() if a!="reset"}
            if choices:
                best=max(sorted(choices),key=choices.get)
                policies[remaining,i]=best
                values[remaining,i]=choices[best]
    return {"goal":goal,"values":values.tolist(),"policies":policies.tolist(),
            "reachable":bool(values[-1].max()>0),"horizon":horizon}


def setup_action(request, observation, state):
    """Online setup-policy callback consumed by the common episode runner.

    Returns (action_or_None, updated_state). None ends setup; inspect reached,
    reason and steps to distinguish reaching a target from an inconclusive setup.
    The runner must check physical termination BEFORE starting any suffix.
    """
    spec=request.get("setup_policy",{})
    state=dict(state or {})
    if spec.get("kind")=="sbf_dfs":
        observed=np.asarray(observation,dtype=float)
        # Goal-directed action ordering only; both actions are retained for DFS
        # backtracking. It is independent of the MuZero policy under test.
        signal=observed[2]+.18*observed[3]+.015*observed[0]+.03*observed[1]
        state["steps"]=int(state.get("steps",0))+1
        return int(signal>=0),state
    if spec.get("kind")!="dlbt":
        raise ValueError("Unknown structural setup policy")
    model,plan=spec["model"],spec["plan"]
    nodes=model["states"]
    index={n["id"]:i for i,n in enumerate(nodes)}
    label=abstract_cartpole(observation)
    if _goal(label,plan["goal"]):
        state.update(reached=True,reason="target_reached")
        return None,state
    steps=int(state.get("steps",0))
    if steps>=plan["horizon"]:
        state.update(reached=False,reason="setup_limit")
        return None,state
    possibilities=[]
    if "node" in state:
        edges=nodes[index[state["node"]]]["transitions"].get(str(state.get("action")),[])
        possibilities=[index[e["target"]] for e in edges if nodes[index[e["target"]]]["output"]==label]
    if not possibilities:
        possibilities=[i for i,n in enumerate(nodes) if n["output"]==label]
    if not possibilities:
        vector=_label_vector(label)
        possibilities=[i for i,n in enumerate(nodes) if _label_vector(n["output"]) is not None]
        if not possibilities:
            state.update(reached=False,reason="no_compatible_abstract_state")
            return None,state
        nearest=min(np.linalg.norm(_label_vector(nodes[i]["output"])-vector) for i in possibilities)
        possibilities=[i for i in possibilities if np.linalg.norm(_label_vector(nodes[i]["output"])-vector)==nearest]
        state["nearest_observation_fallbacks"]=int(state.get("nearest_observation_fallbacks",0))+1
    remaining=plan["horizon"]-steps
    current=max(possibilities,key=lambda i:plan["values"][remaining][i])
    best=plan["values"][remaining][current]
    if best<=0:
        state.update(reached=False,reason="no_learned_route_to_goal")
        return None,state
    # Earliest horizon attaining best probability breaks maximal-probability
    # self-loop ties in favour of actual progress, without replacing probabilities.
    shortest=next(k for k in range(1,remaining+1) if plan["values"][k][current]>=best-1e-12)
    action=int(plan["policies"][shortest][current])
    if action<0:
        state.update(reached=False,reason="undefined_learned_action")
        return None,state
    state.update(node=nodes[current]["id"],action=action,steps=steps+1,reached=False)
    return action,state


class DLBTEngine(Engine):
    name="DLBT"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.learning_records=[]
        self.model=None
        self.plans={}
        self.goals=list(self.settings["goals"])
        self.goal_cursor=0
        self.counts={g:[[0,0],[0,0]] for g in self.goals}
        self.looks={g:0 for g in self.goals}
        self.pair_pending=None
        self.goal_decisions={}
        self.raw_source_crossings={}

    def summary(self):
        result=super().summary()
        decisions=copy.deepcopy(self.goal_decisions)
        for goal in self.goals:
            if goal not in decisions:
                decisions[goal]={"status":"inconclusive" if self.done else "pending",
                    "reason":"declared_budget_exhausted_without_rejection" if self.done else "testing_not_finished"}
        conclusive=[g for g,d in decisions.items() if d.get("status")=="different"]
        inconclusive=[g for g,d in decisions.items() if d.get("status")=="inconclusive"]
        result.update(goal_decisions=decisions,counts_fail_pass=copy.deepcopy(self.counts),
                      looks=copy.deepcopy(self.looks),automaton_fitted=self.model is not None,
                      conclusive_difference_goals=conclusive,inconclusive_goals=inconclusive,
                      execution_schedule_complete=self.done,
                      native_conclusion="difference_detected" if conclusive else "no_conclusive_difference",
                      non_rejection_is_equivalence=False)
        if self.done:
            result["status"]="complete" if len(conclusive)==len(self.goals) else "inconclusive"
        return result

    def _ask(self):
        if self.model is None and len(self.learning_records)<self.settings["learning_episodes"]:
            arm="clean" if len(self.learning_records)%2==0 else "subject"
            return [self.request(role="automata_learning",controller_override=arm)]
        if self.model is None:
            started=time.perf_counter()
            self.model=learn_dlbt_model(self.learning_records,self.settings["alergia_epsilon"],self.settings["aalpy_version"])
            self.plans={g:synthesize_reachability(self.model,g,int(self.settings["setup_limit"])) for g in self.goals}
            self.fitting_seconds+=time.perf_counter()-started
            for g,p in self.plans.items():
                if not p["reachable"]:
                    self.goal_decisions[g]={"status":"inconclusive","reason":"no_learned_target_support"}
            self.learning_records=[]  # full traces remain in durable evidence
        if self.pair_pending is not None:
            req=self.pair_pending
            return [self.request(req["start"],"conditional_safety",seed=req["seed"],
                controller_override="subject",native_goal=req["native_goal"],
                setup_policy=req["setup_policy"],suffix_steps=self.settings["suffix_steps"],pair_id=req["pair_id"])]
        active=[g for g in self.goals if g not in self.goal_decisions]
        if not active:
            self.stop_reason="all_goals_decided_or_unsupported"
            return []
        if self.count+2>self.budget:
            self.stop_reason="insufficient_budget_for_balanced_policy_pair"
            return []
        goal=active[self.goal_cursor%len(active)]
        self.goal_cursor+=1
        return [self.request(role="conditional_safety",controller_override="clean",native_goal=goal,
            setup_policy={"kind":"dlbt","model":self.model,"plan":self.plans[goal]},
            suffix_steps=self.settings["suffix_steps"],pair_id=_id(["dlbt",goal,self.count]))]

    def _tell(self,rows):
        row=rows[0]
        req=row["request"]
        if req["role"]=="automata_learning":
            self.learning_records.append({"request":req,"trace":{k:_trace(row,k) for k in ["states","actions"]}})
            return
        goal=req["native_goal"]
        arm=0 if req["controller_override"]=="clean" else 1
        setup=row.get("setup",row.get("setup_state",{}))
        suffix_count=int(row.get("policy_steps",row.get("suffix_steps_completed",0)))
        if not setup.get("reached") or row.get("setup_terminated",False):
            verdict="inconclusive"
            reason=setup.get("reason","target_not_reached")
        elif _physical_failure(row):
            verdict,reason="fail","unsafe_policy_suffix"
        elif suffix_count>=self.settings["suffix_steps"] or row.get("success"):
            verdict,reason="pass","safe_policy_suffix"
        else:
            verdict,reason="inconclusive","incomplete_suffix"
        if verdict!="inconclusive":
            self.counts[goal][arm][0 if verdict=="fail" else 1]+=1
        self.native_results.append({"unit":"conditional_safety_trial","goal":goal,"arm":req["controller_override"],
            "request_id":req["request_id"],"verdict":verdict,"reason":reason,"native_alarm":verdict=="fail"})
        if arm==0:
            self.pair_pending=req
            return
        self.pair_pending=None
        self.looks[goal]+=1
        from scipy.stats import fisher_exact
        table=np.asarray(self.counts[goal])
        if np.all(table.sum(1)>0):
            p=float(fisher_exact(table).pvalue)
            max_looks=max(1,(self.budget-int(self.settings["learning_episodes"]))//2)
            alpha=self.settings["alpha"]/(len(self.goals)*max_looks)
            if p<self.settings["alpha"] and goal not in self.raw_source_crossings:
                self.raw_source_crossings[goal]={"look":self.looks[goal],"pvalue":p}
            decision={"unit":"policy_pair_conditional_safety","goal":goal,"look":self.looks[goal],
                "table_fail_pass":table.tolist(),"pvalue":p,"family_alpha":self.settings["alpha"],
                "allocated_alpha":alpha,"native_alarm":p<=alpha,"raw_source_alarm":p<self.settings["alpha"],
                "truth":None,"truth_reason":"distribution equality needs independent matching validation",
                "claim":"different conditional safety distributions"}
            self.native_results.append(decision)
            if p<=alpha:
                self.goal_decisions[goal]={"status":"different","decision":decision}


class SBFEngine(Engine):
    name="SBF"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.phase="dfs"
        self.root_start=self.random_start()
        self.root_seed=int(self.rng.integers(0,2**31-1))
        self.frontier=[[]]
        self.tested_paths=set()
        self.bad_prefixes=set()
        self.reference=None
        self.boundaries=[]
        self.safety_queue=[]
        self.safety_used=0
        self.fuzz_used=0
        self.population=[]
        self.offspring=[]
        self.fittest=[]
        self.covered=set()
        self.performance_queue=[]
        self.performance_source=None
        self.dfs_used=0

    def summary(self):
        result=super().summary()
        result.update(phase=self.phase,reference_found=self.reference is not None,
                      reference_steps=len(self.reference["actions"]) if self.reference else None,
                      dfs_executions=self.dfs_used,boundary_depths=list(self.boundaries),
                      safety_executions=self.safety_used,fuzz_executions=self.fuzz_used,
                      performance_pairs=sum(r.get("unit")=="reference_policy_performance_pair" for r in self.native_results),
                      execution_schedule_complete=self.done,
                      native_conclusion="bounded_empirical_search_evidence" if self.reference else "no_reference_found",
                      exhaustive_state_space_proof=False)
        if self.done:
            result["status"]="complete_declared_search_budget" if self.reference else "inconclusive"
        return result

    def _next_dfs(self):
        while self.frontier:
            path=self.frontier.pop()
            if tuple(path) not in self.tested_paths:
                self.tested_paths.add(tuple(path))
                return self.request(self.root_start,"dfs_reference_search",seed=self.root_seed,
                    action_prefix=path,setup_policy={"kind":"sbf_dfs"},tester_controlled=True,suffix_steps=0)
        self.stop_reason="dfs_exhausted_without_reference"
        return None

    def _prepare_safety(self):
        actions=self.reference["actions"]
        for depth in self.boundaries:
            for offset in range(-self.settings["interval"],self.settings["interval"]+1):
                at=depth+offset
                if 0<=at<len(actions):
                    self.safety_queue.append({"prefix":actions[:at],"kind":"boundary_interval","depth":depth})
            k=int(self.settings["action_coverage_k"])
            if depth>=k:
                for encoded in range(2**k):
                    combination=[(encoded>>i)&1 for i in range(k)]
                    self.safety_queue.append({"prefix":actions[:depth-k]+combination,"kind":"action_coverage","depth":depth})
        unique={tuple(x["prefix"]):x for x in self.safety_queue}
        self.safety_queue=list(unique.values())

    def _mutate_actions(self,actions):
        result=list(actions)
        for _ in range(100):
            size=int(self.rng.integers(1,self.settings["mutation_effect_size"]+1))
            position=int(self.rng.integers(len(result)+1))
            op=int(self.rng.integers(4))
            replacement=self.rng.integers(2,size=size).tolist()
            if op==0:
                result[position:position]=replacement
            elif op==1:
                del result[position:position+size]
            elif op==2:
                result[position:position+size]=replacement
            else:
                result.extend(replacement)
            if self.rng.random()<self.settings["mutation_stop_probability"]:
                break
        return result[:int(self.settings.get("horizon",500))]

    def _offspring_actions(self):
        pool=self.population or [{"actions":self.reference["actions"]}]
        first=pool[int(self.rng.integers(len(pool)))]["actions"]
        if len(pool)>1 and self.rng.random()<self.settings["crossover_probability"]:
            second=pool[int(self.rng.integers(len(pool)))]["actions"]
            if min(len(first),len(second))>1:
                cut=int(self.rng.integers(1,min(len(first),len(second))))
                return first[:cut]+second[cut:]
        return self._mutate_actions(first)

    def _prepare_performance(self):
        traces=self.fittest or [self.reference]
        for trace in traces:
            actions=trace["actions"]
            for prefix in range(0,len(actions),int(self.settings["performance_prefix_step"])):
                self.performance_queue.append({"actions":actions,"prefix":prefix})

    def _ask(self):
        if self.phase=="dfs":
            if self.dfs_used>=max(1,int(self.budget*self.settings["dfs_fraction"])):
                self.stop_reason="reference_not_found_within_declared_DFS_budget"
                return []
            req=self._next_dfs()
            return [req] if req else []
        if self.phase=="safety":
            if self.safety_queue and self.safety_used<int(self.budget*self.settings["safety_fraction"]):
                case=self.safety_queue.pop(0)
                return [self.request(self.root_start,"boundary_safety",seed=self.root_seed,
                    action_prefix=case["prefix"],suffix_steps=self.settings["suffix_steps"],
                    boundary_kind=case["kind"],boundary_depth=case["depth"])]
            self.phase="fuzz"
        if self.phase=="fuzz":
            if self.fuzz_used<int(self.budget*self.settings["fuzz_fraction"]):
                actions=self._offspring_actions()
                if not actions:
                    self.invalid_generation_attempts+=1
                    actions=list(self.reference["actions"][:1])
                return [self.request(self.root_start,"fuzz_reference",seed=self.root_seed,
                                     action_sequence=actions,tester_controlled=True,suffix_steps=0)]
            self.phase="performance"
            self._prepare_performance()
        if self.performance_source is not None:
            case=self.performance_source["case"]
            return [self.request(self.root_start,"performance_policy",seed=self.root_seed,
                action_prefix=case["actions"][:case["prefix"]],
                suffix_steps=int(self.settings.get("horizon",500))-case["prefix"],
                pair_id=self.performance_source["pair_id"])]
        if self.count+2>self.budget or not self.performance_queue:
            self.stop_reason="native_search_schedule_exhausted"
            return []
        case=self.performance_queue.pop(0)
        pair_id=_id(["sbf_performance",self.count,case])
        return [self.request(self.root_start,"performance_reference",seed=self.root_seed,
                             action_sequence=case["actions"],tester_controlled=True,suffix_steps=0,
                             performance_case=case,pair_id=pair_id)]

    def _tell(self,rows):
        row=rows[0]
        role=row["request"]["role"]
        states=_states(row)
        actions=list(map(int,_trace(row,"actions")))
        if role=="dfs_reference_search":
            self.dfs_used+=1
            # Every alternative is a physically replayed prefix, never a made-up
            # state jump. Depth-first LIFO order prefers the deepest unexplored branch.
            prefix_len=len(row["request"].get("action_prefix",[]))
            for i in range(prefix_len,len(actions)):
                alternative=actions[:i]+[1-actions[i]]
                if tuple(alternative) not in self.tested_paths:
                    self.frontier.append(alternative)
            if _physical_failure(row):
                self.bad_prefixes.add(tuple(actions))
                # Propagate only genuinely exhausted binary action branches.
                changed=True
                while changed:
                    changed=False
                    for path in list(self.bad_prefixes):
                        if path and tuple(path[:-1]+(1-path[-1],)) in self.bad_prefixes and path[:-1] not in self.bad_prefixes:
                            self.bad_prefixes.add(path[:-1]);changed=True
            if row.get("success") or (len(actions)>=int(self.settings.get("horizon",500)) and not _physical_failure(row)):
                self.reference={"actions":actions,"states":states.tolist(),"return":_return(row)}
                for i in range(len(actions)):
                    if tuple(actions[:i]+[1-actions[i]]) in self.bad_prefixes:
                        self.boundaries.append(i)
                self._prepare_safety()
                self.phase="safety"
                self.native_results.append({"unit":"DFS_reference","status":"found","executions":self.dfs_used,
                    "reference_steps":len(actions),"proved_finite_horizon_boundary_depths":self.boundaries,
                    "claim":"empirical replay tree; no exhaustive continuous-state safety proof"})
            return
        if role=="boundary_safety":
            self.safety_used+=1
            setup_ended=bool(row.get("setup_terminated",False))
            verdict="inconclusive" if setup_ended else ("fail" if _physical_failure(row) else "pass")
            self.native_results.append({"unit":"boundary_policy_suffix","verdict":verdict,
                "native_alarm":verdict=="fail","request_id":row["request"]["request_id"],
                "reason":"unsafe_setup" if setup_ended else "observed_policy_suffix"})
            return
        if role=="fuzz_reference":
            self.fuzz_used+=1
            cells={abstract_cartpole(x) for x in states}
            rewards=np.asarray(_trace(row,"rewards"))
            self.offspring.append({"actions":actions,"coverage":cells,"new_coverage":len(cells-self.covered),
                "positive":float(rewards[rewards>0].sum()),"negative":float(abs(rewards[rewards<0].sum())),
                "return":_return(row)})
            if len(self.offspring)>=int(self.settings["population"]):
                maxc=max(1,max(x["new_coverage"] for x in self.offspring))
                maxp=max(1.,max(x["positive"] for x in self.offspring))
                maxn=max(1.,max(x["negative"] for x in self.offspring))
                for x in self.offspring:
                    x["fitness"]=(self.settings["coverage_weight"]*x["new_coverage"]/maxc+
                        self.settings["positive_reward_weight"]*x["positive"]/maxp+
                        self.settings["negative_reward_weight"]*(1-x["negative"]/maxn))
                self.population=self.offspring
                self.fittest.append(max(self.population,key=lambda x:x["fitness"]))
                for x in self.population:
                    self.covered.update(x["coverage"])
                self.offspring=[]
            return
        if role=="performance_reference":
            self.performance_source={"case":row["request"]["performance_case"],"return":_return(row),
                                     "pair_id":row["request"]["pair_id"]}
            return
        source=self.performance_source
        self.native_results.append({"unit":"reference_policy_performance_pair","pair_id":source["pair_id"],
            "prefix_steps":source["case"]["prefix"],"reference_return":source["return"],"policy_return":_return(row),
            "difference_policy_minus_reference":_return(row)-source["return"],"native_alarm":None,
            "claim":"performance comparison; no universal low-return failure oracle"})
        self.performance_source=None


ENGINES={"DLBT":DLBTEngine,"SBF":SBFEngine,"GMBT":GMBTEngine,
         "CureFuzz":CureFuzzEngine,"FS":FSEngine,"MDPMorph":MDPMorphEngine}


def make_engine(name,settings=None,rng=None,**unused_callbacks):
    if name not in ENGINES:
        raise KeyError(name)
    return ENGINES[name](settings,rng)
