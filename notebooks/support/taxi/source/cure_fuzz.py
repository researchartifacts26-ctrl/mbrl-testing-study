"""CureFuzz for the declared Taxi domain: RND, seed energy and real probes.

Source: He et al., ICSE 2024, Algorithms 1--3 and Equation 2,
DOI 10.1145/3597503.3639149. See docs/cure_fuzz.md for adaptations.
The agent remains frozen. Only the tester's predictor network learns.
"""

from copy import deepcopy
import math
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from search_methods import InputSearch, positive_integer, state_vector


def seed_log_energy(reward, novelty, robustness, alpha, beta, gamma):
    """Equation 2 in log space: exp(-alpha*r) + exp(beta*i) + gamma*r'."""
    values = [reward, novelty, robustness, alpha, beta, gamma]
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("CureFuzz energy received a nonfinite value")
    if novelty < 0 or robustness < 0 or alpha <= 0 or beta <= 0 or gamma < 0:
        raise ValueError("Invalid CureFuzz energy inputs")
    terms = [-alpha * reward, beta * novelty]
    if gamma > 0 and robustness > 0:
        terms.append(math.log(gamma) + math.log(robustness))
    largest = max(terms)
    result = largest + math.log(sum(math.exp(t - largest) for t in terms))
    if not math.isfinite(result):
        raise ValueError("CureFuzz log energy is not finite")
    return result


class RandomNetworkDistillation:
    def __init__(self, seed, hidden_size, output_size, learning_rate, l2_coefficient):
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.l2_coefficient = l2_coefficient
        self.updates = 0
        # Isolate initialization from other methods' PyTorch random streams.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.target = nn.Sequential(nn.Linear(11, hidden_size), nn.ReLU(),
                                        nn.Linear(hidden_size, output_size)).cpu()
            self.predictor = nn.Sequential(nn.Linear(11, hidden_size), nn.ReLU(),
                                           nn.Linear(hidden_size, output_size)).cpu()
            for layer in self.target:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=1.0)
                    nn.init.zeros_(layer.bias)
            self.torch_rng_state = torch.get_rng_state().tolist()
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate,
                                           betas=(0.9, 0.999), eps=1e-8,
                                           foreach=False)

    def prediction_errors(self, states):
        """Read-only squared-L2 errors; used only for initial feature calibration."""
        values = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        with torch.no_grad():
            errors = (self.predictor(values) - self.target(values)).square().sum(dim=1)
        if not torch.isfinite(errors).all():
            raise ValueError("RND calibration error is not finite")
        return errors.cpu().numpy().astype(np.float64)

    def novelty_and_update(self, states):
        """Mean pre-update squared-L2 error; one predictor update per observed state."""
        errors = []
        for state in states:
            value = torch.as_tensor(state, dtype=torch.float32).reshape(1, 11)
            with torch.no_grad():
                target = self.target(value)
            prediction = self.predictor(value)
            squared_error = (prediction - target).square().sum()
            if not torch.isfinite(squared_error):
                raise ValueError("RND prediction error is not finite")
            errors.append(float(squared_error.detach()))
            regularizer = sum(p.square().sum() for p in self.predictor.parameters())
            loss = squared_error / self.output_size + self.l2_coefficient * regularizer
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.updates += 1
        if not errors:
            raise ValueError("Curiosity requires at least one observed state")
        return float(np.mean(errors))

    def state_dict(self):
        def network_values(network):
            return {name: tensor.detach().cpu().tolist()
                    for name, tensor in network.state_dict().items()}
        adam = []
        for name, parameter in self.predictor.named_parameters():
            values = self.optimizer.state.get(parameter)
            adam.append({"parameter": name, "state": None if not values else {
                "step": float(values["step"]),
                "exp_avg": values["exp_avg"].cpu().tolist(),
                "exp_avg_sq": values["exp_avg_sq"].cpu().tolist(),
            }})
        return {"target": network_values(self.target), "predictor": network_values(self.predictor),
                "adam": adam, "updates": self.updates,
                "torch_rng_state": self.torch_rng_state.copy()}

    def load_state(self, state):
        for network, key in [(self.target, "target"), (self.predictor, "predictor")]:
            expected = network.state_dict()
            if set(state[key]) != set(expected):
                raise ValueError("RND checkpoint has different network parameters")
            values = {}
            for name, reference in expected.items():
                value = torch.tensor(state[key][name], dtype=reference.dtype)
                if value.shape != reference.shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid RND parameter in checkpoint")
                values[name] = value
            network.load_state_dict(values, strict=True)
        parameters = list(self.predictor.named_parameters())
        if len(state["adam"]) != len(parameters):
            raise ValueError("Adam checkpoint does not match the predictor")
        self.optimizer.state.clear()
        for (name, parameter), saved in zip(parameters, state["adam"]):
            if saved["parameter"] != name:
                raise ValueError("Adam checkpoint parameter order changed")
            values = saved["state"]
            if values is None:
                continue
            moment = torch.tensor(values["exp_avg"], dtype=parameter.dtype)
            square = torch.tensor(values["exp_avg_sq"], dtype=parameter.dtype)
            if moment.shape != parameter.shape or square.shape != parameter.shape:
                raise ValueError("Adam moment dimensions changed")
            if not torch.isfinite(moment).all() or not torch.isfinite(square).all():
                raise ValueError("Adam checkpoint contains nonfinite moments")
            self.optimizer.state[parameter] = {
                "step": torch.tensor(values["step"], dtype=torch.float32),
                "exp_avg": moment, "exp_avg_sq": square,
            }
        self.updates = int(state["updates"])
        self.torch_rng_state = list(state["torch_rng_state"])
        self.target.requires_grad_(False)
        self.target.eval()


class CureFuzz(InputSearch):
    name = "CureFuzz"

    def __init__(self, seed, config, valid_states):
        super().__init__(seed, config, valid_states)
        self.settings.update({
            "init_budget": positive_integer(config.get("init_budget", 300), "init_budget"),
            "hidden_size": positive_integer(config.get("cure_hidden_size", 64), "hidden_size"),
            "output_size": positive_integer(config.get("cure_output_size", 64), "output_size"),
            "learning_rate": float(config.get("cure_learning_rate", 1e-4)),
            "l2_coefficient": float(config.get("cure_l2_coefficient", 1e-4)),
            "normalized_novelty_threshold": float(config.get("cure_novelty_threshold", 1.0)),
            "alpha": float(config.get("cure_alpha", 0.1)),
            "beta_multiplier": float(config.get("cure_beta_multiplier", 1.0)),
            "gamma": float(config.get("cure_gamma", 1.0)),
            "device": "cpu", "torch_version": str(torch.__version__),
            "torch_threads": 1,
            "calibration": "mean_initial_squared_error_on_valid_state_vectors",
        })
        if self.settings["init_budget"] > self.settings["budget"] or self.settings["init_budget"] % 2:
            raise ValueError("CureFuzz initialization needs an even charged budget within total budget")
        for key in ["learning_rate", "normalized_novelty_threshold", "alpha", "beta_multiplier"]:
            if not math.isfinite(self.settings[key]) or self.settings[key] <= 0:
                raise ValueError(f"CureFuzz {key} must be finite and positive")
        for key in ["l2_coefficient", "gamma"]:
            if not math.isfinite(self.settings[key]) or self.settings[key] < 0:
                raise ValueError(f"CureFuzz {key} must be finite and nonnegative")
        torch.set_num_threads(1)
        self.rnd = RandomNetworkDistillation(seed, self.settings["hidden_size"],
                                             self.settings["output_size"],
                                             self.settings["learning_rate"],
                                             self.settings["l2_coefficient"])
        started, cpu_started = perf_counter(), process_time()
        errors = self.rnd.prediction_errors([state_vector(s) for s in self.valid_states])
        reference_error = float(errors.mean())
        if not math.isfinite(reference_error) or reference_error <= 0:
            raise ValueError("Initial RND calibration must have a finite positive scale")
        self.calibration = {
            "state_vectors": len(self.valid_states), "policy_executions": 0,
            "predictor_updates": 0, "mean_initial_error": reference_error,
            "minimum_initial_error": float(errors.min()),
            "maximum_initial_error": float(errors.max()),
            "raw_novelty_threshold": reference_error * self.settings["normalized_novelty_threshold"],
            "effective_beta": self.settings["beta_multiplier"] / reference_error,
            "work_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_started,
        }
        self.corpus = {}
        self.probe_parent = None
        self.reported_crashes = []

    def _choose_case(self):
        if self.probe_parent is not None:
            parent = self.probe_parent
            return {
                "start_state": self._mutate(parent["start_state"]),
                "role": "robustness_probe",
                "metadata": {"reference_state": parent["start_state"],
                             "reference_episode_id": parent["episode_id"]},
            }
        if self.completed < self.settings["init_budget"]:
            return {"start_state": int(self.rng.choice(self.valid_states)),
                    "role": "corpus_initialization", "metadata": {}}
        if not self.corpus:
            raise RuntimeError("CureFuzz completed initialization without a seed corpus")
        keys = sorted(self.corpus)
        energies = np.array([self.corpus[k]["log_energy"] for k in keys])
        probabilities = np.exp(energies - energies.max())
        probabilities /= probabilities.sum()
        selected = int(self.rng.choice(len(keys), p=probabilities))
        parent = self.corpus[keys[selected]]
        return {
            "start_state": self._mutate(parent["start_state"]),
            "role": "corpus_mutation",
            "metadata": {"parent_state": parent["start_state"], "parent_return": parent["return"],
                         "parent_episode_id": parent["episode_id"],
                         "parent_selection_probability": float(probabilities[selected])},
        }

    def observe(self, record):
        self._check_record(record)
        role = self.pending["role"]
        metadata = self.pending["metadata"]
        self.completed += 1
        if role == "robustness_probe":
            parent = self.probe_parent
            distance = float(np.linalg.norm(state_vector(record["end_state"])
                                           - state_vector(parent["end_state"])))
            entry = deepcopy(parent)
            entry["robustness"] = distance
            entry["log_energy"] = seed_log_energy(
                entry["return"], entry["novelty"], distance,
                self.settings["alpha"], self.calibration["effective_beta"], self.settings["gamma"])
            self.corpus[str(parent["start_state"])] = entry
            record["method_feedback"] = {
                "reference_episode_id": parent["episode_id"], "terminal_distance": distance,
                "retained_state": parent["start_state"], "log_energy": entry["log_energy"],
                "corpus_size": len(self.corpus), "predictor_updates": 0,
            }
            self.probe_parent = None
        else:
            if len(record["trajectory"]) != record["steps"]:
                raise ValueError("CureFuzz received an incomplete trajectory")
            ids = [record["start_state"]] + [t["next_state"] for t in record["trajectory"]]
            novelty = self.rnd.novelty_and_update([state_vector(s) for s in ids])
            normalized_novelty = novelty / self.calibration["mean_initial_error"]
            novel = novelty > self.calibration["raw_novelty_threshold"]
            lower_return = (role == "corpus_mutation"
                            and record["return"] < metadata["parent_return"])
            native_report = role == "corpus_mutation" and bool(record["failure"])
            if native_report:
                self.reported_crashes.append({
                    "episode_id": record["episode_id"], "start_state": int(record["start_state"]),
                    "scenario_id": record["scenario_id"], "oracle_version": record["oracle_version"],
                })
            eligible = (role == "corpus_initialization"
                        or (not record["failure"] and (lower_return or novel)))
            can_probe = self.completed < self.settings["budget"]
            if eligible and can_probe:
                self.probe_parent = {
                    "start_state": int(record["start_state"]), "end_state": int(record["end_state"]),
                    "episode_id": record["episode_id"], "return": float(record["return"]),
                    "novelty": novelty, "normalized_novelty": normalized_novelty,
                }
            record["method_feedback"] = {
                "novelty": novelty, "normalized_novelty": normalized_novelty,
                "raw_novelty_threshold": self.calibration["raw_novelty_threshold"],
                "normalized_novelty_threshold": self.settings["normalized_novelty_threshold"],
                "effective_beta": self.calibration["effective_beta"],
                "above_novelty_threshold": bool(novel),
                "lower_return": bool(lower_return), "eligible_for_corpus": bool(eligible),
                "robustness_pending": bool(eligible and can_probe),
                "unretained_at_budget": bool(eligible and not can_probe),
                "corpus_size": len(self.corpus), "predictor_updates": len(ids),
                "native_crash_reported": bool(native_report),
            }
        self.pending = None

    def state_dict(self):
        state = super().state_dict()
        state.update({"corpus": deepcopy(self.corpus), "probe_parent": deepcopy(self.probe_parent),
                      "rnd": self.rnd.state_dict(), "calibration": deepcopy(self.calibration),
                      "reported_crashes": deepcopy(self.reported_crashes)})
        return state

    def load_state(self, state):
        super().load_state(state)
        self.corpus = deepcopy(state["corpus"])
        self.probe_parent = deepcopy(state["probe_parent"])
        self.reported_crashes = deepcopy(state["reported_crashes"])
        self.rnd.load_state(state["rnd"])
        calibration = deepcopy(state["calibration"])
        if (calibration["state_vectors"] != len(self.valid_states)
                or calibration["policy_executions"] != 0 or calibration["predictor_updates"] != 0
                or not math.isfinite(calibration["mean_initial_error"])
                or calibration["mean_initial_error"] <= 0):
            raise ValueError("Invalid RND calibration checkpoint")
        self.calibration = calibration
