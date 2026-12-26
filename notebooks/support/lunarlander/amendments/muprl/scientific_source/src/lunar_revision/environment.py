"""Legitimate episode-boundary reset, intervention and physical terminal evidence.

The eight observed coordinates cannot restore Box2D bodies, contacts, joints,
solver caches or RNG. Recovery always replays a complete episode from its
declared seed and reset recipe. No observation-vector state setter exists.
"""
from __future__ import annotations

import importlib.metadata
import ast
import inspect
import math
import textwrap
from functools import lru_cache
from pathlib import Path
import numpy as np

from .provenance import ProvenanceError, canonical_id, sha256_file


ACTION_MEANINGS = ["noop", "left_orientation_engine", "main_engine", "right_orientation_engine"]
OBSERVATION_FIELDS = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg_contact", "right_leg_contact"]
FORCE_BOUNDS = (-1000.0, 1000.0)


@lru_cache(maxsize=16)
def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=8)
def wrapper_reward_scale(game_type):
    """Recognize only an explicit reward or reward/constant wrapper expression."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(game_type.step)))
    returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, (ast.Tuple, ast.List)):
        return None
    expression = returns[0].value.elts[1]
    if isinstance(expression, ast.Name) and expression.id == "reward":
        return 1.0
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Div) and isinstance(expression.left, ast.Name) and expression.left.id == "reward" and isinstance(expression.right, ast.Constant):
        return 1.0 / float(expression.right.value)
    return None


def validate_case(case):
    if not isinstance(case, dict) or "seed" not in case:
        raise ValueError("A test case requires an explicit episode-boundary seed.")
    seed = case["seed"]
    if not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**32:
        raise ValueError("Case seed must be an integer in [0,2**32).")
    params = case.get("parameters", {})
    if not isinstance(params, dict):
        raise ValueError("parameters must be a dictionary.")
    allowed = {"initial_force_x", "initial_force_y", "gravity", "side_engine_power"}
    if set(params) - allowed:
        raise ValueError(f"Unsupported reset/environment parameters: {set(params)-allowed}")
    for name in ("initial_force_x", "initial_force_y"):
        if name in params and not FORCE_BOUNDS[0] <= float(params[name]) <= FORCE_BOUNDS[1]:
            raise ValueError(f"{name} lies outside original initial-force support {FORCE_BOUNDS}.")
    for name, bounds in (("gravity", (-15.0, -5.0)), ("side_engine_power", (0.3, 0.9))):
        if name in params and not bounds[0] <= float(params[name]) <= bounds[1]:
            raise ValueError(f"{name} exceeds the declared changed-environment domain {bounds}.")
    intervention = case.get("intervention", {})
    supported = {"action_prefix", "sensor_bias", "sensor_noise_std", "sensor_script",
                 "sensor_absolute_script", "action_noise_probability", "nr_attack", "native_window_steps",
                 "behavior_epsilon", "dlbt_setup_policy", "dlbt_suffix_steps"}
    if set(intervention) - supported:
        raise ValueError(f"Unsupported intervention fields {set(intervention)-supported}")
    prefix = intervention.get("action_prefix", [])
    if not isinstance(prefix, (list, tuple)) or any(not isinstance(a, (int, np.integer)) or a not in range(4) for a in prefix):
        raise ValueError("action_prefix must contain discrete actions in {0,1,2,3}.")
    for key in ("sensor_noise_std", "action_noise_probability", "behavior_epsilon"):
        value = float(intervention.get(key, 0.0))
        if not math.isfinite(value) or value < 0 or (key in {"action_noise_probability", "behavior_epsilon"} and value > 1):
            raise ValueError(f"Invalid {key}.")
    for key in ("sensor_script", "sensor_absolute_script"):
        script = intervention.get(key, {})
        if not isinstance(script, (dict, list, tuple)):
            raise ValueError(f"{key} must map decision steps to eight sensor values.")
    if "native_window_steps" in intervention:
        n = intervention["native_window_steps"]
        if not isinstance(n, int) or n < 1:
            raise ValueError("native_window_steps must be a positive declared property window.")
    if any(not np.isfinite(float(v)) for v in params.values()):
        raise ValueError("Nonfinite reset/environment parameter.")
    return {"seed": int(seed), "parameters": dict(params), "intervention": dict(intervention)}


class ResetForceRNG:
    """Intercept the two source-verified initial-force draws while consuming RNG.

    A force recipe is a valid construction in the source's [-1000,1000] domain,
    not a replacement for restoring a physics snapshot. Other random draws are
    delegated unchanged. A missing or extra matching draw fails the reset.
    """
    def __init__(self, rng, overrides, initial_random):
        self.rng, self.overrides = rng, dict(overrides)
        self.initial_random = float(initial_random)
        self.matched = []

    def __getattr__(self, key):
        return getattr(self.rng, key)

    def uniform(self, low=0.0, high=1.0, size=None):
        original = self.rng.uniform(low, high, size)
        if size is None and float(low) == -self.initial_random and float(high) == self.initial_random:
            axis = "initial_force_x" if len(self.matched) == 0 else "initial_force_y"
            value = float(self.overrides.get(axis, original))
            self.matched.append({"axis": axis, "source_draw": float(original), "applied": value,
                                 "overridden": axis in self.overrides})
            return value
        return original


def rng_snapshot(rng):
    if isinstance(rng, ResetForceRNG):
        rng = rng.rng
    if hasattr(rng, "bit_generator"):
        return {"kind": type(rng.bit_generator).__name__, "state": rng.bit_generator.state}
    if hasattr(rng, "get_state"):
        state = rng.get_state()
        return {"kind": state[0], "state": state[1].tolist(), "position": int(state[2]),
                "has_gauss": int(state[3]), "cached_gaussian": float(state[4])}
    return {"kind": "unknown", "state": None}


def physical_snapshot(raw):
    def body(b):
        if b is None:
            return None
        return {"position": [float(v) for v in b.position],
                "velocity": [float(v) for v in b.linearVelocity],
                "angle": float(b.angle), "angular_velocity": float(b.angularVelocity),
                "awake": bool(b.awake), "ground_contact": bool(getattr(b, "ground_contact", False))}
    lander = getattr(raw, "lander", None)
    world = getattr(raw, "world", None)
    snapshot = {"lander": body(lander), "legs": [body(b) for b in getattr(raw, "legs", [])],
                "game_over": bool(raw.game_over) if hasattr(raw, "game_over") else None,
                "helipad": [float(getattr(raw, k)) for k in ("helipad_x1", "helipad_x2", "helipad_y")]
                           if all(hasattr(raw, k) for k in ("helipad_x1", "helipad_x2", "helipad_y")) else None,
                "gravity": [float(v) for v in world.gravity] if world else None,
                "previous_shaping": float(raw.prev_shaping) if getattr(raw, "prev_shaping", None) is not None else None}
    # This is audit evidence, explicitly not a complete Box2D serialization.
    snapshot["restorable_full_physics_state"] = False
    return snapshot


class GameEpisode:
    def __init__(self, game_module, case, expected_environment=None):
        self.case = validate_case(case)
        self.module = game_module
        self.game = game_module.Game(self.case["seed"])
        self.outer_env = self.game.env
        self.raw = getattr(self.outer_env, "unwrapped", self.outer_env)
        self.previous_global_side_power = None
        params = self.case["parameters"]
        if "gravity" in params:
            if not hasattr(self.raw, "world"):
                raise ProvenanceError("Changed gravity requires the recovered Box2D world.")
            self.raw.world.gravity = (0.0, float(params["gravity"]))
        if "side_engine_power" in params:
            # Each worker owns its imported source namespace and mutable environment.
            # The subject prohibits simultaneous episodes in a worker.
            if not hasattr(game_module, "SIDE_ENGINE_POWER"):
                raise ProvenanceError("Recovered source has no explicit side-engine power constant.")
            self.previous_global_side_power = game_module.SIDE_ENGINE_POWER
            game_module.SIDE_ENGINE_POWER = float(params["side_engine_power"])
        action_n = getattr(self.raw.action_space, "n", None)
        if action_n != 4:
            raise ProvenanceError(f"Expected discrete four-action LunarLander; observed {action_n}")
        self.last_raw_reward = None
        self.last_terminated = False
        self.last_truncated = False
        self.last_info = {}
        original_step = self.outer_env.step
        def recording_step(action):
            out = original_step(action)
            if len(out) == 5:
                _, reward, terminated, truncated, info = out
            elif len(out) == 4:
                _, reward, done, info = out
                truncated = bool(info.get("TimeLimit.truncated", False))
                terminated = bool(done) and not truncated
            else:
                raise ProvenanceError("Raw environment.step must expose a four- or five-value result.")
            self.last_raw_reward = float(reward)
            self.last_terminated, self.last_truncated = bool(terminated), bool(truncated)
            self.last_info = dict(info)
            return out
        self.outer_env.step = recording_step
        self.reset_evidence = {}
        self.environment_manifest = {
            "game_class": type(self.game).__name__, "raw_class": type(self.raw).__name__,
            "game_source_sha256": getattr(game_module, "_revision_source_sha256", None) or sha256_file(Path(game_module.__file__)),
            "gym_version": _version("gym"), "box2d_version": _version("box2d-py") or _version("Box2D"),
            "numpy_version": np.__version__, "spec_id": getattr(getattr(self.outer_env, "spec", None), "id", None),
            "action_mapping": ACTION_MEANINGS, "observation_fields": OBSERVATION_FIELDS,
            "wind_enabled": getattr(self.raw, "enable_wind", False),
            "wind_power": getattr(self.raw, "wind_power", None),
            "turbulence_power": getattr(self.raw, "turbulence_power", None),
            "reward_scale": wrapper_reward_scale(type(self.game)),
            "raw_observation_shape": list(self.raw.observation_space.shape),
            "outer_wrappers": self._wrappers(self.outer_env),
            "source_environment": "recovered_Game_wrapper", "horizon_owner": "experiment_harness"}
        for key, expected in (expected_environment or {}).items():
            if key not in self.environment_manifest:
                self.close()
                raise ProvenanceError(f"No environment identity validator for declared field {key!r}.")
            if expected != self.environment_manifest[key]:
                self.close()
                raise ProvenanceError(f"Environment identity differs for {key}: expected {expected}, "
                                      f"observed {self.environment_manifest[key]}")

    @staticmethod
    def _wrappers(env):
        names, seen = [], set()
        while id(env) not in seen:
            seen.add(id(env)); names.append(type(env).__name__)
            if not hasattr(env, "env"):
                break
            env = env.env
        return names

    def reset(self):
        # Game constructor seeds its own environment. Re-seed explicitly so any
        # constructor reset never consumes the declared episode start stream.
        if hasattr(self.raw, "seed"):
            self.raw.seed(self.case["seed"])
        force = {k: v for k, v in self.case["parameters"].items() if k.startswith("initial_force_")}
        rng = self.raw.np_random
        initial_random = getattr(self.module, "INITIAL_RANDOM", None)
        if force and initial_random is None:
            raise ProvenanceError("Initial-force interception requires a verified INITIAL_RANDOM source constant.")
        proxy = ResetForceRNG(rng, force, initial_random) if initial_random is not None else None
        if proxy is not None:
            self.raw.np_random = proxy
        before = rng_snapshot(rng)
        try:
            observation = self.game.reset()
        finally:
            self.raw.np_random = rng
        if proxy is not None and len(proxy.matched) != 2:
            raise ProvenanceError("Recovered reset no longer makes exactly two initial-force draws; "
                                  "the declared reset operator must be re-audited.")
        observation = np.asarray(observation, dtype=np.float32)
        if observation.size != 8 or not np.isfinite(observation).all():
            raise ProvenanceError("Reset observation is not a finite eight-value LunarLander observation.")
        self.reset_evidence = {"case": self.case, "rng_before": before, "rng_after": rng_snapshot(rng),
                               "initial_force": proxy.matched if proxy else None,
                               "physical": physical_snapshot(self.raw),
                               "observation": observation.tolist(),
                               "episode_boundary_only": True,
                               "reset_id": canonical_id(self.case)}
        return observation

    def step(self, action):
        if not isinstance(action, (int, np.integer)) or int(action) not in range(4):
            raise ValueError(f"Invalid discrete action {action!r}")
        out = self.game.step(int(action))
        if not isinstance(out, tuple) or len(out) < 3:
            raise ProvenanceError("Recovered Game.step must return observation, reward, done.")
        observation, reward, done = out[:3]
        observation = np.asarray(observation, dtype=np.float32)
        if observation.size != 8 or not np.isfinite(observation).all() or not math.isfinite(float(reward)):
            raise FloatingPointError("Nonfinite environment observation/reward.")
        return observation, float(reward), bool(done), {
            "terminated": self.last_terminated, "truncated": self.last_truncated,
            "raw_reward": self.last_raw_reward, "physical": physical_snapshot(self.raw),
            "raw_info": self.last_info}

    def close(self):
        try:
            self.game.close()
        finally:
            if self.previous_global_side_power is not None:
                self.module.SIDE_ENGINE_POWER = self.previous_global_side_power


def terminal_outcome(episode_return, raw_return, steps, terminated, truncated,
                     final_observation, physical, primary_oracle="historical_return50", threshold=50.0,
                     process_error=None, property_window=False):
    """Multi-label outcomes; ordinary truncation is not itself an agent failure."""
    if process_error is not None:
        return {"failure": None, "oracle_eligible": False, "reason": "process_error",
                "labels": ["process_error"], "process_error": process_error,
                "historical_return50_failure": None, "physical_terminal_failure": None}
    obs = np.asarray(final_observation).reshape(-1)
    body, legs = physical.get("lander"), physical.get("legs", [])
    crash = physical.get("game_over")
    outside = bool(abs(float(obs[0])) >= 1.0)
    rested = bool(body and not body["awake"] and terminated)
    pad = physical.get("helipad")
    on_pad = bool(body and pad and pad[0] <= body["position"][0] <= pad[1])
    both_legs = len(legs) == 2 and all(x and x.get("ground_contact") for x in legs)
    landed = bool(rested and not crash and not outside and on_pad and both_legs)
    low_return = float(episode_return) < float(threshold)
    physical_failure = bool(crash or outside) if crash is not None else None
    labels = []
    for label, active in [("crash", crash), ("out_of_bounds", outside),
                          ("landing_success", landed), ("rested_off_pad", rested and not on_pad),
                          ("rest_without_confirmed_landing", rested and not landed),
                          ("timeout", truncated), ("performance_below_threshold", low_return),
                          ("native_property_window", property_window)]:
        if active:
            labels.append(label)
    if primary_oracle == "historical_return50":
        failure = low_return
    elif primary_oracle == "physical_terminal":
        failure = physical_failure
    else:
        raise ValueError(f"Unknown primary oracle {primary_oracle}")
    eligible = not property_window and failure is not None
    return {"failure": bool(failure) if eligible else None, "oracle_eligible": eligible,
            "reason": "native_property_window_not_full_episode" if property_window else
                      ("missing_physical_evidence" if failure is None else None),
            "labels": labels, "historical_return50_failure": low_return if not property_window else None,
            "physical_terminal_failure": physical_failure if not property_window else None,
            "landing_success": landed, "crash": crash, "out_of_bounds": outside,
            "rested": rested, "on_pad": on_pad, "both_legs_contact": bool(both_legs),
            "timeout": bool(truncated), "terminated": bool(terminated), "truncated": bool(truncated),
            "threshold": float(threshold), "reward_units": "recovered_Game_wrapped_reward",
            "return": float(episode_return), "raw_return": float(raw_return),
            "steps": int(steps), "process_error": None}
