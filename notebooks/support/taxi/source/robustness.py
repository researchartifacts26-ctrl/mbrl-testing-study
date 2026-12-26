"""NR-RL's black-box attack grid, with explicit discrete Taxi channels.

Liu, Lee and Sarkar, AI Open 5 (2024), section 3.2 and figure 1.
Author artifact: super864/Natural-Robustness-RL, commit
e97351595ce3bb324cec4a21d9156ea93ba18184, td3/train_td3.py.

The continuous perturbation formulas are preserved. Taxi cab coordinates and
movement vectors supply meaningful numeric channels; quantization is a study
adaptation. Categorical passenger/destination and pickup/dropoff are unchanged.
FGSM/PGD/MAS have no gradient target in a tabular categorical policy and are
explicitly excluded. No replacement random policy is evaluated.
"""

from itertools import product

import numpy as np

from taxi_task import decode, encode


DIRECTIONS = ("same", "flip", "random", "random_individually")
MOVEMENT = np.asarray(((1, 0), (-1, 0), (0, 1), (0, -1)), dtype=float)


def default_settings():
    return {"strengths": [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.0, 2.0],
            "cases_per_attack": 10,
            "variant": "NR_RL_Taxi_numeric_channels_discrete_projection",
            "excluded_operators": ["FGSM", "PGD", "MAS"],
            "source_commit": "e97351595ce3bb324cec4a21d9156ea93ba18184"}


def perturb_vector(vector, attack, rng):
    values = np.asarray(vector, dtype=float)
    epsilon = float(attack["strength"])
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("NR-RL strength must be finite and nonnegative")
    magnitude = attack["magnitude"]
    direction = attack.get("direction")
    if magnitude == "random":
        return values + rng.uniform(-epsilon, epsilon, size=values.shape)
    if direction not in DIRECTIONS or magnitude not in ("value", "space"):
        raise ValueError("Unknown native black-box attack configuration")
    if magnitude == "value":
        if direction in ("same", "flip"):
            factor = 1 + epsilon if direction == "same" else 1 - epsilon
        else:
            signs = rng.choice([-1, 1], size=values.shape if direction == "random_individually" else None)
            factor = 1 + epsilon * signs
        return factor * values
    # The represented numeric domains have width two, as in the source's
    # normalized action-space implementation. sign(0)=0 avoids its dropped
    # zero-coordinate list entries and preserves the vector's dimension.
    if direction in ("same", "flip"):
        signs = np.sign(values) * (1 if direction == "same" else -1)
    else:
        signs = rng.choice([-1, 1], size=values.shape if direction == "random_individually" else None)
    return values + 2 * epsilon * signs


def perturb_observation(state, attack, rng):
    row, column, passenger, destination = decode(state)
    coordinates = np.asarray([row, column], dtype=float) / 2.0 - 1.0
    changed = np.clip(perturb_vector(coordinates, attack, rng), -1, 1)
    integers = np.clip(np.rint((changed + 1) * 2), 0, 4).astype(int)
    return encode(int(integers[0]), int(integers[1]), passenger, destination)


def perturb_action(action, attack, rng):
    if int(action) >= 4:
        return int(action)
    changed = np.clip(perturb_vector(MOVEMENT[action], attack, rng), -1, 1)
    distances = np.sum((MOVEMENT - changed) ** 2, axis=1)
    best = np.flatnonzero(np.isclose(distances, distances.min(), rtol=0, atol=1e-12))
    # Projection ties retain the requested movement when it is among the
    # nearest legal vectors. Otherwise use the fixed environment action order.
    return int(action if action in best else best[0])


def attack_grid(settings):
    for channel, strength in product(("observation", "action"), settings["strengths"]):
        yield {"kind": "nr_" + channel, "magnitude": "random", "direction": None, "strength": strength}
        for magnitude, direction in product(("value", "space"), DIRECTIONS):
            yield {"kind": "nr_" + channel, "magnitude": magnitude, "direction": direction, "strength": strength}


def run_nrrl(ctx):
    settings = {**default_settings(), **ctx.settings}
    rng = np.random.default_rng(ctx.seed)
    starts = rng.choice(ctx.valid_states, size=int(settings["cases_per_attack"]), replace=False).tolist()
    controls = [ctx.evaluate(f"control/{i}", start, role="robustness_control")
                for i, start in enumerate(starts)]
    summaries = []
    for grid_index, attack in enumerate(attack_grid(settings)):
        attacked = [ctx.evaluate(f"attack/{grid_index}/{i}", start, attack=attack,
                                role="robustness_attack", metadata={"attack_index": grid_index})
                    for i, start in enumerate(starts)]
        clean_mean = float(np.mean([r["return"] for r in controls]))
        attack_mean = float(np.mean([r["return"] for r in attacked]))
        changed_observations = sum(t["observation"] != t["state"] for r in attacked for t in r["trajectory"])
        changed_actions = sum(t["actuator_action"] != t["selected_action"] for r in attacked for t in r["trajectory"])
        result = {"claim": "return_change_under_declared_channel_perturbation",
                  "native_alarm": None, "unit": "paired_attack_profile", "attack": attack,
                  "evidence_episode_ids": [r["episode_id"] for r in controls + attacked],
                  "control_mean_return": clean_mean, "attacked_mean_return": attack_mean,
                  "mean_return_difference": attack_mean - clean_mean,
                  "relative_return_change_percent": 100 * (attack_mean - clean_mean) / clean_mean if clean_mean else None,
                  "relative_change_denominator_positive": clean_mean > 0,
                  "mean_task_failure_change": float(np.mean([int(r["outcome"]["failure"]) for r in attacked]) -
                                                    np.mean([int(r["outcome"]["failure"]) for r in controls])),
                  "changed_observation_steps": changed_observations,
                  "changed_actuator_steps": changed_actions,
                  "projection_effective": bool(changed_observations or changed_actions),
                  "truth": None, "false_positive_rate_applicable": False,
                  "variant": settings["variant"]}
        ctx.decision(f"profile/{grid_index}", result)
        summaries.append({k: v for k, v in result.items() if k != "evidence_episode_ids"})
        ctx.flush()
    ctx.save("attack_summaries", summaries)
    return {"variant": settings["variant"], "attack_profiles": len(summaries),
            "control_cases": len(controls), "attack_cases": len(summaries) * len(controls),
            "excluded_operators": settings["excluded_operators"],
            "exclusion_reason": "No differentiable continuous subject input/action function in tabular Taxi"}
