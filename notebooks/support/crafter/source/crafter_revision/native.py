"""Native statistical, specification, learning and mutation frameworks.

These entrypoints keep their native output units. A hypothesis rejection, a
learning-program verdict and a killed mutant are never rewritten as episode
failures. Long learning jobs are content identified and independently enabled.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product, combinations
from contextlib import nullcontext
from pathlib import Path
import json
import math
import numpy as np

from .native_assets import (DEFAULT_NATIVE_LEARNING, NativeAssetManager,
    PendingNativeArtifact, atomic_json, base_job, digest, learning_plan as _raw_learning_plan,
    native_learning_settings, seed_for)
from .native_stats import (SequentialPermutation, compliance_series, fuzzy_membership,
    fuzzy_trend, linear_cusum, fit_linear_fqi, exact_paired_mean, paired_binary_evidence,
    source_gaussian_glm, relative_distance, exponential_values, interpolate_neighbors)


FRAMEWORKS = ("AdaStop", "F-Oracle", "CUSUM-RL", "AlphaTest", "RLMutation", "FS", "μPRL")


def learning_plan(config, subject_identity):
    effective = deepcopy(config)
    effective.setdefault("frameworks", {})
    for name, values in default_settings().items():
        effective["frameworks"][name] = {**values, **effective["frameworks"].get(name, {})}
    return _raw_learning_plan(effective, subject_identity)


def _scope(ctx, name):
    return ctx.cost.scope(name) if hasattr(ctx, "cost") else nullcontext()


def default_settings(name=None):
    """Prospective study settings, explicitly smaller search profiles where declared."""
    settings = {
        "AdaStop": {"scores_per_arm_per_look": 10, "permutations": 10000, "alpha": 0.05,
                    "score_budget": 500, "score": "undiscounted_episode_return",
                    "population": "independent_episode_resets_conditional_on_fixed_checkpoints"},
        "F-Oracle": {"intended_policies": 10, "reference_states": 16,
                     "state_membership_threshold": .1, "oracle_threshold": .7,
                     "window": 5, "convergence_tolerance": .01,
                     "reward_min": -1., "reward_max": 0., "evaluation_starts": 10},
        "CUSUM-RL": {"split_fractions": [.25, .5, .75], "bootstrap_samples": 2000,
                     "alpha": .05, "gamma": .99, "fqi_tolerance": 1e-7,
                     "fqi_max_iterations": 500, "basis_components": 4,
                     "transition_stride": 1, "require_unique_optimum": True,
                     "markov_state_verified": False},
        "AlphaTest": {"parameter_names": ["control_reliability", "reward_scale"],
                      "initial": [1., 1.], "lower": [.5, 1.], "upper": [1., 2.],
                      "adaptation_restarts": 3, "evaluation_starts": 10,
                      "multiplier_evaluation_starts": 10, "adaptation_success_threshold": .8,
                      "regression_success_threshold": .8, "frontier_epsilon": .05,
                      "max_search_points": 12, "max_binary_iterations": 16,
                      "grid_size": 30, "use_dominance": False,
                      "environment_wrapper_profile": "executed_action_dropout_and_reward_scaling"},
        "RLMutation": {
            "operators": [
                {"operator": "RN", "probability": .5, "std": 1.0},
                {"operator": "M", "probability": .5},
                {"operator": "Ra", "probability": .5},
                {"operator": "R", "probability": .5},
                {"operator": "MTS", "probability": 1.},
                {"operator": "MSU", "probability": 1.}],
            "evaluation_starts": 10, "boundary_evaluation_starts": 10,
            "boundary_precision": .05, "boundary_refinement_depth": 1,
            "boundary_initial": [1., 1.], "boundary_lower": [.5, .5],
            "boundary_upper": [1., 2.], "alpha": .05,
            "effect_threshold": .5, "source_power_threshold": .8,
            "higher_order": False, "maximum_higher_order_pairs": 3,
            "primary_killing_rule": "source_Gaussian_GLM_effect_power_with_paired_sensitivity"},
        "μPRL": {
            "operators": [{"operator": "SDF", "value": .99},
                          {"operator": "SDF", "value": .95},
                          {"operator": "NEI", "fraction": .5},
                          {"operator": "SEC", "value": 0.0},
                          {"operator": "SNU", "value": 10},
                          {"operator": "SPV", "value": .1}],
            "training_replay_cases": 30, "candidate_configurations": 100,
            "test_suite_size": 20, "alpha": .05, "kill_rate_threshold": .5,
            "triviality_threshold": .9, "predictor_epochs": 100,
            "predictor_hidden": 32, "predictor_learning_rate": .0003,
            "primary_pair_rule": "source_fisher", "paired_sensitivity_rule": "exact_mcnemar"},
        "FS": {"property_episodes": 40, "observation_low": 0., "observation_high": 255.,
               "check_achievement_monotonicity": True,
               "include_Dreamer_numerical_extension": True},
    }
    if name is None:
        return settings
    if name not in settings:
        raise ValueError(f"Unknown native framework {name}")
    return deepcopy(settings[name])


def _settings(ctx):
    return {**default_settings(ctx.framework), **ctx.config.get("frameworks", {}).get(ctx.framework, {})}


def _identity(ctx):
    identity = deepcopy(getattr(ctx, "baseline_subject_identity", None) or
                        getattr(ctx.subject, "base_identity", None) or
                        getattr(ctx.subject, "identity", {}))
    identity.setdefault("model_id", ctx.model_id)
    return identity


def _seed(ctx, *parts, shared=False):
    return seed_for(ctx.config.get("master_seed", 20261111), "native", *parts,
                    0 if shared else int(ctx.rep))


def _horizon(ctx):
    return int(ctx.config.get("episode", {}).get("max_steps", 540))


def _case(ctx, *parts, environment=None, shared=False):
    return {"world_seed": _seed(ctx, "world", *parts, shared=shared),
            "agent_seed": _seed(ctx, "agent", *parts, shared=shared),
            "max_steps": _horizon(ctx), "action_prefix": [],
            "environment": deepcopy(environment or {})}


def _decision(ctx, key, **value):
    record = {"decision_id": digest([ctx.run_id, key]), "framework": ctx.framework,
              "native_alarm": None, "truth": None, "truth_reason": "independent_claim_level_truth_unavailable",
              "task_failure_claim": False, "evidence_episode_ids": [], **value}
    record.setdefault("unit_id", record["decision_id"])
    record.setdefault("alarm", record.get("native_alarm"))
    if record.get("unit") in {
            "learning_program_assay", "continual_adaptation_frontier",
            "independent_training_population", "mutant_configuration_population",
            "mutant_composition_population", "generator_mutation_population"}:
        # A population verdict is a separate unit from its execution anchor and
        # its members' training IDs. Removing tester_rep prevents a relocated
        # review/anchor from pretending the same population is a fresh sample.
        population_identity = deepcopy(getattr(ctx, "job", {}).get("identity", {}))
        population_identity.pop("tester_rep", None)
        population_identity.pop("tester_rep_is_execution_anchor_only", None)
        if not population_identity:
            population_identity = {"model_id": ctx.model_id, "framework": ctx.framework,
                "condition": ctx.condition, "settings": _settings(ctx),
                "training_blocks": native_learning_settings(ctx.config)["training_blocks"],
                "base_learning_identity": base_job(ctx.config, _identity(ctx))["scientific_identity"]}
        record.setdefault("population_verdict_id", digest({"schema_version": "native_population_verdict_v1",
            "population_identity": population_identity, "claim": record.get("claim"),
            "unit": record["unit"], "native_decision_key": key}))
        record.setdefault("tester_rep_is_execution_anchor_only", True)
    if record.get("truth") is not None:
        record.setdefault("independent_truth", {"claim": record.get("claim"),
            "unit_id": record["unit_id"], "positive": bool(record["truth"]),
            "reason": record.get("truth_reason"), "independent_of_observed_alarm": True})
    ctx.emit_decision(record)
    return record


def _rows(dataset):
    if isinstance(dataset, list):
        return dataset
    if isinstance(dataset, dict):
        for key in ("rows", "episodes", "records"):
            if key in dataset:
                return dataset[key]
    raise ValueError("Dataset manifest must contain actual episode rows")


def _dataset_id(dataset):
    if isinstance(dataset, dict):
        return dataset.get("dataset_split_id", dataset.get("dataset_id", dataset.get("artifact_id")))
    return None


def _valid_score(record):
    return bool(record.get("oracle_eligible") and record.get("process_error") is None
                and record.get("return") is not None and np.isfinite(record["return"]))


def image_features(observations, grid=4):
    """Fixed raw-image coordinates, independent of learned/faulted encoders."""
    values = np.asarray(observations)
    if values.ndim == 3:
        values = values[None]
    if values.ndim != 4 or values.shape[-1] != 3:
        raise ValueError("Image feature definition requires RGB image observations")
    result = []
    for row in np.array_split(np.arange(values.shape[1]), grid):
        for col in np.array_split(np.arange(values.shape[2]), grid):
            result.append(values[:, row][:, :, col].mean(axis=(1, 2)) / 255.)
    return np.concatenate(result, axis=1)


def _trace_observations(trace):
    for key in ("observations", "observed_observations", "images", "image"):
        if key in trace:
            array = np.asarray(trace[key])
            if array.ndim == 4 and array.shape[-1] == 3:
                return array
    raise ValueError("Actual RGB observation traces are missing")


def run_adastop(ctx, state=None):
    settings = _settings(ctx)
    state = deepcopy(state or {})
    block_size = int(settings["scores_per_arm_per_look"])
    looks = int(settings["score_budget"]) // (2 * block_size)
    if looks < 1:
        raise ValueError("AdaStop's cap must permit a complete two-arm score block")
    test = SequentialPermutation(block_size, looks, int(settings["permutations"]),
                                 float(settings["alpha"]), _seed(ctx, "AdaStop", "permutations"))
    if state.get("test"):
        test.load_state(state["test"])
    scores = state.setdefault("scores", [[], []])
    evidence = state.setdefault("evidence", [])
    for look in range(test.look, looks):
        if not test.active:
            break
        block = [[], []]
        # Independent reset and agent streams by arm. Matched common random
        # numbers would violate this independent-sample permutation design.
        for arm in range(2):
            for index in range(block_size):
                key = f"adastop/look_{look:03d}/arm_{arm}/score_{index:03d}"
                case = _case(ctx, "AdaStop", look, arm, index)
                result = ctx.evaluate(case, key=key, role="native_score",
                    subject="clean" if arm == 0 else None,
                    metadata={"score_unit": "independent_episode_return", "arm": arm,
                              "native_claim": "fixed_checkpoint_score_distribution_difference"})
                if not _valid_score(result):
                    _decision(ctx, "adastop/incomplete", claim="fixed_checkpoint_score_distribution_difference",
                              unit="sequential_comparison", status="inconclusive",
                              reason="A required score execution was not eligible; the missing score was not replaced by zero",
                              evidence_episode_ids=evidence + [result["episode_id"]])
                    ctx.set_status("inconclusive", "invalid_score_unit")
                    return state
                block[arm].append(float(result["return"]))
                evidence.append(result["episode_id"])
        interim = test.add_block(block)
        for arm in range(2):
            scores[arm].extend(block[arm])
        state.update(test=test.state_dict(), last_interim=interim)
        ctx.checkpoint(state)
        if interim["finished"]:
            break
    alarm = test.decisions[0] in {"left_higher", "left_lower"}
    condition = ctx.condition if isinstance(ctx.condition, str) else ctx.condition.get("id")
    same_law = condition in {"clean", "sham"}
    _decision(ctx, "adastop/final", claim="fixed_checkpoint_score_distribution_difference",
        unit="sequential_comparison", native_alarm=bool(alarm), verdict=test.decisions[0],
        alpha=settings["alpha"], maximum_looks=looks, completed_looks=test.look,
        samples_per_arm=list(map(len, scores)), evidence_episode_ids=evidence,
        truth=False if same_law else None,
        truth_reason="Identical controller and score-generating law under clean/sham control" if same_law
            else "A component recipe alone does not establish unequal score distributions",
        population=settings["population"], inference_over_independent_training_runs=False,
        nonrejection_is_equivalence=False, identity_permutation_included=True,
        status="completed")
    ctx.set_status("completed")
    return state


def _fuzzy_policy(ctx, trial, settings):
    reference = ctx.reference_dataset("foracle_reference", condition_specific=False)
    features = []
    for row in _rows(reference):
        observations = _trace_observations(ctx.load_trace(row))
        # A bounded, predeclared subsample is only reference-state selection;
        # all learning compliance traces retain every actual decision.
        features.extend(image_features(observations[::max(1, len(observations) // 16)]))
    features = np.unique(np.asarray(features, float), axis=0)
    count = int(settings["reference_states"])
    if len(features) < count:
        raise PendingNativeArtifact("F-Oracle reference data have too few unique actual states.",
                                    requirement={"required_unique_states": count, "available": len(features)})
    rng = np.random.default_rng(_seed(ctx, "F-Oracle", "policy", trial, shared=True))
    selected = features[rng.choice(len(features), count, replace=False)]
    scale = np.maximum(np.std(features, axis=0), 1. / 255.)
    pair_dist = np.linalg.norm((selected[:, None] - selected[None, :]) / scale, axis=2)
    pair_dist[np.diag_indices(count)] = np.inf
    policy = {"kind": "fuzzy_reference_v1", "reference_states": selected.tolist(),
              "intended_actions": rng.integers(0, 17, count).tolist(),
              "feature_scale": scale.tolist(),
              "minimum_reference_separation": float(pair_dist.min()),
              "feature_definition": {"kind": "image_block_mean", "grid": 4,
                                     "channels": 3, "normalization": 255.},
              "reward_min": float(settings["reward_min"]),
              "reward_max": float(settings["reward_max"]),
              "state_threshold": float(settings["state_membership_threshold"]),
              "reference_dataset_id": _dataset_id(reference) or digest(features.tolist())}
    policy["policy_id"] = digest(policy)
    return policy


def _learning_epochs(receipt):
    if receipt.get("learning_epochs"):
        if not receipt.get("development_fixture"):
            raise ValueError("Production learning trajectories require checksummed native trace artifacts")
        return receipt["learning_epochs"]
    path = receipt.get("learning_trace_manifest")
    if not path:
        raise PendingNativeArtifact("Reward-policy training has no complete ordered state/action learning trace manifest.")
    path = Path(path)
    if not path.is_absolute():
        path = Path(receipt["artifact_directory"]) / path
    if not path.is_file():
        raise PendingNativeArtifact("The native learning-trace manifest is unavailable",
                                    receipt.get("training_instance_id"), {"path": str(path)})
    from .util import file_hash
    fixture = bool(receipt.get("development_fixture"))
    expected_manifest_hash = receipt.get("learning_trace_manifest_sha256")
    if not expected_manifest_hash and not fixture:
        raise ValueError("Production learning-trace receipt lacks its manifest checksum")
    if expected_manifest_hash and file_hash(path) != expected_manifest_hash:
        raise ValueError("Native learning-trace manifest checksum mismatch")
    manifest = json.loads(path.read_text())
    if manifest.get("training_instance_id") != receipt.get("training_instance_id") and not fixture:
        raise ValueError("Learning-trace manifest belongs to a different training instance")
    expected_policy = receipt.get("scientific_identity", {}).get("reward_policy")
    if expected_policy is not None and manifest.get("reward_policy") != expected_policy:
        raise ValueError("Learning-trace reward-policy provenance is incompatible with the assay")
    epochs = []
    for entry in manifest.get("epochs", []):
        file = Path(entry["path"])
        if not file.is_absolute():
            file = path.parent / file
        if not file.is_file():
            raise PendingNativeArtifact("A recorded native learning epoch is unavailable",
                                        receipt.get("training_instance_id"), {"path": str(file)})
        if not entry.get("complete", False) and not fixture:
            raise ValueError("An incomplete learning episode cannot be an F-Oracle epoch")
        if not entry.get("sha256") and not fixture:
            raise ValueError("Production learning epoch lacks a trace checksum")
        if entry.get("sha256") and file_hash(file) != entry["sha256"]:
            raise ValueError("Native learning-epoch checksum mismatch")
        if entry.get("size_bytes") is not None and file.stat().st_size != entry["size_bytes"]:
            raise ValueError("Native learning-epoch size mismatch")
        with np.load(file, allow_pickle=False) as data:
            states = data["states"] if "states" in data else image_features(data["observations"][:-1])
            actions = data["actions"]
            if len(states) != len(actions) or not len(actions):
                raise ValueError("Learning epoch state/action sequence is incomplete")
            epochs.append({"states": states.tolist(), "actions": actions.tolist()})
    if not epochs:
        raise PendingNativeArtifact("Learning trace contains no complete recorded epochs")
    return epochs


def run_foracle(ctx, state=None):
    settings, state = _settings(ctx), deepcopy(state or {})
    manager = NativeAssetManager(ctx)
    trials = state.setdefault("trials", [])
    for trial in range(len(trials), int(settings["intended_policies"])):
        policy = _fuzzy_policy(ctx, trial, settings)
        job = base_job(ctx.config, _identity(ctx), block=trial + 1,
                       family="foracle_reward_variation", reward_policy=policy)
        receipt = manager.ensure(job)
        epochs = _learning_epochs(receipt)
        if len(epochs) <= int(settings["window"]):
            raise PendingNativeArtifact("The declared exposure has too few real learning epochs for F-Oracle trend analysis.",
                                        job["training_instance_id"], {"epochs": len(epochs), "window": settings["window"]})
        series, support = compliance_series(epochs, policy, settings["state_membership_threshold"])
        trend = fuzzy_trend(series, int(settings["window"]), settings["convergence_tolerance"])
        supported = any(item["selected_steps"] > 0 for item in support)
        decision = _decision(ctx, f"foracle/trial_{trial}",
            claim="learning_compliance_trend_under_intended_reward_policy", unit="reward_policy_learning_trial",
            native_alarm=not trend["passes"] if supported else None,
            status="completed" if supported else "inconclusive",
            reason=None if supported else "No state membership support; zero series is not evidence of a correct program",
            training_instance_id=receipt["training_instance_id"],
            policy_id=policy["policy_id"], trend=trend, compliance=series, support=support,
            origin_kind=receipt["origin_kind"], exposure_window=receipt["exposure_window"])
        evaluation_ids = []
        for index in range(int(settings["evaluation_starts"])):
            if ctx.remaining <= 0:
                break
            result = ctx.evaluate(_case(ctx, "F-Oracle", trial, index),
                                  key=f"foracle/trial_{trial}/evaluation_{index}",
                                  subject=receipt, role="reward_variant_trained_policy_evaluation",
                                  metadata={"training_instance_id": receipt["training_instance_id"],
                                            "reward_policy_id": policy["policy_id"],
                                            "evaluation_reward": "original_Crafter_reward"})
            evaluation_ids.append(result["episode_id"])
        trials.append({"trial": trial, "policy_id": policy["policy_id"],
                       "training_instance_id": receipt["training_instance_id"],
                       "trend": trend, "membership_supported": supported,
                       "decision_id": decision["decision_id"], "evaluation_episode_ids": evaluation_ids})
        ctx.checkpoint(state)
    valid = [trial for trial in trials if trial["membership_supported"]]
    complete = len(valid) == int(settings["intended_policies"])
    fraction = float(np.mean([trial["trend"]["passes"] for trial in valid])) if complete else None
    _decision(ctx, "foracle/final", claim="learning_program_fuzzy_reward_compliance",
              unit="learning_program_assay", native_alarm=fraction < settings["oracle_threshold"] if complete else None,
              status="completed" if complete else "inconclusive", passing_fraction=fraction,
              intended_policy_count=int(settings["intended_policies"]), eligible_trials=len(valid),
              threshold=settings["oracle_threshold"],
              training_instance_ids=[trial["training_instance_id"] for trial in trials],
              repeated_tester_use_is_reanalysis_of_same_native_assets=True)
    ctx.set_status("completed" if complete else "inconclusive")
    return state


def run_cusum(ctx, state=None):
    settings, state = _settings(ctx), deepcopy(state or {})
    if ctx.config.get("protocol") == "crafter_applicability_v2_h250":
        # The retained older adapter below indexes episode order. The source
        # method's within-trajectory stationarity axis has not been validated.
        # A history path or boolean cannot certify an implementation correction.
        reason = ("implementation_gap: current CUSUM adapter uses episode-order time; "
                  "native within-trajectory time axis, state/Markov representation and "
                  "action support require a validated correction. Missing chronological "
                  "data is an additional artifact prerequisite, not native incompatibility.")
        ctx.set_status("unsupported", reason)
        _decision(ctx, "cusum/native-contract-held", claim="optimal_Q_stationarity",
                  unit="chronological_dataset", status="unsupported", alarm=None,
                  reason=reason, blocker_category="implementation_gap",
                  native_effectiveness_assessed=False)
        return state
    reference = ctx.reference_dataset("cusum_basis", condition_specific=False)
    ref_features = []
    for row in _rows(reference):
        ref_features.extend(image_features(_trace_observations(ctx.load_trace(row))[::8]))
    ref_features = np.asarray(ref_features)
    if len(ref_features) < 20:
        raise PendingNativeArtifact("CUSUM needs independent reference trajectories to fix its sieve basis")
    mean = ref_features.mean(axis=0)
    scale = np.maximum(ref_features.std(axis=0), 1. / 255.)
    _, singular, vectors = np.linalg.svd((ref_features - mean) / scale, full_matrices=False)
    dimension = int(settings["basis_components"])
    if len(singular) < dimension or singular[dimension - 1] <= 1e-10:
        ctx.set_status("inconclusive", "independent_reference_basis_rank_deficient")
        return state
    projection = vectors[:dimension].T

    def transform(images):
        return np.column_stack((np.ones(len(images)), ((image_features(images) - mean) / scale) @ projection))

    dataset = ctx.reference_dataset("cusum_stationarity", condition_specific=False)
    arrays = {key: [] for key in ("features", "next_features", "actions", "rewards", "terminated", "time_index")}
    episode_ids = []
    stride = int(settings["transition_stride"])
    if stride < 1:
        raise ValueError("CUSUM transition stride must be a positive predeclared integer")
    for index, row in enumerate(_rows(dataset)):
        trace = ctx.load_trace(row)
        images = _trace_observations(trace)
        actions = np.asarray(trace.get("actions", []))
        rewards = np.asarray(trace.get("rewards", []))
        terminal = np.asarray(trace.get("terminated", trace.get("is_terminal", [])))
        count = len(actions)
        if len(images) != count + 1 or len(rewards) != count or len(terminal) != count:
            raise PendingNativeArtifact("CUSUM needs full actual one-step transitions and terminal masks, without artificial reset edges")
        selected = np.arange(0, count, stride)
        arrays["features"].extend(transform(images[:-1])[selected])
        arrays["next_features"].extend(transform(images[1:])[selected])
        arrays["actions"].extend(actions[selected])
        arrays["rewards"].extend(rewards[selected])
        arrays["terminated"].extend(terminal[selected])
        arrays["time_index"].extend([index] * len(selected))
        episode_ids.append(row["episode_id"])
    data = {key: np.asarray(value) for key, value in arrays.items()}
    data.update(n_actions=17, evaluation_features=np.column_stack((
        np.ones(len(ref_features[::8])), (((ref_features[::8] - mean) / scale) @ projection))),
        markov_state_verified=bool(settings["markov_state_verified"]))

    def fit_provider(cut, side, indices):
        fit_key = f"{cut}/{side}"
        identity = {"dataset_id": _dataset_id(dataset) or digest(episode_ids),
                    "basis_reference_id": _dataset_id(reference),
                    "feature_definition": "independent_raw_image_PCA_v1", "components": dimension,
                    "cut": cut, "side": side, "observations": len(indices),
                    "gamma": settings["gamma"], "tolerance": settings["fqi_tolerance"],
                    "maximum_iterations": settings["fqi_max_iterations"],
                    "projection_sha256": digest({"mean": mean.tolist(), "scale": scale.tolist(), "projection": projection.tolist()})}

        def progress(value):
            state.setdefault("fqi_progress", {})[fit_key] = value
            ctx.heartbeat(phase="CUSUM_FQI", split=cut, side=side, optimizer_updates=0,
                          fqi_iterations=value["iteration"])
            ctx.checkpoint(state)

        def builder(directory):
            fit = fit_linear_fqi(data, indices, gamma=float(settings["gamma"]),
                                 tolerance=float(settings["fqi_tolerance"]),
                                 max_iterations=int(settings["fqi_max_iterations"]),
                                 state=state.get("fqi_progress", {}).get(fit_key), progress=progress)
            arrays = {key: value for key, value in fit.items() if isinstance(value, np.ndarray)}
            if arrays:
                np.savez_compressed(Path(directory) / "fit.npz", **arrays)
            metadata = {key: value for key, value in fit.items() if key not in arrays}
            atomic_json(Path(directory) / "fit.json", metadata)
            return {"identified": fit["identified"], "native_unit": "sieve_FQI_fit"}

        artifact = ctx.prepare("cusum_fqi", identity, builder)
        directory = Path(artifact["path"])
        fit = json.loads((directory / "fit.json").read_text())
        if (directory / "fit.npz").exists():
            with np.load(directory / "fit.npz", allow_pickle=False) as arrays:
                fit.update({key: arrays[key] for key in arrays.files})
        state.setdefault("fqi_artifacts", {})[fit_key] = artifact["artifact_id"]
        state.get("fqi_progress", {}).pop(fit_key, None)
        ctx.checkpoint(state)
        return fit

    def save_bootstrap(value):
        state["bootstrap_state"] = value
        ctx.checkpoint(state)

    with _scope(ctx, "tester_fitting_and_preparation"):
        result = linear_cusum(data, settings, _seed(ctx, "CUSUM", "bootstrap"),
                              checkpoint=state.get("bootstrap_state"), heartbeat=ctx.heartbeat,
                              fit_provider=fit_provider, save_bootstrap=save_bootstrap)
    state["bootstrap_state"] = result.pop("bootstrap_state", None)
    state["result"] = result
    _decision(ctx, "cusum/final", **result, evidence_episode_ids=episode_ids,
              dataset_id=_dataset_id(dataset),
              dataset_role="native_statistical_dataset_not_production_task_failure_pool",
              state_representation="fixed_raw_image_PCA_sieve;partial_observability_limit_explicit",
              condition_scope="stationary_internal_agent_fault_is_not_an_environment_nonstationarity_alternative")
    ctx.checkpoint(state)
    ctx.set_status(result["status"], result.get("reason"))
    return state


def run_fs(ctx, state=None):
    settings, state = _settings(ctx), deepcopy(state or {})
    results = state.setdefault("properties", [])
    _decision(ctx, "fs/applicability", claim="formal_specification_clause_applicability",
              unit="specification_contract", status="completed", clauses={
                  "Eq17_18_observation_domain": "tested_on_authentic_reachable_states",
                  "Eq19_initial_not_terminal": "tested_only_with_recorded_health_time_and_predicate_provenance",
                  "Eq20_transition_observation_closure": "tested_on_actual_transitions",
                  "Eq29_action_domain": "tested_on_real_actor_outputs",
                  "Eq21_Q_update_numerical_range": "Dreamer_extension_only_no_Q_table",
                  "Eq27_28_Q_table_initialization": "scientifically_inapplicable_to_Dreamer",
                  "Eq30_epsilon_greedy_distribution": "scientifically_inapplicable_to_categorical_Dreamer_actor",
                  "Eq31_32_BDL_tabular_TD_update": "scientifically_inapplicable_to_full_Dreamer_learning_update"})
    for index in range(len(results), min(int(settings["property_episodes"]), int(settings.get("score_budget", 500)))):
        if ctx.remaining <= 0:
            break
        episode = ctx.evaluate(_case(ctx, "FS", index), key=f"fs/property_{index}", role="native_property_witness")
        trace = ctx.load_trace(episode)
        from .fs_evidence import evaluate_trace
        audited = evaluate_trace(trace, settings)
        properties = audited["properties"]
        extension = audited["Dreamer_extension"]
        decision = _decision(ctx, f"fs/property_{index}", claim="formal_problem_domain_property",
                  unit="actual_episode_property_case", native_alarm=audited["native_alarm"],
                  evidence_episode_ids=[episode["episode_id"]], properties=properties,
                  violated_properties=audited["violated_properties"], Dreamer_extension=extension,
                  property_evidence=audited["property_evidence"],
                  extension_evidence=audited["extension_evidence"],
                  narrower_diagnostics=audited["narrower_diagnostics"],
                  native_variant=audited["schema"], native_alarm_scope=audited["native_alarm_scope"],
                  truth_reason="Recorded domain predicates only; named numerical diagnostics are separate.",
                  status=audited["status"])
        results.append({"episode_id": episode["episode_id"], "decision_id": decision["decision_id"],
                        "properties": properties, "extension": extension,
                        "evidence_schema": audited["schema"]})
        ctx.checkpoint(state)
    ctx.set_status("completed" if results else "inconclusive", None if results else "No executable property witnesses")
    return state


def _environment(point):
    reliability, reward_scale = map(float, point)
    if not 0 < reliability <= 1 or reward_scale <= 0:
        raise ValueError("Illegal declared Crafter native-test environment parameters")
    return {"control_reliability": reliability, "reward_scale": reward_scale,
            "wrapper_profile": "executed_action_dropout_and_reward_scaling"}


def _evaluate_suite(ctx, receipt, cases, key, role, metadata=None):
    records = []
    for index, case in enumerate(cases):
        record = ctx.evaluate(case, key=f"{key}/{index:05d}", role=role,
                              subject=receipt, metadata=metadata)
        records.append(record)
    return records


def _suite_summary(records):
    valid = [row for row in records if _valid_score(row)]
    eligible = len(valid) == len(records) and len(records) > 0
    return {"eligible": eligible, "episodes": len(records), "valid_episodes": len(valid),
            "mean_return": float(np.mean([row["return"] for row in valid])) if eligible else None,
            "success_rate": float(np.mean([not row["failure"] for row in valid])) if eligible else None,
            "episode_ids": [row["episode_id"] for row in records]}


def _volume(points, lower, upper, size):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(upper <= lower):
        raise ValueError("AlphaTest volume dimensions require nonzero ranges")
    matrices = [np.full((size, size), np.nan), np.full((size, size), np.nan)]
    buckets = [{}, {}]
    for point in points:
        position = tuple(np.rint((np.asarray(point["parameters"]) - lower) / (upper - lower) * (size - 1)).astype(int))
        for bucket, key in zip(buckets, ("adaptation_probability", "regression_probability")):
            if point.get(key) is not None:
                bucket.setdefault(position, []).append(point[key])
    observed = []
    for matrix, bucket in zip(matrices, buckets):
        for position, values in bucket.items():
            matrix[position] = np.mean(values)
        observed.append(np.isfinite(matrix))
    filled = [interpolate_neighbors(matrix) if np.isfinite(matrix).any() else matrix for matrix in matrices]
    adaptation = filled[0] > .5
    retained = adaptation & (filled[1] <= .5)
    return {"adaptation_volume_estimate": float(adaptation.mean()),
            "anti_regression_volume_estimate": float(retained.mean()) if observed[1].any() else None,
            "observed_adaptation_cells": int(observed[0].sum()),
            "observed_regression_cells": int(observed[1].sum()),
            "total_grid_cells": int(size * size),
            "adaptation_grid": filled[0].tolist(),
            "regression_grid": [[float(x) if np.isfinite(x) else None for x in row] for row in filled[1]],
            "estimated_not_executed": True,
            "interpolation": "source_simultaneous_eight_neighbor_mean"}


def run_alphatest(ctx, state=None):
    """Actual continual adaptation with multiplier, exponential and binary search."""
    settings, state = _settings(ctx), deepcopy(state or {})
    if settings.get("use_dominance"):
        raise ValueError("Dominance shortcuts require a proved task-specific monotonicity premise; none is claimed")
    manager = NativeAssetManager(ctx)
    initial = list(map(float, settings["initial"]))
    points = state.setdefault("points", {})
    frontiers = state.setdefault("frontiers", [])
    initial_id = digest(initial)
    if "baseline" not in state:
        cases = [_case(ctx, "AlphaTest", "baseline", i, environment=_environment(initial), shared=True)
                 for i in range(int(settings["evaluation_starts"]))]
        rows = _evaluate_suite(ctx, "clean", cases, "alpha/baseline", "native_adaptation_baseline")
        state["baseline"] = _suite_summary(rows)
        ctx.checkpoint(state)
    baseline = state["baseline"]
    if not baseline["eligible"] or baseline["success_rate"] < settings["regression_success_threshold"]:
        _decision(ctx, "alpha/precondition", claim="trained_baseline_meets_initial_task_requirement",
                  unit="plasticity_precondition", status="inconclusive",
                  native_alarm=None, baseline=baseline,
                  reason="The source plasticity precondition is unmet or unmeasured; a frozen sweep cannot replace adaptation",
                  evidence_episode_ids=baseline["episode_ids"])
        ctx.set_status("inconclusive", "baseline_plasticity_precondition")
        return state
    points.setdefault(initial_id, {"parameters": initial, "adaptation_probability": 1.,
                                   "regression_probability": 0., "trials": [], "baseline": True})

    def execute_point(point):
        key = digest(list(map(float, point)))
        if key in points and points[key].get("complete"):
            return points[key]
        entry = points.setdefault(key, {"parameters": list(map(float, point)), "trials": []})
        for trial in range(len(entry["trials"]), int(settings["adaptation_restarts"])):
            job = base_job(ctx.config, _identity(ctx), block=trial + 1,
                           family="alphatest_continuation", environment=_environment(point),
                           origin_kind="continuation")
            receipt = manager.ensure(job)
            cases = [_case(ctx, "AlphaTest", key, trial, i, environment=_environment(point), shared=True)
                     for i in range(int(settings["evaluation_starts"]))]
            adaptation_rows = _evaluate_suite(ctx, receipt, cases, f"alpha/{key}/{trial}/adaptation",
                        "native_adapted_policy", {"training_instance_id": receipt["training_instance_id"]})
            adaptation = _suite_summary(adaptation_rows)
            if not adaptation["eligible"]:
                raise PendingNativeArtifact("AlphaTest candidate lacks a full valid adaptation score sample")
            passed = adaptation["success_rate"] >= settings["adaptation_success_threshold"]
            regression = None
            if passed:
                regression_cases = [{**case, "environment": _environment(initial)} for case in cases]
                regression = _suite_summary(_evaluate_suite(ctx, receipt, regression_cases,
                    f"alpha/{key}/{trial}/regression", "native_original_environment_regression"))
                if not regression["eligible"]:
                    raise PendingNativeArtifact("AlphaTest candidate lacks a full valid regression score sample")
            result = {"training_instance_id": receipt["training_instance_id"],
                      "adapted": bool(passed), "adaptation": adaptation, "regression": regression,
                      "regressed": bool(regression["success_rate"] < settings["regression_success_threshold"])
                                   if regression is not None else None}
            entry["trials"].append(result)
            _decision(ctx, f"alpha/{key}/{trial}", claim="continued_learning_adaptation_and_regression",
                      unit="independent_continuation_trial", native_alarm=not passed or result["regressed"] is True,
                      status="completed", parameters=point, **result,
                      evidence_episode_ids=adaptation["episode_ids"] + (regression["episode_ids"] if regression else []),
                      baseline_checkpoint_id=ctx.model_id, origin_kind="continuation")
            ctx.checkpoint(state)
        successful = [trial for trial in entry["trials"] if trial["adapted"]]
        probability = len(successful) / len(entry["trials"])
        entry.update(adaptation_probability=probability,
                     regression_probability=float(np.mean([trial["regressed"] for trial in successful]))
                         if probability > .5 else None, complete=True)
        ctx.checkpoint(state)
        return entry

    if "multipliers" not in state:
        multipliers = []
        # Direction-specific candidates use the full explicitly declared
        # parameter rectangle; no monotonicity is assumed for score quality.
        for dimension, boundary in ((0, settings["lower"][0]), (1, settings["upper"][1])):
            point = initial.copy()
            factor = .5 if boundary < initial[dimension] else 2.
            failed = False
            while point[dimension] != boundary:
                proposed = point[dimension] * factor
                point[dimension] = max(boundary, proposed) if factor < 1 else min(boundary, proposed)
                key = digest(point)
                cases = [_case(ctx, "AlphaTest", "multiplier", dimension, key, i,
                               environment=_environment(point), shared=True)
                         for i in range(int(settings["multiplier_evaluation_starts"]))]
                summary = _suite_summary(_evaluate_suite(ctx, "clean", cases,
                    f"alpha/multiplier/{dimension}/{key}", "native_multiplier_calibration"))
                if not summary["eligible"]:
                    raise PendingNativeArtifact("AlphaTest multiplier calibration has missing eligible scores")
                if summary["success_rate"] < settings["adaptation_success_threshold"]:
                    failed = True
                    break
            multipliers.append({"factor": point[dimension] / initial[dimension],
                                "failed_baseline_found": failed, "boundary": boundary})
        state["multipliers"] = multipliers
        values = [exponential_values(initial[0], settings["lower"][0], multipliers[0]["factor"]),
                  exponential_values(initial[1], settings["upper"][1], multipliers[1]["factor"])]
        candidates = [list(candidate) for candidate in product(*values) if list(candidate) != initial]
        rng = np.random.default_rng(_seed(ctx, "AlphaTest", "candidate_order", shared=True))
        state["candidates"] = [candidates[index] for index in rng.permutation(len(candidates))]
        state["candidate_index"] = 0
        ctx.checkpoint(state)
    for index in range(state.get("candidate_index", 0), len(state["candidates"])):
        if len(points) >= int(settings["max_search_points"]):
            break
        candidate = state["candidates"][index]
        failed = execute_point(candidate)
        if failed["adaptation_probability"] <= .5:
            passed = points[initial_id]
            refinements = 0
            while relative_distance(passed["parameters"], failed["parameters"]) > settings["frontier_epsilon"]:
                if refinements >= settings["max_binary_iterations"] or len(points) >= settings["max_search_points"]:
                    break
                proposals = []
                for endpoint in (passed, failed):
                    for dimension in range(2):
                        proposal = list(endpoint["parameters"])
                        proposal[dimension] = (passed["parameters"][dimension] + failed["parameters"][dimension]) / 2
                        if digest(proposal) not in points:
                            proposals.append(proposal)
                if not proposals:
                    break
                # Stable decision stream makes recovery independent of an
                # interruption between a point commit and frontier commit.
                rng = np.random.default_rng(_seed(ctx, "AlphaTest", "binary", index, refinements, shared=True))
                point = execute_point(proposals[int(rng.integers(len(proposals)))])
                if point["adaptation_probability"] > .5:
                    passed = point
                else:
                    failed = point
                refinements += 1
            distance = relative_distance(passed["parameters"], failed["parameters"])
            frontiers.append({"successful": passed["parameters"], "unsuccessful": failed["parameters"],
                              "distance": distance, "resolved": bool(distance <= settings["frontier_epsilon"]),
                              "binary_iterations": refinements})
        state["candidate_index"] = index + 1
        ctx.checkpoint(state)
    complete_points = [point for point in points.values() if point.get("complete") or point.get("baseline")]
    volume = _volume(complete_points, settings["lower"], settings["upper"], int(settings["grid_size"]))
    state["volume"] = volume
    _decision(ctx, "alpha/summary", claim="plasticity_in_declared_environment_domain",
              unit="continual_adaptation_frontier", status="completed", volume=volume,
              baseline_checkpoint_id=ctx.model_id, observed_points=len(complete_points),
              frontiers=frontiers, bounded_search_exhausted=state["candidate_index"] == len(state["candidates"]),
              training_instance_ids=sorted({trial["training_instance_id"]
                  for point in complete_points for trial in point.get("trials", [])}),
              unexecuted_interpolated_points_are_not_tests=True)
    ctx.checkpoint(state)
    ctx.set_status("completed")
    return state


def _population_count(ctx):
    return int(native_learning_settings(ctx.config)["training_blocks"])


def _selected_blocks(ctx):
    settings = native_learning_settings(ctx.config)
    count = int(settings["training_blocks"])
    blocks = sorted(set(map(int, settings["blocks_this_invocation"])))
    if any(block < 1 for block in blocks):
        raise ValueError("Selected independent training blocks must be positive")
    # The global selection also covers F-Oracle policy instances and AlphaTest
    # restarts, whose declared counts can differ from this mutation population.
    return [block for block in blocks if block <= count]


def _pair_id(original, mutant):
    return digest([original["training_instance_id"], mutant["training_instance_id"]])


def _operator_key(operator):
    return operator["operator"] + "_" + digest(operator)[:12]


def _population_evidence(pairs, alpha=.05):
    eligible = [pair for pair in pairs if pair["original"]["eligible"] and pair["mutant"]["eligible"]]
    original = [pair["original"]["mean_return"] for pair in eligible]
    mutant = [pair["mutant"]["mean_return"] for pair in eligible]
    native = source_gaussian_glm(original, mutant, alpha)
    native["paired_exact_signflip_pvalue"] = exact_paired_mean(original, mutant) if len(eligible) >= 2 else None
    native["independent_training_blocks"] = len(eligible)
    native["mean_original_minus_mutant"] = float(np.mean(np.asarray(original) - np.asarray(mutant))) if eligible else None
    native["training_pair_ids"] = [pair["original_mutant_pair_id"] for pair in eligible]
    native["shared_baseline_dependence"] = True
    return native


def _binary_pair(original_rows, mutant_rows, alpha):
    if len(original_rows) != len(mutant_rows) or not original_rows:
        raise ValueError("A native mutation pair needs the same nonempty test suite")
    if any(not _valid_score(row) for row in original_rows + mutant_rows):
        return {"eligible": False, "reason": "incomplete_oracle_eligible_pair", "native_killed": None}
    for original, mutant in zip(original_rows, mutant_rows):
        if original["case_id"] != mutant["case_id"]:
            # Environment/agent RNG identities must match even if trajectories
            # later diverge because policies take different actions.
            raise ValueError("Original/mutant evidence does not have matched input identities")
    evidence = paired_binary_evidence([row["failure"] for row in original_rows],
                                     [row["failure"] for row in mutant_rows], alpha)
    return {"eligible": True, **evidence}


def run_rlmutation(ctx, state=None):
    """Actual first-order populations, generated boundary environments and optional HOM."""
    settings, state = _settings(ctx), deepcopy(state or {})
    manager = NativeAssetManager(ctx)
    assets = state.setdefault("assets", {})
    original_jobs = {}
    for block in _selected_blocks(ctx):
        original_job = base_job(ctx.config, _identity(ctx), block=block)
        original_jobs[block] = original_job
        original = manager.ensure(original_job)
        assets.setdefault(str(block), {})["original"] = original
        for operator in settings["operators"]:
            key = _operator_key(operator)
            job = base_job(ctx.config, _identity(ctx), block=block, operators=[operator])
            mutant = manager.ensure(job)
            assets[str(block)][key] = mutant
            cases = [_case(ctx, "RLMutation", "baseline", block, index, shared=True)
                     for index in range(int(settings["evaluation_starts"]))]
            # Reuse the same baseline control evaluations across operators,
            # preserving their shared-control identity in the population row.
            original_rows = _evaluate_suite(ctx, original, cases, f"rlmutation/block_{block}/original/base",
                                           "native_mutation_original")
            mutant_rows = _evaluate_suite(ctx, mutant, cases, f"rlmutation/block_{block}/{key}/base",
                                         "native_mutation_mutant")
            pair = {"block": block, "original_mutant_pair_id": _pair_id(original, mutant),
                    "original": _suite_summary(original_rows), "mutant": _suite_summary(mutant_rows),
                    "original_training_instance_id": original["training_instance_id"],
                    "mutant_training_instance_id": mutant["training_instance_id"]}
            state.setdefault("baseline_pairs", {}).setdefault(key, {})[str(block)] = pair
            ctx.checkpoint(state)
    count = _population_count(ctx)
    required = {str(block) for block in range(1, count + 1)}
    complete = all(required.issubset(set(state.get("baseline_pairs", {}).get(_operator_key(operator), {})))
                   for operator in settings["operators"])
    if not complete:
        _decision(ctx, "rlmutation/pending/" + digest(state.get("baseline_pairs", {})), claim="native_training_mutation_population_killing",
                  unit="independent_training_population", status="pending_prerequisite",
                  reason="The declared independent training population is not yet complete",
                  required_training_blocks=count, available_blocks=sorted(map(int, assets)),
                  first_block_native_mechanics_executed=True)
        ctx.set_status("pending_prerequisite", "independent_training_population_incomplete")
        return state

    originals = [assets[str(block)]["original"] for block in range(1, count + 1)]
    baseline_scores = {}
    # Boundary construction uses a separate declared calibration stream; its
    # outcomes are never inserted into the common held-out failure pool.
    def boundary_scores(point):
        key = digest(list(map(float, point)))
        cache = state.setdefault("boundary_scores", {})
        if key in cache:
            return cache[key]
        summaries = []
        for block, original in enumerate(originals, 1):
            cases = [_case(ctx, "RLMutation", "boundary_calibration", block, i,
                           environment=_environment(point), shared=True)
                     for i in range(int(settings["boundary_evaluation_starts"]))]
            summary = _suite_summary(_evaluate_suite(ctx, original, cases,
                f"rlmutation/boundary/{key}/block_{block}", "native_boundary_calibration"))
            if not summary["eligible"]:
                raise PendingNativeArtifact("RLMutation boundary has an ineligible calibration population score")
            summaries.append(summary["mean_return"])
        cache[key] = summaries
        ctx.checkpoint(state)
        return summaries

    initial = list(map(float, settings["boundary_initial"]))
    healthy = boundary_scores(initial)

    def differs(point):
        scores = boundary_scores(point)
        diagnostic = source_gaussian_glm(healthy, scores, settings["alpha"], settings["effect_threshold"],
                                         settings["source_power_threshold"])
        state.setdefault("boundary_diagnostics", {})[digest(point)] = diagnostic
        if diagnostic["native_killed"] is None:
            raise PendingNativeArtifact("The source distribution test is inconclusive at a boundary point; no boundary is invented")
        return bool(diagnostic["native_killed"])

    if "environments" not in state:
        boundaries = []
        for dimension in range(2):
            for bound in (settings["boundary_lower"][dimension], settings["boundary_upper"][dimension]):
                point = initial.copy()
                point[dimension] = float(bound)
                if point == initial:
                    continue
                if not differs(point):
                    boundaries.append(point)
                    continue
                low, high = initial.copy(), point
                while relative_distance(low, high) > settings["boundary_precision"]:
                    mid = [(a + b) / 2 for a, b in zip(low, high)]
                    if differs(mid):
                        high = mid
                    else:
                        low = mid
                boundaries.append(low)
        for _ in range(int(settings["boundary_refinement_depth"])):
            ordered = sorted(boundaries, key=lambda p: math.atan2(p[1] - initial[1], p[0] - initial[0]))
            additional = []
            for a, b in zip(ordered, ordered[1:] + ordered[:1]):
                point = [(x + y) / 2 for x, y in zip(a, b)]
                if not differs(point):
                    additional.append(point)
                else:
                    low, high = initial.copy(), point
                    while relative_distance(low, high) > settings["boundary_precision"]:
                        mid = [(x + y) / 2 for x, y in zip(low, high)]
                        if differs(mid):
                            high = mid
                        else:
                            low = mid
                    additional.append(low)
            boundaries.extend(additional)
        state["environments"] = list({digest(point): point for point in [initial, *boundaries]}.values())
        ctx.checkpoint(state)
    decisions = state.setdefault("population_decisions", {})
    for operator in settings["operators"]:
        opkey = _operator_key(operator)
        for point in state["environments"]:
            pointkey = digest(point)
            decision_key = opkey + "/" + pointkey
            if decision_key in decisions:
                continue
            pairs = []
            for block in range(1, count + 1):
                original, mutant = assets[str(block)]["original"], assets[str(block)][opkey]
                cases = [_case(ctx, "RLMutation", "heldout", block, i,
                               environment=_environment(point), shared=True)
                         for i in range(int(settings["evaluation_starts"]))]
                original_rows = _evaluate_suite(ctx, original, cases,
                    f"rlmutation/heldout/{pointkey}/block_{block}/original", "native_mutation_original")
                mutant_rows = _evaluate_suite(ctx, mutant, cases,
                    f"rlmutation/heldout/{pointkey}/block_{block}/{opkey}", "native_mutation_mutant")
                pairs.append({"block": block, "original_mutant_pair_id": _pair_id(original, mutant),
                              "original": _suite_summary(original_rows), "mutant": _suite_summary(mutant_rows)})
            result = _population_evidence(pairs, settings["alpha"])
            decisions[decision_key] = result
            _decision(ctx, "rlmutation/population/" + decision_key,
                claim="native_training_mutation_population_killing", unit="independent_training_population",
                native_alarm=result["native_killed"], status="completed" if result["native_killed"] is not None else "inconclusive",
                operator=operator, environment=point, population=result,
                origin_kind=native_learning_settings(ctx.config)["origin_kind"],
                evidence_episode_ids=[eid for pair in pairs for arm in ("original", "mutant") for eid in pair[arm]["episode_ids"]])
            ctx.checkpoint(state)
    if settings["higher_order"]:
        _run_higher_order(ctx, state, settings, manager)
    ctx.set_status("completed" if all(value["native_killed"] is not None for value in decisions.values()) else "inconclusive",
                   None if all(value["native_killed"] is not None for value in decisions.values()) else "source_population_test_inconclusive")
    return state


def _run_higher_order(ctx, state, settings, manager):
    """Source FOM filtering, composed real learner mutations and kill-set evidence."""
    environments = state["environments"]
    first_order_sets = {}
    for operator in settings["operators"]:
        key = _operator_key(operator)
        relevant = [state["population_decisions"][key + "/" + digest(point)] for point in environments]
        if any(item["native_killed"] is None for item in relevant):
            continue
        killed = {digest(point) for point, item in zip(environments, relevant) if item["native_killed"]}
        if 0 < len(killed) < len(environments):
            first_order_sets[key] = killed
    candidates = [(a, b) for a, b in combinations(settings["operators"], 2)
                  if _operator_key(a) in first_order_sets and _operator_key(b) in first_order_sets]
    candidates = candidates[:int(settings["maximum_higher_order_pairs"])]
    for a, b in candidates:
        key = _operator_key(a) + "__" + _operator_key(b)
        if key in state.setdefault("higher_order", {}):
            continue
        mutants = {}
        for block in range(1, _population_count(ctx) + 1):
            job = base_job(ctx.config, _identity(ctx), block=block,
                           family="rlmutation_higher_order", operators=[a, b])
            mutants[block] = manager.ensure(job)
        outcomes = {}
        for point in environments:
            pairs = []
            for block, mutant in mutants.items():
                original = state["assets"][str(block)]["original"]
                cases = [_case(ctx, "RLMutation", "heldout", block, index,
                               environment=_environment(point), shared=True)
                         for index in range(int(settings["evaluation_starts"]))]
                original_rows = _evaluate_suite(ctx, original, cases,
                    f"rlmutation/heldout/{digest(point)}/block_{block}/original", "native_mutation_original")
                mutant_rows = _evaluate_suite(ctx, mutant, cases,
                    f"rlmutation/higher_order/{key}/{digest(point)}/block_{block}", "native_higher_order_mutant")
                pairs.append({"original_mutant_pair_id": _pair_id(original, mutant),
                              "original": _suite_summary(original_rows), "mutant": _suite_summary(mutant_rows)})
            outcomes[digest(point)] = _population_evidence(pairs, settings["alpha"])
        complete = all(item["native_killed"] is not None for item in outcomes.values())
        hom_kills = {point for point, value in outcomes.items() if value["native_killed"]}
        intersection = first_order_sets[_operator_key(a)] & first_order_sets[_operator_key(b)]
        result = {"operators": [a, b], "populations": outcomes,
                  "first_order_kill_intersection": sorted(intersection),
                  "higher_order_kill_set": sorted(hom_kills),
                  "strongly_subsuming_on_executed_environments": bool(hom_kills and hom_kills.issubset(intersection)) if complete else None,
                  "finite_test_environment_claim_only": True,
                  "status": "completed" if complete else "inconclusive"}
        state["higher_order"][key] = result
        _decision(ctx, "rlmutation/higher_order/" + key,
                  claim="higher_order_mutant_subsumption_on_executed_environment_set",
                  unit="mutant_composition_population", **result)
        ctx.checkpoint(state)


def fit_failure_predictor(features, labels, *, seed, hidden=32, epochs=100, learning_rate=.0003):
    """Genuine two-layer failure predictor with deterministic persisted parameters.

    It is fitted only on the native training-configuration replay split, before
    held-out candidate outcome ranking. A one-class target is an explicit lack
    of discrimination evidence, not a fabricated balanced training set.
    """
    x, y = np.asarray(features, float), np.asarray(labels, float)
    if x.ndim != 2 or len(x) != len(y) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Failure predictor needs finite actual feature/label pairs")
    if len(np.unique(y)) < 2:
        return {"status": "inconclusive", "reason": "one_class_native_training_replay", "positive_fraction": float(y.mean())}
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / scale
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, np.sqrt(2 / hidden), hidden)
    b2 = 0.
    losses = []
    # Full-batch updates preserve exact resume/reproducibility for these small
    # native calibration sets. No subject or actor training happens here.
    for _ in range(int(epochs)):
        pre = z @ w1 + b1
        hidden_x = np.maximum(pre, 0.)
        logits = hidden_x @ w2 + b2
        probability = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        error = (probability - y) / len(y)
        gw2, gb2 = hidden_x.T @ error, float(error.sum())
        dh = error[:, None] * w2[None, :] * (pre > 0)
        gw1, gb1 = z.T @ dh, dh.sum(axis=0)
        w1 -= learning_rate * gw1
        b1 -= learning_rate * gb1
        w2 -= learning_rate * gw2
        b2 -= learning_rate * gb2
        losses.append(float(np.mean(np.logaddexp(0., logits) - y * logits)))
    return {"status": "completed", "mean": mean.tolist(), "scale": scale.tolist(),
            "w1": w1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": float(b2),
            "epochs": int(epochs), "cross_entropy_initial": losses[0], "cross_entropy_final": losses[-1],
            "examples": len(y), "positive_fraction": float(y.mean()), "seed": int(seed)}


def predict_failure(model, features):
    if model.get("status") != "completed":
        raise ValueError("An inconclusive predictor has no validated predictions")
    x = (np.asarray(features) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    h = np.maximum(x @ np.asarray(model["w1"]) + np.asarray(model["b1"]), 0.)
    logits = h @ np.asarray(model["w2"]) + float(model["b2"])
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def _initial_features(ctx, episode):
    trace = ctx.load_trace(episode)
    return image_features(_trace_observations(trace)[:1])[0].tolist()


def _quality_of_control(ctx, episode):
    trace = ctx.load_trace(episode)
    if "health" in trace:
        health = np.asarray(trace["health"], float)
    elif "semantic_state_features" in trace:
        # environment.py explicitly declares semantic feature index zero health/9.
        health = np.asarray(trace["semantic_state_features"], float)[:, 0] * 9.
    else:
        raise PendingNativeArtifact("μPRL weak generator requires recorded actual health for its declared Crafter QOC")
    if not len(health) or not np.isfinite(health).all():
        raise PendingNativeArtifact("μPRL candidate quality-of-control evidence is missing or nonfinite")
    threshold = max(1, int(ctx.config.get("oracle", {}).get("minimum_distinct_achievements", 1)))
    achievements = episode.get("achievements", {})
    count = sum(float(value) > 0 for value in achievements.values()) if isinstance(achievements, dict) else int(episode.get("distinct_achievements", 0))
    # Predeclared task adaptation: distance to death and final achievement target.
    # The second term is capped for ranking, not for APFD or hypothesis tests.
    return min(float(np.min(health)) / 9., min(1., count / threshold))


def _training_cases(receipt, count):
    cases = receipt.get("training_cases")
    if not isinstance(cases, list) or not cases:
        manifest = receipt.get("training_cases_manifest")
        if manifest:
            path = Path(manifest)
            if not path.is_absolute():
                path = Path(receipt["artifact_directory"]) / path
            value = json.loads(path.read_text())
            cases = value.get("cases", value) if isinstance(value, dict) else value
    if not isinstance(cases, list) or not cases:
        raise PendingNativeArtifact("μPRL requires the actual original training initial-configuration sequence, not fresh substitutes")
    # Repeated worlds remain repeated native exposure, but a test suite uses
    # unique complete case identities up to its declared size.
    unique = {}
    for case in cases:
        if "world_seed" not in case:
            raise ValueError("Training case lacks actual world-generation identity")
        unique.setdefault(digest(case), case)
    if len(unique) < count:
        raise PendingNativeArtifact("The recorded original training set has fewer unique configurations than required for μPRL replay",
                                    requirement={"requested": count, "available": len(unique)})
    return list(unique.values())[:count]


def _baseline_operator_value(ctx, operator):
    identity = _identity(ctx)
    config = identity.get("effective_config", identity.get("configuration", {})) or {}
    agent = config.get("agent", config)
    code = operator["operator"]
    if code == "NEI":
        return 1.
    if code == "SDF" and agent.get("horizon"):
        return 1. - 1. / float(agent["horizon"])
    if code == "SEC" and isinstance(agent.get("imag_loss"), dict):
        return agent["imag_loss"].get("actent")
    if code in {"SNU", "SPV"} and isinstance(agent.get("slowvalue"), dict):
        return agent["slowvalue"].get("every" if code == "SNU" else "rate")
    return None


def _killability_summary(pairs, settings):
    eligible = [pair for pair in pairs if pair.get("eligible")]
    retained = [pair for pair in eligible if not pair["original_weaker_excluded"]]
    rate = sum(pair["source_fisher_killed"] for pair in retained) / len(retained) if retained else None
    paired_rate = sum(pair["paired_mcnemar_killed"] for pair in retained) / len(retained) if retained else None
    original_successes = sum(pair["original_successes"] for pair in eligible)
    errors = sum(pair["original_success_mutant_failure"] for pair in eligible)
    trivial_fraction = errors / original_successes if original_successes else None
    return {"pairs": len(pairs), "eligible_pairs": len(eligible), "retained_pairs": len(retained),
            "original_weaker_excluded_pairs": len(eligible) - len(retained),
            "source_killing_rate": rate, "paired_sensitivity_killing_rate": paired_rate,
            "killable": bool(rate >= settings["kill_rate_threshold"]) if rate is not None else None,
            "triviality_fraction": trivial_fraction,
            "trivial": bool(trivial_fraction > settings["triviality_threshold"]) if trivial_fraction is not None else None,
            "original_successes_for_triviality": original_successes}


def run_muprl(ctx, state=None):
    """Source statistical killing, training-set filters, weak/learned-strong suites."""
    settings, state = _settings(ctx), deepcopy(state or {})
    manager = NativeAssetManager(ctx)
    assets = state.setdefault("assets", {})
    calibration = state.setdefault("calibration", {})
    # Original data stream and base job are shared with RLMutation where all
    # scientific identity fields agree; each mutation retains its own phase.
    for block in _selected_blocks(ctx):
        original = manager.ensure(base_job(ctx.config, _identity(ctx), block=block))
        block_assets = assets.setdefault(str(block), {})
        block_assets["original"] = original
        cases = _training_cases(original, int(settings["training_replay_cases"]))
        cases = [{**case, "max_steps": _horizon(ctx),
                  "agent_seed": _seed(ctx, "muPRL", "training_replay", block, index, shared=True)}
                 for index, case in enumerate(cases)]
        original_rows = _evaluate_suite(ctx, original, cases,
            f"muprl/block_{block}/training_replay/original", "native_training_configuration_replay")
        for operator in settings["operators"]:
            opkey = _operator_key(operator)
            job = base_job(ctx.config, _identity(ctx), block=block, operators=[operator])
            if operator["operator"] == "NEI":
                fraction = float(operator["fraction"])
                if not 0 < fraction < 1:
                    raise ValueError("Reduced exposure fraction must lie strictly between zero and one")
                # If an exact source prefix checkpoint is imported, the backend
                # may reuse it. Otherwise a real shorter matching prefix is run.
                if job["steps"] is not None and job["max_updates"] is not None:
                    job = base_job(ctx.config, _identity(ctx), block=block, operators=[operator],
                                   steps=max(1, int(job["steps"] * fraction)),
                                   max_updates=max(1, int(job["max_updates"] * fraction)))
            mutant = manager.ensure(job)
            block_assets[opkey] = mutant
            mutant_rows = _evaluate_suite(ctx, mutant, cases,
                f"muprl/block_{block}/training_replay/{opkey}", "native_training_configuration_replay")
            pair = _binary_pair(original_rows, mutant_rows, settings["alpha"])
            pair.update(original_mutant_pair_id=_pair_id(original, mutant), block=block,
                        original_episode_ids=[row["episode_id"] for row in original_rows],
                        mutant_episode_ids=[row["episode_id"] for row in mutant_rows],
                        predictor_features=[_initial_features(ctx, row) for row in mutant_rows],
                        predictor_labels=[int(bool(row["failure"])) for row in mutant_rows
                                          if row.get("failure") is not None],
                        calibration_cases=cases)
            calibration.setdefault(opkey, {})[str(block)] = pair
            ctx.checkpoint(state)
    required_blocks = {str(block) for block in range(1, _population_count(ctx) + 1)}
    if not all(required_blocks.issubset(calibration.get(_operator_key(op), {})) for op in settings["operators"]):
        _decision(ctx, "muprl/pending/" + digest(calibration), claim="native_mutation_filter_and_generator_population",
                  unit="independent_training_population", status="pending_prerequisite",
                  required_training_blocks=_population_count(ctx), available_blocks=sorted(map(int, assets)),
                  reason="Killability/triviality selection awaits the declared independent training blocks")
        ctx.set_status("pending_prerequisite", "independent_training_population_incomplete")
        return state
    filters = state.setdefault("filters", {})
    grouped = {}
    for operator in settings["operators"]:
        opkey = _operator_key(operator)
        pairs = [calibration[opkey][block] for block in sorted(required_blocks, key=int)]
        summary = _killability_summary(pairs, settings)
        summary["operator"] = operator
        summary["baseline_value"] = _baseline_operator_value(ctx, operator)
        value = operator.get("value", operator.get("fraction"))
        summary["distance_to_original"] = abs(float(value) - float(summary["baseline_value"])) \
            if value is not None and summary["baseline_value"] is not None else None
        filters[opkey] = summary
        grouped.setdefault(operator["operator"], []).append((opkey, summary))
        _decision(ctx, "muprl/filter/" + opkey, claim="native_mutant_killability_and_triviality",
                  unit="mutant_configuration_population", status="completed" if summary["killable"] is not None else "inconclusive",
                  native_alarm=summary["killable"], filter=summary,
                  training_pair_ids=[pair["original_mutant_pair_id"] for pair in pairs],
                  evidence_episode_ids=[eid for pair in pairs for role in ("original_episode_ids", "mutant_episode_ids") for eid in pair[role]])
    selected = {}
    unresolved = []
    for code, candidates in grouped.items():
        valid = [(key, summary) for key, summary in candidates
                 if summary["killable"] is True and summary["trivial"] is False]
        if not valid:
            continue
        if any(summary["distance_to_original"] is None for _, summary in valid):
            unresolved.append(code)
            continue
        selected[code] = min(valid, key=lambda item: item[1]["distance_to_original"])[0]
    state["selected"] = selected
    state["selection_unresolved"] = unresolved
    ctx.checkpoint(state)
    if unresolved:
        raise PendingNativeArtifact("The effective original learner configuration is needed to select the nearest nontrivial killable μPRL configuration",
                                    requirement={"operators": unresolved})
    if not selected:
        _decision(ctx, "muprl/final", claim="native_generator_mutation_score",
                  unit="generator_mutation_population", status="inconclusive",
                  reason="No eligible nontrivial killable mutant; mutation-score denominator is empty",
                  mutation_score_weak=None, mutation_score_strong=None, sensitivity=None)
        ctx.set_status("inconclusive", "empty_nontrivial_killable_mutant_set")
        return state
    predictors = state.setdefault("predictors", {})
    for opkey in selected.values():
        if opkey in predictors:
            continue
        pairs = list(calibration[opkey].values())
        x = [row for pair in pairs for row in pair["predictor_features"]]
        y = [label for pair in pairs for label in pair["predictor_labels"]]
        if len(x) != len(y):
            raise PendingNativeArtifact("μPRL predictor has missing true labels; it is not fitted on substituted values")
        with _scope(ctx, "tester_fitting_and_preparation"):
            predictors[opkey] = fit_failure_predictor(x, y, seed=_seed(ctx, "muPRL", "predictor", opkey, shared=True),
                hidden=int(settings["predictor_hidden"]), epochs=int(settings["predictor_epochs"]),
                learning_rate=float(settings["predictor_learning_rate"]))
        ctx.checkpoint(state)
    suites = state.setdefault("suite_results", {})
    for block in range(1, _population_count(ctx) + 1):
        original = assets[str(block)]["original"]
        seen_worlds = {int(case["world_seed"]) for pair in calibration[next(iter(selected.values()))].values()
                       for case in pair["calibration_cases"]}
        cases = []
        index = 0
        while len(cases) < int(settings["candidate_configurations"]):
            case = _case(ctx, "muPRL", "heldout_candidates", block, index)
            index += 1
            if case["world_seed"] not in seen_worlds:
                cases.append(case)
        candidate_rows = _evaluate_suite(ctx, original, cases,
            f"muprl/block_{block}/candidate_probe", "native_weak_generator_candidate_probe")
        if any(not _valid_score(row) for row in candidate_rows):
            raise PendingNativeArtifact("μPRL candidate generator has ineligible physical probes")
        feature_matrix = [_initial_features(ctx, row) for row in candidate_rows]
        quality = [_quality_of_control(ctx, row) for row in candidate_rows]
        weak_indices = np.argsort(-np.asarray(quality), kind="stable")[:int(settings["test_suite_size"])].tolist()
        for code, opkey in selected.items():
            mutant = assets[str(block)][opkey]
            predictor = predictors[opkey]
            choices = {"weak": weak_indices}
            if predictor["status"] == "completed":
                probability = predict_failure(predictor, feature_matrix)
                choices["strong"] = np.argsort(-probability, kind="stable")[:int(settings["test_suite_size"])].tolist()
            for strength, indices in choices.items():
                suite_key = f"{opkey}/{block}/{strength}"
                if suite_key in suites:
                    continue
                selected_cases = [cases[i] for i in indices]
                original_rows = _evaluate_suite(ctx, original, selected_cases,
                    f"muprl/suite/{opkey}/block_{block}/{strength}/original", "native_generated_suite_original")
                mutant_rows = _evaluate_suite(ctx, mutant, selected_cases,
                    f"muprl/suite/{opkey}/block_{block}/{strength}/mutant", "native_generated_suite_mutant")
                pair = _binary_pair(original_rows, mutant_rows, settings["alpha"])
                pair.update(original_mutant_pair_id=_pair_id(original, mutant),
                            candidate_indices=indices, generator=strength,
                            evidence_episode_ids=[row["episode_id"] for row in original_rows + mutant_rows],
                            selection_used_heldout_mutant_labels=False,
                            physical_candidate_probes_charged=True)
                suites[suite_key] = pair
                ctx.checkpoint(state)
    mutation_scores = {}
    per_operator = {}
    for strength in ("weak", "strong"):
        scores = []
        for code, opkey in selected.items():
            pairs = [suites.get(f"{opkey}/{block}/{strength}") for block in range(1, _population_count(ctx) + 1)]
            if any(pair is None for pair in pairs):
                per_operator[code + "/" + strength] = {"source_killing_rate": None,
                                                       "reason": "source_generator_missing_or_inconclusive"}
                continue
            summary = _killability_summary(pairs, settings)
            per_operator[code + "/" + strength] = summary
            if summary["source_killing_rate"] is not None:
                scores.append(summary["source_killing_rate"])
        mutation_scores[strength] = float(np.mean(scores)) if len(scores) == len(selected) else None
    weak, strong = mutation_scores["weak"], mutation_scores["strong"]
    sensitivity = (max(0., (strong - weak) / strong) if weak is not None and strong is not None and strong > 0 else None)
    complete = weak is not None and strong is not None
    _decision(ctx, "muprl/final", claim="native_generator_mutation_score",
              unit="generator_mutation_population", status="completed" if complete else "inconclusive",
              selected_configurations=selected, per_operator=per_operator,
              mutation_score_weak=weak, mutation_score_strong=strong, sensitivity=sensitivity,
              sensitivity_reason=None if sensitivity is not None else "strong_score_zero_or_incomplete_population",
              shared_training_population_ids=[assets[block]["original"]["training_instance_id"] for block in sorted(assets, key=int)],
              native_Fisher_primary_and_matched_McNemar_sensitivity_separate=True)
    ctx.set_status("completed" if complete else "inconclusive")
    return state


def run_framework(ctx, state=None):
    dispatch = {"AdaStop": run_adastop, "F-Oracle": run_foracle, "CUSUM-RL": run_cusum,
                "AlphaTest": run_alphatest, "RLMutation": run_rlmutation,
                "FS": run_fs, "μPRL": run_muprl}
    if ctx.framework not in dispatch:
        raise ValueError(f"Unknown native method {ctx.framework}")
    try:
        return dispatch[ctx.framework](ctx, state)
    except PendingNativeArtifact as error:
        pending_identity = {"training_instance_id": error.job_id,
                            "reason": error.reason, "requirement": error.requirement}
        _decision(ctx, "pending/" + digest(pending_identity),
                  claim="native_pipeline_prerequisite", unit="prerequisite",
                  status="pending_prerequisite", reason=error.reason,
                  training_instance_id=error.job_id, requirement=error.requirement,
                  scientific_inapplicability=False, code_path_implemented=True)
        ctx.set_status("pending_prerequisite", error.reason)
        # Entry points commit their advanced method state before each bounded
        # dependent phase. Do not overwrite it with the earlier input snapshot.
        return {"status": "pending_prerequisite", "reason": error.reason,
                "training_instance_id": error.job_id}
