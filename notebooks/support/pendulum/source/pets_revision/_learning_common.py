"""Shared native-learning job identities and evidence helpers.

These helpers intentionally exclude the requesting framework and tester
repetition from training-job identity. Reusing a job does not create a new
independent trained agent or population observation.
"""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
from copy import deepcopy
import numpy as np
from ._learning_stats import seed_for, stable_id


def start_from_rng(rng):
    return {"theta": float(rng.uniform(-np.pi, np.pi)), "omega": float(rng.uniform(-1, 1)),
            "env_seed": int(rng.integers(0, 2**31 - 1)),
            "planner_seed": int(rng.integers(0, 2**31 - 1)), "elapsed_steps": 0}


def deterministic_starts(seed, number):
    rng = np.random.default_rng(seed)
    return [start_from_rng(rng) for _ in range(int(number))]


def block_of(ctx):
    return int(getattr(ctx, "training_block", 1) or 1)


def base_training_request(ctx, *, block=None, operators=None, origin="reconstructed_from_start"):
    block = block_of(ctx) if block is None else int(block)
    settings = getattr(ctx, "config", {})
    study = getattr(ctx, "study_config", None)
    learner = deepcopy(getattr(study, "training_defaults", {}))
    learner.update(settings.get("learner", {}))
    seed = int(learner.get("training_seed_base", 34000)) + block
    cfg = ctx.clean_subject.cfg
    architecture = asdict(cfg) if is_dataclass(cfg) else dict(vars(cfg))
    # Deliberately do not embed ctx.framework, ctx.rep, or condition labels.
    result = {
        "kind": "native_training", "learner_id": "reconstructed_online_delta_ensemble_v1",
        "source": "observed_config_plus_explicit_reconstructed_optimizer_profile_v1",
        "origin": origin, "seed": seed, "training_seed": seed, "training_block": block,
        "architecture": architecture,
        "episodes": int(learner.get("episodes", 20)),
        "warmup_episodes": int(learner.get("warmup_episodes", 5)),
        "train_batches_per_ep": int(learner.get("train_batches_per_ep", 50)),
        "batch_size": int(learner.get("batch_size", 256)),
        "learning_rate": float(learner.get("learning_rate", 0.001)),
        "loss": str(learner.get("loss", "mse")).lower(),
        "optimizer": str(learner.get("optimizer", "adam")).lower(),
        "activation": str(learner.get("activation", "relu")).lower(),
        "operators": deepcopy(operators or []), "env_options": {}, "reward_policy": None,
        "exposure": "full_training" if origin == "reconstructed_from_start" else "continuation_window",
        "training_stream_id": f"shared_pendulum_training_starts_block_{block:03d}_v1",
        "dataset_split_id": f"native_learning_block_{block:03d}",
    }
    if origin != "reconstructed_from_start":
        result["initial_checkpoint_id"] = ctx.clean_subject.model_id
        result["continuation_data_policy"] = learner.get("continuation_data_policy", "new_online_data_fresh_optimizer")
    return result


def prepare_asset(ctx, request):
    asset = ctx.prepare(request)
    if not isinstance(asset, dict) or not asset.get("training_instance_id") or asset.get("subject") is None:
        raise ValueError("A native training consumer requires a verified prepared asset and resident subject")
    return asset


def training_traces(asset):
    traces = asset.get("training_trace")
    if isinstance(traces, dict):
        traces = traces.get("episodes", traces.get("traces"))
    if traces is None:
        raise ValueError("Missing actual training state/action traces; evaluation archives are not substitutes")
    traces = list(traces)
    if not traces:
        raise ValueError("Actual native learning trace is empty")
    return traces


def actual_training_starts(asset):
    """Exact reset configurations used by the particular original learner."""
    starts = asset.get("training_starts") or asset.get("manifest", {}).get("training_starts")
    if starts is None:
        traces = training_traces(asset)
        starts = [row.get("start") for row in traces]
    if not starts or any(s is None for s in starts):
        raise ValueError("μPRL killability needs the original's exact actual training starts")
    return deepcopy(starts)


def evaluate_suite(ctx, subject, starts, key, *, env_options=None, role="native_evaluation", metadata=None):
    rows = []
    for i, start in enumerate(starts):
        rows.append(ctx.execute(deepcopy(start), subject=subject, key=f"{key}/{i:05d}", role=role,
                                env_options=deepcopy(env_options or {}), budget_scope="native_evaluation",
                                metadata=metadata or {}))
        ctx.heartbeat(native_evaluation_completed=i + 1, native_evaluation_total=len(starts))
    return rows


def evidence_ids(rows):
    return [row["episode_id"] for row in rows]


def task_failures(rows):
    values = [row.get("failure") for row in rows]
    if any(v is None for v in values):
        raise ValueError("Native mutation success/failure comparison requires eligible full-horizon task oracles")
    return [bool(v) for v in values]


def native_decision(ctx, claim, unit, verdict, *, truth=None, truth_reason=None, evidence=None, **extra):
    record = {"framework": ctx.framework, "claim": claim, "unit": unit, "verdict": verdict,
              "truth": truth, "truth_reason": truth_reason or "Independent truth for this native claim is unresolved",
              "evidence_ids": evidence or [], **extra}
    ctx.decision(record)
    return record


def checkpoint_note(ctx, state, **counters):
    ctx.checkpoint(state)
    if counters:
        ctx.heartbeat(**counters)
