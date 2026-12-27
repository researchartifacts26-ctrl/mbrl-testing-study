"""Immutable, reusable real-learning artifacts and explicit training workloads.

The requesting framework and tester repetition are deliberately absent from a
training identity. Scientific provenance, initialization, seed, data schedule,
intervention phase and exact learner configuration are present. One saved pair
may support several consumers; that never creates new independent pairs.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import json
import os
import time


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def seed_for(master, *parts):
    return int(digest([int(master), *parts])[:8], 16) % (2**31 - 1)


def _implementation_identity():
    directory = Path(__file__).parent
    return {name: sha256((directory / name).read_bytes()).hexdigest()
            for name in ("native_backend.py", "environment.py") if (directory / name).is_file()}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


@dataclass
class PendingNativeArtifact(RuntimeError):
    reason: str
    job_id: str | None = None
    requirement: dict | None = None

    def __post_init__(self):
        # These are evidence/scope findings. They never establish a native
        # framework impossibility, even when no exact receipt is linked.
        self.requirement = deepcopy(self.requirement or {})
        self.requirement.setdefault('blocker_attribution', 'native_artifact_or_execution_scope')
        self.requirement.setdefault('intrinsic_framework_incompatibility_established', False)
        self.requirement.setdefault('search_scope', 'declared_manifests_and_exact_scientific_job_id_only')

    def __str__(self):
        return self.reason


DEFAULT_NATIVE_LEARNING = {
    "origin_kind": "continuation",
    "exposure_label": "declared_continuation_window_not_full_training_mutant",
    "training_blocks": 10,
    "blocks_this_invocation": [1],
    "steps": None,
    "max_updates": None,
    "allowed_training_job_ids": [],
    "allowed_job_families": [],
    "allow_new_learning": False,
    "max_new_jobs_this_invocation": 1,
    "optimizer_state_required": True,
    "replay_manifest": None,
    "source_training_manifest": None,
    "saved_assets_manifest": None,
}


def native_learning_settings(config):
    return {**DEFAULT_NATIVE_LEARNING, **config.get("native_learning", {})}


def manifest_identity(reference):
    """Fingerprint the small provenance manifest, never repeatedly load replay.

    A pathname alone is not an artifact identity: the referenced manifest can
    be changed in place. Conversely, an identical manifest copied to another
    account remains the same declared scientific dependency.
    """
    if reference is None:
        return None
    if isinstance(reference, dict):
        return {"manifest_sha256": digest(reference)}
    path = Path(reference)
    if not path.is_file():
        return {"unresolved_manifest_path": str(path)}
    return {"manifest_sha256": digest(json.loads(path.read_text()))}


def base_job(config, identity, *, block=1, family="matched_learning", operators=(),
             environment=None, reward_policy=None, steps=None, max_updates=None,
             origin_kind=None, origin_override=None):
    """A complete prospective scientific identity; no consumer-specific cache key."""
    settings = native_learning_settings(config)
    if int(block) < 1:
        raise ValueError("Training blocks are positive, independently seeded units")
    origin_kind = origin_kind or settings["origin_kind"]
    if origin_kind not in {"continuation", "from_start"}:
        raise ValueError("Unknown native training origin")
    if origin_kind == "continuation":
        origin = origin_override or {
            "model_id": identity.get("model_id") or identity.get("checkpoint_sha256"),
            "source_training_manifest": settings.get("source_training_manifest"),
            "replay_manifest": settings.get("replay_manifest"),
        }
    else:
        origin = {"initialization": "source_defined_random_initialization",
                  "architecture": identity.get("architecture"),
                  "configuration": identity.get("effective_config", identity.get("configuration"))}
    # Training seed is common to an original-mutant pair. It is not equal to a
    # tester repetition seed and does not depend on the requesting framework.
    training_seed = seed_for(config.get("master_seed", 20261111), "native_training", int(block))
    job = {
        "schema_version": "native_job_v1", "subject_id": "dreamerv3_crafter",
        "source_commit": identity.get("source_commit"),
        "learner_configuration": identity.get("effective_config", identity.get("configuration")),
        "origin_kind": origin_kind, "origin": origin,
        "training_seed": training_seed, "seed": training_seed,
        "independent_block": int(block),
        "data_stream_seed": seed_for(config.get("master_seed", 20261111), "native_data_stream", int(block)),
        "operators": deepcopy(list(operators)),
        "exposure_window": "entire_training" if origin_kind == "from_start" else "declared_continuation_window",
        "steps": steps if steps is not None else settings.get("steps"),
        "max_updates": max_updates if max_updates is not None else settings.get("max_updates"),
        "environment": deepcopy(environment or {}),
        "reward_policy": deepcopy(reward_policy),
        "training_process": "original_full_world_model_imagination_actor_value_learner",
        "collector_profile": "source_full_learner_synchronous_seeded_collection_v1",
        "implementation_sha256": _implementation_identity(),
        "environment_profile": deepcopy(config.get("environment", {})),
        "observation_profile": {key: deepcopy(config.get("episode", {}).get(key))
                                for key in ("image_size", "action_count")},
        "optimizer_state_required": True,
        "preserve_source_batch_and_train_ratio": True,
    }
    # Family is scheduling metadata, not part of the scientific identity.
    scientific = deepcopy(job)
    if origin_kind == "continuation":
        scientific["origin"] = {**deepcopy(origin),
            "source_training_manifest": manifest_identity(origin.get("source_training_manifest")),
            "replay_manifest": manifest_identity(origin.get("replay_manifest"))}
    job["training_instance_id"] = digest(scientific)
    job["job_family"] = family
    job["scientific_identity"] = scientific
    return job


class NativeAssetManager:
    """Bounded creation and exact reuse of genuine Dreamer learning artifacts."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.settings = native_learning_settings(ctx.config)
        self.root = Path(ctx.artifacts) / "native_learning"
        self.root.mkdir(parents=True, exist_ok=True)
        self.new_jobs = 0
        self.external_assets = {}
        manifest = self.settings.get("saved_assets_manifest")
        if manifest:
            if isinstance(manifest, dict):
                value, base = manifest, Path.cwd()
            else:
                manifest_path = Path(manifest)
                if not manifest_path.is_file():
                    raise PendingNativeArtifact("The selected saved-native-assets manifest is unavailable.",
                                                requirement={"path": str(manifest_path)})
                value, base = json.loads(manifest_path.read_text()), manifest_path.parent
            for entry in value.get("assets", []):
                receipt = entry.get("receipt")
                if receipt is None:
                    path = Path(entry["native_receipt"])
                    path = path if path.is_absolute() else base / path
                    if not path.is_file():
                        raise PendingNativeArtifact("A declared saved native receipt is unavailable.", requirement={"path": str(path)})
                    if entry.get("receipt_sha256") and sha256(path.read_bytes()).hexdigest() != entry["receipt_sha256"]:
                        raise RuntimeError("Imported native receipt hash mismatch")
                    receipt = json.loads(path.read_text())
                    receipt.setdefault("artifact_directory", str(path.parent))
                identifier = receipt.get("training_instance_id")
                if not identifier or receipt.get("scientific_identity") is None:
                    raise RuntimeError("Imported native assets need full scientific identity; filename similarity is insufficient")
                if identifier in self.external_assets and self.external_assets[identifier] != receipt:
                    raise RuntimeError("Conflicting saved native assets for one training identity")
                self.external_assets[identifier] = receipt

    def _directory(self, job):
        return self.root / job["training_instance_id"]

    def lookup(self, job):
        directory = self._directory(job)
        path = directory / "native_receipt.json"
        if path.exists():
            receipt = json.loads(path.read_text())
        else:
            receipt = self.external_assets.get(job["training_instance_id"])
            if receipt is None:
                return None
            directory = Path(receipt.get("artifact_directory", directory))
        if receipt.get("training_instance_id") != job["training_instance_id"]:
            raise RuntimeError("Native receipt identity mismatch; refusing conflicting history")
        if receipt.get("scientific_identity") != job["scientific_identity"]:
            raise RuntimeError("A native cache hit has incompatible scientific provenance")
        if receipt.get("status") != "completed":
            return None
        if receipt.get("development_fixture") and not self.ctx.config.get("development_fixture"):
            raise RuntimeError("Development learning artifacts cannot be production subjects")
        staged = receipt.get("staged_manifest")
        if not isinstance(staged, dict):
            raise RuntimeError("Completed learning receipt lacks a real checkpoint manifest")
        # The backend verifies learned tensor identity when loading. This cheap
        # hit checks immutable receipt identity, without rehashing giant weights.
        return {**receipt, "reused": True, "artifact_directory": str(directory)}

    def ensure(self, job):
        existing = self.lookup(job)
        if existing is not None:
            self.ctx.heartbeat(phase="native_reuse", training_instance_id=job["training_instance_id"],
                               reused=True, independent_block=job["independent_block"])
            return existing
        settings = self.settings
        # This applies to every learner consumer, including F-Oracle policy
        # instances and AlphaTest restarts. Enabling a larger invocation cap
        # must not silently expand validate_first beyond its declared block.
        # Exact completed imports are still reusable before this creation gate.
        selected_blocks = set(map(int, settings.get("blocks_this_invocation", [1])))
        if any(block < 1 for block in selected_blocks):
            raise ValueError("Selected independent training blocks must be positive")
        if int(job["independent_block"]) not in selected_blocks:
            raise PendingNativeArtifact(
                "This independent learning block is outside the declared invocation selection; its exact completed artifact may still be reused.",
                job["training_instance_id"], {"independent_block": job["independent_block"],
                                            "blocks_this_invocation": sorted(selected_blocks),
                                            "scientific_identity": job["scientific_identity"]})
        execution = self.ctx.config.get("execution", {})
        if (int(execution.get("worker_count", 1)) > 1
                and int(execution.get("worker_index", 0)) != int(execution.get("preparation_worker_index", 0))):
            raise PendingNativeArtifact(
                "Shared native preparation is owned by the declared preparation worker; import/reuse its immutable completed artifact.",
                job["training_instance_id"], {"preparation_worker_index": int(execution.get("preparation_worker_index", 0)),
                                            "scientific_identity": job["scientific_identity"]})
        directory = self._directory(job)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "prospective_job.json", job)
        if not settings.get("allow_new_learning", False):
            raise PendingNativeArtifact(
                "No exact matching native receipt is linked; new learning is disabled in this invocation. This is not native incompatibility or proof that source assets are absent.",
                job["training_instance_id"], {**job, 'blocker_attribution': 'new_learning_disabled_in_invocation',
                                            'new_learning_enabled': False})
        allowed_ids = set(settings.get("allowed_training_job_ids", []))
        allowed_families = set(settings.get("allowed_job_families", []))
        if job["training_instance_id"] not in allowed_ids and job["job_family"] not in allowed_families:
            raise PendingNativeArtifact("This unique native job is outside the enabled workload plan.",
                                        job["training_instance_id"], job)
        session_budget = getattr(self.ctx, "session_budget", None)
        new_count = session_budget.get("new_learning_jobs", 0) if session_budget is not None else self.new_jobs
        if new_count >= int(settings.get("max_new_jobs_this_invocation", 1)):
            raise PendingNativeArtifact("The declared new-learning job cap has been reached.",
                                        job["training_instance_id"], job)
        if not isinstance(job.get("steps"), int) or job["steps"] <= 0:
            raise PendingNativeArtifact("A positive native physical-step exposure must be declared before learning.",
                                        job["training_instance_id"], job)
        if not isinstance(job.get("max_updates"), int) or job["max_updates"] <= 0:
            raise PendingNativeArtifact("A positive native optimizer-update cap must be declared before learning.",
                                        job["training_instance_id"], job)
        if job["origin_kind"] == "continuation" and not job["origin"].get("source_training_manifest"):
            raise PendingNativeArtifact("Exact continuation requires the original full learner/checkpoint state manifest.",
                                        job["training_instance_id"], job)
        if job["origin_kind"] == "continuation" and not job["origin"].get("replay_manifest"):
            raise PendingNativeArtifact("Exact continuation requires compatible replay/data-stream evidence.",
                                        job["training_instance_id"], job)
        if not hasattr(self.ctx.subject, "run_learning_job"):
            raise PendingNativeArtifact("Restored source version has no verified full-learner bridge.",
                                        job["training_instance_id"], job)
        resume_path = directory / "learning_progress.json"
        resume = json.loads(resume_path.read_text()) if resume_path.exists() else None
        self.new_jobs += 1
        if session_budget is not None:
            session_budget["new_learning_jobs"] = new_count + 1
        started = time.perf_counter()
        self.ctx.heartbeat(phase="native_learning", training_instance_id=job["training_instance_id"],
                           declared_steps=job["steps"], declared_updates=job["max_updates"],
                           independent_block=job["independent_block"], reused=False)
        # Native evaluations may leave a derived checkpoint resident. Learner
        # construction must use the immutable historical configuration/origin,
        # not whichever mutant happened to be evaluated most recently.
        if hasattr(self.ctx, "_subject_for"):
            self.ctx._subject_for("clean")
        cost = getattr(self.ctx, "cost", None)
        with cost.scope("native_learning") if cost is not None else nullcontext():
            result = self.ctx.subject.run_learning_job(job, directory, heartbeat=self.ctx.heartbeat,
                                                       resume_manifest=resume)
        if not isinstance(result, dict):
            raise RuntimeError("The full learner did not return a learning receipt")
        if result.get("status") != "completed":
            atomic_json(directory / "learning_progress.json", result)
            raise PendingNativeArtifact(result.get("reason", "Native learning has an incomplete dependency"),
                                        job["training_instance_id"], job)
        if not isinstance(result.get("staged_manifest"), dict):
            raise RuntimeError("Native learning finished without a verifiable checkpoint")
        if result.get("optimizer_updates", 0) <= 0:
            raise RuntimeError("No genuine full-learner update was recorded")
        receipt = {**result, "scientific_identity": job["scientific_identity"],
                   "training_instance_id": job["training_instance_id"],
                   "training_seed": job["training_seed"],
                   "independent_block": job["independent_block"],
                   "origin_kind": job["origin_kind"], "exposure_window": job["exposure_window"],
                   "native_wall_seconds_observed": float(time.perf_counter() - started),
                   "artifact_directory": str(directory), "reused": False}
        atomic_json(directory / "native_receipt.json", receipt)
        return receipt


def learning_plan(config, subject_identity):
    """Exact unique jobs for fixed native prerequisites; adaptive frontiers bounded separately."""
    settings = native_learning_settings(config)
    frameworks = config.get("frameworks", {})
    jobs = {}

    def add(job, consumer):
        key = job["training_instance_id"]
        if key not in jobs:
            jobs[key] = {**job, "consumers": [], "estimated_seconds": None,
                         "estimate_basis": "unknown_until_restored_subject_profile",
                         "peak_RAM_bytes": None, "disk_bytes": None,
                         "required_external_artifacts": []}
        if consumer not in jobs[key]["consumers"]:
            jobs[key]["consumers"].append(consumer)

    block_count = int(settings["training_blocks"])
    if block_count < 2:
        raise ValueError("Native population procedures need at least two independent blocks; default is ten")
    for block in range(1, block_count + 1):
        original = base_job(config, subject_identity, block=block)
        for framework in ("RLMutation", "μPRL"):
            add(original, framework)
            for operator in frameworks.get(framework, {}).get("operators", []):
                kwargs = {}
                if operator.get("operator") == "NEI" and settings.get("steps") and settings.get("max_updates"):
                    fraction = float(operator["fraction"])
                    kwargs = {"steps": max(1, int(settings["steps"] * fraction)),
                              "max_updates": max(1, int(settings["max_updates"] * fraction))}
                add(base_job(config, subject_identity, block=block, operators=[operator], **kwargs), framework)
    return {
        "schema_version": "native_workload_v1", "unique_fixed_learning_jobs": list(jobs.values()),
        "unique_fixed_job_count": len(jobs), "independent_training_blocks": block_count,
        "tester_repetitions_do_not_multiply_preparation": True,
        "exact_original_jobs_shared_between_frameworks": True,
        "reused_artifact_does_not_create_new_independent_block": True,
        "weights_only_noise_is_not_a_learning_operator_substitute": True,
        "native_origin": settings["origin_kind"],
        "exposure_interpretation": settings["exposure_label"],
        "native_step_budget": settings["steps"], "native_optimizer_update_cap": settings["max_updates"],
        "new_learning_enabled": bool(settings["allow_new_learning"]),
        "adaptive_dependencies": {
            "AlphaTest": {"kind": "bounded_frontier_continuations", "requires_baseline_precondition": True,
                          "maximum_points": frameworks.get("AlphaTest", {}).get("max_search_points", 12),
                          "independent_continuations_per_point": frameworks.get("AlphaTest", {}).get("adaptation_restarts", 3)},
            "F-Oracle": {"kind": "fuzzy_reward_policy_learning", "policies": frameworks.get("F-Oracle", {}).get("intended_policies", 10),
                         "policy_identity_known_after_reference_fit": True,
                         "requires_actual_ordered_learning_traces": True},
            "RLMutation_higher_order": {"kind": "post_first_order_nontrivial_selection",
                                         "automatically_launch": False},
        },
        "required_artifacts_for_exact_continuation": ["source commit", "effective config", "learned weights",
                "optimizer state", "learner RNG", "normalizers/slow targets", "replay chunks", "data stream state"],
        "missing_artifact_interpretation": "Unavailable declared continuation evidence, not intrinsic native incompatibility; archive inventory is a recovery lead and must be authenticated before use.",
    }
