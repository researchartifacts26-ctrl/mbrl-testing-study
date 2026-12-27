"""Read-only foreign assets and explicitly identified MSU recovery for C.

Only missing, declared, unchanged-frozen RLMutation mutants may be trained in
the new handoff project. The successful guarded MSU asset stays in its original
recovery project under its own source and physical training identity. Neither
the old terminal error nor any old asset/index/journal is modified here.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import time
import uuid

import numpy as np
import pets_parallel as p
import pets_rlmutation_diagnostic as d
import pets_rl_c_assets as legacy
import pets_c_msu_recovery_v1 as recovery
from pets_revision import training as frozen_training
from pets_revision.persistence import CommitStore
from pets_revision.training import TrainingManager, canonical_request
from pets_revision.util import EvidenceError, PrerequisiteBlocked, plain

SCHEMA = "pets_c_explicit_recovery_asset_handoff_v1"
FAILED_ID = "e2a3c08769820c8ab0f870151e6e1df632a52b974a6a85ecf2a691af268a599f"
RECOVERED_ID = "99e4af0df285a3cd36d1e45c3e0edc61f7f4768fbebac9473d5cfe11018ab2e4"
RECOVERY_SOURCE_ID = "e954bdac55a77c0ae7855a8ef01515b7b10fe346fe57db0980f558dd776653c0"
RECOVERY_POLICY_ID = "7531d2d94cc491437dd36b649bd40077df77805350bff2d2aeb291c1f32c55c0"
RECOVERY_FILE_PINS = {
    "completion.json": "967d88bcd33ad8441fd78e85f34734e8416b3e8dd6ad8ca6d3639989c1d4c82e",
    "identity.json": "195ea23f64b0088b34fb5291d03dd673ffff04c15d39367c36f5f8fe4f7576cf",
    "runtime_binding.json": "f2e0e82c74f22bca1677e579889823205178a048ab2c59c8db07786914c443e3",
}
RECOVERY_HELPER_SHA = "e02bc5613f674da50b1b68fb11d41e6d82a3ceb52010b9ab206ac0e721e076ef"
_LOADED_SHA = p._sha(Path(__file__))
_FROZEN_TRAIN = TrainingManager._train


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def runtime_group(runtime):
    """Bind physical learner continuation; deliberately exclude host allocation."""
    gpu, hardware = runtime["gpu"], runtime["hardware"]
    capability = gpu.get("capability", gpu.get("compute_capability"))
    require(gpu.get("family") in {"A100_80GB", "A100_40GB", "L4", "T4"}
            and isinstance(capability, (list, tuple)) and len(capability) == 2,
            "A validated full-device GPU runtime is required")
    return {"gpu_family": gpu["family"], "capability": list(capability),
            "software": {k: copy.deepcopy(hardware[k]) for k in
                         ("python", "packages", "cuda_version", "torch_threads")},
            "precision": copy.deepcopy(runtime["precision"])}


def assert_no_error_records(sessions, invocations):
    """A native process-error receipt remains terminal without an outer marker."""
    errors = {"process_error", "error", "terminal_error", "blocked"}
    for row in [*sessions, *invocations]:
        require(row.get("status") not in errors,
                "A retained native error prohibits automatic retry, even without terminal.json")


def select_frozen_owner(tid, shared_original_ids, entries):
    """Choose one committed owner; never migrate an old partial learner."""
    for owner in ("A", "OLD_C"):
        entry = entries.get(owner)
        if entry is not None and entry.get("status") != "complete":
            raise PrerequisiteBlocked(
                "A prior owner retains an incomplete native identity; no duplicate training is allowed.",
                category="awaiting_explicit_asset_handoff",
                details={"training_instance_id": tid, "owner": owner, "status": entry.get("status")})
    if tid in set(shared_original_ids):
        require(entries.get("C") is None, "The handoff project cannot own a shared original")
        if entries.get("A") is None:
            raise PrerequisiteBlocked("Shared originals remain exclusively owned by A.",
                                      category="awaiting_A_original", details={"training_instance_id": tid})
    complete = [(owner, entries[owner]) for owner in ("A", "OLD_C", "C")
                if entries.get(owner) is not None and entries[owner].get("status") == "complete"]
    if complete:
        require(all(entry == complete[0][1] for _, entry in complete),
                "Conflicting complete executions share one frozen native identity")
        require(entries.get("C") is None or entries["C"].get("status") == "complete",
                "A new partial learner conflicts with a foreign complete native identity")
        return complete[0][0], complete[0][1], [owner for owner, _ in complete[1:]]
    return ("C", entries["C"], []) if entries.get("C") is not None else (None, None, [])


def recovery_alias(logical_spec, physical_spec):
    """The sole allowed alias changes source/policy, never the physical ID."""
    require(p._digest(logical_spec) == FAILED_ID, "Only the exact failed MSU block10 may be aliased")
    require(p._digest(physical_spec) == RECOVERED_ID
            and physical_spec.get("source_id") == RECOVERY_SOURCE_ID
            and physical_spec.get("numerical_training_policy_id") == RECOVERY_POLICY_ID,
            "The recovered physical learner/source/policy is not the reviewed successful asset")
    expected = recovery.derive_spec(logical_spec, RECOVERY_POLICY_ID, RECOVERY_SOURCE_ID)
    require(expected == physical_spec, "The recovery alias changes undeclared scientific fields")
    return {"schema": SCHEMA, "logical_training_instance_id": FAILED_ID,
            "physical_training_instance_id": RECOVERED_ID,
            "physical_learner_source_id": RECOVERY_SOURCE_ID,
            "numerical_training_policy_id": RECOVERY_POLICY_ID,
            "relationship": "explicit replacement in new population; not original-asset equivalence",
            "original_failed_asset_retained": True, "old_prefix_imported": False}


class _ReadOnlyForeignManager(legacy._ReadOnlyManager):
    """Construction, safe inference loading and trace reading have no writes."""


class HandoffAssetBroker(legacy.RLAssetBroker):
    def __init__(self, config, baseline, core_source_id, heartbeat, profile,
                 original_project_root, extension_root, wrap_subject, execution_identity, *,
                 old_c_project_root, recovery_root, old_execution_identity, runtime_getter,
                 before_training=None):
        self._initializing = True
        super().__init__(config, baseline, core_source_id, heartbeat, profile,
                         original_project_root, extension_root, wrap_subject, execution_identity)
        self.handoff_code_sha = _LOADED_SHA
        self.old_project = p._absolute(old_c_project_root)
        self.old_extension = p._absolute(self.old_project / "rlmutation_guarded_v1")
        self.recovery_root = p._absolute(recovery_root)
        self.recovery_project = p._absolute(self.recovery_root / "production")
        for root in (self.old_project, self.recovery_root):
            p._separate(self.project, root)
            p._separate(self.original, root)
        p._separate(self.old_project, self.recovery_root)
        self.old_execution_identity = copy.deepcopy(old_execution_identity)
        require(self.old_execution_identity.get("execution_id") == p._digest({
            k: v for k, v in self.old_execution_identity.items() if k != "execution_id"}),
            "Old C execution identity is not canonical")
        self.runtime_getter, self.before_training = runtime_getter, before_training
        old_config = copy.deepcopy(config)
        old_config.project_root, old_config.learning_enabled = str(self.old_project), False
        recovered_config = copy.deepcopy(config)
        recovered_config.project_root, recovered_config.learning_enabled = str(self.recovery_project), False
        self.old_reader = _ReadOnlyForeignManager(old_config, baseline, core_source_id, heartbeat, profile)
        self.recovered_reader = _ReadOnlyForeignManager(recovered_config, baseline, RECOVERY_SOURCE_ID, heartbeat, profile)
        self.readers = {"A": self.reader, "OLD_C": self.old_reader,
                        "RECOVERY": self.recovered_reader, "C": self.manager}
        self.roots = {"A": self.original, "OLD_C": self.old_project,
                      "RECOVERY": self.recovery_project, "C": self.project}
        self._initializing = False
        self._recovery_verified = False
        self.recovery_metadata = self._recovery_metadata()
        self.refresh()

    def _check_code(self):
        require(p._sha(Path(__file__)) == self.handoff_code_sha
                and p._sha(Path(legacy.__file__)) == self.code_sha
                and p._sha(Path(recovery.__file__)) == RECOVERY_HELPER_SHA,
                "A loaded asset/recovery helper changed on disk; use a fresh runtime")
        require(TrainingManager._train is _FROZEN_TRAIN,
                "Frozen training function was replaced; new native learners are not permitted")

    def _recovery_metadata(self):
        self._check_code()
        rows = {}
        for filename, expected in RECOVERY_FILE_PINS.items():
            path = p._absolute(self.recovery_root / filename)
            require(path.is_file() and p._sha(path) == expected,
                    "Reviewed recovery metadata differs: " + filename)
            rows[filename] = recovery._read_sealed(path)
        identity, completion = rows["identity.json"], rows["completion.json"]
        require(identity == completion.get("identity")
                and identity.get("original_project") == str(self.original)
                and identity.get("old_c_project") == str(self.old_project)
                and identity.get("recovery_root") == str(self.recovery_root)
                and identity.get("source_scientific_config_id") == self.config.scientific_id
                and identity.get("source_id") == RECOVERY_SOURCE_ID
                and identity.get("training_instance_id") == RECOVERED_ID,
                "The successful recovery belongs to another source project or study")
        alias = recovery_alias(self._allowed[FAILED_ID], identity["effective_request"])
        require(completion.get("status") == "RECOVERED_ASSET_READY_FOR_EXPLICIT_C_HANDOFF"
                and completion.get("old_failure_retained") is True
                and completion.get("old_results_unchanged") is True
                and completion.get("original_prefix_imported") is False
                and completion.get("C_population_complete") is False
                and rows["runtime_binding.json"] == completion.get("runtime_group"),
                "The pinned recovery is not a completed, separately identified handoff asset")
        require(not (self.recovery_root / "terminal.json").exists(),
                "A recovery terminal error conflicts with the successful handoff")
        old_terminal = p._absolute(self.old_extension / "training_failures" / FAILED_ID / "terminal.json")
        old_invocation = p._absolute(self.old_extension / "training_invocations" / FAILED_ID /
                                    recovery.OLD_INVOCATION_ID / "invocation.json")
        require(p._sha(old_terminal) == recovery.EVIDENCE_HASHES["terminal.json"]
                and p._sha(old_invocation) == recovery.EVIDENCE_HASHES["invocation.json"],
                "Retained original failure/invocation evidence changed")
        original = d._read_completed_report(old_invocation.parent, old_invocation.name)
        require(original["effective_request"] == self._allowed[FAILED_ID],
                "Original failed learner no longer matches its logical request")
        invocation_path = p._absolute(completion["last_invocation_receipt"])
        require(invocation_path.parent == self.recovery_root / "invocations"
                and p._sha(invocation_path) == completion["last_invocation_sha256"],
                "Recovery creation-cost invocation receipt differs")
        invocation = p._read(invocation_path)
        require(invocation.get("identity") == identity and invocation.get("status") == "complete"
                and invocation.get("runtime_before") == invocation.get("runtime_after")
                and runtime_group(invocation["runtime_before"]) == rows["runtime_binding.json"],
                "Recovery creation runtime/cost evidence is inconsistent")
        return {"identity": identity, "completion": completion, "alias": alias,
                "logical_request": copy.deepcopy(original["requested"]),
                "invocation": invocation,
                "protected_files": {str(self.recovery_root / name): sha for name, sha in RECOVERY_FILE_PINS.items()} |
                    {str(old_terminal): recovery.EVIDENCE_HASHES["terminal.json"],
                     str(old_invocation): recovery.EVIDENCE_HASHES["invocation.json"],
                     str(invocation_path): completion["last_invocation_sha256"]}}

    def refresh(self):
        if getattr(self, "_initializing", False):
            return super().refresh()
        for owner, reader in self.readers.items():
            require(owner == "C" or p._absolute(reader.index_path).is_file(),
                    "A required immutable foreign native index is missing; it is not an empty project")
            reader.index = legacy._read_index(reader.index_path)
        permitted_new = set(self._allowed) - set(self.shared_original_ids.values()) - {FAILED_ID}
        require(set(self.manager.index["assets"]).issubset(permitted_new),
                "New handoff project contains an undeclared/shared/recovered learner identity")
        for tid, entry in self.manager.index["assets"].items():
            self._check_entry(tid, entry)
            require(not entry.get("prefix_reuse"),
                    "Declared RLMutation FOM/HOM requests are full-training jobs, not NEI prefixes")
        require(set(self.recovered_reader.index["assets"]) == {RECOVERED_ID},
                "Recovery production index contains another learner or lost the recovered asset")
        return self.inventory(refresh=False)

    def _check_entry(self, tid, entry):
        super()._check_entry(tid, entry)
        requested = entry.get("requested")
        require(isinstance(requested, dict)
                and canonical_request(requested, self.config, self.core_source_id, self.baseline) == self._allowed[tid],
                "Frozen native requested/effective identity differs")

    def _logical(self, request):
        effective = canonical_request(request, self.config, self.core_source_id, self.baseline)
        tid = p._digest(effective)
        require(tid in self._allowed and effective == self._allowed[tid],
                "Only the declared original/FOM/HOM requests may enter the handoff")
        return tid, effective

    def _selected_handoff(self, logical_tid):
        if logical_tid == FAILED_ID:
            for owner in ("A", "C"):
                require(logical_tid not in self.readers[owner].index["assets"],
                        "Another owner conflicts with the exact failed logical MSU identity")
            old = self.old_reader.index["assets"].get(logical_tid)
            if old is not None:
                self._check_entry(logical_tid, old)
                require(old.get("status") != "complete", "Old failed MSU was silently promoted to complete")
            entry = self.recovered_reader.index["assets"].get(RECOVERED_ID)
            require(entry is not None and entry.get("status") == "complete"
                    and entry.get("training_instance_id") == RECOVERED_ID
                    and entry.get("source_id") == RECOVERY_SOURCE_ID
                    and entry.get("effective_request") == self.recovery_metadata["identity"]["effective_request"],
                    "The explicit recovered MSU asset is missing/incomplete/changed")
            return "RECOVERY", RECOVERED_ID, entry, []
        entries = {owner: self.readers[owner].index["assets"].get(logical_tid)
                   for owner in ("A", "OLD_C", "C")}
        old_marker = p._absolute(self.old_extension / "training_failures" / logical_tid / "terminal.json")
        if old_marker.exists():
            failure = d._read_completed_report(old_marker.parent, old_marker.name)
            require(failure.get("training_instance_id") == logical_tid
                    and failure.get("execution_identity") == self.old_execution_identity,
                    "A retained old native error has a foreign identity")
            raise PrerequisiteBlocked("A retained old C error cannot be retried under the new handoff project.",
                category="recorded_native_training_error", details={"training_instance_id": logical_tid,
                    "failure_receipt": str(old_marker), "error": failure.get("error")})
        for owner in ("A", "OLD_C"):
            path = p._absolute(self.roots[owner] / p._NATIVE_REL / logical_tid)
            if entries[owner] is None and path.exists():
                raise PrerequisiteBlocked("Foreign native files exist without an index entry; no new duplicate is allowed.",
                    category="unindexed_foreign_native_asset", details={"training_instance_id": logical_tid,
                        "owner": owner, "path": str(path)})
        for entry in entries.values():
            if entry is not None:
                self._check_entry(logical_tid, entry)
        owner, entry, duplicates = select_frozen_owner(logical_tid, self.shared_original_ids.values(), entries)
        return owner, logical_tid, entry, duplicates

    def resolve_request_identity(self, request):
        logical_tid, _ = self._logical(request)
        self.refresh()
        owner, physical_tid, entry, duplicates = self._selected_handoff(logical_tid)
        return {"logical_training_instance_id": logical_tid, "physical_training_instance_id": physical_tid,
                "owner": owner, "status": entry.get("status") if entry else "missing",
                "source_id": entry.get("source_id") if entry else self.core_source_id,
                "duplicate_owners": duplicates,
                "handoff_alias": copy.deepcopy(self.recovery_metadata["alias"]) if logical_tid == FAILED_ID else None}

    def inventory(self, refresh=True):
        if getattr(self, "_initializing", False):
            return super().inventory(refresh=refresh)
        if refresh:
            for reader in self.readers.values():
                reader.index = legacy._read_index(reader.index_path)
        return {"schema": SCHEMA, "shared_original_producer": str(self.original),
                "read_only_old_C_project": str(self.old_project), "new_mutant_producer": str(self.project),
                "recovered_MSU_alias": copy.deepcopy(self.recovery_metadata["alias"]),
                "shared_originals": [{"training_block": block, "training_instance_id": tid,
                    "A_status": self.reader.index["assets"].get(tid, {}).get("status", "not_present")}
                    for block, tid in sorted(self.shared_original_ids.items())],
                "complete_declared_assets_by_owner": {owner: sum(
                    tid in self._allowed and entry.get("status") == "complete"
                    for tid, entry in reader.index["assets"].items())
                    for owner, reader in self.readers.items() if owner != "RECOVERY"},
                "recovered_asset_complete": self.recovered_reader.index["assets"].get(RECOVERED_ID, {}).get("status") == "complete",
                "new_training_invocations_this_session": self.new_jobs,
                "consumed_asset_receipts": [str(v) for _, v in sorted(self._consumed.items())]}

    def _cost_receipts(self, owner, tid):
        if owner == "RECOVERY":
            completion = self.recovery_metadata["completion"]
            return [{"path": completion["last_invocation_receipt"], "sha256": completion["last_invocation_sha256"],
                     "status": "complete", "runtime": self.recovery_metadata["invocation"]["runtime_before"],
                     "unobserved_tail_possible": False}]
        if owner not in {"OLD_C", "C"}:
            return []
        extension = self.old_extension if owner == "OLD_C" else self.extension_root
        expected_execution = self.old_execution_identity if owner == "OLD_C" else self.execution_identity
        paths = sorted((extension / "training_invocations" / tid).glob("*/invocation.json"))
        require(len(paths) <= 128, "Native invocation receipt count exceeds the explicit audit cap")
        rows = []
        for path in paths:
            path = p._absolute(path)
            marker = path.with_suffix(".sha256.json")
            if marker.exists():
                value = d._read_completed_report(path.parent, path.name)
            else:
                value = p._read(path)
                require(value.get("status") == "started" and value.get("unobserved_tail_possible") is True,
                        "An unsealed native invocation is neither a retained interrupted tail nor a valid completion")
            require(value.get("training_instance_id") == tid
                    and value.get("core_learner_source_id") == self.core_source_id
                    and value.get("execution_identity") == expected_execution,
                    "Native creation receipt has a foreign source or execution")
            rows.append({"path": str(path), "sha256": p._sha(path), "status": value.get("status"),
                         "runtime": value.get("runtime"),
                         "invocation_sealed": marker.exists(),
                         "unobserved_tail_possible": value.get("unobserved_tail_possible", True)})
        require(any(row["status"] == "complete" for row in rows),
                "A C-created completed native asset lacks its completed creation receipt")
        assert_no_error_records([], rows)
        return rows

    def _inherited_audit(self, owner, tid, entry):
        if owner not in {"A", "OLD_C"}:
            return None
        old_owner = "A" if owner == "A" else "C"
        path = p._absolute(self.old_extension / "asset_references" / (old_owner + "_" + tid + ".json"))
        if not path.exists():
            return None
        value = d._read_completed_report(path.parent, path.name)
        require(value.get("schema") == legacy.BROKER_PROTOCOL
                and value.get("execution_identity") == self.old_execution_identity
                and value.get("core_learner_source_id") == self.core_source_id
                and value.get("owner") == old_owner and value.get("owner_project_root") == str(self.roots[owner])
                and value.get("training_instance_id") == tid and value.get("entry") == entry
                and value.get("verification") == "full_frozen_native_dependency_and_safe_weights_audit"
                and value.get("dependency_entries", {}).get(tid) == entry
                and set(value.get("dependency_entries", {})) == set(value.get("asset_trees", {})),
                "The inherited old full-audit receipt has a foreign identity or incomplete closure")
        for pointer in value.get("cost_ownership", {}).get("C_creation_invocation_receipts", []):
            candidate = p._absolute(pointer["path"])
            require(owner == "OLD_C" and self.old_extension / "training_invocations" / tid in candidate.parents
                    and p._sha(candidate) == pointer["sha256"], "An inherited creation-cost receipt changed")
        return {"path": str(path), "sha256": p._sha(path), "value": value}

    def _verify_selected_files(self, owner, dependency_entries):
        """Current index/manifest/final-snapshot/export checks; no unpickling."""
        reader, root = self.readers[owner], self.roots[owner]
        index = legacy._read_index(reader.index_path)["assets"]
        expected_source = RECOVERY_SOURCE_ID if owner == "RECOVERY" else self.core_source_id
        for tid, entry in dependency_entries.items():
            require(index.get(tid) == entry and entry.get("status") == "complete"
                    and entry.get("training_instance_id") == tid and entry.get("source_id") == expected_source
                    and p._digest(entry.get("effective_request")) == tid,
                    "An immutable dependency index entry changed")
            directory = p._absolute(root / p._NATIVE_REL / tid)
            require(p._read(p._absolute(directory / "manifest.json")) == entry,
                    "Native manifest/index entries disagree")
            pointer = entry["final_checkpoint"]
            snapshot = p._absolute(reader._artifact_path(tid, entry, pointer))
            require(p._sha(snapshot) == pointer["sha256"], "Selected native checkpoint bytes changed")
            weights = pointer["inference_weights"]
            path = p._absolute(reader._artifact_path(tid, entry, weights))
            require(p._sha(path) == weights["sha256"] and path.stat().st_size == weights["bytes"]
                    and weights.get("source_checkpoint_sha256") == pointer["sha256"],
                    "Selected native safe inference bytes/checkpoint binding changed")
            # _load additionally verifies exact NPZ metadata, parameter set,
            # shape, dtype and finiteness before any resident subject is returned.

    def _verify_asset(self, owner, tid, entry):
        key = (owner, tid)
        if key in self._verified:
            require(self._verified[key]["entry"] == entry,
                    "A verified native selection changed during this invocation")
            return self._verified[key]
        path = p._absolute(self.extension_root / "asset_references" / (owner + "_" + tid + ".json"))
        if path.exists():
            value = d._read_completed_report(path.parent, path.name)
            value["_receipt_path"] = str(path)
            self._verify_receipt(value)
            self._verified[key] = value
            return value
        if self.hb is not None:
            self.hb.update(phase="verifying_handoff_native_asset", training_instance_id=tid, asset_owner=owner)
        inherited = None
        if owner == "RECOVERY":
            verified = recovery._verify_completion(self.recovered_reader, RECOVERED_ID,
                self.recovery_metadata["identity"]["effective_request"])
            require(verified == self.recovery_metadata["completion"]["asset_verification"],
                    "Raw recovered artifact does not match the reviewed successful completion")
            self._recovery_verified = True
            dependencies, trees = {tid: copy.deepcopy(entry)}, None
            proof = {"kind": "full_guarded_recovery_completion_verification",
                     "completion_sha256": RECOVERY_FILE_PINS["completion.json"], "asset_verification": verified}
        else:
            inherited = self._inherited_audit(owner, tid, entry)
            if inherited:
                dependencies = inherited["value"]["dependency_entries"]
                trees = inherited["value"]["asset_trees"]
                proof = {"kind": "inherited_sealed_full_audit_plus_current_selected_files",
                         "path": inherited["path"], "sha256": inherited["sha256"],
                         "prior_verified_at": inherited["value"].get("verified_at"),
                         "unused_training_trace_and_checkpoint_trees_rehashed_now": False}
            else:
                dependencies, trees = d._asset_closure(self.roots[owner], tid, self.manifest)
                require(dependencies[tid] == entry, "Native index changed during full closure verification")
                proof = {"kind": "full_frozen_native_dependency_and_safe_weights_audit_now"}
        self._verify_selected_files(owner, dependencies)
        costs = self._cost_receipts(owner, tid)
        value = {"schema": SCHEMA, "execution_identity": self.execution_identity,
                 "owner": owner, "owner_project_root": str(self.roots[owner]),
                 "training_instance_id": tid, "entry": copy.deepcopy(entry),
                 "dependency_entries": dependencies, "asset_trees": trees,
                 "verification_proof": proof, "verified_at": p._now(),
                 "cost_ownership": {"creation_owner_project_root": str(self.roots[owner]),
                    "creation_wall_seconds": entry.get("wall_seconds"),
                    "creation_timing_missing_tail": entry.get("timing_missing_tail"),
                    "creation_invocation_receipts": costs, "consumer_load_is_new_training": False,
                    "hardware_timings_pooled": False},
                 "handoff_alias": copy.deepcopy(self.recovery_metadata["alias"]) if owner == "RECOVERY" else None}
        d._write_completed_report(path, value)
        value["_receipt_path"] = str(path)
        self._verify_receipt(value)
        self._verified[key] = value
        return value

    def _verify_receipt(self, value):
        owner, tid = value.get("owner"), value.get("training_instance_id")
        require(value.get("schema") == SCHEMA and value.get("execution_identity") == self.execution_identity
                and owner in self.roots and value.get("owner_project_root") == str(self.roots[owner]),
                "Native handoff reference has a foreign owner or execution identity")
        path = p._absolute(value["_receipt_path"])
        require(path == self.extension_root / "asset_references" / (owner + "_" + tid + ".json")
                and d._read_completed_report(path.parent, path.name) == {
                    k: v for k, v in value.items() if k != "_receipt_path"},
                "A sealed handoff reference changed")
        dependencies = value.get("dependency_entries", {})
        require(dependencies.get(tid) == value.get("entry"), "Handoff reference lacks its selected native entry")
        if owner == "RECOVERY":
            require(tid == RECOVERED_ID and value.get("handoff_alias") == self.recovery_metadata["alias"],
                    "Recovered asset was relabeled as the failed frozen asset")
            require(value.get("verification_proof") == {
                "kind": "full_guarded_recovery_completion_verification",
                "completion_sha256": RECOVERY_FILE_PINS["completion.json"],
                "asset_verification": self.recovery_metadata["completion"]["asset_verification"]},
                "Recovered handoff reference lost its pinned full verification")
            self._recovery_metadata()
            if not self._recovery_verified:
                actual = recovery._verify_completion(self.recovered_reader, RECOVERED_ID,
                    self.recovery_metadata["identity"]["effective_request"])
                require(actual == self.recovery_metadata["completion"]["asset_verification"],
                        "Recovered completion no longer matches its raw immutable asset")
                self._recovery_verified = True
        else:
            self._check_entry(tid, value["entry"])
            require(value.get("handoff_alias") is None and set(dependencies) == set(value.get("asset_trees") or {}),
                    "Frozen asset reference has an undeclared alias or incomplete dependency inventory")
            proof = value["verification_proof"]
            if proof["kind"] == "inherited_sealed_full_audit_plus_current_selected_files":
                inherited = self._inherited_audit(owner, tid, value["entry"])
                require(inherited is not None and inherited["path"] == proof["path"]
                        and inherited["sha256"] == proof["sha256"]
                        and inherited["value"]["dependency_entries"] == dependencies
                        and inherited["value"]["asset_trees"] == value["asset_trees"],
                        "Inherited full-audit lineage changed")
            else:
                require(proof["kind"] == "full_frozen_native_dependency_and_safe_weights_audit_now",
                        "Unrecognized frozen asset verification proof")
        self._verify_selected_files(owner, dependencies)
        actual_costs = self._cost_receipts(owner, tid)
        require(actual_costs == value["cost_ownership"]["creation_invocation_receipts"],
                "Native creation invocation/cost history changed")

    def verify_recovery_asset(self):
        self.refresh()
        owner, tid, entry, _ = self._selected_handoff(FAILED_ID)
        return self._verify_asset(owner, tid, entry)

    def _decorate(self, asset, logical_tid, owner, receipt=None, trained=False):
        result = {**asset, "reused": not trained, "training_executed_this_call": trained,
                  "physical_training_instance_id": asset["training_instance_id"],
                  "asset_owner": owner, "asset_owner_project_root": str(self.roots[owner]),
                  "learner_source_id": asset["manifest"]["source_id"],
                  "evaluation_execution_id": self.execution_id}
        if logical_tid == FAILED_ID:
            result.update(logical_request=copy.deepcopy(self.recovery_metadata["logical_request"]),
                          logical_request_id=FAILED_ID,
                          handoff_alias=copy.deepcopy(self.recovery_metadata["alias"]))
        if receipt:
            result["asset_reference_receipt"] = receipt["_receipt_path"]
        return result

    def assets(self):
        self.refresh()
        result = []
        present_ids = set().union(*(set(self.readers[owner].index["assets"]) for owner in ("A", "OLD_C", "C")))
        # Inventory only present logical IDs. Missing source-required HOMs are
        # checked by prepare when selected, not by thousands of Drive stat calls.
        for logical_tid in sorted((present_ids & set(self._allowed)) | {FAILED_ID}):
            try:
                owner, tid, entry, _ = self._selected_handoff(logical_tid)
            except PrerequisiteBlocked:
                continue
            if entry is None or entry.get("status") != "complete":
                continue
            reader = self.readers[owner]
            asset = {"training_instance_id": tid, "request": copy.deepcopy(entry["requested"]),
                     "manifest": copy.deepcopy(entry), "subject": None,
                     "training_trace": frozen_training._LazyTrainingTraces(reader.root, reader.source_id, tid, entry),
                     "training_starts": copy.deepcopy(entry.get("training_starts")),
                     "checkpoints": copy.deepcopy(entry.get("checkpoints", {})), "reused": True}
            result.append(self._decorate(asset, logical_tid, owner))
        return result

    def prepare_existing(self, request, consumer=None):
        return self._prepare(request, consumer=consumer, existing_only=True)

    def prepare(self, request, consumer=None):
        return self._prepare(request, consumer=consumer, existing_only=False)

    def _prepare(self, request, consumer=None, existing_only=False):
        self._check_code()
        logical_tid, effective = self._logical(request)
        self.refresh()
        owner, tid, entry, duplicates = self._selected_handoff(logical_tid)
        trained = False
        if owner in (None, "C"):
            self._check_own_error_history(tid)
        if entry is None or entry.get("status") != "complete":
            require(tid != FAILED_ID and logical_tid not in self.shared_original_ids.values(),
                    "The original/recovered target cannot be trained by the handoff broker")
            if existing_only:
                raise PrerequisiteBlocked("A required reused native asset is not complete; this read-only path will not train.",
                    category="missing_committed_handoff_asset", details={"training_instance_id": tid})
            self._before_train(request, effective, tid)
            jobs_before = self.manager.new_jobs
            self.manager.prepare(request, consumer=consumer)
            trained = self.manager.new_jobs > jobs_before
            self.refresh()
            owner, tid, entry, duplicates = self._selected_handoff(logical_tid)
            require(owner == "C" and entry.get("status") == "complete", "New native learner did not publish a complete asset")
        receipt = self._verify_asset(owner, tid, entry)
        for duplicate_owner in duplicates:
            other = self._verify_asset(duplicate_owner, tid, entry)
            require(receipt["dependency_entries"] == other["dependency_entries"]
                    and receipt["asset_trees"] == other["asset_trees"],
                    "Duplicate frozen identities do not have identical immutable evidence trees")
        reader = self.readers[owner]
        raw = reader.loaded.get(tid)
        if raw is None:
            raw = reader._load(tid, entry)
        key = (owner, tid)
        if key not in self._wrapped:
            self._wrapped[key] = self.wrap_subject(raw["subject"])
        raw = {**raw, "subject": self._wrapped[key]}
        self._consumed[key] = Path(receipt["_receipt_path"])
        return self._decorate(raw, logical_tid, owner, receipt, trained)

    def _own_history(self, tid):
        session_dir = p._absolute(self.manager.root / tid / "sessions")
        invocation_dir = p._absolute(self.extension_root / "training_invocations" / tid)
        session_paths = sorted(session_dir.glob("*.json"))
        invocation_paths = sorted(invocation_dir.glob("*/invocation.json"))
        require(len(session_paths) <= 128 and len(invocation_paths) <= 128,
                "Native error-history audit exceeded its bounded receipt count")
        sessions = [p._read(p._absolute(path)) for path in session_paths]
        invocations = [p._read(p._absolute(path)) for path in invocation_paths]
        for value in invocations:
            require(value.get("training_instance_id") == tid
                    and value.get("execution_identity") == self.execution_identity
                    and value.get("core_learner_source_id") == self.core_source_id,
                    "New-project native invocation has a foreign identity")
        return sessions, invocations

    def _check_own_error_history(self, tid):
        marker = p._absolute(self.extension_root / "training_failures" / tid / "terminal.json")
        if marker.exists():
            failure = d._read_completed_report(marker.parent, marker.name)
            require(failure.get("training_instance_id") == tid
                    and failure.get("execution_identity") == self.execution_identity,
                    "Retained new-training error marker has a foreign identity")
            raise PrerequisiteBlocked("Retained native training error: automatic retry is disabled.",
                category="recorded_native_training_error", details={"training_instance_id": tid,
                    "failure_receipt": str(marker), "error": failure.get("error")})
        assert_no_error_records(*self._own_history(tid))

    def _before_train(self, requested, effective, tid):
        self._check_code()
        require(tid in self._allowed and tid != FAILED_ID and tid not in self.shared_original_ids.values()
                and effective == self._allowed[tid] and p._digest(effective) == tid,
                "Only missing declared frozen mutants may be trained in the new project")
        self.refresh()
        require(all(tid not in self.readers[owner].index["assets"] for owner in ("A", "OLD_C")),
                "A foreign owner holds this identity; duplicate/migrated training is prohibited")
        directory = p._absolute(self.manager.root / tid)
        if directory.exists():
            require(directory.is_dir(), "New native learner path is not an ordinary directory")
            seen = 0
            # Only the selected NEW learner tree is inspected. Old projects and
            # the growing population are never recursively traversed here.
            for folder, directories, files in os.walk(directory, followlinks=False):
                for name in directories + files:
                    candidate = Path(folder) / name
                    seen += 1
                    require(seen <= 4096 and not candidate.is_symlink()
                            and (candidate.is_dir() or candidate.is_file()),
                            "New native learner tree contains an unsafe entry or exceeds its safety cap")
        self._check_own_error_history(tid)
        if self.before_training is not None:
            self.before_training(copy.deepcopy(requested), copy.deepcopy(effective), tid)

    def _resume_guard(self, tid, effective, group):
        directory = p._absolute(self.manager.root / tid)
        binding = p._absolute(self.extension_root / "training_runtime_bindings" / (tid + ".json"))
        sessions, invocations = self._own_history(tid)
        if binding.exists():
            saved = recovery._read_sealed(binding)
            require(saved == {"schema": SCHEMA, "training_instance_id": tid,
                              "execution_id": self.execution_id, "runtime_group": group},
                    "This learner must resume on its original GPU family/software/precision")
        else:
            require(not sessions and not invocations and tid not in self.manager.index["assets"]
                    and not (directory / "latest_checkpoint.json").exists()
                    and not (directory / "evidence/commit_manifest.json").exists(),
                    "Unbound partial learner exists; no implicit runtime migration or prefix import")
            recovery._sealed(binding, {"schema": SCHEMA, "training_instance_id": tid,
                                      "execution_id": self.execution_id, "runtime_group": group})
        assert_no_error_records(sessions, invocations)
        pointer_path = p._absolute(directory / "latest_checkpoint.json")
        store_path = p._absolute(directory / "evidence/commit_manifest.json")
        rows = []
        store = None
        if store_path.exists():
            store = CommitStore(directory / "evidence", {"kind": "native_training",
                "training_instance_id": tid, "source_id": self.core_source_id}, read_only=True)
            rows = list(store.records())
        if not pointer_path.exists():
            require(not rows, "Native durable episodes without a full checkpoint require explicit review")
            return {"mode": "fresh_frozen_native_training", "completed_episodes": 0}
        pointer = p._read(pointer_path)
        rel = Path(pointer["path"])
        total = int(effective["warmup_episodes"]) + int(effective["episodes"])
        require(not rel.is_absolute() and ".." not in rel.parts
                and pointer.get("storage_training_instance_id") == tid
                and 0 < int(pointer["completed_episodes"]) <= total,
                "Invalid new-learner checkpoint owner or exposure")
        cp = p._absolute(directory / rel)
        require(cp.is_file() and p._sha(cp) == pointer["sha256"], "New-learner checkpoint bytes changed")
        completed = int(pointer["completed_episodes"])
        require([row.get("episode_index") for row in rows] in (list(range(completed)), list(range(completed + 1))),
                "New learner has a discontinuous or excessive uncheckpointed episode prefix")
        for row in rows:
            require(not row.get("process_error") and row.get("training_instance_id") == tid,
                    "New learner prefix contains a foreign or failed episode")
            require(all(np.isfinite(array).all() for array in store.read_trace(row).values()),
                    "New learner prefix contains nonfinite real traces")
        return {"mode": "resume_own_frozen_native_same_GPU_group", "completed_episodes": completed,
                "checkpoint_sha256": pointer["sha256"], "foreign_prefix_imported": False}

    def _run_frozen_train(self, manager, tid, requested, effective):
        self._before_train(requested, effective, tid)
        p.verify_frozen_source(self.manifest)
        current = self.runtime_getter()
        group = runtime_group(current)
        resumed = self._resume_guard(tid, effective, group)
        invocation_id = uuid.uuid4().hex
        directory = p._absolute(self.extension_root / "training_invocations" / tid / invocation_id)
        path = directory / "invocation.json"
        marker = p._absolute(self.extension_root / "training_failures" / tid / "terminal.json")
        receipt = {"schema": SCHEMA, "execution_identity": self.execution_identity,
                   "broker_sha256": self.handoff_code_sha, "training_instance_id": tid,
                   "owner_project_root": str(self.project), "core_learner_source_id": self.core_source_id,
                   "requested": plain(requested), "effective_request": effective,
                   "invocation_id": invocation_id, "started_at": p._now(), "status": "started",
                   "runtime": current, "runtime_group": group, "resume": resumed,
                   "training_policy": "unchanged_frozen_learner; not guarded_MSU_recovery",
                   "automatic_retry_allowed": False, "unobserved_tail_possible": True,
                   "cost_scope": "new C native invocation; do not add nested core session wall times"}
        p._atomic_json(path, receipt)
        begin = time.perf_counter()
        try:
            raw = _FROZEN_TRAIN(manager, tid, requested, effective)
            after = self.runtime_getter()
            require(runtime_group(after) == group, "Native runtime changed during training")
            receipt.update(status="complete", ended_at=p._now(),
                           observed_wall_lower_bound_seconds=time.perf_counter() - begin,
                           unobserved_tail_possible=False, runtime_after=after,
                           final_entry_sha256=p._digest(manager.index["assets"][tid]))
            d._write_completed_report(path, receipt)
            return raw
        except BaseException as error:
            interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
            receipt.update(status="interrupted" if interrupted else "error", ended_at=p._now(),
                           observed_wall_lower_bound_seconds=time.perf_counter() - begin,
                           unobserved_tail_possible=interrupted,
                           error={"type": type(error).__name__, "message": str(error)})
            if not interrupted:
                try:
                    receipt["error_capture"] = self._save_error_evidence(error, tid, path)
                except Exception as capture_error:
                    receipt["error_capture"] = {"captured": False, "reason": str(capture_error)}
            d._write_completed_report(path, receipt)
            if not interrupted:
                require(not marker.exists(), "Retained terminal marker will not be overwritten")
                d._write_completed_report(marker, {"schema": SCHEMA, "training_instance_id": tid,
                    "core_learner_source_id": self.core_source_id, "execution_identity": self.execution_identity,
                    "error": receipt["error"], "created_at": p._now(), "automatic_retry_allowed": False,
                    "native_asset_complete": False, "invocation_receipt": str(path),
                    "invocation_receipt_sha256": p._sha(path), "error_capture": receipt.get("error_capture"),
                    "process_error_is_not_mutant_kill": True})
            raise

    def verify_consumed(self):
        self._check_code()
        self._recovery_metadata()
        for key in self._consumed:
            self._verify_receipt(self._verified[key])
        p.verify_frozen_source(self.manifest)
        return {"verified_consumed_assets": len(self._consumed), "core_learner_source_id": self.core_source_id,
                "recovery_learner_source_id": RECOVERY_SOURCE_ID, "original_failed_asset_retained": True}
