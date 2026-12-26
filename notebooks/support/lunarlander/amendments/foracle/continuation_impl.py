"""Approved, fail-closed continuation of ONLY ten LunarLander F-Oracle units.

The original 1.0.1 learning algorithm and campaign unit driver are reused.
Only scheduling, explicit asset routing, provenance, and bounded monitoring
are added. No full review, budget amendment, original-asset replacement, or
recovery of a second damaged asset is attempted.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

import recovery_impl as r

VERSION = "foracle_targeted_continuation_v1"
REVIEW_SHA = "d9f4aec93daca9e5c55640320d1ee5df0a36a435b4414d79566c5de307d31b34"
RECOVERY_ENGINE_SHA = "06cb8d8054f60cc55d2da23f16d939911ea61f5032775061cefebd31882bad2e"
BRANCH_REL = "recovery/foracle_asset_74bb151f_isolated_v1"
CONTINUATION_REL = "recovery/foracle_continue_74bb151f_v1"
REVIEW_NAMES = {"result.json", "binding.json", "consumer_audit.json", "start.json",
                "runtime_proof.json", "runtime_precheck.json", "recovered_complete.json",
                "recovered_commit.json", "recovered_episode_boundaries.json"}
require = r.require


def read_review():
    raw = r.read_bytes(Path(__file__).with_name("reviewed_recovery.zip"), r.MIB)
    require(r.sha(raw) == REVIEW_SHA, "Reviewed recovery diagnostic payload changed.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(set(archive.namelist()) == REVIEW_NAMES and len(archive.namelist()) == len(REVIEW_NAMES),
                "Unexpected reviewed diagnostic members.")
        require(all(x.file_size <= r.MIB for x in archive.infolist()), "Oversized reviewed metadata.")
        review = {name: json.loads(archive.read(name)) for name in REVIEW_NAMES}
    result, binding = review["result.json"], review["binding.json"]
    require(result["status"] == "isolated_asset_recovered_not_published" and
            result["published_to_campaign"] is False and binding["published_to_campaign"] is False,
            "Not the approved isolated-recovery result.")
    require(binding["asset_id"] == r.ASSET and binding["engine_sha256"] == RECOVERY_ENGINE_SHA,
            "Recovery provenance differs.")
    require(r.sha(r.read_bytes(Path(r.__file__))) == RECOVERY_ENGINE_SHA,
            "Bundled recovery verifier changed.")
    return review


def select_config(config, local, rep=None):
    """Execution selectors only; caller separately checks scientific_config."""
    cfg = copy.deepcopy(config)
    cfg.update(mode="continue_campaign", frameworks=["F-Oracle"], stages=["testing"],
               selected_repetitions=[rep] if rep is not None else list(range(1, 11)),
               device="cuda", local_work_root=str(local / "subject"))
    cfg["native"]["active_training_blocks"] = list(range(1, 11))
    return cfg


def make_specs(config, subject_manifest, reference, learning, native):
    """Reproduce the pinned run_foracle policy derivation without running it."""
    import numpy as np
    settings = {**native.default_settings("F-Oracle"), **config.get("framework_settings", {}).get("F-Oracle", {})}
    require(settings["intended_policies"] == 3 and settings["reference_states"] == 6,
            "This continuation is only for the approved three-policy/six-state profile.")
    require(learning.learning_settings(config)["training_blocks"] == 10,
            "The declared training-block count differs.")
    jobs = {}
    for block in range(1, 11):
        seed = learning.seed_for(config["base_seed"], "native_training", block)
        for policy_index in range(3):
            rng = np.random.default_rng(learning.seed_for(seed, "fuzzy_policy", policy_index))
            policy = {"reference_states": reference["reference_states"], "scales": reference["scales"],
                      "intended_actions": rng.integers(0, 4, len(reference["reference_states"])).tolist(),
                      "state_threshold": settings["state_threshold"], "reward_scale": settings["reward_scale"],
                      "compliance_definition": "Algorithm_2_state_membership_selection; Eq9 ambiguity disclosed"}
            spec = learning.make_job_spec(subject_manifest, learning.learning_settings(config), seed, reward_policy=policy)
            key = spec["training_instance_id"]
            require(key not in jobs, "Unexpected duplicate F-Oracle job identity.")
            jobs[key] = {"training_block": block, "policy_index": policy_index, "spec": spec}
    require(len(jobs) == 30 and jobs[r.ASSET]["training_block"] == 3 and jobs[r.ASSET]["policy_index"] == 0,
            "The approved target is not block 3 / policy 0.")
    return jobs, settings


def make_route(review, jobs):
    binding, complete = review["binding.json"], review["recovered_complete.json"]
    body = {
        "schema": VERSION, "approval_scope": "User approved targeted F-Oracle routing and continuation; not a full campaign rerun",
        "study_fingerprint": r.FINGERPRINT, "base_source_id": r.BASE_SOURCE,
        "continuation_engine_sha256": r.sha(r.read_bytes(__file__)),
        "asset_guard_sha256": r.sha(r.read_bytes(Path(__file__).with_name("native_asset_guard.py"))),
        "reviewed_recovery_diagnostic_sha256": REVIEW_SHA,
        "recovery_binding_sha256": r.sha(r.canonical(binding)),
        "runtime_backend_identity": binding["recovery_runtime_identity"],
        "adapter_sha256": r.ADAPTER_SHA,
        "selection": {"framework": "F-Oracle", "repetitions": list(range(1, 11)), "training_blocks": list(range(1, 11)),
                      "stages": ["testing"], "worker_count": 1, "worker_index": 0, "budgets_unchanged": True},
        "allowed_jobs": {key: {"training_block": value["training_block"], "policy_index": value["policy_index"],
                               "spec_sha256": r.sha(r.canonical(value["spec"]))} for key, value in jobs.items()},
        "target": {"asset_id": r.ASSET, "original_relative_path": "native_assets/" + r.ASSET,
                   "routed_relative_path": BRANCH_REL + "/native_assets/" + r.ASSET,
                   "checkpoint_sha256": complete["checkpoint_sha256"],
                   "inference_weights_sha256": complete["inference_weights_sha256"],
                   "completion_sha256": r.sha(r.canonical(complete)),
                   "original_unavailable_checkpoint_sha256": binding["original_completion_claim"]["checkpoint_sha256"],
                   "original_missing_bytes_recovered": False, "origin": "regenerated_suffix_from_verified_checkpoint_000003"},
        "original_asset_files": binding["original_files"],
        "baseline_consumer_files": binding["original_consumer_files"],
        "target_recovery_cost_provenance": review["result.json"]["cost_provenance"],
        "limitations": ["Original asset remains unchanged and unavailable at its old completion pointer.",
                       "Routing is active only inside this dedicated continuation process.",
                       "New decision annotations are provenance, not a changed native oracle.",
                       "No universal numerical reproducibility or independent fault truth is claimed."]}
    return {**body, "route_id": r.sha(r.canonical(body))}


def exact_identity(unit, config, manifest):
    return {**unit, "task": config["task"], "study_id": config["study_id"],
            "study_fingerprint": r.FINGERPRINT, "subject_id": manifest["subject_id"],
            "source_id": r.BASE_SOURCE, "worker_assignment": {"worker_count": 1, "worker_index": 0}}


def bounded_envelope(path):
    import gzip
    from lunar_revision.io import unpack, digest
    raw = r.read_bytes(path, 4 * r.MIB)
    if str(path).endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            plain = stream.read(16 * r.MIB + 1)
        require(len(plain) <= 16 * r.MIB, "Oversized decompressed journal; nothing adopted.")
    else:
        plain = raw
    envelope = unpack(json.loads(plain))
    require(digest(envelope["payload"]) == envelope["sha256"], "Journal envelope checksum mismatch.")
    return envelope["payload"], raw


def verify_baseline_archive(root, review, cache=None, force=False):
    archive = root / BRANCH_REL / "original_consumers"
    files = review["binding.json"]["original_consumer_files"]
    cache_key = (str(root), r.sha(r.canonical(files)))
    if not force and cache is not None and cache.get("verified_archive") == cache_key:
        return archive
    for rel, expected in files.items():
        path = archive / r.relative_path(rel)
        require(r.sha(r.read_bytes(path, 4 * r.MIB)) == expected,
                "Preserved pre-continuation journal evidence differs: " + rel)
        # Mutable heads are expected to advance. Old immutable events/states and
        # the physical attempt ledger are not changed by this F-only continuation.
        if Path(rel).name not in {"commit.json.gz", "commit.previous.json.gz"}:
            require(r.sha(r.read_bytes(root / rel, 4 * r.MIB)) == expected,
                    "An original immutable journal or attempt ledger changed: " + rel)
    if cache is not None:
        cache["verified_archive"] = cache_key
    return archive


def read_finished_attempt_ledger(folder):
    """Read only: a started attempt needs its own evidence review, not repair."""
    path = folder / "physical_attempts.json.gz"
    if not path.exists():
        return path, None, None
    attempts, raw = bounded_envelope(path)
    require(isinstance(attempts, list) and all(isinstance(x, dict) for x in attempts), "Invalid physical attempt ledger.")
    require(not any(x.get("status") == "started" for x in attempts),
            "A prior physical attempt is unresolved. This F-Oracle continuation will not reconcile or reset it.")
    return path, attempts, raw


def asset_lineage(receipt):
    return {key: receipt[key] for key in ("training_instance_id", "asset_relative_path", "checkpoint_sha256",
            "inference_weights_sha256", "completion_sha256", "origin")}


def provenance_for(block, jobs, route, receipts):
    selected = sorted((job["policy_index"], key) for key, job in jobs.items() if job["training_block"] == block)
    require(len(selected) == 3, "Incorrect approved policy-family size.")
    return {"schema": VERSION, "route_id": route["route_id"],
            "runtime_backend_identity": route["runtime_backend_identity"],
            "assets": [asset_lineage(receipts[key]) for _, key in selected]}


def expected_row(block, rep, jobs, settings, route, receipts):
    from lunar_revision.native_learning import identity
    from lunar_revision.native_statistics import fuzzy_trend
    results = []
    selected = sorted((job["policy_index"], key, job) for key, job in jobs.items() if job["training_block"] == block)
    for _, key, job in selected:
        receipt = receipts[key]
        series = receipt["compliance_series"]
        trend = fuzzy_trend(series, int(settings["window"]), float(settings["convergence_epsilon"]))
        results.append({"policy_id": identity(job["spec"]["reward_policy"]), "training_instance_id": key,
                        "series": series, "trend": trend, "selected_step_counts": receipt["selected_step_counts"]})
    computed = all(item["trend"]["native_pass"] is not None for item in results)
    passing = sum(item["trend"]["native_pass"] is True for item in results) / len(results)
    covered = all(any(n > 0 for n in item["selected_step_counts"]) for item in results)
    return {"framework": "F-Oracle", "training_block": block, "claim": "learning_program_fuzzy_reward_compliance_trend",
            "unit": "independent_training_block_with_intended_policy_family", "policy_results": results,
            "passing_fraction": passing,
            "native_alarm": bool(passing < float(settings["passing_fraction"])) if computed and covered else None,
            "status": "computed" if computed and covered else "inconclusive_fuzzy_support_or_exposure",
            "truth": None, "truth_reason": "A short non-improving continuation is not independently established as a code defect",
            "origin": "verified_pretrained_continuation_window", "tester_repetition": rep,
            "continuation_provenance": provenance_for(block, jobs, route, receipts)}


def load_asset_receipts(continuation, route, jobs):
    receipts = {}
    for key, job in jobs.items():
        if job["training_block"] < 3:
            continue
        path = continuation / "asset_receipts" / (key + ".json")
        if path.exists():
            value = r.read_json(path)
            require(value.get("route_id") == route["route_id"] and value.get("training_instance_id") == key and
                    value.get("spec_sha256") == r.sha(r.canonical(job["spec"])), "Asset-use receipt binding differs.")
            receipts[key] = value
    return receipts


def audit_units(root, cfg, manifest, review, route, jobs, settings, receipts, first_use=False, baseline_cache=None):
    """Verify current heads, preserved prefixes, and only attributable suffixes.

    A committed decision ahead of the algorithm cursor is valid; the pinned
    ExperimentContext replays it. Orphan events/corrupt heads are NOT repaired.
    """
    from lunar_revision.config import planned_units
    from lunar_revision.io import digest
    from lunar_revision.persistence import UnitStore
    archive = verify_baseline_archive(root, review, baseline_cache)
    if first_use:
        for rel, expected in review["binding.json"]["original_consumer_files"].items():
            require(r.sha(r.read_bytes(root / r.relative_path(rel), 4 * r.MIB)) == expected,
                    "Original consumer evidence changed before first route use: " + rel)
    rows, snapshots = [], {}
    for unit in (u for u in planned_units(cfg) if u["framework"] == "F-Oracle"):
        folder = root / "units" / unit["unit_id"]
        ledger_rel = f"units/{unit['unit_id']}/physical_attempts.json.gz"
        require((folder / "physical_attempts.json.gz").exists() == (ledger_rel in review["binding.json"]["original_consumer_files"]),
                "An unexpected physical-attempt ledger appeared/disappeared; no new attempts are authorized.")
        read_finished_attempt_ledger(folder)
        baseline_folder = archive / "units" / unit["unit_id"]
        cached_unit = baseline_cache.get(unit["unit_id"]) if baseline_cache is not None else None
        if cached_unit is None:
            baseline, _ = bounded_envelope(baseline_folder / "commit.json.gz")
            baseline_state, _ = bounded_envelope(baseline_folder / r.relative_path(baseline["algorithm_state"]))
            if baseline_cache is not None:
                baseline_cache[unit["unit_id"]] = (baseline, baseline_state)
        else:
            baseline, baseline_state = cached_unit
        head, head_raw = bounded_envelope(folder / "commit.json.gz")
        identity = exact_identity(unit, cfg, manifest)
        require(head["identity"] == baseline["identity"] == identity, "F-Oracle unit identity differs.")
        require(len(head["events"]) <= 64 and head["events"][:len(baseline["events"])] == baseline["events"],
                "A F-Oracle original event prefix was replaced or exceeded the bounded audit.")
        if first_use:
            require(r.sha(head_raw) == review["binding.json"]["original_consumer_files"][f"units/{unit['unit_id']}/commit.json.gz"],
                    "F-Oracle records advanced before the routing amendment. Review new records first.")
        # Before pinned methods read envelopes, bound every referenced input.
        if head.get("algorithm_state"):
            bounded_envelope(folder / r.relative_path(head["algorithm_state"]))
        store = UnitStore(folder, identity, readonly=True)
        # Equality with the explicitly verified CURRENT head prevents a fresh
        # fallback. A historical recovery annotation already present in that
        # verified head is evidence, not a new rollback by this continuation.
        require(store.head == head, "Current unit head could not be verified without rollback.")
        previous = folder / "commit.previous.json.gz"
        if previous.exists():
            prior, _ = bounded_envelope(previous)
            require(prior["identity"] == identity and head["events"][:len(prior["events"])] == prior["events"],
                    "Previous head is not a compatible prefix.")
        names = r.names_in(folder / "events", 64)
        require(names == {r.relative_path(e["path"]).name for e in head["events"]},
                "Unreferenced event files exist. Nothing was deleted or adopted.")
        for event in head["events"]:
            require(r.relative_path(event["path"]).parent == Path("events"), "Unsafe event reference.")
            bounded_envelope(folder / event["path"])
        store.verify(deep=True)
        state = store.algorithm_state()
        old_state = baseline_state["state"]
        require(state and state.get("reference") == old_state.get("reference") and state["reference"] is not None,
                "Saved fuzzy reference is missing or changed; no new calibration is authorized.")
        require([x["training_block"] for x in old_state["records"]] == [1, 2], "Unexpected reviewed starting blocks.")
        require(state["records"][:2] == old_state["records"], "Original block 1/2 results changed.")
        additions = []
        start = len(baseline["events"])
        for index in range(start, len(head["events"])):
            event = store.read(index)
            require(event.get("record_type") == "decision", "Unexpected new physical episode or event in this continuation.")
            block = index - start + 3
            require(block <= 10, "Duplicate or extra F-Oracle block decision.")
            expected = expected_row(block, unit["tester_rep"], jobs, settings, route, receipts)
            expected_event = {**expected, "decision_id": digest({"unit_identity": identity, "decision": expected})}
            require(event["decision"] == expected_event, "New F-Oracle decision is not attributable to the approved route/algorithm.")
            additions.append(expected)
        cursor = head["algorithm_cursor"]
        require(start <= cursor <= len(head["events"]), "Algorithm cursor moved behind the reviewed prefix.")
        require(state["records"] == old_state["records"] + additions[:cursor - start],
                "Algorithm state does not match the committed decision prefix.")
        for key in ("invocations", "timing_segments"):
            old = baseline.get(key, [])
            require(head.get(key, [])[:len(old)] == old, "Original timing/invocation history changed.")
        for invocation in head.get("invocations", [])[len(baseline.get("invocations", [])):]:
            require(invocation.get("hardware", {}).get("foracle_continuation_route_id") == route["route_id"],
                    "A different runner wrote this unit after the routing amendment.")
        complete = bool(head.get("complete"))
        if complete:
            summary = head.get("summary") or {}
            require(len(state["records"]) == 10 and cursor == len(head["events"]) and
                    summary.get("native_decisions") == state["records"] and summary.get("complete") is True and
                    summary.get("independent_training_blocks_complete") == 10,
                    "F-Oracle completion marker lacks all ten verified block decisions.")
        snapshots[f"units/{unit['unit_id']}/commit.json.gz"] = head_raw
        rows.append({**unit, "complete": complete, "recorded_blocks": [x["training_block"] for x in state["records"]],
                     "committed_decision_blocks": [1, 2] + list(range(3, 3 + len(additions))),
                     "algorithm_cursor": cursor, "event_count": len(head["events"]), "head_sha256": r.sha(head_raw),
                     "target_consumed": len(additions) > 0})
    require(len(rows) == 10, "Expected exactly ten F-Oracle units.")
    for rel, raw in snapshots.items():
        require(r.read_bytes(root / rel, 4 * r.MIB) == raw, "A concurrent writer changed the F-Oracle heads during audit.")
    return {"schema": VERSION, "units": rows, "complete_repetitions": sum(x["complete"] for x in rows),
            "route_id": route["route_id"], "new_physical_calibration_allowed": False}


def continuation_context(base, route, jobs, settings, receipts):
    class RoutedFOracleContext(base):
        def __init__(self, config, subject, store, progress, unit, study_root):
            from lunar_revision import context as context_module
            from lunar_revision.io import digest
            require(unit["framework"] == "F-Oracle" and unit["condition"] == "native_learning", "Non-F-Oracle execution refused.")
            state = store.algorithm_state()
            require(state and state.get("reference"), "Saved fuzzy reference required; no recollection.")
            path, attempts, raw = read_finished_attempt_ledger(store.root)
            original_save = context_module.save_envelope

            def preserve_ledger(destination, payload):
                require(Path(destination) == path and attempts is not None and digest(payload) == digest(attempts) and
                        r.read_bytes(path, 4 * r.MIB) == raw, "Unexpected attempt-ledger mutation refused.")
                return digest(attempts)  # The pinned constructor's identical rewrite is a no-op.

            context_module.save_envelope = preserve_ledger
            try:
                super().__init__(config, subject, store, progress, unit, study_root)
            finally:
                context_module.save_envelope = original_save
            if raw is not None:
                require(r.read_bytes(path, 4 * r.MIB) == raw, "Original physical attempt ledger changed during construction.")

        def execute(self, *args, **kwargs):
            raise r.RecoveryStop("New physical evaluation/calibration is outside this F-Oracle continuation.")

        def calibration(self, *args, **kwargs):
            raise r.RecoveryStop("Reference recollection is forbidden; preserve the reviewed reference.")

        def decision(self, decision=None, **kwargs):
            require(isinstance(decision, dict) and not kwargs, "Unexpected native decision call.")
            block = decision.get("training_block")
            require(type(block) is int and 3 <= block <= 10, "Only new F-Oracle blocks 3..10 may be appended.")
            expected = expected_row(block, self.tester_rep, jobs, settings, route, receipts)
            plain = {k: v for k, v in expected.items() if k != "continuation_provenance"}
            require(decision == plain, "Pinned F-Oracle decision differs from receipt-bound recomputation.")
            # IN PLACE: run_foracle appends the same row to its algorithm state.
            decision["continuation_provenance"] = expected["continuation_provenance"]
            return super().decision(decision)

        record_decision = decision

    return RoutedFOracleContext


def make_asset_receipt(asset, job, route, root):
    folder = Path(asset["root"])
    complete = r.read_json(folder / "complete.json")
    require(complete["spec"] == job["spec"] and complete["status"] == "complete" and
            complete["episodes"] == 10 and complete["updates"] == 100, "Native completion differs from the frozen job.")
    logs = complete["learning_logs"]
    require(len(logs) == 10 and [x["episode"] for x in logs] == list(range(10)), "Incomplete native learning series.")
    key = job["spec"]["training_instance_id"]
    return {"schema": VERSION, "route_id": route["route_id"], "training_instance_id": key,
            "training_block": job["training_block"], "policy_index": job["policy_index"],
            "spec_sha256": r.sha(r.canonical(job["spec"])),
            "asset_relative_path": folder.relative_to(root).as_posix(),
            "checkpoint_sha256": complete["checkpoint_sha256"],
            "inference_weights_sha256": complete["inference_weights_sha256"],
            "completion_sha256": r.sha(r.canonical(complete)),
            "origin": "approved_recovered_branch" if key == r.ASSET else "original_native_asset_location",
            "compliance_series": [x["compliance"] for x in logs],
            "selected_step_counts": [x["selected_fuzzy_steps"] for x in logs],
            "episodes": 10, "updates": 100,
            "observed_native_seconds_lower_bound": complete["observed_seconds_lower_bound"],
            "timing_incomplete": bool(complete.get("timing_incomplete")),
            "runtime_backend_identity": route["runtime_backend_identity"]}


def shared_cost_report(receipts, route):
    """Unique-asset lower bounds, never added to inclusive unit wall times."""
    records = []
    for key, value in sorted(receipts.items()):
        seconds = value["observed_native_seconds_lower_bound"]
        row = {"training_instance_id": key, "training_block": value["training_block"],
               "policy_index": value["policy_index"], "recorded_seconds_lower_bound": seconds,
               "timing_incomplete": value["timing_incomplete"], "count_once_across_all_tester_repetitions": True}
        if key == r.ASSET:
            costs = route["target_recovery_cost_provenance"]
            row.update(recorded_seconds_lower_bound=costs["original_recorded_plus_new_committed_seconds"],
                       recovered_branch_including_retained_prefix_seconds=seconds,
                       old_unavailable_suffix_seconds=costs["old_unavailable_suffix_recorded_seconds"],
                       timing_incomplete=True, recovered_branch_not_visible_to_legacy_native_asset_scan=True)
        records.append(row)
    return {"scope": "Verified assets used for blocks 3..10 only; earlier assets are not re-audited here",
            "unique_assets": records, "unique_asset_count": len(records),
            "recorded_native_seconds_lower_bound": sum(x["recorded_seconds_lower_bound"] for x in records),
            "add_to_inclusive_unit_invocation_wall": False,
            "full_billed_compute_or_isolated_method_time": False}


def guard_continuation_idle(continuation):
    path = continuation / "active_session.json"
    if not path.exists():
        return
    active = r.read_json(path)
    if active.get("status") not in {"running", "checking", "stopping"}:
        return
    if active.get("hostname") == socket.gethostname() and type(active.get("pid")) is int:
        try:
            os.kill(active["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            raise r.RecoveryStop("A prior continuation child is still alive on this runtime. Do not start a second writer.")
    require(time.time() - active.get("heartbeat_at", active.get("started_at", time.time())) >= 180,
            "A continuation heartbeat is still fresh. Wait for its owner to stop; no concurrent writer is allowed.")


@contextmanager
def installed_hooks(campaign, native, *, cfg, root, attempt, manifest, context_type, router, route):
    """Child-process-only hooks. All original bindings restored on exit."""
    original = {"context": campaign.ExperimentContext, "write": campaign.write_json,
                "hardware": campaign.hardware_info, "freeze": campaign.freeze_study,
                "ensure": native.ensure_learning_asset}

    def frozen(config, subject):
        from lunar_revision.config import scientific_config
        require(scientific_config(config) == manifest["scientific_config"] and
                subject.subject_manifest["identity"] == manifest["subject"]["identity"], "Frozen identity changed.")
        require(r.read_json(root / "manifest.json") == manifest, "Original manifest changed externally.")
        return copy.deepcopy(manifest)

    def write(path, value):
        require(Path(path) == root / "progress_index.json", "Unexpected campaign-level write refused: " + str(path))
        return original["write"](attempt / "progress_index.json", value)

    def hardware():
        return {**original["hardware"](), "execution_device": "cuda", "foracle_continuation_route_id": route["route_id"],
                "runtime_backend_identity": route["runtime_backend_identity"], "runtime_adapter_sha256": r.ADAPTER_SHA,
                "timing_scope": "Dedicated F-Oracle continuation invocation; includes checks and any child training; not full original run timing"}

    campaign.ExperimentContext = context_type
    campaign.write_json, campaign.hardware_info, campaign.freeze_study = write, hardware, frozen
    native.ensure_learning_asset = router
    try:
        yield
    finally:
        campaign.ExperimentContext = original["context"]
        campaign.write_json, campaign.hardware_info, campaign.freeze_study = original["write"], original["hardware"], original["freeze"]
        native.ensure_learning_asset = original["ensure"]


class AssetRouter:
    """Verify approved jobs, route one exact ID, and persist before-use lineage."""
    def __init__(self, root, continuation, route, jobs, review, evidence, torch, subject, ensure, emit):
        self.root, self.continuation = root, continuation
        self.route, self.jobs, self.review, self.evidence = route, jobs, review, evidence
        self.torch, self.subject, self.ensure, self.emit = torch, subject, ensure, emit
        self.cache = {}
        self.receipts = load_asset_receipts(continuation, route, jobs)
        self.baseline = None

    def folder(self, key):
        return self.root / (BRANCH_REL + "/native_assets" if key == r.ASSET else "native_assets") / key

    def check_baseline(self, key):
        if self.baseline is None or key == r.ASSET:
            return
        initial = self.baseline["assets"][key]
        folder = self.folder(key)
        for name, expected in initial.get("files", {}).items():
            if name in {"commit.json", "episode_boundaries.json"}:
                continue
            require(r.sha(r.read_bytes(folder / r.relative_path(name), 16 * r.MIB)) == expected,
                    "Previously committed native evidence changed: " + key + "/" + name)

    def verify(self, key):
        from native_asset_guard import verify_native_asset
        require(key in self.jobs and self.jobs[key]["training_block"] >= 3, "Only approved unfinished block assets may be accessed.")
        folder = self.folder(key)
        # Complete artifacts are immutable during this exclusive child. Clear
        # this cache in every new process; recheck the two small heads on reuse.
        if key in self.cache:
            checked = self.cache[key]
            require(r.sha(r.read_bytes(folder / "complete.json")) == checked["complete_raw_sha256"] and
                    r.sha(r.read_bytes(folder / "commit.json")) == checked["commit_raw_sha256"],
                    "A verified completed asset changed while the continuation owned it.")
            return checked
        self.check_baseline(key)
        if key == r.ASSET:
            checked = r.verify_branch(folder, self.jobs[key]["spec"], self.torch, self.evidence)
            require(checked["complete"] == self.review["recovered_complete.json"] and
                    r.read_json(folder / "commit.json") == self.review["recovered_commit.json"] and
                    r.read_json(folder / "episode_boundaries.json") == self.review["recovered_episode_boundaries.json"],
                    "Recovered binary/manifest history differs from the approved diagnostic.")
            checked.update(status="complete", externally_anchored_recovery=True)
        else:
            checked = verify_native_asset(folder, self.jobs[key]["spec"], self.torch)
        if checked["status"] == "complete":
            checked["complete_raw_sha256"] = r.sha(r.read_bytes(folder / "complete.json"))
            checked["commit_raw_sha256"] = r.sha(r.read_bytes(folder / "commit.json"))
            self.cache[key] = checked
            receipt = make_asset_receipt({"root": str(folder)}, self.jobs[key], self.route, self.root)
            if key in self.receipts:
                require(receipt == self.receipts[key], "Existing consumer receipt no longer matches native binary evidence.")
        return checked

    def preflight(self):
        baseline_path = self.continuation / "native_asset_baseline.json"
        if baseline_path.exists():
            self.baseline = r.read_json(baseline_path, 8 * r.MIB)
            require(self.baseline.get("route_id") == self.route["route_id"] and
                    set(self.baseline.get("assets", {})) == {k for k, j in self.jobs.items() if j["training_block"] >= 3},
                    "Native baseline receipt scope differs.")
        initial, inventory = {}, []
        for key, job in self.jobs.items():
            if job["training_block"] < 3:
                continue
            self.emit(f"Checking exact F-Oracle asset: block {job['training_block']}/10, policy {job['policy_index'] + 1}/3")
            checked = self.verify(key)
            initial[key] = {k: v for k, v in checked.items() if k not in {"complete", "complete_raw_sha256", "commit_raw_sha256"}}
            inventory.append({"training_instance_id": key, "training_block": job["training_block"],
                              "policy_index": job["policy_index"], "status": checked["status"],
                              "episodes": checked.get("episodes", 0), "updates": checked.get("updates", 0),
                              "recovered_target": key == r.ASSET})
        if self.baseline is None:
            self.baseline = {"schema": VERSION, "route_id": self.route["route_id"], "assets": initial}
        # Keep the original baseline on subsequent invocations, never reset it
        # to newer data. It anchors any ordinary partially completed job.
        plan = {"assets": inventory, "earlier_recorded_blocks_retrained": False,
                "remaining_native_episodes": sum(10 - x["episodes"] for x in inventory),
                "remaining_native_updates": sum(100 - x["updates"] for x in inventory),
                "unfinished_native_jobs": sum(x["status"] != "complete" for x in inventory),
                "shared_across_ten_repetitions": True}
        return plan

    def __call__(self, subject, spec, asset_root, progress=None, stop_after_updates=None, allow_new_learning=False):
        key = spec.get("training_instance_id")
        require(subject is self.subject and key in self.jobs and spec == self.jobs[key]["spec"],
                "A non-approved native job was requested.")
        require(Path(asset_root) == self.root / "native_assets" and stop_after_updates is None and allow_new_learning is True,
                "Native root, stopping rule, or frozen learning authorization differs.")
        self.verify(key)
        destination = self.folder(key).parent
        target = key == r.ASSET
        self.emit(f"{'Reusing recovered asset' if target else 'Continuing/reusing native asset'}: block {self.jobs[key]['training_block']}, policy {self.jobs[key]['policy_index'] + 1}")
        # Both routes call the pinned learner; the repaired target can NEVER
        # start new training or write into its original corrupted directory.
        asset = self.ensure(subject, spec, destination, progress=progress,
                            stop_after_updates=None, allow_new_learning=False if target else allow_new_learning)
        require(asset.get("status") == "complete", "Native job did not complete; inspect its diagnostic before further execution.")
        checked = self.verify(key)
        require(checked["status"] == "complete", "Native completion failed independent validation.")
        receipt = make_asset_receipt(asset, self.jobs[key], self.route, self.root)
        r.put_new(self.continuation / "asset_receipts" / (key + ".json"), r.canonical(receipt))
        self.receipts[key] = receipt
        return asset


def prepare_runtime(cfg, request, local, root, manifest, review, campaign, parallel, stack, progress, emit):
    """The SAME runtime gates used by the successful isolated recovery."""
    import torch
    import numpy as np
    session = root / "acceleration" / r.SESSION
    execution = r.read_json(session / "execution_manifest.json")
    expected_proof = execution.get("runtime", {}).get("proofs", {}).get("cuda", {})
    require(execution.get("source_id") == r.BASE_SOURCE and execution.get("study_fingerprint") == r.FINGERPRINT and
            execution.get("runtime", {}).get("adapter_sha256") == r.ADAPTER_SHA and expected_proof.get("passed") is True and
            expected_proof.get("status") == "verified_exact_observed_parity",
            "Saved CUDA execution proof differs.")
    expected = expected_proof["receipt"]
    require(expected["backend_identity"] == review["binding.json"]["recovery_runtime_identity"], "Recovery runtime binding differs.")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Use one visible Tesla T4 GPU; no CPU fallback.")
    torch.set_num_threads(int(cfg["cpu_threads"]))
    torch.set_num_interop_threads(int(execution["torch_interop_threads"]))
    precision = execution["torch_precision"]
    torch.backends.cuda.matmul.allow_tf32 = precision["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = precision["cudnn_allow_tf32"]
    torch.set_float32_matmul_precision(precision["float32_matmul_precision"])
    torch.use_deterministic_algorithms(precision["deterministic_algorithms"], warn_only=precision["deterministic_warn_only"])
    import accelerated_runtime as adapter
    actual = adapter._runtime(torch.device("cuda:0"))
    differences = parallel.identity_differences(expected["identity"]["runtime"], actual)
    r.put_new(local / "runtime_precheck.json", r.canonical({"expected": expected["identity"]["runtime"], "actual": actual, "differences": differences}))
    require(not differences, "GPU/software differs from the verified recovery runtime. No experiment started.")
    emit("Restoring the verified subject; one bounded reset/step, no new calibration episodes")
    subject = campaign._recover(cfg, progress, "production")
    require(subject.subject_manifest["identity"] == manifest["subject"]["identity"], "Recovered subject identity differs.")
    proof = adapter.validate_and_install(subject, review["binding.json"]["target_spec"]["reward_policy"]["reference_states"], benchmark_repeats=1)
    require(proof.get("passed") is True and proof.get("status") == "verified_exact_observed_parity", "Adapter parity failed.")
    r.compatible_runtime(expected, proof["receipt"], parallel)
    r.put_new(local / "runtime_proof.json", r.canonical(proof))
    stack.callback(adapter.uninstall, subject)
    stack.enter_context(r.safe_native_reads(torch, np))
    return subject, torch


def write_diagnostic(local, continuation, attempt, report, assets):
    # Compact metadata only; never scans the full study or embeds model bytes.
    diagnostic = local / "LunarLander_FOracle_Continuation_Diagnostic.zip"
    if attempt is not None:
        report["diagnostic_drive_path"] = str(attempt / diagnostic.name)
    report["diagnostic_local_path"] = str(diagnostic)
    r.atomic_status(local / "result.json", report)
    with zipfile.ZipFile(diagnostic, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("result.json", r.canonical(report))
        for name in ("status.json", "runtime_precheck.json", "runtime_proof.json", "consumer_before.json", "consumer_after.json",
                     "native_inventory.json", "route.json", "shared_costs.json"):
            path = local / name
            if path.exists():
                archive.writestr(name, r.read_bytes(path, 8 * r.MIB))
        if attempt is not None:
            for name in ("start.json", "units.json", "progress_index.json"):
                path = attempt / name
                if path.exists():
                    archive.writestr(name, r.read_bytes(path, 8 * r.MIB))
        for key, receipt in sorted(assets.items()):
            archive.writestr("asset_receipts/" + key + ".json", r.canonical(receipt))
    if attempt is not None:
        try:
            r.put_new(attempt / diagnostic.name, r.read_bytes(diagnostic, 16 * r.MIB))
        except Exception as exc:
            report["diagnostic_drive_copy_error"] = str(exc)
            report.pop("diagnostic_drive_path", None)
    r.atomic_status(local / "result.json", report)
    return diagnostic


def run(request):
    local = Path(request["local_output"]).resolve()
    local.mkdir(parents=True, exist_ok=True)
    report = {"schema": VERSION, "status": "checking", "started_at": time.time(), "full_campaign_launched": False,
              "framework": "F-Oracle", "original_target_replaced": False, "budgets_changed": False,
              "routing_registered": False, "unit_execution_started": False, "completed_repetitions": None}
    attempt = continuation = None
    router = None
    baseline_cache = {}  # Immutable reviewed inputs cached only within this exclusive child.
    active_path = None
    last_drive_heartbeat = 0.0

    def progress(*args, **kwargs):
        nonlocal last_drive_heartbeat
        update = dict(args[0]) if args else {}
        update.update(kwargs)
        report["last_progress"] = update
        report["heartbeat_at"] = time.time()
        r.atomic_status(local / "status.json", report)
        if active_path is not None and time.monotonic() - last_drive_heartbeat >= 20:
            r.atomic_status(active_path, {"status": "running", "pid": os.getpid(), "hostname": socket.gethostname(),
                "started_at": report["started_at"], "heartbeat_at": time.time(), "attempt_folder": str(attempt),
                "route_id": report["route_id"], "last_progress": update})
            last_drive_heartbeat = time.monotonic()
        if "durable_commit" in update:
            print(f"[saved native] {str(update.get('training_instance_id', ''))[:12]}: episode {update.get('episode')}/10; updates {update.get('update')}/100; commit {update['durable_commit']}", flush=True)

    def emit(message, **updates):
        report.update(updates, phase=message, heartbeat_at=time.time())
        progress(phase=message)
        print("[F-Oracle continuation] " + message, flush=True)

    try:
        require(request.get("single_writer_confirmed") is True, "Stop other LunarLander execution cells before this single writer starts.")
        base = copy.deepcopy(request["config"])
        root = Path(base["project_root"]) / base["task"] / base["study_id"]
        require(str(root) == r.STUDY, "This continuation is not for another configuration/study.")
        require(base.get("profile_frozen") is True and base.get("allow_native_learning") is True and
                base.get("worker_count") == 1 and base.get("worker_index") == 0, "Restore the original frozen 1/0 configuration.")
        require(base.get("subject", {}).get("trust_checkpoint_pickle", False) is False, "Unsafe pickle fallback is not permitted.")
        require(Path(base.get("subject", {}).get("source_root") or "").resolve() ==
                Path(request["package_root"]).resolve() / "vendor" / "muzero_general_0825bd", "Use the verified bundled subject source.")
        review = read_review()
        evidence_raw = r.read_bytes(Path(__file__).with_name("foracle_verified_evidence.json"))
        require(r.sha(evidence_raw) == r.EVIDENCE_SHA, "Original recovery evidence changed.")
        evidence = json.loads(evidence_raw)
        emit("Verifying original source, frozen configuration, and approved recovery evidence; no experiments yet")
        campaign, parallel = r.verify_sources(request["package_root"], request["companion_root"], base["project_root"])
        from lunar_revision import native_frameworks as native, native_learning as learning
        from lunar_revision.config import scientific_config, planned_units, validate_config
        from lunar_revision.io import digest
        manifest = r.read_json(root / "manifest.json")
        require(manifest.get("study_fingerprint") == r.FINGERPRINT and manifest.get("source", {}).get("source_id") == r.BASE_SOURCE and
                digest({k: v for k, v in manifest.items() if k not in {"subject", "study_fingerprint"}}) == r.FINGERPRINT,
                "Frozen manifest identity failed verification.")
        cfg = validate_config(select_config(base, local))
        require(scientific_config(base) == scientific_config(cfg) == manifest["scientific_config"], "Scientific settings differ; no budget or method change is allowed.")
        target_spec = review["binding.json"]["target_spec"]
        jobs, settings = make_specs(cfg, manifest["subject"], target_spec["reward_policy"], learning, native)
        require(jobs[r.ASSET]["spec"] == target_spec == evidence["checkpoint_000003_spec"], "Frozen configuration does not reproduce the approved recovery job.")
        route = make_route(review, jobs)
        continuation = root / CONTINUATION_REL
        branch = root / BRANCH_REL
        require(r.read_json(branch / "binding.json") == review["binding.json"], "Recovery branch binding changed after review.")
        r.put_new(local / "route.json", r.canonical(route))
        with ExitStack() as stack:
            r.guard_idle(root, local, parallel, stack)
            guard_continuation_idle(continuation)
            exists = (continuation / "route.json").exists()
            if exists:
                require(r.read_json(continuation / "route.json") == route, "Existing continuation belongs to another routing amendment.")
            elif continuation.exists():
                require(not any(continuation.iterdir()), "Incomplete/unbound continuation folder exists; nothing was reset.")
            r.verify_original(root / "native_assets" / r.ASSET, evidence)
            early_receipts = load_asset_receipts(continuation, route, jobs)
            before = audit_units(root, cfg, manifest, review, route, jobs, settings, early_receipts, first_use=not exists, baseline_cache=baseline_cache)
            r.put_new(local / "consumer_before.json", r.canonical(before))
            subject, torch = prepare_runtime(cfg, request, local, root, manifest, review, campaign, parallel, stack, progress, emit)
            require(learning.make_job_spec(subject.subject_manifest, learning.learning_settings(cfg), target_spec["training_seed"],
                                           reward_policy=target_spec["reward_policy"]) == target_spec, "Live subject produced a different native specification.")
            router = AssetRouter(root, continuation, route, jobs, review, evidence, torch, subject, learning.ensure_learning_asset, emit)
            inventory = router.preflight()
            r.put_new(local / "native_inventory.json", r.canonical(inventory))
            # The last read-only gates precede registering the route or touching
            # ANY unit. Receipts loaded for a resume must match actual assets.
            audit_units(root, cfg, manifest, review, route, jobs, settings, router.receipts, first_use=not exists, baseline_cache=baseline_cache)
            r.verify_original(root / "native_assets" / r.ASSET, evidence)
            r.no_symlink_ancestors(continuation)
            continuation.mkdir(parents=False, exist_ok=True)
            r.put_new(continuation / "route.json", r.canonical(route))
            r.put_new(continuation / "native_asset_baseline.json", r.canonical(router.baseline))
            for name in ("continuation_impl.py", "native_asset_guard.py", "recovery_impl.py", "foracle_verified_evidence.json", "reviewed_recovery.zip"):
                r.put_new(continuation / "source" / name, r.read_bytes(Path(__file__).with_name(name), 4 * r.MIB))
            call = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
            attempt = continuation / "attempts" / call
            attempt.mkdir(parents=True, exist_ok=False)
            report.update(route_id=route["route_id"], routing_registered=True, attempt_folder=str(attempt),
                          continuation_folder=str(continuation), remaining_at_start=inventory,
                          completed_repetitions=before["complete_repetitions"])
            for name in ("consumer_before.json", "runtime_precheck.json", "runtime_proof.json", "native_inventory.json", "route.json"):
                r.put_new(attempt / name, r.read_bytes(local / name, 8 * r.MIB))
            r.put_new(attempt / "start.json", r.canonical({"call_id": call, "route_id": route["route_id"],
                "started_at": time.time(), "pid": os.getpid(), "hostname": socket.gethostname(),
                "physical_preflight_steps": 1, "new_calibration_episodes_authorized": 0,
                "selection": route["selection"], "same_runtime_locks_held": True}))
            active_path = continuation / "active_session.json"
            emit(f"Verified. Remaining shared native work: {inventory['unfinished_native_jobs']} jobs, {inventory['remaining_native_episodes']} episodes, {inventory['remaining_native_updates']} updates. Earlier blocks are retained.")
            ctx_type = continuation_context(campaign.ExperimentContext, route, jobs, settings, router.receipts)
            results = []
            lock_root = Path(tempfile.gettempdir()) / "lunar_parallel_leases" / parallel._digest(str(root.resolve()))[:24]
            with installed_hooks(campaign, native, cfg=cfg, root=root, attempt=attempt, manifest=manifest,
                                 context_type=ctx_type, router=router, route=route):
                for unit in (u for u in planned_units(cfg) if u["framework"] == "F-Oracle"):
                    rep = unit["tester_rep"]
                    # Inspect ALL ten tiny journals before changing any selected
                    # head, including on each retry. Never infer progress from
                    # an old summary or from filenames alone.
                    audit_units(root, cfg, manifest, review, route, jobs, settings, router.receipts, baseline_cache=baseline_cache)
                    selected = select_config(base, local, rep)
                    emit(f"Continuing F-Oracle tester repetition {rep}/10 from its saved block records", unit_execution_started=True)
                    with parallel.LocalLease(lock_root / (unit["unit_id"] + ".lock")):
                        response = campaign.run_campaign(selected, subject, progress)
                    rows = response.get("units", [])
                    require(len(rows) == 1 and rows[0].get("unit_id") == unit["unit_id"] and rows[0].get("framework") == "F-Oracle",
                            "The exact-unit selector returned an unexpected scope.")
                    results.append(rows[0])
                    r.atomic_status(attempt / "units.json", {"route_id": route["route_id"], "units": results})
                    report["units"] = results
                    after = audit_units(root, cfg, manifest, review, route, jobs, settings, router.receipts, baseline_cache=baseline_cache)
                    r.atomic_status(local / "consumer_after.json", after)
                    report["completed_repetitions"] = after["complete_repetitions"]
                    require(rows[0].get("complete") is True, "F-Oracle returned " + str(rows[0].get("status")) + ": " + str(rows[0].get("reason", "Inspect this unit's diagnostic. No other repetition was started after this result.")))
                    print(f"[unit complete] tester repetition {rep}/10; total verified F-Oracle repetitions {after['complete_repetitions']}/10", flush=True)
            verify_baseline_archive(root, review, baseline_cache, force=True)
            final = audit_units(root, cfg, manifest, review, route, jobs, settings, router.receipts, baseline_cache=baseline_cache)
            require(final["complete_repetitions"] == 10, "Ten complete F-Oracle units were not independently verified.")
            for key in router.receipts:
                router.verify(key)  # Check immutable current completion/head tokens.
            r.verify_original(root / "native_assets" / r.ASSET, evidence)
            costs = shared_cost_report(router.receipts, route)
            r.atomic_status(local / "consumer_after.json", final)
            r.atomic_status(local / "shared_costs.json", costs)
            r.atomic_status(attempt / "consumer_after.json", final)
            r.atomic_status(attempt / "shared_costs.json", costs)
            report.update(status="foracle_ten_repetitions_complete", completed_repetitions=10,
                          original_target_verified_unchanged=True, finished_at=time.time(),
                          next_action="Review the F-Oracle-only diagnostic. This is not completion of the other frameworks or the full campaign analysis.")
            emit("F-ORACLE COMPLETE: ten verified tester repetitions; original target folder preserved")
    except BaseException as exc:
        report.update(status="paused_or_blocked", error_type=type(exc).__name__, reason=str(exc),
                      traceback=traceback.format_exc(), finished_at=time.time(),
                      next_action="Preserve every saved file and send this diagnostic. Do not run the old Execute cell or relax a failed verification gate.")
        try:
            emit("PAUSED: " + str(exc))
        except Exception:
            pass
    finally:
        report["finished_at"] = time.time()
        assets = router.receipts if router else {}
        if router and "route_id" in report:
            try:
                r.atomic_status(local / "shared_costs.json", shared_cost_report(assets, router.route))
            except Exception as exc:
                report["cost_report_error"] = str(exc)
        if attempt is not None:
            try:
                r.atomic_status(attempt / "result.json", report)
                r.atomic_status(continuation / "latest_result.json", report)
                r.atomic_status(active_path, {"status": report["status"], "pid": os.getpid(), "hostname": socket.gethostname(),
                    "heartbeat_at": time.time(), "attempt_folder": str(attempt), "route_id": report.get("route_id")})
            except Exception as exc:
                report["status_save_error"] = str(exc)
        diagnostic = write_diagnostic(local, continuation, attempt, report, assets)
        print("Diagnostic ZIP: " + str(diagnostic), flush=True)
        if report.get("diagnostic_drive_path"):
            print("Drive copy: " + report["diagnostic_drive_path"], flush=True)
    return report


if __name__ == "__main__":
    require(len(sys.argv) == 3 and sys.argv[1] == "--request", "Use the supplied F-Oracle continuation cell.")
    outcome = run(r.read_json(sys.argv[2]))
    sys.exit(0 if outcome["status"] == "foracle_ten_repetitions_complete" else 2)

