"""Recover ONE LunarLander F-Oracle asset into an isolated, non-published branch.

This module deliberately never calls run_campaign, freeze_study, or analyze.
The original native asset and all original unit journals remain read-only.
Only exact reviewed sources and checkpoints are accepted. No package installs.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

VERSION = "foracle_isolated_recovery_v1"
ASSET = "74bb151f3fcddaf0f78ab46410544fe57b8efa6b1fab0b47e17979d2c65ca897"
STUDY = "/content/drive/MyDrive/mbrl-testing-revision/muzero_lunarlander/muzero_lunarlander_reconstructed_0825bd_v1"
SESSION = "session_20261204T220201Z_8e81256e"
BASE_ZIP_SHA = "d8144a8064f89023582c06ae50c30f33b7aae73f43ca4832dc9b0ebadb12252d"
BASE_SOURCE = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
COMPANION_SHA = "dd16075d2cf918e6890f94abcda9a1814b68ce44871811e81c91a4dbd5c5f862"
ADAPTER_SHA = "143a8ffe4b112758c602be8bd8c1b9df12379753713f18f19fafc679e065dc4f"
EVIDENCE_SHA = "3bc292ac3bcc944e36e97e9385ccd0e8426a31fc640fff5aa279d9359e0a55d0"
MIB = 1024 * 1024


class RecoveryStop(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise RecoveryStop(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def read_bytes(path, limit=8 * MIB):
    path = Path(path)
    require(not path.is_symlink(), "Refusing a symbolic-link input: " + str(path))
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "Read limit exceeded; no broad scan attempted: " + str(path))
    return raw


def read_json(path, limit=8 * MIB):
    return json.loads(read_bytes(path, limit))


def relative_path(value):
    require(isinstance(value, str), "Expected a relative filename.")
    p = Path(value)
    require(value and not p.is_absolute() and ".." not in p.parts,
            "Unsafe saved reference: " + str(value))
    return p


def names_in(path, maximum):
    names = set()
    with os.scandir(path) as entries:
        for entry in entries:
            require(len(names) < maximum, "Bounded directory inventory exceeded: " + str(path))
            require(entry.is_file(follow_symlinks=False), "Unexpected non-file: " + entry.path)
            names.add(entry.name)
    return names


def no_symlink_ancestors(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)),
            "Symbolic links are not permitted in a recovery output path: " + str(path))


def put_new(path, data):
    """Idempotent exact bytes; never replace an existing different file."""
    path = Path(path)
    no_symlink_ancestors(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(read_bytes(path, max(8 * MIB, len(data))) == data,
                "Recovery file already exists with different bytes: " + str(path))
        return
    # Exclusive creation is intentional. A partial write is not mistaken for a
    # completed file on retry; the next preflight stops for explicit inspection.
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    require(read_bytes(path, max(8 * MIB, len(data))) == data, "Write verification failed: " + str(path))


def atomic_status(path, value):
    """Only owned recovery status files may be replaced by this helper."""
    path = Path(path)
    no_symlink_ancestors(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value)
    fd, temporary = tempfile.mkstemp(prefix=".status_", dir=path.parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_original(asset_dir, evidence):
    expected = {Path(x["path"]).name: x for x in evidence["members"]}
    require(names_in(asset_dir, 64) == set(expected),
            "The original asset folder has changed since the reviewed ZIP. Nothing was rolled back. Send the new folder listing/metadata.")
    raw = {}
    for name, item in expected.items():
        data = read_bytes(Path(asset_dir) / name, 2 * MIB)
        require(len(data) == item["bytes"] and sha(data) == item["sha256"],
                "Original evidence mismatch: " + name)
        raw[name] = data
    require(json.loads(raw["commit.json"]) == evidence["original_commit_000031"],
            "The missing-completion pointer differs.")
    require(json.loads(raw["commit_000003.json"]) == evidence["surviving_commit_000003"],
            "The surviving boundary differs.")
    require(json.loads(raw["selfplay_000000.json"]) == evidence["replay_reference"], "Replay receipt differs.")
    require(json.loads(raw["episode_boundaries.json"]) == evidence["episode_boundaries"], "Episode boundary differs.")
    return raw


def verify_sources(package, companion, project):
    package, companion = Path(package).resolve(), Path(companion).resolve()
    data = read_bytes(Path(project) / "packages" / "MuZero_LunarLander_Complete_Package.zip", 4 * MIB)
    require(sha(data) == BASE_ZIP_SHA, "Saved base package is not the reviewed release 1.0.1.")
    verified = set()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for item in z.infolist():
            p = relative_path(item.filename)
            require(p.parts[0] == "MuZero_LunarLander_Complete", "Unexpected base archive root.")
            rel = Path(*p.parts[1:])
            if len(rel.parts) and rel.parts[0] in {"src", "vendor"} and rel.suffix in {".py", ".json"}:
                require(read_bytes(package / rel, 2 * MIB) == z.read(item), "Staged source differs: " + str(rel))
                verified.add(rel.as_posix())
    for sub in ("src", "vendor"):
        actual = {p.relative_to(package).as_posix() for p in (package / sub).rglob("*")
                  if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts}
        require(actual == {x for x in verified if x.startswith(sub + "/")}, "Unexpected staged source files.")
    require(sha(read_bytes(companion / "lunar_parallel.py")) == COMPANION_SHA, "Companion version differs.")
    require(sha(read_bytes(companion / "accelerated_runtime.py")) == ADAPTER_SHA,
            "Run the notebook's reviewed CUDA-parser patch; adapter 1.0.2 is required.")
    sys.path[:0] = [str(package / "src"), str(companion)]
    import lunar_parallel
    from lunar_revision import campaign
    require(Path(lunar_parallel.__file__).resolve() == companion / "lunar_parallel.py", "Wrong companion imported.")
    require(campaign.source_manifest()["source_id"] == BASE_SOURCE, "Base source identity differs.")
    return campaign, lunar_parallel


def used_asset(value):
    """Error strings and pending workload mentions do not count as consumers."""
    if isinstance(value, dict):
        policies = value.get("policy_results")
        if isinstance(policies, list) and any(p.get("training_instance_id") == ASSET for p in policies):
            return True
        controller = value.get("controller_identity")
        if isinstance(controller, dict) and controller.get("training_instance_id") == ASSET:
            return True
        return any(used_asset(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(used_asset(v) for v in value)
    return False


def audit_consumers(root, config, manifest, spec):
    """Only ten F-Oracle journals; no other framework/event-tree scan."""
    from lunar_revision.config import planned_units
    from lunar_revision.io import load_envelope, digest
    from lunar_revision.persistence import UnitStore
    snapshots, rows, references = {}, [], []
    total_bytes = 0

    def capture(p):
        nonlocal total_bytes
        rel = p.relative_to(root).as_posix()
        if rel not in snapshots:
            raw = read_bytes(p, 4 * MIB)
            total_bytes += len(raw)
            require(total_bytes <= 32 * MIB, "F-Oracle-only audit exceeded 32 MiB. No training started.")
            snapshots[rel] = raw
        return snapshots[rel]

    for unit in (u for u in planned_units(config) if u["framework"] == "F-Oracle"):
        folder = root / "units" / unit["unit_id"]
        head_path = folder / "commit.json.gz"
        capture(head_path)
        head = load_envelope(head_path)  # A corrupt current head is NOT silently rolled back.
        expected_identity = {**unit, "task": config["task"], "study_id": config["study_id"],
            "study_fingerprint": FINGERPRINT, "subject_id": manifest["subject_id"],
            "source_id": BASE_SOURCE, "worker_assignment": {"worker_count": 1, "worker_index": 0}}
        require(head["identity"] == expected_identity, "F-Oracle journal identity differs.")
        require(len(head.get("events", [])) <= 64, "Unexpectedly long F-Oracle journal; inspect before recovery.")
        store = UnitStore(folder, expected_identity, readonly=True)
        state = store.algorithm_state() or {}
        require(not used_asset(head) and not used_asset(state),
                "A saved F-Oracle result already consumed the missing realization. Recovery needs a dependent-results amendment.")
        reference = state.get("reference")
        if reference:
            require(reference.get("reference_states") == spec["reward_policy"]["reference_states"] and
                    reference.get("scales") == spec["reward_policy"]["scales"], "Saved F-Oracle reference policy differs.")
            references.append(reference)
        if head.get("algorithm_state"):
            capture(folder / relative_path(head["algorithm_state"]))
        paths = set()
        for index, event_ref in enumerate(head["events"]):
            rel = relative_path(event_ref["path"])
            require(rel.parent == Path("events"), "Unexpected event path.")
            paths.add(rel.name)
            capture(folder / rel)
            require(not used_asset(store.read(index)), "A committed decision already consumed the target asset.")
        events = names_in(folder / "events", 64) if (folder / "events").exists() else set()
        require(events == paths, "Unreferenced F-Oracle event files exist. They were not deleted or adopted.")
        previous = folder / "commit.previous.json.gz"
        if previous.exists():
            capture(previous)
            prior = load_envelope(previous)
            require(prior["identity"] == expected_identity and not used_asset(prior), "Previous F-Oracle head conflicts.")
            require(head["events"][:len(prior["events"])] == prior["events"], "Previous head is not a prefix.")
            if prior.get("algorithm_state"):
                pp = folder / relative_path(prior["algorithm_state"])
                capture(pp)
                payload = load_envelope(pp)
                require(not used_asset(payload), "Previous state consumed the missing realization.")
        attempts = folder / "physical_attempts.json.gz"
        if attempts.exists():
            capture(attempts)
        rows.append({"tester_rep": unit["tester_rep"], "unit_id": unit["unit_id"],
                     "head_hash": digest(head), "events": len(head["events"]),
                     "recorded_blocks": [r.get("training_block") for r in state.get("records", [])],
                     "target_consumed": False})
    require(len(rows) == 10 and references, "All ten F-Oracle journal heads and at least one saved reference are required.")
    # Recheck input bytes after the whole audit to detect an active writer.
    for rel, data in snapshots.items():
        require(read_bytes(root / rel, 4 * MIB) == data, "Original journal changed during the read-only audit.")
    return {"units": rows, "bytes": total_bytes, "files": {k: sha(v) for k, v in snapshots.items()}}, snapshots


def guard_idle(root, local_work, parallel, stack):
    lock_root = Path(tempfile.gettempdir()) / "lunar_parallel_leases" / parallel._digest(str(root.resolve()))[:24]
    stack.enter_context(parallel.LocalLease(lock_root / "coordinator.lock"))
    stack.enter_context(parallel.LocalLease(lock_root / "native_0.lock"))
    active = read_json(root / "acceleration" / "active_session.json")
    require(active.get("status") in {"execution_pass_finished", "interrupted", "finished"},
            "The saved coordinator is not stopped. Confirm and stop the other LunarLander writer first.")
    require(Path(active.get("session", "")).name == SESSION,
            "A newer campaign session exists. Send its status rather than using an old recovery basis.")
    status_dir = root / "status"
    if status_dir.exists():
        with os.scandir(status_dir) as entries:
            count = 0
            for entry in entries:
                count += 1
                require(count <= 32, "Unexpected number of serial status files.")
                if not entry.name.endswith(".json"):
                    continue
                status = read_json(entry.path, MIB)
                stamp = status.get("heartbeat_at", entry.stat().st_mtime)
                stopped = status.get("phase") in {"interrupted", "stopped_with_error", "stopped_at_recoverable_boundary", "finished"}
                require(stopped or time.time() - stamp >= 180, "A serial LunarLander heartbeat is still fresh.")


def compatible_runtime(expected, actual, parallel):
    require(expected.get("backend_identity") and actual.get("backend_identity"), "Missing runtime identity.")
    differences = parallel.identity_differences(expected.get("identity", {}), actual.get("identity", {}))
    require(not differences and expected["backend_identity"] == actual["backend_identity"],
            "Current GPU/software does not match the saved verified CUDA runtime. No learner started. " +
            json.dumps(differences[:6], default=str))


@contextmanager
def safe_native_reads(torch, np):
    """Restrict the pinned loader to data-only Torch deserialization.

    No unsafe weights_only=False fallback is allowed, even though the original
    learner requests it. The permitted extra globals only rebuild NumPy arrays.
    """
    original = torch.load
    allowed = [np.ndarray, np.dtype]
    for namespace in ("numpy.core.multiarray", "numpy._core.multiarray"):
        try:
            module = importlib.import_module(namespace)
        except ImportError:
            continue
        for attr in ("_reconstruct", "scalar"):
            obj = getattr(module, attr)
            allowed.append((obj, namespace + "." + attr))
    allowed.extend({type(np.dtype(dtype)) for dtype in (np.float32, np.float64, np.int64, np.int32, np.uint32, np.uint8, np.bool_)})

    def restricted(*args, **kwargs):
        kwargs["weights_only"] = True
        with torch.serialization.safe_globals(allowed):
            return original(*args, **kwargs)

    torch.load = restricted
    try:
        yield restricted
    finally:
        torch.load = original


def verify_branch(branch_asset, spec, torch, evidence):
    """Read committed files only. Never infer a head from the largest filename."""
    commit = read_json(branch_asset / "commit.json", MIB)
    require(commit.get("training_instance_id") == ASSET, "Staged head belongs to another native job.")
    sequence = commit.get("sequence")
    require(type(sequence) is int and 3 <= sequence <= 31, "Unexpected staged commit sequence.")
    previous = evidence["surviving_commit_000003"]
    for number in range(3, sequence + 1):
        c = read_json(branch_asset / f"commit_{number:06d}.json", MIB)
        if number == 3:
            require(c == evidence["surviving_commit_000003"], "Staged chain is not anchored to the exact reviewed checkpoint 3.")
        require(c.get("sequence") == number and c.get("training_instance_id") == ASSET, "Staged commit identity differs.")
        require(c.get("checkpoint") == f"checkpoint_{number:06d}.pt", "Staged checkpoint name differs.")
        require(sha(read_bytes(branch_asset / c["checkpoint"], 16 * MIB)) == c.get("checkpoint_sha256"), "Staged checkpoint hash mismatch.")
        if number > 3:
            require(c["previous_commit"] == {k: previous[k] for k in ("sequence", "checkpoint", "checkpoint_sha256")},
                    "Staged commit chain is not contiguous.")
            pe, pu, ce, cu = previous["episodes"], previous["updates"], c["episodes"], c["updates"]
            phase = c.get("phase")
            valid_transition = (
                phase == "selfplay_committed" and ce == pe + 1 and cu == pu and pu == pe * 10
                or phase == "optimizer_checkpoint" and ce == pe and cu == pu + 10 and previous.get("phase") == "selfplay_committed"
                or phase == "episode_and_updates_committed" and (ce, cu) == (pe, pu) and previous.get("phase") == "optimizer_checkpoint"
                or phase == "complete" and (ce, cu, pe, pu) == (10, 100, 10, 100)
                   and previous.get("phase") in {"optimizer_checkpoint", "episode_and_updates_committed"}
            )
            require(valid_transition and 1 <= ce <= 10 and 10 <= cu <= 100, "Invalid staged phase/counter transition.")
            require(math.isfinite(float(c["observed_seconds_lower_bound"])) and
                    c["observed_seconds_lower_bound"] >= previous["observed_seconds_lower_bound"], "Staged timing history decreased or became nonfinite.")
        previous = c
    require(commit == previous, "Staged current head differs from immutable commit.")
    # Unreferenced later numbered commits/checkpoints could be an interrupted
    # publish. Refuse to overwrite them or choose a new head heuristically.
    for number in range(sequence + 1, 32):
        for extension, prefix in (("json", "commit"), ("pt", "checkpoint")):
            require(not (branch_asset / f"{prefix}_{number:06d}.{extension}").exists(),
                    "A later unpublished recovery checkpoint exists. It was preserved; send the diagnostic.")
    checkpoint = branch_asset / relative_path(commit["checkpoint"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(state.get("spec") == spec, "Staged checkpoint job specification differs.")
    required = {"network", "optimizer", "logs", "rng", "mutation_rng", "python_rng", "torch_rng", "cuda_rng", "transition_buffer", "wall_seconds"}
    require(required <= set(state), "Incomplete optimizer/RNG recovery state.")
    require(len(state["cuda_rng"]) == 1, "Expected saved RNG state for exactly one CUDA device.")
    e, u, done = (int(state[k]) for k in ("episodes", "updates", "episode_updates_done"))
    require(1 <= e <= 10 and 0 <= done <= 10 and u == (e - 1) * 10 + done, "Staged learner counters are inconsistent.")
    require((e, u) == (commit["episodes"], commit["updates"]), "Checkpoint and commit counters disagree.")
    if sequence == 3:
        require((e, u, done) == (1, 10, 10), "Not the reviewed one-episode boundary.")
    refs = state.get("replay_references", [])
    require(len(state.get("logs", [])) == e and [x.get("episode") for x in state["logs"]] == list(range(e)),
            "Learning logs do not match the committed episode prefix.")
    require(isinstance(state["optimizer"], dict) and state["optimizer"].get("state"), "Optimizer state is empty.")
    require(len(refs) == e, "Unexpected replay population size.")
    for index, ref in enumerate(refs):
        require(ref["file"] == f"selfplay_{index:06d}.pt", "Unsafe or unexpected replay reference.")
        raw = read_bytes(branch_asset / ref["file"], 16 * MIB)
        require(sha(raw) == ref["sha256"], "Staged replay hash mismatch.")
        require(read_json(branch_asset / f"selfplay_{index:06d}.json") == ref, "Staged replay receipt differs.")
    complete = None
    if (branch_asset / "complete.json").exists():
        complete = read_json(branch_asset / "complete.json", 8 * MIB)
        require(complete.get("spec") == spec and complete.get("status") == "complete" and
                (e, u, done) == (10, 100, 10) and commit.get("phase") == "complete", "Invalid staged completion.")
        for key in ("checkpoint", "checkpoint_sha256", "sequence", "episodes", "updates"):
            require(complete[key] == commit[key], "Completion disagrees with final commit.")
        weights = branch_asset / relative_path(complete["inference_weights"])
        require(sha(read_bytes(weights, 4 * MIB)) == complete["inference_weights_sha256"], "Inference weights are not verified.")
        saved_weights = torch.load(weights, map_location="cpu", weights_only=True)
        require(set(saved_weights) == set(state["network"]) and
                all(torch.equal(saved_weights[k], state["network"][k].cpu()) for k in saved_weights),
                "Inference weights do not equal the final committed network.")
        require(all(torch.isfinite(v).all().item() for v in saved_weights.values() if v.is_floating_point()),
                "Final recovered network contains nonfinite parameters.")
        require(complete.get("learning_logs") == state["logs"] and complete.get("timing_incomplete") is True,
                "Final recovered learning logs or recovery-timing flag differ.")
    require(commit.get("phase") != "complete" or complete is not None,
            "Final staged checkpoint exists but publication was interrupted. Preserve it; send the diagnostic before retrying.")
    return {"episodes": e, "updates": u, "sequence": sequence,
            "checkpoint": commit["checkpoint"], "checkpoint_sha256": commit["checkpoint_sha256"],
            "wall_seconds": float(state["wall_seconds"]), "complete": complete}


def stage_branch(branch, original_raw, evidence, binding, snapshots):
    no_symlink_ancestors(branch)
    require(branch.parent.name == "recovery", "Invalid isolated recovery parent.")
    if branch.exists():
        require((branch / "binding.json").exists(), "Incomplete recovery setup; no automatic cleanup.")
        require(read_json(branch / "binding.json") == binding, "Recovery binding/source/runtime changed; existing branch preserved.")
    else:
        branch.mkdir(parents=False, exist_ok=False)
        put_new(branch / "binding.json", canonical(binding))
    for name, raw in original_raw.items():
        put_new(branch / "original_asset" / name, raw)
    for rel, raw in snapshots.items():
        put_new(branch / "original_consumers" / relative_path(rel), raw)
    seed_root = branch / "native_assets" / ASSET
    no_symlink_ancestors(seed_root)
    seed_ready = {"checkpoint_sha256": evidence["surviving_commit_000003"]["checkpoint_sha256"],
                  "episodes": 1, "updates": 10, "published_to_campaign": False}
    if not (branch / "seed_ready.json").exists():
        # Re-entrancy is only allowed while byte-identical initial files exist.
        for name, raw in original_raw.items():
            if name == "commit.json":
                continue
            put_new(seed_root / name, raw)
        put_new(seed_root / "commit.json", original_raw["commit_000003.json"])
        put_new(branch / "seed_ready.json", canonical(seed_ready))
    require(read_json(branch / "seed_ready.json") == seed_ready, "Recovery seed binding differs.")
    return seed_root


def result_costs(evidence, before, after, invocation_seconds):
    old = evidence["original_commit_000031"]["observed_seconds_lower_bound"]
    prefix = evidence["surviving_commit_000003"]["observed_seconds_lower_bound"]
    regenerated = max(0.0, after["wall_seconds"] - prefix)
    return {"original_completion_recorded_seconds": old,
            "retained_prefix_recorded_seconds": prefix,
            "old_unavailable_suffix_recorded_seconds": max(0.0, old - prefix),
            "new_branch_cumulative_committed_seconds_excluding_prefix": regenerated,
            "original_recorded_plus_new_committed_seconds": old + regenerated,
            "this_invocation_measured_wall_seconds": invocation_seconds,
            "timing_incomplete": True,
            "warning": "Recorded lower bounds, not full billed compute. Interrupted/uncommitted time and setup/I/O may be absent. Prefix is not counted twice. Do not replace the original campaign cost with branch time."}


def run(request):
    local = Path(request["local_output"]).resolve()
    local.mkdir(parents=True, exist_ok=True)
    report = {"schema": VERSION, "status": "checking", "original_evidence_modified": False,
              "published_to_campaign": False, "full_campaign_launched": False,
              "training_started": False, "asset_id": ASSET, "started_at": time.time()}
    attempt = None

    def emit(message, **updates):
        report.update(updates, phase=message, heartbeat_at=time.time())
        atomic_status(local / "status.json", report)
        print("[F-Oracle recovery] " + message, flush=True)

    def progress(*args, **kwargs):
        data = dict(args[0]) if args else {}
        data.update(kwargs)
        report["last_progress"] = data
        atomic_status(local / "status.json", report)
        if "durable_commit" in data:
            print(f"[saved] episode {data['episode']}/10; updates {data['update']}/100; recovery commit {data['durable_commit']}", flush=True)

    try:
        require(request.get("single_writer_confirmed") is True, "Confirm all other LunarLander execution cells are stopped.")
        cfg = copy.deepcopy(request["config"])
        root = Path(cfg["project_root"]) / cfg["task"] / cfg["study_id"]
        require(str(root) == STUDY, "This cell is only for the reviewed LunarLander study, not FrozenLake/CartPole/Crafter.")
        require(cfg.get("profile_frozen") is True and cfg.get("allow_native_learning") is True,
                "Restore the reviewed notebook configuration; do not change scientific settings.")
        require(cfg.get("worker_count") == 1 and cfg.get("worker_index") == 0, "Original legacy partition must remain 1/0.")
        require(cfg.get("subject", {}).get("trust_checkpoint_pickle", False) is False,
                "Unsafe base-checkpoint pickle fallback is not permitted by this recovery.")
        require(Path(cfg.get("subject", {}).get("source_root") or "").resolve() ==
                Path(request["package_root"]).resolve() / "vendor" / "muzero_general_0825bd",
                "Subject source_root must be the verified bundled MuZero source.")
        evidence_bytes = read_bytes(Path(__file__).with_name("foracle_verified_evidence.json"))
        require(sha(evidence_bytes) == EVIDENCE_SHA, "Recovery evidence payload differs.")
        evidence = json.loads(evidence_bytes)
        spec = evidence["checkpoint_000003_spec"]
        require(sha(canonical({k: v for k, v in spec.items() if k != "training_instance_id"})) == ASSET,
                "Recovery specification identity mismatch.")
        emit("Verifying the exact original source and small asset folder; no training")
        campaign, parallel = verify_sources(request["package_root"], request["companion_root"], cfg["project_root"])
        from lunar_revision import native_learning as learning
        from lunar_revision.config import scientific_config
        from lunar_revision.native_frameworks import default_settings
        from lunar_revision.io import digest
        manifest = read_json(root / "manifest.json")
        require(manifest.get("study_fingerprint") == FINGERPRINT and manifest.get("source", {}).get("source_id") == BASE_SOURCE,
                "Frozen study identity differs.")
        require(digest({k: v for k, v in manifest.items() if k not in {"subject", "study_fingerprint"}}) == FINGERPRINT,
                "Frozen manifest fingerprint failed verification.")
        require(scientific_config(cfg) == manifest["scientific_config"], "Notebook scientific configuration differs from the frozen study.")
        source_asset = root / "native_assets" / ASSET
        original_raw = verify_original(source_asset, evidence)
        with ExitStack() as stack:
            guard_idle(root, local, parallel, stack)
            emit("Checking only the ten F-Oracle journals and their saved reference policy")
            audit, snapshots = audit_consumers(root, cfg, manifest, spec)
            put_new(local / "consumer_audit.json", canonical(audit))
            import numpy as np
            settings = {**default_settings("F-Oracle"), **cfg.get("framework_settings", {}).get("F-Oracle", {})}
            training_seed = learning.seed_for(cfg["base_seed"], "native_training", 3)
            rng = np.random.default_rng(learning.seed_for(training_seed, "fuzzy_policy", 0))
            policy = {"reference_states": spec["reward_policy"]["reference_states"], "scales": spec["reward_policy"]["scales"],
                      "intended_actions": rng.integers(0, 4, len(spec["reward_policy"]["reference_states"])).tolist(),
                      "state_threshold": settings["state_threshold"], "reward_scale": settings["reward_scale"],
                      "compliance_definition": "Algorithm_2_state_membership_selection; Eq9 ambiguity disclosed"}
            derived = learning.make_job_spec(manifest["subject"], learning.learning_settings(cfg), training_seed, reward_policy=policy)
            require(derived == spec, "Frozen subject/config/reference does not reproduce the exact target job.")
            session = root / "acceleration" / SESSION
            execution = read_json(session / "execution_manifest.json")
            expected_proof = execution.get("runtime", {}).get("proofs", {}).get("cuda", {})
            require(execution.get("source_id") == BASE_SOURCE and execution.get("study_fingerprint") == FINGERPRINT and
                    execution.get("runtime", {}).get("adapter_sha256") == ADAPTER_SHA and
                    expected_proof.get("passed") is True and expected_proof.get("status") == "verified_exact_observed_parity",
                    "Saved verified CUDA execution proof is missing or differs; no runtime gate was bypassed.")
            expected_receipt = expected_proof["receipt"]
            saved_request = read_json(session / "workers" / "native_0" / "request.json")
            require(scientific_config(saved_request["config"]) == manifest["scientific_config"], "Saved native worker configuration differs.")
            import torch
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                    "This checkpoint contains CUDA RNG state. Use a GPU runtime with one visible GPU; no CPU fallback is permitted.")
            torch.set_num_threads(int(cfg["cpu_threads"]))
            torch.set_num_interop_threads(int(execution["torch_interop_threads"]))
            precision = execution["torch_precision"]
            torch.backends.cuda.matmul.allow_tf32 = precision["cuda_matmul_allow_tf32"]
            torch.backends.cudnn.allow_tf32 = precision["cudnn_allow_tf32"]
            torch.set_float32_matmul_precision(precision["float32_matmul_precision"])
            torch.use_deterministic_algorithms(precision["deterministic_algorithms"], warn_only=precision["deterministic_warn_only"])
            import accelerated_runtime as adapter
            actual_runtime = adapter._runtime(torch.device("cuda:0"))
            diffs = parallel.identity_differences(expected_receipt["identity"]["runtime"], actual_runtime)
            put_new(local / "runtime_precheck.json", canonical({"expected": expected_receipt["identity"]["runtime"], "actual": actual_runtime, "differences": diffs}))
            require(not diffs, "GPU/software differs from the saved CUDA proof. Nothing was retrained. See runtime_precheck.json.")
            emit("Restoring the verified base model locally; one bounded reset/step preflight")
            cfg.update(device="cuda", local_work_root=str(local / "subject"))
            subject = campaign._recover(cfg, progress, "production")
            require(subject.subject_manifest["identity"] == manifest["subject"]["identity"], "Recovered subject identity differs.")
            require(learning.make_job_spec(subject.subject_manifest, learning.learning_settings(cfg), training_seed, reward_policy=policy) == spec,
                    "Live recovered subject does not reproduce the exact job identity.")
            emit("Checking the original acceleration adapter on six saved states; no new episode collection")
            proof = adapter.validate_and_install(subject, spec["reward_policy"]["reference_states"], benchmark_repeats=1)
            require(proof.get("passed") is True and proof.get("status") == "verified_exact_observed_parity", "Adapter parity failed.")
            compatible_runtime(expected_receipt, proof["receipt"], parallel)
            put_new(local / "runtime_proof.json", canonical(proof))
            stack.callback(adapter.uninstall, subject)
            safe_loader = stack.enter_context(safe_native_reads(torch, np))
            # Safe deserialization preflight of exact-known surviving bytes. No
            # mutable source files are passed to the learner.
            seed_checkpoint = local / "verified_checkpoint_000003.pt"
            put_new(seed_checkpoint, original_raw["checkpoint_000003.pt"])
            seed_state = safe_loader(seed_checkpoint, map_location="cpu")
            require(seed_state["spec"] == spec and len(seed_state.get("cuda_rng", [])) == 1,
                    "Surviving checkpoint spec or RNG evidence differs.")
            require({k: seed_state[k] for k in ("episodes", "updates", "episode_updates_done")} ==
                    evidence["checkpoint_000003_saved_counters"], "Surviving counters differ.")
            require(all(k in seed_state for k in ("optimizer", "rng", "mutation_rng", "python_rng", "torch_rng", "transition_buffer")),
                    "Surviving checkpoint is missing required optimizer/RNG state.")
            replay = local / "verified_selfplay_000000.pt"
            put_new(replay, original_raw["selfplay_000000.pt"])
            seed_game = safe_loader(replay, map_location="cpu")
            require(seed_game["episode_index"] == 0 and seed_state.get("replay_references") == [evidence["replay_reference"]],
                    "Surviving replay binding differs.")
            del seed_state, seed_game
            # Revalidate before the first new Drive write.
            require(verify_original(source_asset, evidence) == original_raw, "Original asset changed during preflight.")
            for rel, raw in snapshots.items():
                require(read_bytes(root / rel, 4 * MIB) == raw, "Original F-Oracle evidence changed during preflight.")
            branch = root / "recovery" / "foracle_asset_74bb151f_isolated_v1"
            binding = {"schema": VERSION, "asset_id": ASSET, "original_study_fingerprint": FINGERPRINT,
                "base_source_id": BASE_SOURCE, "engine_sha256": sha(read_bytes(__file__)), "evidence_sha256": EVIDENCE_SHA,
                "original_files": {k: sha(v) for k, v in original_raw.items()}, "original_consumer_files": audit["files"],
                "base_runtime_identity": expected_receipt["backend_identity"], "recovery_runtime_identity": proof["receipt"]["backend_identity"],
                "original_completion_claim": evidence["original_commit_000031"], "resume_boundary": evidence["surviving_commit_000003"],
                "target_spec": spec, "published_to_campaign": False,
                "scope": "One isolated native job, block3 policy0. No replacement, alias, consumer mutation, or campaign execution.",
                "original_training_gpu_model_unknown": True, "original_missing_checkpoint_bytes_recovered": False}
            require(branch.parent.exists(), "Expected existing study recovery directory is absent; inspect the study first.")
            emit("All preflight checks passed; preserving originals and preparing the separate recovery branch")
            staged_asset = stage_branch(branch, original_raw, evidence, binding, snapshots)
            put_new(branch / "source" / "recovery_impl.py", read_bytes(__file__))
            put_new(branch / "source" / "foracle_verified_evidence.json", evidence_bytes)
            before = verify_branch(staged_asset, spec, torch, evidence)
            call = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
            attempt = branch / "attempts" / call
            attempt.mkdir(parents=True, exist_ok=False)
            for filename in ("runtime_precheck.json", "runtime_proof.json", "consumer_audit.json"):
                put_new(attempt / filename, read_bytes(local / filename, 32 * MIB))
            put_new(attempt / "binding.json", canonical(binding))
            put_new(attempt / "start.json", canonical({"call_id": call, "before": {k: v for k, v in before.items() if k != "complete"},
                "hostname": socket.gethostname(), "pid": os.getpid(), "started_at": time.time(),
                "physical_preflight_steps": 1, "native_asset_only": True, "same_runtime_locks_held": True}))
            report.update(recovery_folder=str(branch), attempt_folder=str(attempt),
                          remaining_episodes_at_start=10 - before["episodes"], remaining_updates_at_start=100 - before["updates"])
            emit(f"Recovery boundary verified: {before['episodes']}/10 episodes and {before['updates']}/100 updates")
            clock = time.monotonic()
            if before["complete"] is None:
                report["training_started"] = True
                emit("Continuing only this isolated F-Oracle job; original campaign remains untouched")
                atomic_status(attempt / "status.json", report)
                asset = learning.ensure_learning_asset(subject, spec, branch / "native_assets", progress=progress,
                                                      stop_after_updates=None, allow_new_learning=True)
                require(asset.get("status") == "complete", "The isolated native job did not complete.")
            after = verify_branch(staged_asset, spec, torch, evidence)
            require(after["complete"] is not None and after["episodes"] == 10 and after["updates"] == 100,
                    "Final recovered branch did not pass its verification.")
            # Verify original evidence remained byte-identical, even after training.
            require(verify_original(source_asset, evidence) == original_raw, "Original native evidence changed externally during recovery.")
            for rel, raw in snapshots.items():
                require(read_bytes(root / rel, 4 * MIB) == raw, "Original F-Oracle evidence changed externally during recovery.")
            report.update(status="isolated_asset_recovered_not_published", episodes=10, updates=100,
                checkpoint_sha256=after["checkpoint_sha256"], inference_weights_sha256=after["complete"]["inference_weights_sha256"],
                recovery_reused=before["complete"] is not None, cost_provenance=result_costs(evidence, before, after, time.monotonic() - clock),
                original_evidence_verified_unchanged=True, finished_at=time.time(),
                next_action="Review this recovery diagnostic before explicitly routing any campaign consumer to the recovered branch. Do not run the old Execute cell yet.")
            emit("RECOVERED IN SEPARATE FOLDER — NOT YET PUBLISHED TO THE CAMPAIGN")
            atomic_status(attempt / "result.json", report)
            atomic_status(branch / "latest_result.json", report)
            for name in ("complete.json", "commit.json", "episode_boundaries.json"):
                put_new(attempt / ("recovered_" + name), read_bytes(staged_asset / name, 8 * MIB))
    except BaseException as exc:
        report.update(status="stopped_without_promotion", error_type=type(exc).__name__, reason=str(exc),
                      traceback=traceback.format_exc(), finished_at=time.time())
        emit("STOPPED SAFELY: " + str(exc))
        if attempt is not None:
            try:
                atomic_status(attempt / "result.json", report)
            except Exception as persist_error:
                report["recovery_report_save_error"] = str(persist_error)
        if not isinstance(exc, (Exception, KeyboardInterrupt, SystemExit)):
            raise
    finally:
        atomic_status(local / "result.json", report)
        # Compact diagnostic contains metadata only, not the original large
        # campaign, model pickle files, or 830-unit raw trace tree.
        diagnostic = local / "LunarLander_FOracle_Recovery_Diagnostic.zip"
        with zipfile.ZipFile(diagnostic, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("result.json", canonical(report))
            for name in ("runtime_precheck.json", "runtime_proof.json", "consumer_audit.json"):
                p = local / name
                if p.exists():
                    z.writestr(name, read_bytes(p, 32 * MIB))
            if attempt is not None:
                for name in ("binding.json", "start.json", "recovered_complete.json", "recovered_commit.json", "recovered_episode_boundaries.json"):
                    p = attempt / name
                    if p.exists():
                        z.writestr(name, read_bytes(p, 8 * MIB))
        if attempt is not None:
            try:
                put_new(attempt / diagnostic.name, read_bytes(diagnostic, 8 * MIB))
                report["diagnostic_drive_path"] = str(attempt / diagnostic.name)
            except Exception as exc:
                report["diagnostic_drive_copy_error"] = str(exc)
        report["diagnostic_local_path"] = str(diagnostic)
        atomic_status(local / "result.json", report)
        print("Diagnostic ZIP: " + str(diagnostic), flush=True)
        if report.get("diagnostic_drive_path"):
            print("Drive copy: " + report["diagnostic_drive_path"], flush=True)
    return report


if __name__ == "__main__":
    require(len(sys.argv) == 3 and sys.argv[1] == "--request", "Use the supplied Colab recovery cell.")
    outcome = run(read_json(sys.argv[2]))
    sys.exit(0 if outcome["status"] == "isolated_asset_recovered_not_published" else 2)
