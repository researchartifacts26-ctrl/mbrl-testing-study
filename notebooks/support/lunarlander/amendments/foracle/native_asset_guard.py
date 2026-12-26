"""Read-only guard for the unchanged, non-target F-Oracle native asset bank.

The supported layout is the pinned MuZero learner's 10 episodes, ten optimizer
updates per episode, checkpoint interval ten, and no mutations. The original
corrupt target is deliberately NOT accepted here: its reviewed isolated branch
has its own stricter, externally anchored recovery verifier.

No Torch module is imported. The caller supplies a module whose load operation
is already restricted to weights_only=True plus the narrow NumPy allowlist.
No file, pointer, budget, model, RNG state, or journal is modified by this code.
"""
from __future__ import annotations

import math
from pathlib import Path

import recovery_impl as _recovery


PINNED_NATIVE_SOURCE_SHA256 = "397bb974cbc267b51ce332aa8b2f34d9d0335a92bed996866b8ce10db2a898ca"
MAX_MEMBERS = 96


def _integer(value):
    return type(value) is int


def _validate_transition(commit, previous, require):
    """Accept precisely the pinned learner's normal and resumed transitions.

    Restoring an optimizer checkpoint already has episode_updates_done == 10.
    The pinned loop therefore proceeds directly to the next self-play episode
    (or completion), without writing the redundant episode boundary. Sequence
    is a persistence counter, not a fixed mathematical function of episodes.
    """
    phase, episodes, updates = (commit.get(k) for k in ("phase", "episodes", "updates"))
    require(_integer(episodes) and _integer(updates) and 1 <= episodes <= 10,
            "Native phase/counters do not match the pinned finite schedule.")
    require(phase in {"selfplay_committed", "optimizer_checkpoint", "episode_and_updates_committed", "complete"},
            "Native commit phase is not part of the pinned production learner.")
    if previous is None:
        valid = (phase, episodes, updates) == ("selfplay_committed", 1, 0)
    else:
        pp, pe, pu = (previous[k] for k in ("phase", "episodes", "updates"))
        valid = (
            phase == "selfplay_committed" and pp in {"optimizer_checkpoint", "episode_and_updates_committed"}
            and pe < 10 and episodes == pe + 1 and updates == pu == pe * 10
            or phase == "optimizer_checkpoint" and pp == "selfplay_committed"
            and episodes == pe and updates == pu + 10 == pe * 10
            or phase == "episode_and_updates_committed" and pp == "optimizer_checkpoint"
            and episodes == pe and updates == pu == pe * 10
            or phase == "complete" and pp in {"optimizer_checkpoint", "episode_and_updates_committed"}
            and (episodes, updates, pe, pu) == (10, 100, 10, 100)
        )
    require(valid, "Native phase/counters contain an invalid learner transition.")
    return phase, episodes, updates, 0 if phase == "selfplay_committed" else 10


def verify_native_asset(asset_dir, spec, torch, *, recovery=_recovery):
    """Validate exact named F-Oracle files; return new/partial/complete.

    asset_dir is the per-job directory, NOT the parent native_assets directory.
    Missing or empty directories are new jobs. Every nonempty directory needs a
    fully valid current commit, contiguous immutable chain, and exact file set.
    Ambiguous/interrupted publications stop rather than selecting another head.
    This function must run with the single-writer/runtime gates already held.
    """
    root = Path(asset_dir)
    require, read_json, read_bytes = recovery.require, recovery.read_json, recovery.read_bytes
    require(isinstance(spec, dict), "Native guard requires an explicit job specification.")
    asset_id = spec.get("training_instance_id")
    require(isinstance(asset_id, str) and len(asset_id) == 64 and
            all(c in "0123456789abcdef" for c in asset_id), "Invalid native asset identifier.")
    require(asset_id != recovery.ASSET, "Use the isolated-recovery verifier for the recovered target.")
    require(root.name == asset_id, "Native asset directory does not match its specification.")
    require(recovery.sha(recovery.canonical({k: v for k, v in spec.items() if k != "training_instance_id"})) == asset_id,
            "Native asset specification digest differs.")
    learning = spec.get("learning", {})
    require(all(_integer(learning.get(k)) and learning[k] == value for k, value in
                (("training_episodes", 10), ("updates_per_episode", 10), ("checkpoint_updates", 10))),
            "Native guard only supports the unchanged 10-episode / 100-update F-Oracle schedule.")
    require(spec.get("mutations") == [] and isinstance(spec.get("reward_policy"), dict)
            and bool(spec["reward_policy"]) and spec.get("environment") == {},
            "Native guard is restricted to unmutated F-Oracle reward-policy jobs.")
    recovery.no_symlink_ancestors(root)
    if not root.exists():
        return {"status": "new", "training_instance_id": asset_id, "root": str(root), "files": {}}
    require(root.is_dir(), "Native asset path is not a directory.")
    names = recovery.names_in(root, MAX_MEMBERS)
    if not names:
        return {"status": "new", "training_instance_id": asset_id, "root": str(root), "files": {}}
    require("commit.json" in names, "Native asset has files but no current commit; no files were adopted or reset.")
    require(not any(n.endswith(".writing") or n.startswith(".pending_") for n in names),
            "Unpublished native writing files exist; preserve them for diagnosis.")
    current_raw = read_bytes(root / "commit.json", recovery.MIB)
    import json
    current = json.loads(current_raw)
    sequence = current.get("sequence")
    require(_integer(sequence) and 1 <= sequence <= 31, "Native current sequence is outside the pinned finite schedule.")
    hashes = {"commit.json": recovery.sha(current_raw)}
    expected_names = {"commit.json"}
    commits = {}
    previous = None
    skipped_boundaries = []
    for number in range(1, sequence + 1):
        commit_name = f"commit_{number:06d}.json"
        checkpoint_name = f"checkpoint_{number:06d}.pt"
        raw = read_bytes(root / commit_name, recovery.MIB)
        commit = json.loads(raw)
        require(commit.get("schema") == "native_training_commit_v1" and
                commit.get("training_instance_id") == asset_id and
                _integer(commit.get("sequence")) and commit["sequence"] == number and
                commit.get("checkpoint") == checkpoint_name,
                "Native immutable commit identity/name differs.")
        phase, episodes, updates, done = _validate_transition(commit, previous, require)
        if previous is not None and previous["phase"] == "optimizer_checkpoint" and phase in {"selfplay_committed", "complete"}:
            skipped_boundaries.append(previous["episodes"])
        expected_previous = None if previous is None else {
            k: previous[k] for k in ("sequence", "checkpoint", "checkpoint_sha256")
        }
        require(commit.get("previous_commit") == expected_previous,
                "Native immutable checkpoint chain is not contiguous.")
        wall = commit.get("observed_seconds_lower_bound")
        require(isinstance(wall, (int, float)) and not isinstance(wall, bool) and
                math.isfinite(wall) and wall >= 0 and
                (previous is None or wall >= previous["observed_seconds_lower_bound"]),
                "Native cumulative timing decreased or became invalid.")
        checkpoint_hash = recovery.sha(read_bytes(root / checkpoint_name, 16 * recovery.MIB))
        require(checkpoint_hash == commit.get("checkpoint_sha256"), "Native committed checkpoint hash differs.")
        hashes[commit_name] = recovery.sha(raw)
        hashes[checkpoint_name] = checkpoint_hash
        expected_names.update((commit_name, checkpoint_name))
        commits[number] = commit
        previous = commit
    require(current == previous, "Native current head differs from its immutable commit; no rollback attempted.")
    state = torch.load(root / current["checkpoint"], map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state.get("spec") == spec, "Native checkpoint specification differs.")
    required = {"network", "optimizer", "logs", "rng", "mutation_rng", "python_rng", "torch_rng", "cuda_rng",
                "transition_buffer", "wall_seconds", "replay_references", "timing_incomplete"}
    require(required <= set(state), "Native checkpoint lacks required optimizer/replay/RNG state.")
    require(all(_integer(state.get(k)) and state[k] == value for k, value in
                (("episodes", episodes), ("updates", updates), ("episode_updates_done", done))),
            "Native checkpoint counters disagree with the committed head.")
    require(isinstance(state["cuda_rng"], (list, tuple)) and len(state["cuda_rng"]) == 1,
            "Expected native RNG state for exactly one CUDA device.")
    require(isinstance(state["optimizer"], dict) and isinstance(state["optimizer"].get("state"), dict)
            and (updates == 0 or bool(state["optimizer"]["state"])), "Native optimizer state is absent.")
    require(isinstance(state["network"], dict) and bool(state["network"]), "Native network state is absent.")
    require(all(torch.is_tensor(v) for v in state["network"].values()), "Native network state contains non-tensors.")
    require(all(torch.isfinite(v).all().item() for v in state["network"].values() if v.is_floating_point()),
            "Native network contains nonfinite parameters.")
    require(state["wall_seconds"] == current["observed_seconds_lower_bound"], "Native checkpoint timing differs from its commit.")
    require(type(state["timing_incomplete"]) is bool and state["timing_incomplete"] == current.get("timing_incomplete"),
            "Native timing-completeness flag differs.")
    logs = state["logs"]
    require(isinstance(logs, list) and len(logs) == episodes and
            [x.get("episode") for x in logs] == list(range(episodes)) and
            [x.get("observed_training_updates_before_episode") for x in logs] == list(range(0, episodes * 10, 10)),
            "Native logs do not match the committed episode/update prefix.")
    references = state["replay_references"]
    require(isinstance(references, list) and len(references) == episodes, "Native replay prefix has the wrong population size.")
    for index, ref in enumerate(references):
        name = f"selfplay_{index:06d}.pt"
        receipt_name = f"selfplay_{index:06d}.json"
        require(isinstance(ref, dict) and set(ref) == {"file", "sha256"} and ref["file"] == name,
                "Native replay reference is unsafe or outside the exact episode prefix.")
        raw = read_bytes(root / name, 16 * recovery.MIB)
        require(recovery.sha(raw) == ref["sha256"], "Native replay hash differs.")
        receipt_raw = read_bytes(root / receipt_name, recovery.MIB)
        require(json.loads(receipt_raw) == ref, "Native replay receipt differs from its checkpoint reference.")
        game = torch.load(root / name, map_location="cpu", weights_only=True)
        require(isinstance(game, dict) and _integer(game.get("episode_index")) and game["episode_index"] == index,
                "Native replay payload has the wrong episode index.")
        expected_names.update((name, receipt_name))
        hashes[name], hashes[receipt_name] = ref["sha256"], recovery.sha(receipt_raw)
    expected_boundaries = {str(c["episodes"]): {k: c[k] for k in
                           ("checkpoint", "checkpoint_sha256", "episodes", "updates")}
                           for c in commits.values() if c["phase"] == "episode_and_updates_committed"}
    if expected_boundaries:
        raw = read_bytes(root / "episode_boundaries.json", recovery.MIB)
        require(json.loads(raw) == expected_boundaries, "Native episode-boundary map differs; no missing boundary was inferred.")
        hashes["episode_boundaries.json"] = recovery.sha(raw)
        expected_names.add("episode_boundaries.json")
    complete = None
    if phase == "complete":
        require("complete.json" in names and "inference_weights.pt" in names,
                "Final native checkpoint publication is incomplete; no extra training or repair was started.")
        raw = read_bytes(root / "complete.json", 8 * recovery.MIB)
        complete = json.loads(raw)
        require(complete.get("status") == "complete" and complete.get("spec") == spec and
                all(complete.get(k) == current.get(k) for k in current),
                "Native completion metadata disagrees with its final commit.")
        require(complete.get("learning_logs") == logs and complete.get("replay_episodes_retained") == 10 and
                complete.get("training_environment_inputs") == [x.get("case") for x in logs] and
                complete.get("inference_weights") == "inference_weights.pt",
                "Native completion logs/replay/weights metadata differs.")
        weights_raw = read_bytes(root / "inference_weights.pt", 4 * recovery.MIB)
        require(recovery.sha(weights_raw) == complete.get("inference_weights_sha256"), "Native inference weights hash differs.")
        weights = torch.load(root / "inference_weights.pt", map_location="cpu", weights_only=True)
        require(isinstance(weights, dict) and set(weights) == set(state["network"]) and
                all(torch.is_tensor(weights[k]) and torch.equal(weights[k], state["network"][k].cpu()) for k in weights),
                "Native inference weights do not match the committed final network.")
        hashes["complete.json"], hashes["inference_weights.pt"] = recovery.sha(raw), recovery.sha(weights_raw)
        expected_names.update(("complete.json", "inference_weights.pt"))
    require(names == expected_names,
            "Unexpected or unpublished native files exist; they were not adopted, removed, or overwritten: " +
            ", ".join(sorted(names - expected_names)))
    # Recheck mutable heads and the flat inventory after the bounded audit.
    # Immutables were individually hashed above; the caller retains ownership.
    require(read_bytes(root / "commit.json", recovery.MIB) == current_raw and
            recovery.names_in(root, MAX_MEMBERS) == names, "Native asset changed during verification.")
    if complete is not None:
        require(recovery.sha(read_bytes(root / "complete.json", 8 * recovery.MIB)) == hashes["complete.json"],
                "Native completion changed during verification.")
    return {"status": "complete" if complete is not None else "partial", "training_instance_id": asset_id,
            "root": str(root), "sequence": sequence, "episodes": episodes, "updates": updates,
            "checkpoint_sha256": current["checkpoint_sha256"], "files": hashes, "complete": complete,
            "episode_boundaries_recorded": sorted(map(int, expected_boundaries)),
            "optimizer_resume_skipped_boundary_records": skipped_boundaries}
