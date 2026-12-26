"""Read native-asset metadata without loading a model or running a campaign.

The returned times are *recorded lower bounds*, never billed compute. A native
asset can be consumed by many tester units; it is charged once. A derived NEI
prefix is not a second training job. An explicitly bound recovery branch adds
only work after its retained prefix to the recorded original cost. Enclosing
invocation wall times and calibration times are reported separately, not added.

Only JSON metadata and selected checksummed JSON.gz calibration envelopes are
read. Checkpoint/weights hashes are recorded claims; their binary files are not
read and are not reported as independently verified here. No scientific source
module, pickle, tensor library, or environment is imported.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


MAX_METADATA_BYTES = 64 * 1024 * 1024


def _canonical(value, *, ascii=False):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=ascii, allow_nan=False).encode("utf-8")


def _digest(value, *, ascii=False):
    return hashlib.sha256(_canonical(value, ascii=ascii)).hexdigest()


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Duplicate JSON key: " + key)
        out[key] = value
    return out


def _read(path, base):
    path.resolve().relative_to(base.resolve())
    if path.is_symlink():
        raise ValueError("Metadata symlink is not accepted")
    with path.open("rb") as stream:
        raw = stream.read(MAX_METADATA_BYTES + 1)
    if len(raw) > MAX_METADATA_BYTES:
        raise ValueError("Metadata exceeds read limit")
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            data = stream.read(MAX_METADATA_BYTES + 1)
    else:
        data = raw
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError("Expanded metadata exceeds read limit")
    value = json.loads(data.decode("utf-8"), parse_constant=_reject_constant,
                       object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError("Metadata root must be an object")
    source = {"path": path.relative_to(base).as_posix(),
              "metadata_sha256": hashlib.sha256(raw).hexdigest(),
              "bytes": len(raw)}
    return value, source


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _equal_seconds(a, b):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-7)


def _issue(kind, path, detail):
    return {"kind": kind, "path": str(path), "detail": detail}


def _category(spec, prefix):
    if prefix:
        return "derived_prefix"
    if spec.get("reward_policy") is not None:
        return "fuzzy_reward_continuation"
    if spec.get("mutations"):
        return "mutation_" + "+".join(str(m.get("operator", "unknown")) for m in spec["mutations"])
    if spec.get("environment"):
        return "changed_environment_continuation"
    return "shared_original_continuation" if spec else "unclassified_recorded_training"


def collect_native_asset_metadata(root):
    """Return provenance, independently deduplicated costs, conflicts and gaps.

    ``root`` may be the returned targeted bundle (containing inputs/targeted),
    its inputs/targeted directory, or a campaign root. Discovery is bounded to
    native_assets/* and recovery/*/{native_assets/*,asset_receipts/*}; no campaign
    event/state tree or model file is traversed. Conflicting assets are retained
    but excluded from the resolved-cost subtotal. A subtotal with any exclusions
    is not a complete campaign cost.
    """
    root = Path(root)
    base = root / "inputs" / "targeted" if (root / "inputs" / "targeted").is_dir() else root
    conflicts, gaps, sources = [], [], []
    variants = defaultdict(list)
    bindings = {}
    receipts = []

    def read(path):
        try:
            value, source = _read(path, base)
            sources.append(source)
            return value, source
        except (OSError, ValueError, UnicodeError) as error:
            gaps.append(_issue("metadata_read_failed", path.relative_to(base), str(error)))
            return None, None

    locations = []
    original = base / "native_assets"
    if original.is_dir():
        locations.append((original, "original", None))
    recoveries = base / "recovery"
    if recoveries.is_dir():
        for branch in sorted(p for p in recoveries.iterdir() if p.is_dir()):
            binding_path = branch / "binding.json"
            if binding_path.is_file():
                value, source = read(binding_path)
                if value is not None:
                    bindings[branch.name] = (value, source)
            native_root = branch / "native_assets"
            if native_root.is_dir():
                locations.append((native_root, "recovery", branch.name))
            receipt_root = branch / "asset_receipts"
            if receipt_root.is_dir():
                for path in sorted(receipt_root.glob("*.json")):
                    value, source = read(path)
                    if value is not None:
                        receipts.append({"data": value, "source": source})

    for native_root, origin, branch in locations:
        for folder in sorted(p for p in native_root.iterdir() if p.is_dir()):
            documents = {}
            for name in ("complete.json", "commit.json", "episode_boundaries.json"):
                path = folder / name
                if path.is_file():
                    value, source = read(path)
                    if value is not None:
                        documents[name] = (value, source)
            if not documents:
                continue
            complete = documents.get("complete.json", (None, None))[0]
            commit = documents.get("commit.json", (None, None))[0]
            chosen = complete or commit
            if not chosen:
                gaps.append(_issue("asset_has_no_commit_or_completion", folder.relative_to(base), "Only auxiliary metadata captured"))
                continue
            spec = chosen.get("spec") or {}
            aid = chosen.get("training_instance_id") or spec.get("training_instance_id")
            local_conflicts = []
            if not aid or aid != folder.name:
                local_conflicts.append("training identity does not match asset folder")
            if spec:
                actual_spec_id = _digest({k: v for k, v in spec.items() if k != "training_instance_id"}, ascii=True)
                if actual_spec_id != aid or spec.get("training_instance_id") != aid:
                    local_conflicts.append("specification identity digest mismatch")
            if complete and commit:
                for key in ("training_instance_id", "checkpoint_sha256", "episodes", "updates", "sequence"):
                    if key in complete and key in commit and complete[key] != commit[key]:
                        local_conflicts.append("completion/commit mismatch: " + key)
                if not _equal_seconds(_seconds(complete.get("observed_seconds_lower_bound")),
                                      _seconds(commit.get("observed_seconds_lower_bound"))):
                    local_conflicts.append("completion/commit timing mismatch")
            relative = folder.relative_to(base).as_posix()
            for detail in local_conflicts:
                conflicts.append(_issue("asset_metadata_conflict", relative, detail))
            prefix = chosen.get("prefix_reused_from")
            item = {"training_instance_id": aid, "location": relative,
                    "origin": origin, "recovery_branch": branch,
                    "completion_present": complete is not None,
                    "completion_status": complete.get("status") if complete else None,
                    "recorded_phase": chosen.get("phase"), "episodes": chosen.get("episodes"),
                    "updates": chosen.get("updates"), "spec": spec,
                    "spec_sha256": _digest(spec, ascii=True) if spec else None,
                    "category": _category(spec, prefix), "prefix_reused_from": prefix,
                    "observed_seconds_lower_bound": _seconds(chosen.get("observed_seconds_lower_bound")),
                    "additional_native_training_seconds": _seconds(chosen.get("additional_native_training_seconds")),
                    "timing_incomplete": chosen.get("timing_incomplete", True),
                    "checkpoint_sha256_claim": chosen.get("checkpoint_sha256"),
                    "inference_weights_sha256_claim": chosen.get("inference_weights_sha256"),
                    "model_bytes_verified": False, "metadata_conflicted": bool(local_conflicts),
                    "metadata_sources": [v[1] for v in documents.values()],
                    "completion_sha256": documents["complete.json"][1]["metadata_sha256"] if complete else None,
                    "_commit": commit, "_complete": complete,
                    "_boundaries": documents.get("episode_boundaries.json", ({}, None))[0]}
            variants[aid or relative].append(item)

    by_location = {row["location"]: row for group in variants.values() for row in group}
    receipt_rows = []
    seen_receipts = {}
    for receipt in receipts:
        value, source = receipt["data"], receipt["source"]
        row = {**source, "training_instance_id": value.get("training_instance_id"),
               "asset_relative_path": value.get("asset_relative_path"), "origin": value.get("origin"),
               "training_block": value.get("training_block"), "policy_index": value.get("policy_index"),
               "route_id": value.get("route_id"), "completion_sha256_claim": value.get("completion_sha256"),
               "checkpoint_sha256_claim": value.get("checkpoint_sha256"),
               "inference_weights_sha256_claim": value.get("inference_weights_sha256"),
               "model_bytes_verified": False}
        target = by_location.get(row["asset_relative_path"])
        checks = {"target_present": target is not None}
        if target:
            for source_key, target_key in (("training_instance_id", "training_instance_id"),
                                           ("completion_sha256", "completion_sha256"),
                                           ("checkpoint_sha256", "checkpoint_sha256_claim"),
                                           ("inference_weights_sha256", "inference_weights_sha256_claim"),
                                           ("spec_sha256", "spec_sha256")):
                checks[source_key] = value.get(source_key) == target.get(target_key)
        row["metadata_checks"] = checks
        row["metadata_binding_verified"] = all(checks.values())
        if not row["metadata_binding_verified"]:
            conflicts.append(_issue("receipt_binding_mismatch", row["path"], checks))
        key = (row["training_instance_id"], row["route_id"], row["training_block"], row["policy_index"])
        digest = _digest(value)
        if key in seen_receipts and seen_receipts[key] != digest:
            conflicts.append(_issue("receipt_identity_conflict", row["path"], "Distinct content for one route/job identity"))
        seen_receipts[key] = digest
        receipt_rows.append(row)

    assets = []
    for aid, group in sorted(variants.items()):
        originals = [r for r in group if r["origin"] == "original"]
        branches = [r for r in group if r["origin"] == "recovery"]
        complete = [r for r in group if r["completion_status"] == "complete"]
        specs = {r["spec_sha256"] for r in group if r["spec"]}
        resolved = not any(r["metadata_conflicted"] for r in group) and len(originals) == 1 and len(specs) <= 1
        cost = None
        components = []
        category = next((r["category"] for r in group if r["spec"]), group[0]["category"])
        if len(specs) > 1:
            conflicts.append(_issue("training_spec_conflict", aid, "Distinct specifications for one training identity"))
        if len(originals) != 1:
            gaps.append(_issue("original_asset_not_unique", aid, "Expected one captured original metadata location"))
        if originals:
            initial = originals[0]
            if initial["prefix_reused_from"]:
                cost = initial["additional_native_training_seconds"]
                if initial["prefix_reused_from"] not in variants:
                    gaps.append(_issue("derived_prefix_parent_not_captured", aid, initial["prefix_reused_from"]))
                if cost is None:
                    gaps.append(_issue("derived_prefix_additional_time_unknown", aid, "Cumulative prefix time must not be charged again"))
            else:
                cost = initial["observed_seconds_lower_bound"]
            if cost is not None:
                components.append({"kind": "original_once" if not initial["prefix_reused_from"] else "prefix_additional_only",
                                   "location": initial["location"], "seconds": cost})
            # Multiple recovered branches cannot be assumed disjoint. Preserve
            # them and withhold a combined cost rather than adding blindly.
            if len(branches) > 1:
                resolved = False
                conflicts.append(_issue("multiple_recovery_cost_overlap_unresolved", aid, "More than one recovered branch"))
            for branch in branches:
                binding_pair = bindings.get(branch["recovery_branch"])
                binding = binding_pair[0] if binding_pair else {}
                bound_original = binding.get("original_completion_claim") or {}
                boundary = binding.get("resume_boundary") or {}
                prefix_seconds = _seconds(boundary.get("observed_seconds_lower_bound"))
                branch_seconds = branch["observed_seconds_lower_bound"]
                old_seconds = initial["observed_seconds_lower_bound"]
                captured_boundary = initial["_boundaries"].get(str(boundary.get("episodes"))) or {}
                required_boundary_keys = {"checkpoint", "checkpoint_sha256", "episodes", "updates"}
                checks = {
                    "schema": binding.get("schema") == "foracle_isolated_recovery_v1",
                    "asset_id": binding.get("asset_id") == aid,
                    "original_commit": bool(initial["_commit"]) and bound_original == initial["_commit"],
                    "target_spec": binding.get("target_spec") == branch["spec"],
                    "prefix_record": (required_boundary_keys <= captured_boundary.keys()
                                      and all(boundary.get(k) == v for k, v in captured_boundary.items())),
                    "nonnegative_times": None not in (prefix_seconds, branch_seconds, old_seconds),
                    "timing_order": (None not in (prefix_seconds, branch_seconds, old_seconds)
                                     and prefix_seconds <= branch_seconds and prefix_seconds <= old_seconds),
                }
                if all(checks.values()) and cost is not None:
                    additional = branch_seconds - prefix_seconds
                    cost += additional
                    components.append({"kind": "recovery_suffix_only", "location": branch["location"],
                                       "retained_prefix_seconds_not_recharged": prefix_seconds,
                                       "branch_cumulative_seconds": branch_seconds, "seconds": additional,
                                       "binding_source": binding_pair[1],
                                       "original_missing_checkpoint_bytes_recovered": binding.get("original_missing_checkpoint_bytes_recovered"),
                                       "original_training_gpu_model_unknown": binding.get("original_training_gpu_model_unknown")})
                else:
                    resolved = False
                    conflicts.append(_issue("recovery_cost_binding_unresolved", branch["location"], checks))
        if cost is None:
            resolved = False
            gaps.append(_issue("recorded_training_time_unknown", aid, "No usable nonnegative additional/cumulative metadata time"))
        assets.append({"training_instance_id": aid, "category": category,
                       "completion_metadata_present": bool(complete),
                       "completed_output_locations": [r["location"] for r in complete],
                       "distinct_completed_weight_hash_claims": sorted({r["inference_weights_sha256_claim"] for r in complete if r["inference_weights_sha256_claim"]}),
                       "model_bytes_verified": False, "cost_resolved_for_captured_metadata": resolved,
                       "recorded_spent_seconds_lower_bound": cost if resolved else None,
                       "cost_components": components, "timing_incomplete": any(r["timing_incomplete"] for r in group),
                       "variants": [{k: v for k, v in r.items() if not k.startswith("_")} for r in group]})

    calibrations = []
    for path in sorted((base / "shared_assets").glob("*/*.json.gz")):
        value, source = read(path)
        if value is None:
            continue
        payload = value.get("payload")
        valid = isinstance(payload, dict) and value.get("sha256") == _digest(payload)
        if not valid:
            conflicts.append(_issue("calibration_envelope_hash_mismatch", source["path"], "Raw packed JSON payload digest mismatch"))
            continue
        identity = payload.get("identity") or {}
        calibrations.append({**source, "payload_sha256": value["sha256"],
                             "kind": identity.get("kind"), "identity": identity,
                             "created_seconds": _seconds(payload.get("created_seconds")),
                             "producer_transaction": payload.get("producer_transaction"),
                             "enclosing_time_overlap": "May already be inside its producer invocation; do not add to invocation wall time"})
    groups = defaultdict(list)
    for asset in assets:
        groups[asset["category"]].append(asset)
    totals = [{"category": key, "unique_training_identities": len(rows),
               "resolved_cost_identities": sum(r["cost_resolved_for_captured_metadata"] for r in rows),
               "recorded_spent_seconds_lower_bound": sum(r["recorded_spent_seconds_lower_bound"] or 0 for r in rows)}
              for key, rows in sorted(groups.items())]
    return {"schema": "native_asset_metadata_review_v1", "metadata_only": True,
            "model_bytes_read": False, "campaign_code_imported": False,
            "unique_training_identities": len(assets),
            "completion_metadata_identities": sum(a["completion_metadata_present"] for a in assets),
            "derived_prefix_identities": sum(a["category"] == "derived_prefix" for a in assets),
            "recorded_spent_seconds_lower_bound_resolved_subtotal": sum(a["recorded_spent_seconds_lower_bound"] or 0 for a in assets),
            "unresolved_cost_identities": sum(not a["cost_resolved_for_captured_metadata"] for a in assets),
            "full_billed_compute_known": False,
            "scope": "Only captured native asset metadata; not historical base training, test invocations, or full experiment replication",
            "cost_warning": "Do not add child training/calibration times to enclosing invocation wall times. Consumers, receipts and NEI prefixes are not new training jobs.",
            "assets": assets, "category_costs": totals, "receipts": receipt_rows,
            "shared_calibrations": calibrations, "metadata_sources": sources,
            "conflicts": conflicts, "gaps": gaps}
