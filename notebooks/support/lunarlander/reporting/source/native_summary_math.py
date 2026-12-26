"""Read-only, claim-specific review of saved LunarLander native summaries.

This module never imports the evaluated campaign, loads model checkpoints, or
executes a policy.  It reviews exported summary records, not raw event bytes.
The caller supplies the SHA256 of the exact source file.  No experimental data
are embedded in this module.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any


FRAMEWORKS = (
    "QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT", "STARLA",
    "NR-RL", "pi-Fuzz", "SBF", "MDPMorph", "DLBT", "AdaStop",
    "CUSUM-RL", "F-Oracle", "AlphaTest", "RLMutation", "μPRL", "FS",
)
QUALIFIER = (
    "Review of saved summary records only. Raw episodes, checkpoint bytes, "
    "claim prerequisites, and independent truth have not been verified by "
    "this module. Record counts are not independent sample sizes."
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _count(values: list[Any]) -> dict[str, int]:
    """Use JSON keys so false, null and zero cannot collapse together."""
    return dict(sorted(Counter(_canonical(value) for value in values).items()))


def _require_bool_or_null(value: Any, label: str) -> None:
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean or null, not a numeric code")


def _validate(data: dict[str, Any], source_sha256: str) -> list[dict[str, Any]]:
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("source_sha256 must be the lowercase SHA256 of the source bytes")
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise ValueError("Expected an object containing a records list")
    _canonical(data)  # Reject nonfinite JSON values before any derived output.
    records = data["records"]
    for index, row in enumerate(records):
        if not isinstance(row, dict) or not isinstance(row.get("record"), dict):
            raise ValueError(f"Record {index}: missing nested record object")
        if row.get("framework") not in FRAMEWORKS:
            raise ValueError(f"Record {index}: unknown framework {row.get('framework')!r}")
        if not isinstance(row.get("unit_id"), str) or not row["unit_id"]:
            raise ValueError(f"Record {index}: missing unit_id")
        if not isinstance(row.get("record_category"), str):
            raise ValueError(f"Record {index}: missing record_category")
        for key in ("native_alarm", "truth"):
            _require_bool_or_null(row.get(key), f"Record {index} wrapper {key}")
            _require_bool_or_null(row["record"].get(key), f"Record {index} nested {key}")
    return records


def _base(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in (
        "unit_id", "framework", "condition", "tester_rep", "record_category",
        "record_index", "claim", "decision_unit",
    )}


def _join_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    record = row["record"]
    return (row["framework"], row["unit_id"],
            _canonical(record.get("operator")), _canonical(record.get("point")))


def _pair_membership(pairs: list[dict[str, Any]]) -> Counter:
    return Counter((pair.get("original_training_id"), pair.get("mutant_training_id"))
                   for pair in pairs)


def _adastop(rows: list[dict[str, Any]], issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["unit_id"]].append(row)
    result = []
    for unit_id, unit_rows in sorted(grouped.items()):
        looks = [r["record"].get("decision", {}).get("look") for r in unit_rows]
        valid_looks = all(type(look) is int and look >= 1 for look in looks)
        if not valid_looks:
            issues.append({"kind": "adastop_look_missing_or_invalid", "unit_id": unit_id})
            result.append({**_base(unit_rows[0]), "saved_look_records": len(unit_rows),
                           "classification": "saved_final_look_unavailable", "last_look": None})
            continue
        last_look = max(looks)
        last_rows = [r for r in unit_rows if r["record"]["decision"]["look"] == last_look]
        variants = {_canonical(r["record"]) for r in last_rows}
        row = last_rows[0]
        record, decision = row["record"], row["record"]["decision"]
        finished, alarm = decision.get("finished"), record.get("native_alarm")
        if len(variants) != 1:
            classification = "conflicting_saved_last_look"
            issues.append({"kind": classification, "unit_id": unit_id, "last_look": last_look})
        elif finished is not True:
            classification = "unfinished_saved_sequential_decision"
        elif alarm is True:
            classification = "completed_alarm_unverified"
        elif alarm is False:
            classification = "completed_no_alarm_unverified"
        else:
            classification = "completed_decision_alarm_unavailable"
        result.append({
            **_base(row), "saved_look_records": len(unit_rows), "last_look": last_look,
            "last_look_duplicate_records": len(last_rows), "last_look_content_variants": len(variants),
            "finished": finished, "native_alarm": alarm, "decisions": decision.get("decisions"),
            "scores_per_arm": decision.get("scores_per_arm"), "saved_truth": record.get("truth"),
            "saved_truth_reason": record.get("truth_reason"), "classification": classification,
            "scientific_validity": "not_established_by_summary_review",
        })
    return result


def _foracle(rows: list[dict[str, Any]], issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        block = row["record"].get("training_block")
        if type(block) is not int or block < 1:
            issues.append({"kind": "foracle_training_block_missing_or_invalid", "unit_id": row["unit_id"]})
            # Never combine unrelated missing-block records.
            key = f"unresolved:{row['unit_id']}:{row.get('record_index')}"
        else:
            key = str(block)
        grouped[key].append(row)
    result = []
    for key, block_rows in sorted(grouped.items()):
        content = []
        for row in block_rows:
            content.append({k: v for k, v in row["record"].items() if k != "tester_repetition"})
        variants = {_canonical(record) for record in content}
        conflict = len(variants) != 1 or key.startswith("unresolved:")
        if conflict:
            issues.append({"kind": "foracle_shared_block_not_collapsible", "block_key": key,
                           "content_variants": len(variants)})
        first = block_rows[0]["record"]
        policies = first.get("policy_results", []) if not conflict else []
        if conflict:
            classification = "shared_summary_conflict"
        elif first.get("status") == "computed":
            classification = "shared_computed_result_unverified"
        else:
            classification = "shared_saved_result_requires_review"
        result.append({
            "training_block": first.get("training_block"), "saved_consumer_records": len(block_rows),
            "consumer_unit_ids": sorted({r["unit_id"] for r in block_rows}),
            "content_variants_excluding_consumer_rep": len(variants),
            "identical_shared_summary_verified": not conflict,
            "classification": classification,
            "native_alarm": first.get("native_alarm") if not conflict else None,
            "saved_status": first.get("status") if not conflict else None,
            "saved_truth": first.get("truth") if not conflict else None,
            "saved_truth_reason": first.get("truth_reason") if not conflict else None,
            "origin": first.get("origin") if not conflict else None,
            "passing_fraction": first.get("passing_fraction") if not conflict else None,
            "policy_results": [
                {"policy_id": p.get("policy_id"), "training_instance_id": p.get("training_instance_id"),
                 "trend": p.get("trend"), "saved_series_length": len(p.get("series", [])),
                 "saved_selected_step_counts": p.get("selected_step_counts")}
                for p in policies if isinstance(p, dict)
            ],
            "independent_training_validity": "not_established_by_summary_identity",
        })
    return result


def _populations(records: list[dict[str, Any]], issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs_by_key: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["framework"] in ("RLMutation", "μPRL") and row["record_category"] == "native_decisions":
            pairs_by_key[_join_key(row)].append(row)
    result = []
    for row in records:
        if row["framework"] not in ("RLMutation", "μPRL") or row["record_category"] != "population_decisions":
            continue
        record = row["record"]
        linked = pairs_by_key[_join_key(row)]
        declared_pairs = record.get("training_pairs")
        usable_pair_list = (isinstance(declared_pairs, list)
                            and all(isinstance(pair, dict) for pair in declared_pairs))
        observed_pairs = [r["record"] for r in linked]
        all_pair_ids_present = all(
            isinstance(p.get("original_training_id"), str) and isinstance(p.get("mutant_training_id"), str)
            for p in ((declared_pairs if usable_pair_list else []) + observed_pairs)
        )
        pair_match = (usable_pair_list and all_pair_ids_present
                      and type(record.get("independent_pairs")) is int
                      and record["independent_pairs"] == len(linked) == len(declared_pairs)
                      and _pair_membership(declared_pairs) == _pair_membership(observed_pairs))
        if not pair_match:
            issues.append({"kind": "population_pair_summary_link_mismatch", "unit_id": row["unit_id"],
                           "population_verdict_id": record.get("population_verdict_id")})
        native = record.get("native") if isinstance(record.get("native"), dict) else {}
        procedure_status = record.get("status")
        native_status = native.get("status")
        if procedure_status == "population_pending":
            classification = "population_pending"
        elif isinstance(native_status, str) and native_status.startswith("inconclusive"):
            classification = "inconclusive_recorded_native_rule"
        elif row["framework"] == "μPRL" and procedure_status == "complete" and record.get("sensitivity") is None:
            classification = "completed_population_sensitivity_unavailable"
        elif row["framework"] == "RLMutation" and native_status == "computed":
            classification = "computed_native_verdict_unverified"
        else:
            classification = "saved_population_requires_review"
        result.append({
            **_base(row), "population_verdict_id": record.get("population_verdict_id"),
            "operator": record.get("operator"), "point": record.get("point"),
            "procedure_status": procedure_status, "native_status": native_status,
            "classification": classification, "native_alarm": record.get("native_alarm"),
            "native_killed": native.get("native_killed"),
            "declared_independent_pairs": record.get("independent_pairs"),
            "required_pairs": record.get("required_pairs"), "linked_pair_record_count": len(linked),
            "exact_pair_summary_membership_verified": pair_match,
            "declared_training_pairs": declared_pairs,
            "saved_episode_id_count": len(record.get("episode_ids", [])),
            "raw_p_value": native.get("p_value"),
            "raw_paired_signflip_p_value": record.get("paired_signflip_p_value"),
            "cohen_d": native.get("cohen_d"), "mean_difference": native.get("mean_difference"),
            "source_artifact_power": native.get("source_artifact_power"),
            "corrected_two_group_power": native.get("corrected_two_group_power"),
            "source_ratio_kill_fraction": native.get("source_ratio_kill_fraction"),
            "source_ratio_killed": native.get("source_ratio_killed"),
            "ratio_undefined_reason": native.get("ratio_undefined_reason"),
            "saved_multiplicity_note": record.get("multiplicity"),
            "killable": record.get("killable"), "killability_rate": record.get("killability_rate"),
            "killing_rates": record.get("killing_rates"), "sensitivity": record.get("sensitivity"),
            "triviality_diagnostic": record.get("triviality_diagnostic"),
            "triviality_established": record.get("triviality_established"),
            "likely_equivalent_within_declared_exposure": record.get("likely_equivalent_within_declared_exposure"),
            "saved_reason": record.get("reason"), "scientific_validity": "not_established_by_summary_review",
        })
    return result


def review_native(data: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    """Return a deterministic review without changing ``data`` or reading files.

    The SHA256 is supplied by the caller; this function cannot verify it against
    bytes that it was not given. The CLI and parent runner must hash source bytes.
    """
    records = _validate(data, source_sha256)
    issues: list[dict[str, Any]] = []
    for row in records:
        for key in ("framework", "claim", "native_alarm", "truth"):
            if key in row["record"] and key in row and row[key] != row["record"][key]:
                issues.append({"kind": "wrapper_nested_field_disagreement", "unit_id": row["unit_id"],
                               "record_category": row["record_category"], "record_index": row.get("record_index"),
                               "field": key})
    by_framework = {fw: [r for r in records if r["framework"] == fw] for fw in FRAMEWORKS}
    adastop = _adastop([r for r in by_framework["AdaStop"] if r["record_category"] == "native_decisions"], issues)
    foracle = _foracle([r for r in by_framework["F-Oracle"] if r["record_category"] == "native_decisions"], issues)
    populations = _populations(records, issues)
    cusum = []
    for row in by_framework["CUSUM-RL"]:
        record = row["record"]
        status = record.get("status")
        encoding = record.get("diagnostic_encoding_receipt") or {}
        cusum.append({
            **_base(row), "control": record.get("control"), "saved_status": status,
            "classification": ("inconclusive_recorded_native_rule" if isinstance(status, str) and status.startswith("inconclusive")
                               else "native_result_requires_review"),
            "native_alarm": record.get("native_alarm"), "raw_p_value": record.get("p_value"),
            "inference_eligible": record.get("inference_eligible"), "identified_splits": record.get("identified_splits"),
            "saved_truth": record.get("truth"), "saved_truth_reason": record.get("truth_reason"),
            "reason": record.get("reason"), "dataset_split_id": record.get("dataset_split_id"),
            "shared_control_dataset": record.get("shared_control_dataset"),
            "synthetic_control": record.get("synthetic_control"), "trajectories": record.get("trajectories"),
            "window_steps": record.get("window_steps"), "recovery_provenance": record.get("recovery_provenance"),
            "diagnostic_encoding_scope": encoding.get("scope"),
            "diagnostic_encoding_replacement_count": encoding.get("replacement_count"),
            "scientific_validity": "not_established_by_summary_review",
        })
    summaries = []
    for framework in FRAMEWORKS:
        rows = by_framework[framework]
        pair_rows = [r for r in rows if r["record_category"] == "native_decisions" and framework in ("RLMutation", "μPRL")]
        unique_pairs = {(r["record"].get("original_training_id"), r["record"].get("mutant_training_id")) for r in pair_rows}
        original_ids = {a for a, _ in unique_pairs if a is not None}
        mutant_ids = {b for _, b in unique_pairs if b is not None}
        if framework == "AdaStop":
            outcome_counts = dict(Counter(r["classification"] for r in adastop))
        elif framework == "F-Oracle":
            outcome_counts = dict(Counter(r["classification"] for r in foracle))
        elif framework == "CUSUM-RL":
            outcome_counts = dict(Counter(r["classification"] for r in cusum))
        else:
            outcome_counts = dict(Counter(r["classification"] for r in populations if r["framework"] == framework))
        summaries.append({
            "framework": framework, "saved_record_count": len(rows),
            "saved_consumer_unit_count": len({r["unit_id"] for r in rows}),
            "record_category_counts": dict(Counter(r["record_category"] for r in rows)),
            "coverage_status": "records_present" if rows else "not_present_in_this_summary_export",
            "coverage_reason": ("Saved records reviewed; this is not raw-event or validity verification." if rows else
                                "No entry in this export. Native output may be stored elsewhere; this is not zero outcomes or proof of inapplicability."),
            "claim_specific_outcome_counts": outcome_counts,
            "raw_record_alarm_counts_not_sample_sizes": _count([r.get("native_alarm") for r in rows]),
            "raw_record_truth_counts_not_sample_sizes": _count([r.get("truth") for r in rows]),
            "observed_unique_training_pairs": len(unique_pairs) if pair_rows else None,
            "observed_unique_original_training_ids": len(original_ids) if pair_rows else None,
            "observed_unique_mutant_training_ids": len(mutant_ids) if pair_rows else None,
            "predictor_status_counts": _count([r["record"].get("predictor", {}).get("status") for r in pair_rows]) if framework == "μPRL" else None,
            "validity_certified": False,
        })
    return {
        "schema": "Muzero_Lunarlander_native_saved_summary_review_v1",
        "source_sha256": source_sha256, "source_path": None,
        "evidence_qualifier": QUALIFIER, "raw_event_bytes_verified": False,
        "native_validity_certified": False, "independent_truth_verified": False,
        "campaign_identity_verified_by_this_module": False,
        "input_flags": {key: data.get(key) for key in ("validity_established", "deduplicated_for_inference", "note")},
        "saved_record_count": len(records), "framework_summary": summaries,
        "adastop_last_saved_looks": adastop, "foracle_shared_blocks": foracle,
        "cusum_saved_results": cusum, "native_populations": populations,
        "population_link_review": {
            "population_records": len(populations),
            "exact_pair_summary_membership_verified": sum(r["exact_pair_summary_membership_verified"] for r in populations),
            "scope": "Internal linkage of summaries, not independent-training or raw-episode verification",
        },
        "issues": issues,
    }


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""  # Blank is unavailable, never a substituted numeric zero.
    if isinstance(value, (dict, list, tuple)):
        return _canonical(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _csv_write(path: Path, rows: list[dict[str, Any]], empty_fields: tuple[str, ...]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else list(empty_fields)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})


def write_native_review(data: dict[str, Any], source_sha256: str,
                        output_dir: str | Path, *, source_path: str | None = None) -> list[Path]:
    """Write three new review files; never overwrite existing files.

    Parent code should supply a fresh, task-owned output directory. A path that
    overlaps an input file must not be used. No input file is opened for writing.
    """
    review = review_native(data, source_sha256)
    review["source_path"] = source_path
    root = Path(output_dir)
    if root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
        raise ValueError("Output directory must not traverse symlinks")
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / name for name in ("native_review.json", "native_summary.csv", "native_populations.csv")]
    if any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError("Native review outputs already exist; choose a fresh directory")
    if source_path is not None and Path(source_path).resolve() in [p.resolve() for p in paths]:
        raise ValueError("Output would overwrite the source input")
    serialized = json.dumps(review, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with paths[0].open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    _csv_write(paths[1], review["framework_summary"], ("framework", "saved_record_count", "coverage_status"))
    _csv_write(paths[2], review["native_populations"], ("framework", "unit_id", "classification"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))
    paths = write_native_review(data, hashlib.sha256(raw).hexdigest(), args.output,
                                source_path=str(args.input.resolve()))
    print(json.dumps({"generated": [str(p) for p in paths], "native_validity_certified": False}))


if __name__ == "__main__":
    main()

