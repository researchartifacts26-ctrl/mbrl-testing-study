"""Read-only, byte-pinned reporting adapter for completed Connect Four amendments.

No training, policy, generator, unpickling, extraction, or network operations occur.
The output reconciles saved records, not original trajectories or author-code fidelity.
The three inputs are the exact reviewed handoff ZIPs, not arbitrary newer exports.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import pathlib
import stat
import statistics
import zipfile


SCHEMA = "connect4_rq_reporting_amendments_v1"
ARCHIVE_PINS = {
    "starla": "3316b950ba71740acb69dc5d9fe32d26ff422bc951b1c918b200b3f274ea8144",
    "native_closure": "ec4e2f92e6701f8d78b694a11af2e30c04a537081d59cac34053f41cff3c7224",
    "muprl": "d430d7691ebbd2e12b30fa07ab37442ba4cc06aeedff6dfae98f05fa5964199d",
}
CONDITIONS = ("clean", "sham", "dynamics_action_shift", "reward_sign", "backup_player_sign")
SYMPTOMS = ("loss", "immediate_blunder", "missed_immediate_block", "missed_immediate_win", "draw", "illegal_action")
PREFIX_BUDGETS = (50, 100, 250, 300, 500)
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_MEMBER_BYTES = 8 * 1024 * 1024
MAX_EXPANDED_BYTES = 192 * 1024 * 1024
MAX_MEMBERS = 300
ORIGINAL_CAMPAIGN = "db8951fd1544bc0d090e16bbb4ba715590c34d896fa42d7f3bc6ad4326468b79"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _safe_name(name):
    _require(isinstance(name, str) and bool(name), "Empty/non-string archive name")
    parts = name.split("/")
    _require(not name.startswith("/") and "\\" not in name and ":" not in name,
             "Unsafe archive name: " + name)
    _require(all(p not in ("", ".", "..") for p in parts), "Unsafe archive path: " + name)
    _require(not any(ord(c) < 32 for c in name), "Control character in archive name")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError("Non-finite JSON constant: " + value)


def _json(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicate_keys,
                      parse_constant=_bad_constant)


class _Archive:
    """Bounded in-memory archive; never extracts members to disk."""

    def __init__(self, path, kind):
        self.path = pathlib.Path(path)
        self.kind = kind
        _require(self.path.is_file() and not self.path.is_symlink(), "Expected an ordinary input ZIP")
        _require(self.path.stat().st_size <= MAX_ARCHIVE_BYTES, "Archive exceeds read limit")
        with self.path.open("rb") as stream:
            archive_bytes = stream.read(MAX_ARCHIVE_BYTES + 1)
        _require(len(archive_bytes) <= MAX_ARCHIVE_BYTES, "Archive exceeds read limit")
        self.sha256 = hashlib.sha256(archive_bytes).hexdigest()
        _require(self.sha256 == ARCHIVE_PINS[kind], "Wrong reviewed archive identity: " + kind)
        # Parse the very bytes just hashed, avoiding a second mutable source read.
        self.zip = zipfile.ZipFile(io.BytesIO(archive_bytes))
        entries = self.zip.infolist()
        _require(len(entries) <= MAX_MEMBERS, "Too many archive members")
        names = [entry.filename for entry in entries]
        _require(len(names) == len(set(names)), "Duplicate ZIP member")
        _require(sum(entry.file_size for entry in entries) <= MAX_EXPANDED_BYTES,
                 "Expanded archive exceeds limit")
        for entry in entries:
            _safe_name(entry.filename)
            _require(not entry.is_dir(), "Unexpected directory entry")
            _require(entry.file_size <= MAX_MEMBER_BYTES, "Oversized archive member")
            _require(not (entry.flag_bits & 1), "Encrypted member is not supported")
            _require(not stat.S_ISLNK(entry.external_attr >> 16), "Symlink member rejected")
        self.names = set(names)
        self.consumed = {}
        self.inventory_members_verified = 0
        if "REPORT_MANIFEST.json" in self.names:
            inventory = self.read_json("REPORT_MANIFEST.json")
            _require(isinstance(inventory, dict), "Malformed report inventory")
            _require(set(inventory) == self.names - {"REPORT_MANIFEST.json"},
                     "Report inventory does not cover exact ZIP member set")
            for name, record in inventory.items():
                _safe_name(name)
                data = self.zip.read(name)
                _require(len(data) == record["bytes"], "Manifest size mismatch: " + name)
                _require(hashlib.sha256(data).hexdigest() == record["sha256"],
                         "Manifest hash mismatch: " + name)
                self.inventory_members_verified += 1

    def read_json(self, name):
        _safe_name(name)
        _require(name in self.names, "Missing required member: " + name)
        data = self.zip.read(name)
        self.consumed[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        return _json(data)

    def provenance(self):
        return {
            "archive_name": self.path.name,
            "archive_sha256": self.sha256,
            "archive_members": len(self.names),
            "whole_archive_identity_verified": True,
            "internal_inventory_members_verified": self.inventory_members_verified,
            "internal_inventory_scope": (
                "Exact report-file SHA256/size inventory verified; source-file manifests describe external code."
                if self.inventory_members_verified else
                "No whole-file inventory supplied; exact archive SHA256 pinned. STARLA_MANIFEST is a campaign manifest."
            ),
            "consumed_json": dict(self.consumed),
        }

    def close(self):
        self.zip.close()


def _number(value, label):
    _require(type(value) in (int, float) and math.isfinite(value), "Non-finite/non-number: " + label)
    return value


def _int(value, label, minimum=0):
    _require(type(value) is int and value >= minimum, "Invalid count: " + label)
    return value


def _stats(values):
    _require(bool(values), "Cannot summarize an empty sample")
    return {"n": len(values), "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "minimum": min(values), "maximum": max(values), "median": statistics.median(values)}


def _prefix_counts(decisions, summary):
    """Reconstruct common failure (loss OR illegal), not the loss-type label."""
    try:
        _require(len(decisions) == 500, "Not 500 native decision records")
        order = [e["event_index"] for e in decisions]
        _require(all(type(i) is int for i in order) and order == sorted(set(order)),
                 "Non-unique/non-increasing native event order")
        for e in decisions:
            _require(e["unit"] == "executed_episode" and e["status"] == "observed"
                     and e["claim"] == "validated_episode_search", "Unexpected native unit/status")
            f = e["fitness"]
            _require(len(f) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in f),
                     "Invalid three-objective fitness")
            _require(f[0] in (-1, 0, 1), "Unexpected full-game native score")
        failures = [int(e["fitness"][0] == -1) for e in decisions]
        _require(sum(failures) == summary["task_failures"], "Fitness-failure count disagrees with saved task failures")
        first = next((i + 1 for i, failure in enumerate(failures) if failure), None)
        _require(first == summary["TTF_execution_index"], "Fitness sequence disagrees with saved first failure")
        return {"status": "available_recorded_failure_proxy", "reason": None,
                "source": "Ordered native_decision fitness[0] == -1 represents terminal loss OR illegal action; counts and first index reconciled with saved task summary.",
                "independent_episode_trace_replay": False,
                "budgets": [{"executed_cases": b, "common_failure_count": sum(failures[:b])} for b in PREFIX_BUDGETS]}
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "unavailable", "reason": str(error), "budgets": None,
                "independent_episode_trace_replay": False}


def _starla(archive):
    cohort = archive.read_json("starla_cohort_summary.json")
    manifest = archive.read_json("STARLA_MANIFEST.json")
    protocol = archive.read_json("PROTOCOL_FROZEN.json")
    executed_config = archive.read_json("STARLA_EXECUTED_CONFIG.json")
    calibration = archive.read_json("calibration_reuse_receipt.json")
    software = archive.read_json("SOFTWARE_ENVIRONMENT.json")
    _require(protocol["source_campaign_id"] == ORIGINAL_CAMPAIGN, "Unexpected original campaign")
    _require(cohort["all50_at500"] is True and cohort["planned_jobs"] == 50,
             "Corrected cohort is incomplete")
    jobs = cohort["jobs"]
    _require(len(jobs) == 50 and len({j["job_id"] for j in jobs}) == 50, "Invalid STARLA job set")
    _require({(j["condition"], j["tester_rep"]) for j in jobs}
             == {(c, r) for c in CONDITIONS for r in range(1, 11)}, "STARLA condition/repetition mismatch")
    rows, matched_runs, cost_runs = [], [], []
    symptom_counts = collections.defaultdict(collections.Counter)
    all_game_symptom_counts = collections.defaultdict(collections.Counter)
    event_ids, segment_ids, counter_ids = set(), set(), set()
    constant_runs = zero_guided = total_guided = 0
    hardware_ids = set()
    for summary in sorted(jobs, key=lambda j: (CONDITIONS.index(j["condition"]), j["tester_rep"])):
        job = summary["job_id"]
        local_summary = archive.read_json("starla_job_summaries/" + job + ".json")
        _require(local_summary == summary, "Cohort/per-job summary mismatch")
        condition, rep = summary["condition"], summary["tester_rep"]
        _require(summary["status"] == "complete" and summary["common_fr_eligible_games"] == 500
                 and summary["complete_execution_receipt"] is True, "Invalid completion receipt")
        losses = _int(summary["task_failures"], "task failures")
        _require(losses <= 500 and math.isclose(summary["descriptive_task_fr"], losses / 500, abs_tol=1e-12),
                 "STARLA FR denominator mismatch")
        _require(summary["invalid_traces"] == 0, "STARLA invalid traces were not zero")
        _require(summary["TTF_right_censored"] is False and summary["TTF_missing_reason"] is None
                 and 1 <= _int(summary["TTF_execution_index"], "first failure index", 1) <= 500,
                 "Unexpected first-failure observation state")
        native = archive.read_json("starla_native/" + job + ".json")
        diagnostic = archive.read_json("starla_diagnostics/" + job + ".json")
        _require(diagnostic["job_id"] == job, "Diagnostic identity mismatch")
        decisions = [e for e in native["events"] if e["record_type"] == "native_decision"]
        for event in native["events"]:
            _require(event["event_id"] not in event_ids, "Duplicate STARLA event")
            event_ids.add(event["event_id"])
            _require(event["condition"] == condition and event["tester_rep"] == rep,
                     "Cross-job native record")
        prefix = _prefix_counts(decisions, summary)
        row = {key: summary[key] for key in (
            "job_id", "condition", "tester_rep", "task_failures", "common_fr_eligible_games",
            "descriptive_task_fr", "TTF_execution_index", "TTF_observation_cap", "TTF_right_censored",
            "unique_start_cases", "unique_failing_start_cases", "guided_RF_probability_unique_count",
            "guided_all_zero_feature_games", "guided_games", "independent_counterfactual_games_new",
            "independent_counterfactual_games_reused")}
        row.update({"cohort": "STARLA_selector_v2", "prefix_counts": prefix,
                    "elapsed_TTF_seconds": None,
                    "elapsed_TTF_reason": "Per-episode active-time clock absent from the review handoff; timestamps are not substituted.",
                    "source_member": "starla_job_summaries/" + job + ".json"})
        rows.append(row)
        _require(summary["guided_RF_probability_unique_count"] == diagnostic["guided_RF_probability_unique_count"],
                 "RF probability diagnostic mismatch")
        _require(summary["guided_all_zero_feature_games"] == diagnostic["counts"]["guided_all_zero_feature_episodes"],
                 "Feature support diagnostic mismatch")
        constant_runs += int(summary["guided_RF_probability_unique_count"] == 1)
        zero_guided += summary["guided_all_zero_feature_games"]
        total_guided += summary["guided_games"]

        pairs = diagnostic["counterfactuals"]
        _require(len(pairs) == (500 if condition not in ("clean", "sham") else 0),
                 "Unexpected counterfactual denominator")
        match = collections.Counter()
        for pair in pairs:
            _require(pair["event_id"] not in counter_ids, "Duplicate counterfactual event")
            counter_ids.add(pair["event_id"])
            _require(pair["condition"] == condition and pair["tester_rep"] == rep,
                     "Cross-job counterfactual")
            clean, fault = pair["clean_verified"], pair["fault_verified"]
            _require(clean["trace_valid"] is True and fault["trace_valid"] is True
                     and clean["complete_game"] is True and fault["complete_game"] is True,
                     "Invalid/incomplete recorded counterfactual verdict")
            _require(pair["counted_in_common_500"] is False, "Counterfactual included in primary budget")
            for verdict in (clean, fault):
                _require(all(type(verdict[key]) is bool for key in
                             ("verified_failure", "task_loss", "illegal_action", "draw")),
                         "Non-boolean recorded common-failure verdict")
                _require(verdict["verified_failure"] is (verdict["task_loss"] or verdict["illegal_action"]),
                         "Verified failure disagrees with loss-or-illegal common criterion")
            _require(("loss" in fault["labels"]) is fault["task_loss"]
                     and ("draw" in fault["labels"]) is fault["draw"]
                     and ("illegal_action" in fault["labels"]) is fault["illegal_action"],
                     "Symptom labels disagree with recorded outcome flags")
            induced = fault["verified_failure"] and not clean["verified_failure"]
            inherited = fault["verified_failure"] and clean["verified_failure"]
            _require(pair["induced_failure"] is induced and pair["inherited_failure"] is inherited,
                     "Recorded induced/inherited classification disagreement")
            match["pairs"] += 1
            match["induced_task_failures"] += int(induced)
            match["inherited_task_failures"] += int(inherited)
            match["clean_task_failures"] += int(clean["verified_failure"])
            match["fault_task_failures"] += int(fault["verified_failure"])
            match["component_read_cases"] += int(pair["component_reads"] > 0)
            match["internal_change_cases"] += int(pair["internal_changes"] > 0)
            match["action_sequence_change_cases"] += int(pair["tested_action_sequence_changed"])
            match["new_clean_counterpart_executions"] += pair["validation_executions_new"]
            match["reused_clean_counterpart_lookups"] += pair["validation_executions_reused"]
            for label in set(fault["labels"]):
                all_game_symptom_counts[condition][label] += 1
                if fault["verified_failure"]:
                    symptom_counts[condition][label] += 1
        if pairs:
            _require(match["fault_task_failures"] == losses, "Matched fault losses differ from primary summary")
            matched_runs.append({"condition": condition, "tester_rep": rep, "job_id": job, **dict(match)})

        costs = collections.Counter()
        scope_segment_counts = collections.Counter()
        all_lower_bounds = True
        for segment in native["cost_segments"]:
            _require(segment["event_id"] not in segment_ids, "Duplicate cost segment")
            segment_ids.add(segment["event_id"])
            _require(segment["condition"] == condition and segment["tester_rep"] == rep, "Cross-job cost segment")
            hardware_ids.add(segment["hardware_id"])
            wall = _number(segment["wall_seconds"], "cost wall seconds")
            excluded = _number(segment["excluded_from_marginal_testing_seconds"], "excluded cost")
            _require(0 <= excluded <= wall + 1e-8, "Invalid excluded cost")
            exclusive = segment["exclusive"]
            _require(all(_number(v, k) >= 0 for k, v in exclusive.items()), "Negative exclusive cost")
            _require(math.isclose(sum(exclusive.values()), wall, rel_tol=1e-7, abs_tol=1e-7),
                     "Exclusive costs do not reconcile with observed wall segment")
            _require(math.isclose(excluded, exclusive.get("independent_counterfactual_execution", 0)
                                 + exclusive.get("independent_counterfactual_validation", 0),
                                 rel_tol=1e-7, abs_tol=1e-7), "Excluded scope is not counterfactual cost")
            costs["observed_wall_seconds"] += wall
            costs["observed_cpu_seconds"] += _number(segment["cpu_seconds"], "CPU seconds")
            costs["excluded_counterfactual_seconds"] += excluded
            costs["observed_marginal_seconds"] += wall - excluded
            costs["segments"] += 1
            for category, value in exclusive.items():
                costs["exclusive:" + category] += value
                scope_segment_counts[category] += 1
            all_lower_bounds = all_lower_bounds and segment["observed_lower_bound"] is True
        cost_runs.append({"condition": condition, "tester_rep": rep, "job_id": job,
                          "exclusive_scope_segment_counts": dict(scope_segment_counts),
                          "recorded_lower_bound": all_lower_bounds, **dict(costs)})

    common = []
    prefix_summaries = []
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        fr = _stats([r["descriptive_task_fr"] for r in group])
        first = _stats([r["TTF_execution_index"] for r in group])
        common.append({"framework": "STARLA", "cohort": "STARLA_selector_v2", "condition": condition,
                       "n": fr["n"], "failures": sum(r["task_failures"] for r in group), "eligible_games": 5000,
                       "mean_fr": fr["mean"], "sd_fr": fr["sd"], "minimum_fr": fr["minimum"],
                       "maximum_fr": fr["maximum"], "first_failure_execution_median": first["median"],
                       "first_failure_execution_minimum": first["minimum"],
                       "first_failure_execution_maximum": first["maximum"],
                       "first_failure_observed_runs": len(group), "right_censored_runs": 0,
                       "elapsed_TTF_seconds": None,
                       "uncertainty_scope": "Ten tester repetitions conditional on the condition's fixed calibration corpus."})
        valid = all(r["prefix_counts"]["status"] == "available_recorded_failure_proxy" for r in group)
        for index, budget in enumerate(PREFIX_BUDGETS):
            counts = [r["prefix_counts"]["budgets"][index]["common_failure_count"] for r in group] if valid else []
            prefix_summaries.append({"condition": condition, "executed_cases_per_run": budget,
                                     "status": "available_recorded_failure_proxy" if valid else "unavailable",
                                     "common_failure_count_stats": _stats(counts) if valid else None,
                                     "total_common_failures": sum(counts) if valid else None,
                                     "eligible_cases": budget * len(group) if valid else None,
                                     "independent_episode_trace_replay": False})
    matched = []
    for condition in CONDITIONS[2:]:
        group = [r for r in matched_runs if r["condition"] == condition]
        totals = {k: sum(r[k] for r in group) for k in group[0] if k not in ("condition", "tester_rep", "job_id")}
        clean_pass = totals["pairs"] - totals["clean_task_failures"]
        matched.append({"condition": condition, "n": len(group), **totals,
                        "induced_fraction_all_tested_pairs": totals["induced_task_failures"] / totals["pairs"],
                        "clean_passing_cases": clean_pass,
                        "induced_fraction_clean_passing_cases": totals["induced_task_failures"] / clean_pass if clean_pass else None,
                        "independent_paired_trajectory_replay": False,
                        "source": "Recorded counterfactual verdicts; induced/inherited classifications recomputed."})
    def symptom_rows(counts, failing_only):
        result = []
        for condition in CONDITIONS:
            for symptom in SYMPTOMS:
                available = condition not in ("clean", "sham")
                count = counts[condition][symptom] if available else None
                result.append({"condition": condition, "symptom": symptom, "count": count,
                               "eligible_games": 5000 if available else None,
                               "status": "available_saved_verdict" if available else "unavailable_in_review_handoff",
                               "rate": count / 5000 if available else None,
                               "numerator_scope": "labels_on_common_failing_games" if failing_only else "labels_on_all_games",
                               "denominator_scope": "all_common_eligible_games",
                               "reason": (("Explicit fault_verified labels in matched records, restricted to verified_failure == true (loss OR illegal action); raw trajectories not replayed."
                                           if failing_only else "Explicit fault_verified labels on all matched games, including passing games; not comparable to failure-conditioned S17/SF1.")
                                          if available else "Common failure can mean loss OR illegal action; no separate clean/sham symptom records supplied."),
                               "independent_episode_trace_replay": False})
        return result
    symptoms = symptom_rows(symptom_counts, True)
    all_game_symptoms = symptom_rows(all_game_symptom_counts, False)
    cost_conditions = []
    for condition in CONDITIONS:
        group = [r for r in cost_runs if r["condition"] == condition]
        keys = sorted({k for r in group for k in r if k not in ("condition", "tester_rep", "job_id", "recorded_lower_bound", "exclusive_scope_segment_counts")})
        scope_counts = collections.Counter()
        for row in group:
            scope_counts.update(row["exclusive_scope_segment_counts"])
        cost_conditions.append({"condition": condition, "n": len(group),
                                **{key: sum(r.get(key, 0) for r in group) for key in keys},
                                "exclusive_scope_segment_counts": dict(scope_counts),
                                "recorded_lower_bound": all(r["recorded_lower_bound"] for r in group)})
    _require((constant_runs, zero_guided, total_guided) == (47, 18567, 18600), "Unexpected selector-feature totals")
    return {
        "cohort": "STARLA_selector_v2", "status": "completed_corrected_bounded_cohort",
        "campaign_id": manifest["campaign_id"], "original_campaign_id": ORIGINAL_CAMPAIGN,
        "subject_contract": manifest["subject"], "scientific_config": manifest["scientific_config"],
        "executed_config": executed_config, "protocol": protocol,
        "selector_version": protocol["selector_revision"], "full_author_equivalence_established": False,
        "per_run": rows, "common_summaries": common, "prefix_summaries": prefix_summaries,
        "matched_per_run": matched_runs, "matched_summaries": matched, "symptoms": symptoms,
        "symptoms_on_failing_games": symptoms, "all_game_symptoms": all_game_symptoms,
        "cost_per_run": cost_runs, "cost_summaries": cost_conditions,
        "cost_scope": "Observed exclusive job-wall segments summed across concurrent jobs; not elapsed campaign time. Nested details are not added. Calibration is separate; cross-hardware ranking is not established.",
        "calibration": {"inherited_games": calibration["inherited_calibration_games_total"],
                        "new_games": calibration["new_calibration_games_total"],
                        "observed_inherited_game_wall_seconds": calibration["inherited_committed_calibration_game_wall_seconds"],
                        "scope": "Shared inherited calibration counted once, separately from primary and counterpart costs."},
        "hardware_ids": sorted(hardware_ids), "software_environment": software,
        "selector_degeneracy": {"constant_RF_probability_runs": constant_runs, "runs": 50,
                                 "guided_all_zero_feature_episodes": zero_guided, "guided_episodes": total_guided,
                                 "interpretation": "High task loss does not establish useful RF guidance or full native mechanism fidelity."},
        "limitations": ["Do not pool original, selector-v1 and selector-v2 results.",
                        "Recorded verdict reconciliation is not independent raw-trajectory replay.",
                        "Common failures mean terminal loss OR illegal action; clean/sham symptom labels are unavailable separately.",
                        "Start-case counts are not distinct defects.",
                        "No native binary fault-alarm accuracy is inferred from task losses.",
                        "Historical STARLA-dependent inference does not test this corrected cohort."],
    }


def _native(archive):
    cusum = archive.read_json("cusum/stage_result.json")
    mdp = archive.read_json("mdpmorph/summary.json")
    premise = archive.read_json("mdpmorph/premise_closure.json")
    relations = archive.read_json("mdpmorph/relation_ledger.json")
    aggregate = cusum["report_validation"]["aggregate"]
    _require(aggregate["datasets_validated"] == 20 and aggregate["native_decisions_available"] == 0
             and aggregate["native_effectiveness"] is None, "Unexpected CUSUM feasibility result")
    _require(mdp["verified_complete_jobs"] == 50 and mdp["verified_pair_denominator"] == 12500
             and mdp["verified_pair_violations"] == 0, "Unexpected MDPMorph subset result")
    return {
        "cusum": {
            "framework": "CUSUM-RL", "status": "inconclusive_missing_support_or_FQI",
            "datasets": aggregate["datasets_validated"], "episodes": aggregate["episodes"],
            "physical_transitions": aggregate["physical_transitions"], "fits": aggregate["fit_count"],
            "fit_reasons": aggregate["fit_reasons"], "identified_fits": aggregate["identified_fits"],
            "valid_native_decisions": 0, "native_alarm_count": None,
            "bootstrap_samples_computed": aggregate["bootstrap_samples_computed"],
            "native_effectiveness": None, "native_false_positive_rate": None,
            "known_null_datasets": aggregate["reported_known_null_datasets"],
            "known_alternative_datasets": aggregate["reported_known_alternative_datasets"],
            "unknown_truth_datasets": aggregate["reported_unknown_truth_datasets"],
            "author_core_equivalence_status": cusum["author_core_equivalence"]["status"],
            "raw_trajectories_refit": False,
            "interpretation": "No valid native decisions: declared representation/splits/budget feasibility, not zero fault detection or intrinsic inapplicability.",
            "source_member": "cusum/stage_result.json",
        },
        "mdpmorph": {
            "framework": "MDPMorph", "status": "verified_coupled_repeatability_subset",
            "jobs": 50, "pairs": 12500, "pair_violations": 0, "pair_violation_rate": 0.0,
            "conditions": mdp["condition_summaries"], "relations": relations["relations"],
            "premise": {k: premise[k] for k in ("deterministic_policy_premise", "decision_receipts_verified",
                        "same_seed_action_disagreement_cases", "same_seed_policy_vector_disagreement_cases",
                        "different_seed_action_disagreement_cases", "different_seed_policy_vector_disagreement_cases")},
            "premise_cases": len(premise["case_summaries_recomputed"]),
            "full_native_framework_fidelity_certified": False, "native_effectiveness": None,
            "native_false_positive_rate": None,
            "interpretation": "MR4/MR5 repeat same state and keyed random tape; repeatable systematic defects can pass. Other relations not evaluated, not universal inapplicability.",
            "source_member": "mdpmorph/summary.json",
        },
    }


def _muprl(archive):
    data = archive.read_json("muprl/muprl_saved_evidence_closure.json")
    check = data["checks"]["native_training_replay_and_filters"]
    calibration = check["calibration"]
    _require(data["status"] == "verified" and check["completed_calibration_pairs"] == 10,
             "MuPRL saved-evidence verification incomplete")
    _require(calibration["retained_configuration_ids"] == [] and calibration["mutation_scores"] is None
             and data["native_generator_effectiveness_measured"] is False, "Unexpected MuPRL retention/adequacy state")
    configurations = []
    for config in calibration["configurations"]:
        audits = config["pair_audits"]
        configurations.append({"configuration_id": config["configuration_id"],
                               "matched_calibration_pairs": len(audits),
                               "native_alarms": sum(int(a["native_alarm"]) for a in audits),
                               "filter_eligible_pairs": config["eligible_pairs"],
                               "weaker_original_pairs": config["weaker_original_pairs"],
                               "selection": config["selection"], "retained": config["selection_eligible"],
                               "killing_rate": config["killing_rate"],
                               "mutation_score": None, "generator_adequacy": "not_measured"})
    return {"framework": "muPRL", "status": calibration["status"], "saved_assets_verified": len(data["assets"]),
            "matched_training_blocks": len(data["blocks"]), "calibration_pairs": check["completed_calibration_pairs"],
            "physical_case_arm_records_verified": check["physical_case_arm_records_verified"],
            "configurations": configurations, "retained_configurations": 0,
            "native_calibration_alarms": sum(c["native_alarms"] for c in configurations),
            "mutation_scores": None, "sensitivity": None, "generator_effectiveness_measured": False,
            "full_native_pipeline_fidelity_certified": False,
            "inference_discount_scope": data["inference_discount_scope"],
            "filter_profile": calibration["profile"],
            "generator_gate": data["generator_gate"],
            "interpretation": "Verified calibration/filtering only; likely-equivalent is not proved equivalence. An empty retained set leaves downstream generator adequacy unmeasured, not zero.",
            "source_member": "muprl/muprl_saved_evidence_closure.json"}


def load_amendments(starla_zip, native_closure_zip, muprl_zip):
    """Return JSON-serializable v1 reporting evidence; raise on identity/integrity errors."""
    opened = []
    try:
        for path, kind in ((starla_zip, "starla"), (native_closure_zip, "native_closure"), (muprl_zip, "muprl")):
            opened.append(_Archive(path, kind))
        starla, closure, muprl = opened
        result = {"schema": SCHEMA, "starla": _starla(starla), "native_closure": _native(closure),
                  "muprl": _muprl(muprl),
                  "scope": {"new_experiments": False, "new_policy_calls": False, "training_executed": False,
                            "source_results_modified": False, "archives_extracted": False,
                            "full_original_trajectory_replay": False, "full_author_equivalence_certified": False,
                            "separate_from_original_cohort": True,
                            "unavailable_inconclusive_and_zero_remain_distinct": True},
                  "provenance": {archive.kind: archive.provenance() for archive in opened}}
        json.dumps(result, allow_nan=False)
        return result
    finally:
        for archive in opened:
            archive.close()
