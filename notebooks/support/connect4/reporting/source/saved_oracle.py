"""Version-labelled common-task oracle sensitivity from saved Connect Four data.

This module executes no experimental, policy, training, or validation producer
code.  It does not recover elapsed clocks or tactical symptom labels.  The
STARLA ZIP is read through the reporting loader's byte-pinned, bounded reader.

Producer-code inspection (the SHA256 values below match STARLA_MANIFEST.json):
* search_methods.py: STARLATester._fitness returns [_score(result), 1-p, margin].
* subject.py: for full_game, score is -1 for an illegal action; otherwise win
  minus loss.  A verified complete game with score 0 is therefore a draw.
* campaign.py: common_endpoint_eligible requires a complete, trace-valid,
  unaltered primary-subject full game under the declared condition.
* validation.py: complete_game is terminal OR illegal; loss/draw/win/illegal
  flags are explicit.  Counterpart verdicts are saved checker evidence, not a
  fresh trajectory replay by this reporting process.

Accordingly score -1 is NOT relabelled as "loss" for primary clean/sham games.
Their loss-only rates remain unavailable unless the separately verified saved
primary-observation export is supplied.  For injected-fault games, explicit
fault_verified verdicts support that distinction.  Matched clean counterparts
never replace the independently sampled primary clean/sham cohort.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import statistics

from amendments import ARCHIVE_PINS, CONDITIONS, ORIGINAL_CAMPAIGN, _Archive


SCHEMA = "connect4_saved_oracle_sensitivity_v1"
COMMON_FRAMEWORKS = ("QD-Testing", "MDPFuzz", "GMBT", "CureFuzz", "Indago", "STARLA")
RULES = ("declared_loss_or_illegal", "loss_only", "common_plus_draw")
RULE_LABELS = {
    "declared_loss_or_illegal": "Declared common failure: loss OR illegal action",
    "loss_only": "Terminal loss only",
    "common_plus_draw": "Common failure OR draw (loss OR illegal action OR draw)",
}
BASE_RULE_MAP = {
    "declared_loss_or_illegal": "declared_loss_or_illegal",
    "loss_only": "loss_only",
    "loss_draw_or_illegal": "common_plus_draw",
}
SOURCE_HASHES = {
    "muzero_study/subject.py": "fc2d4404a31026c2b7f1cd2f77d13e712e1738c3149d2e5f75a6b8199dd5d6b1",
    "muzero_study/search_methods.py": "ffadc7c04fa08d4b94082e0443cd824d63b0ef134e264a8155da0554e9944fdd",
    "muzero_study/campaign.py": "6a0e7fe2b480941655001cf7b199d3eda4430f3a9c940dc9f7ebcda2e30e6053",
    "muzero_study/validation.py": "ad5bc1767604ec7ffda233f39cf4b378375c08a2134e204f8688b63d6cbec0e3",
}
BASE_SOURCE = "audit/oracle_sensitivity_saved_outcomes.csv"
DENOMINATOR_SCOPE = "common_endpoint_eligible_primary_full_games_not_native_alarm_opportunities"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, label):
    _require(not isinstance(value, bool), "Boolean used as number: " + label)
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid number: " + label) from exc
    _require(math.isfinite(result), "Nonfinite number: " + label)
    return result


def _integer(value, label, minimum=0):
    number = _number(value, label)
    _require(number.is_integer() and number >= minimum, "Invalid integer: " + label)
    return int(number)


def _first_index(values):
    return next((index + 1 for index, value in enumerate(values) if value), None)


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _verify_source_contract(manifest):
    _require(isinstance(manifest, dict) and isinstance(manifest.get("source"), dict),
             "STARLA source manifest is missing")
    files = manifest["source"].get("files", {})
    for path, digest in SOURCE_HASHES.items():
        _require(files.get(path) == digest, "Unrecognised STARLA score producer: " + path)
    _require(isinstance(manifest["source"].get("sha256"), str), "Missing STARLA aggregate source identity")


def _score_outcomes(decisions, expected_games, expected_failures, expected_first):
    """Recover complete-game outcome categories, never split score -1 by guess."""
    _require(len(decisions) == expected_games, "Native decision denominator disagrees")
    indices = [event.get("event_index") for event in decisions]
    _require(all(type(i) is int and i >= 0 for i in indices)
             and indices == sorted(set(indices)), "Native event order is not unique/increasing")
    scores = []
    for event in decisions:
        _require(event.get("record_type") == "native_decision"
                 and event.get("unit") == "executed_episode"
                 and event.get("claim") == "validated_episode_search"
                 and event.get("status") == "observed", "Unexpected native decision scope")
        fitness = event.get("fitness")
        _require(isinstance(fitness, list) and len(fitness) == 3
                 and all(type(v) in (int, float) and math.isfinite(v) for v in fitness),
                 "Invalid native fitness vector")
        _require(fitness[0] in (-1, 0, 1), "Native full-game score is outside -1/0/1")
        scores.append(fitness[0])
    result = {"scores": scores, "common": [score == -1 for score in scores],
              "draw": [score == 0 for score in scores], "win": [score == 1 for score in scores]}
    _require(sum(result["common"]) == expected_failures, "Native score count differs from saved common failures")
    _require(_first_index(result["common"]) == expected_first,
             "Native score first index differs from saved TTF execution index")
    result["common_plus_draw"] = [score <= 0 for score in scores]
    return result


def _fault_outcomes(decisions, pairs, identity):
    """Use only the primary fault verdict in each ordered matched record."""
    _require(len(pairs) == len(decisions), "Fault verdict denominator differs from primary games")
    losses, illegals = [], []
    fault_ids, pair_ids = set(), set()
    for decision, pair in zip(decisions, pairs):
        for field, expected in identity.items():
            _require(pair.get(field) == expected, "Foreign matched verdict: " + field)
        _require(pair.get("record_type") == "counterfactual"
                 and pair.get("counted_in_common_500") is False,
                 "Matched counterpart has wrong budget/scope")
        event_index = pair.get("event_index")
        _require(type(event_index) is int and decision["event_index"] - event_index == 2,
                 "Native decision and fault verdict order do not reconcile")
        for key, seen in (("fault_event_id", fault_ids), ("event_id", pair_ids)):
            value = pair.get(key)
            _require(isinstance(value, str) and bool(value) and value not in seen,
                     "Missing/duplicate matched identity: " + key)
            seen.add(value)
        verdict = pair.get("fault_verified", {})
        _require(verdict.get("trace_valid") is True and verdict.get("complete_game") is True,
                 "Fault outcome lacks a complete trace-valid saved verdict")
        fields = ("verified_failure", "task_loss", "illegal_action", "draw", "win")
        _require(all(type(verdict.get(key)) is bool for key in fields), "Missing/nonboolean saved outcome")
        loss, illegal, draw, win = (verdict[key] for key in fields[1:])
        _require(sum((loss, illegal, draw, win)) == 1, "Saved full-game outcomes are not mutually exclusive/exhaustive")
        _require(verdict["verified_failure"] is (loss or illegal), "Saved common verdict disagrees with its flags")
        labels = verdict.get("labels")
        _require(isinstance(labels, list) and all(isinstance(label, str) for label in labels),
                 "Missing saved verdict labels")
        for label, flag in (("loss", loss), ("illegal_action", illegal), ("draw", draw)):
            _require((label in labels) is flag, "Saved outcome flag and label disagree")
        score = -1 if illegal else int(win) - int(loss)
        _require(decision["fitness"][0] == score, "Saved fault verdict and native score disagree")
        losses.append(loss)
        illegals.append(illegal)
    return {"loss": losses, "illegal": illegals}


def _primary_observation_groups(observations, campaign_id):
    """Accept only the byte-pinned export after its ingestion reconciliation.

    This guard also rejects a previously verified object whose payload was
    changed in memory.  The downstream checks below independently reconcile
    each saved primary outcome against the already-pinned native sequence.
    """
    from saved_observations import assert_verified_observations

    assert_verified_observations(observations)
    payload = observations["payload"]
    _require(payload.get("source_campaign_id") == campaign_id,
             "Primary observations belong to a different STARLA campaign")
    grouped = collections.defaultdict(list)
    records = payload.get("primary_clean_sham_rows")
    _require(isinstance(records, list) and len(records) == 10000,
             "Primary observation export lacks the twenty complete500 runs")
    for row in records:
        _require(isinstance(row, dict) and row.get("condition") in ("clean", "sham"),
                 "Primary observation export has a foreign condition")
        grouped[row.get("job_id")].append(row)
    _require(len(grouped) == 20 and all(len(group) == 500 for group in grouped.values()),
             "Primary observation job denominators differ from the complete500 design")
    return grouped


def _primary_outcomes(decisions, records, identity):
    """Split loss/illegal only from explicit primary saved verdict flags.

    The saved producer records native decisions two event positions after each
    clean/sham execution.  Counts alone are insufficient: the ordered identity,
    session, hardware, flags, labels, and native score must all agree.
    """
    _require(len(records) == len(decisions) == 500,
             "Primary verdict denominator differs from the native sequence")
    losses, illegals = [], []
    seen_events, execution_cases = set(), {}
    for number, (decision, record) in enumerate(zip(decisions, records), 1):
        _require(all(record.get(key) == value for key, value in identity.items()),
                 "Foreign saved primary verdict")
        _require(type(record.get("execution_index")) is int and record["execution_index"] == number
                 and type(record.get("charged_index")) is int and record["charged_index"] == number,
                 "Primary saved execution ordering does not reconcile")
        event_index = record.get("event_index")
        _require(type(event_index) is int and decision["event_index"] == event_index + 2,
                 "Primary saved verdict and native decision order do not reconcile")
        for field in ("hardware_id", "session_id"):
            _require(isinstance(record.get(field), str) and record[field]
                     and record[field] == decision.get(field),
                     "Primary saved verdict and native identity differ: " + field)
        event_id = record.get("event_id")
        _require(isinstance(event_id, str) and event_id and event_id not in seen_events,
                 "Missing/duplicate primary identity: event_id")
        seen_events.add(event_id)
        # The canonical execution identity may recur when the tester executes
        # the same case again. Event/charged identities, not canonical cases,
        # distinguish the 500 observed executions.
        execution, case = record.get("execution_identity"), record.get("case_id")
        _require(isinstance(execution, str) and execution and isinstance(case, str) and case,
                 "Missing primary execution/case identity")
        _require(execution_cases.setdefault(execution, case) == case,
                 "Primary canonical execution identity refers to different cases")
        fields = ("verified_failure", "task_loss", "illegal_action", "draw", "win")
        _require(all(type(record.get(key)) is bool for key in fields),
                 "Missing/nonboolean primary outcome")
        loss, illegal, draw, win = (record[key] for key in fields[1:])
        _require(sum((loss, illegal, draw, win)) == 1,
                 "Primary full-game outcomes are not mutually exclusive/exhaustive")
        _require(record["verified_failure"] is (loss or illegal),
                 "Primary common verdict disagrees with its flags")
        labels = record.get("labels")
        _require(isinstance(labels, list) and all(isinstance(label, str) for label in labels)
                 and len(labels) == len(set(labels)), "Missing/duplicate primary labels")
        for label, flag in (("loss", loss), ("illegal_action", illegal), ("draw", draw)):
            _require((label in labels) is flag, "Primary outcome flag and label disagree")
        score = -1 if illegal else int(win) - int(loss)
        _require(decision["fitness"][0] == score,
                 "Primary saved verdict and native score disagree")
        losses.append(loss)
        illegals.append(illegal)
    return {"loss": losses, "illegal": illegals}


def _base_run_rows(base_rows):
    """Validate and retain the original five other common-method cohorts."""
    _require(isinstance(base_rows, list) and all(isinstance(row, dict) for row in base_rows),
             "Base oracle input must be a list of records")
    selected = []
    dropped_starla = 0
    for row in base_rows:
        if row.get("framework") == "STARLA":
            dropped_starla += 1
            continue
        if row.get("framework") not in COMMON_FRAMEWORKS:
            continue
        _require(row.get("condition") in CONDITIONS, "Unexpected base common condition")
        _require(row.get("oracle") in BASE_RULE_MAP, "Unexpected base oracle rule")
        selected.append(row)
    keyed = {}
    grouped = collections.defaultdict(list)
    result = []
    for row in selected:
        framework, condition = row["framework"], row["condition"]
        rep = _integer(row.get("tester_rep"), "base tester repetition", 1)
        _require(rep <= 10, "Base tester repetition exceeds fixed ten-run design")
        oracle = BASE_RULE_MAP[row["oracle"]]
        key = (framework, condition, rep, oracle)
        _require(key not in keyed, "Duplicate base oracle run")
        _require(row.get("status") == "computed" and row.get("procedure_status") == "complete",
                 "Base common oracle run is unavailable/incomplete")
        games = _integer(row.get("eligible_games"), "base eligible games", 1)
        counts = {field: _integer(row.get(field), "base " + field)
                  for field in ("wins", "losses", "draws", "illegal_actions")}
        _require(counts["illegal_actions"] == 0,
                 "Base snapshot no longer matches its explicitly recorded zero illegal actions")
        _require(sum(counts.values()) == games, "Base outcome counts do not cover eligible games")
        expected = counts["losses"] + (counts["draws"] if oracle == "common_plus_draw" else 0)
        failures = _integer(row.get("failures"), "base oracle failures")
        _require(failures == expected, "Base oracle count disagrees with saved outcome flags")
        rate = _number(row.get("rate"), "base oracle rate")
        _require(math.isclose(rate, failures / games, rel_tol=1e-12, abs_tol=1e-12),
                 "Base oracle rate does not reconcile")
        job_id = row.get("job_id")
        _require(isinstance(job_id, str) and bool(job_id), "Base job identity is missing")
        entry = {"framework": framework, "condition": condition, "tester_rep": rep,
                 "job_id": job_id, "cohort": "original_non_STARLA_common_cohort", "oracle": oracle,
                 "oracle_label": RULE_LABELS[oracle], "source_oracle": row["oracle"],
                 "oracle_role": "declared_common" if oracle == RULES[0] else "retrospective_saved_outcome_sensitivity",
                 "eligible_games": games, "failures": failures, "rate": failures / games,
                 **counts, "status": "available_saved_checker", "reason": None,
                 "denominator_scope": DENOMINATOR_SCOPE,
                 "native_alarm_measure": False, "source": BASE_SOURCE,
                 "TTF_execution_index": None, "TTF_right_censored": None,
                 "execution_index_status": "not_supplied_by_base_aggregate_source",
                 "first_draw_execution_index": None, "first_win_execution_index": None,
                 "independent_episode_trace_replay": False}
        result.append(entry)
        keyed[key] = entry
        grouped[(framework, condition, rep)].append(entry)
    expected_keys = {(f, c, rep, rule) for f in COMMON_FRAMEWORKS if f != "STARLA"
                     for c in CONDITIONS for rep in range(1, 11) for rule in RULES}
    _require(set(keyed) == expected_keys, "Base oracle cohort does not contain every planned non-STARLA run/rule")
    for group in grouped.values():
        signatures = {(r["job_id"], r["eligible_games"], r["wins"], r["losses"], r["draws"], r["illegal_actions"])
                      for r in group}
        _require(len(signatures) == 1, "Different base oracle rules refer to inconsistent game cohorts")
    return result, {"selected_base_rows": len(selected), "discarded_base_STARLA_rows": dropped_starla,
                    "selected_records_canonical_sha256": _canonical_sha256(selected),
                    "base_source": BASE_SOURCE,
                    "base_file_byte_verification": "Performed by the caller's pinned input contract; this module reconciles the supplied rows."}


def _starla_run_rows(starla, archive, observations=None):
    _require(isinstance(starla, dict) and starla.get("cohort") == "STARLA_selector_v2",
             "Expected the already-verified STARLA-v2 reporting cohort")
    manifest = archive.read_json("STARLA_MANIFEST.json")
    protocol = archive.read_json("PROTOCOL_FROZEN.json")
    cohort = archive.read_json("starla_cohort_summary.json")
    _verify_source_contract(manifest)
    _require(protocol.get("source_campaign_id") == ORIGINAL_CAMPAIGN,
             "STARLA correction belongs to a different original campaign")
    _require(starla.get("campaign_id") == manifest.get("campaign_id")
             and starla.get("original_campaign_id") == ORIGINAL_CAMPAIGN,
             "Verified STARLA input and archive campaign identities differ")
    _require(cohort.get("all50_at500") is True and cohort.get("planned_jobs") == 50,
             "Saved STARLA cohort is incomplete")
    supplied = starla.get("per_run")
    summaries = cohort.get("jobs")
    _require(isinstance(supplied, list) and isinstance(summaries, list)
             and len(supplied) == len(summaries) == 50, "Expected exactly fifty STARLA runs")
    supplied_by_id = {row["job_id"]: row for row in supplied}
    summary_by_id = {row["job_id"]: row for row in summaries}
    _require(len(supplied_by_id) == len(summary_by_id) == 50
             and set(supplied_by_id) == set(summary_by_id), "STARLA job sets differ or contain duplicates")
    expected_runs = {(c, r) for c in CONDITIONS for r in range(1, 11)}
    _require({(r["condition"], r["tester_rep"]) for r in summaries} == expected_runs,
             "STARLA condition/repetition panel is incomplete")
    primary_groups = (_primary_observation_groups(observations, manifest["campaign_id"])
                      if observations is not None else None)
    if primary_groups is not None:
        _require(set(primary_groups) == {jid for jid, row in summary_by_id.items()
                                        if row["condition"] in ("clean", "sham")},
                 "Primary observation and pinned clean/sham job sets differ")
    rows = []
    checked = collections.Counter()
    seen_native_ids = set()
    for job_id, summary in summary_by_id.items():
        saved = supplied_by_id[job_id]
        for field in ("condition", "tester_rep", "common_fr_eligible_games", "task_failures", "TTF_execution_index"):
            _require(saved.get(field) == summary.get(field), "Supplied and archived STARLA run disagree: " + field)
        _require(summary.get("status") == "complete" and summary.get("complete_execution_receipt") is True
                 and summary.get("invalid_traces") == 0 and summary.get("common_fr_eligible_games") == 500,
                 "STARLA run lacks a complete500 valid common-game receipt")
        condition = summary["condition"]
        rep = _integer(summary["tester_rep"], "STARLA tester repetition", 1)
        native_name = "starla_native/" + job_id + ".json"
        diagnostic_name = "starla_diagnostics/" + job_id + ".json"
        native = archive.read_json(native_name)
        diagnostics = archive.read_json(diagnostic_name)
        _require(diagnostics.get("job_id") == job_id, "Foreign STARLA diagnostic")
        decisions = [event for event in native["events"] if event.get("record_type") == "native_decision"]
        identity = {"framework": "STARLA", "condition": condition, "tester_rep": rep,
                    "framework_source_id": manifest["source"]["sha256"]}
        for event in decisions:
            _require(all(event.get(key) == value for key, value in identity.items()), "Foreign STARLA native decision")
            event_id = event.get("event_id")
            _require(isinstance(event_id, str) and bool(event_id) and event_id not in seen_native_ids,
                     "Missing/duplicate native event identity")
            seen_native_ids.add(event_id)
        outcomes = _score_outcomes(decisions, 500, summary["task_failures"], summary["TTF_execution_index"])
        pairs = diagnostics.get("counterfactuals")
        _require(isinstance(pairs, list), "Missing STARLA counterpart list")
        saved_outcomes = None
        primary_observed = condition in ("clean", "sham") and primary_groups is not None
        if condition in ("clean", "sham"):
            _require(not pairs, "Unexpected counterparts in a primary clean/sham job")
            if primary_observed:
                saved_outcomes = _primary_outcomes(
                    decisions, primary_groups[job_id],
                    {"job_id": job_id, "condition": condition, "tester_rep": rep})
                checked["primary_clean_sham_verdicts_checked"] += len(primary_groups[job_id])
                checked["explicit_primary_clean_sham_illegal_actions"] += sum(saved_outcomes["illegal"])
        else:
            saved_outcomes = _fault_outcomes(decisions, pairs, identity)
            checked["fault_verdicts_checked"] += len(pairs)
            checked["explicit_fault_illegal_actions"] += sum(saved_outcomes["illegal"])
        checked["native_decisions_checked"] += len(decisions)
        checked["runs_checked"] += 1
        checked["first_index_changed_by_including_draw"] += int(
            _first_index(outcomes["common"]) != _first_index(outcomes["common_plus_draw"]))
        for oracle in RULES:
            sequence = (outcomes["common"] if oracle == RULES[0] else
                        outcomes["common_plus_draw"] if oracle == "common_plus_draw" else
                        saved_outcomes["loss"] if saved_outcomes is not None else None)
            available = sequence is not None
            first = _first_index(sequence) if available else None
            failures = sum(sequence) if available else None
            reason = (None if available else
                      "Native score -1 denotes loss OR illegal action; primary clean/sham outcome flags are not supplied. Matched clean counterparts are a different cohort.")
            rows.append({"framework": "STARLA", "condition": condition, "tester_rep": rep,
                         "job_id": job_id, "cohort": "STARLA_selector_v2", "oracle": oracle,
                         "oracle_label": RULE_LABELS[oracle],
                         "source_oracle": "full_game_native_score_and_saved_primary_verdicts" if primary_observed else "full_game_native_score_and_saved_fault_verdicts",
                         "oracle_role": "declared_common" if oracle == RULES[0] else "retrospective_saved_outcome_sensitivity",
                         "eligible_games": 500, "failures": failures,
                         "rate": failures / 500 if available else None,
                         "wins": sum(outcomes["win"]), "draws": sum(outcomes["draw"]),
                         "losses": sum(saved_outcomes["loss"]) if saved_outcomes is not None else None,
                         "illegal_actions": sum(saved_outcomes["illegal"]) if saved_outcomes is not None else None,
                         "status": "available_saved_primary_verdict" if primary_observed and oracle == "loss_only" else
                                   "available_saved_fault_verdict" if available and oracle == "loss_only" else
                                   "available_source_mapped_native_score" if available else "unavailable_outcome_split",
                         "reason": reason, "denominator_scope": DENOMINATOR_SCOPE,
                         "native_alarm_measure": False,
                         "source": "starla_v2_missing_observations.json#/primary_clean_sham_rows" if primary_observed and oracle == "loss_only" else
                                   diagnostic_name if oracle == "loss_only" else native_name,
                         "TTF_execution_index": first, "TTF_right_censored": first is None if available else None,
                         "execution_index_status": "observed" if first is not None else
                                                   "right_censored_at_500" if available else "unavailable_outcome_split",
                         "first_draw_execution_index": _first_index(outcomes["draw"]),
                         "first_win_execution_index": _first_index(outcomes["win"]),
                         "independent_episode_trace_replay": False})
    _require(checked["native_decisions_checked"] == 25000 and checked["fault_verdicts_checked"] == 15000,
             "STARLA checked-game denominators do not reconcile")
    if primary_groups is not None:
        _require(checked["primary_clean_sham_verdicts_checked"] == 10000,
                 "Primary clean/sham checked-game denominator does not reconcile")
    return rows, dict(checked)


def _summaries(run_rows):
    grouped = collections.defaultdict(list)
    for row in run_rows:
        grouped[(row["framework"], row["condition"], row["oracle"])].append(row)
    summaries = []
    for framework in COMMON_FRAMEWORKS:
        for condition in CONDITIONS:
            for oracle in RULES:
                group = grouped[(framework, condition, oracle)]
                _require(len(group) == 10 and {r["tester_rep"] for r in group} == set(range(1, 11)),
                         "Summary does not contain ten unique tester repetitions")
                available = [row for row in group if row["rate"] is not None]
                complete = len(available) == 10
                rates = [row["rate"] for row in available]
                failures = sum(row["failures"] for row in available) if complete else None
                games = sum(row["eligible_games"] for row in group)
                first_indices = [row["TTF_execution_index"] for row in group if row["TTF_execution_index"] is not None]
                summaries.append({"framework": framework, "condition": condition, "oracle": oracle,
                                  "oracle_label": RULE_LABELS[oracle], "cohort": group[0]["cohort"],
                                  "planned_runs": 10, "runs": len(group), "available_runs": len(available),
                                  "mean_rate": statistics.mean(rates) if complete else None,
                                  "sd_rate": statistics.stdev(rates) if complete else None,
                                  "minimum_rate": min(rates) if complete else None,
                                  "maximum_rate": max(rates) if complete else None,
                                  "failures": failures, "eligible_games": games,
                                  "available_eligible_games": sum(row["eligible_games"] for row in available),
                                  "pooled_rate": failures / games if complete else None,
                                  "status": "available_ten_run_descriptive" if complete else "unavailable_incomplete_rule_evidence",
                                  "reason": None if complete else " | ".join(sorted({r["reason"] for r in group if r["reason"]})),
                                  "denominator_scope": DENOMINATOR_SCOPE, "native_alarm_measure": False,
                                  "uncertainty_scope": "Unweighted mean and sample SD across ten tester runs; no bootstrap interval or hypothesis test in this module. STARLA repeats condition on fixed per-condition calibration.",
                                  "TTF_execution_index_observed_runs": len(first_indices),
                                  "TTF_execution_index_median": statistics.median(first_indices) if len(first_indices) == 10 else None,
                                  "independent_episode_trace_replay": False})
    return summaries


def compute_oracle_sensitivity(base_rows: list[dict], starla: dict, starla_zip: Path,
                               *, observations=None) -> dict:
    """Return supported current common-task sensitivity; never mutate inputs.

    ``base_rows`` is the already byte-verified original
    audit/oracle_sensitivity_saved_outcomes.csv parsed as records. ``starla`` is
    load_amendments(...)["starla"]. The exact reviewed v2 ZIP is rechecked here.
    Optional ``observations`` must be the unchanged result of
    saved_observations.load_observations; it supplies the twenty primary
    clean/sham explicit-outcome sequences, not matched clean counterparts.
    A missing required run, changed source contract, or contradictory record
    raises ValueError instead of becoming zero or a selectively smaller sample.
    """
    old_rows, base_provenance = _base_run_rows(base_rows)
    archive = _Archive(starla_zip, "starla")
    try:
        new_rows, checks = _starla_run_rows(starla, archive, observations)
        archive_provenance = archive.provenance()
    finally:
        archive.close()
    rows = old_rows + new_rows
    fw_order = {value: index for index, value in enumerate(COMMON_FRAMEWORKS)}
    condition_order = {value: index for index, value in enumerate(CONDITIONS)}
    rule_order = {value: index for index, value in enumerate(RULES)}
    rows.sort(key=lambda row: (fw_order[row["framework"]], condition_order[row["condition"]],
                               row["tester_rep"], rule_order[row["oracle"]]))
    _require(len(rows) == 900, "Unexpected current common-cohort sensitivity row count")
    summaries = _summaries(rows)
    unavailable = [row for row in rows if row["rate"] is None]
    _require(len(unavailable) == (20 if observations is None else 0) and all(row["framework"] == "STARLA"
             and row["condition"] in ("clean", "sham") and row["oracle"] == "loss_only" for row in unavailable),
             "Unexpected oracle availability boundary")
    current_totals = []
    for oracle in RULES:
        selected = [row for row in rows if row["oracle"] == oracle]
        all_available = all(row["rate"] is not None for row in selected)
        current_totals.append({"oracle": oracle, "runs": len(selected),
                               "available_runs": sum(row["rate"] is not None for row in selected),
                               "eligible_games": sum(row["eligible_games"] for row in selected),
                               "failures": sum(row["failures"] for row in selected) if all_available else None,
                               "status": "available_version_labelled_descriptive_total" if all_available else "unavailable_incomplete_rule_evidence",
                               "scope": "Bookkeeping total across version-labelled method cohorts, not one independently rerun campaign or framework ranking."})
    result = {
        "schema": SCHEMA, "run_rows": rows, "summary": summaries,
        "closure_summary": {
            "status": ("supported_saved_data_sensitivity_completed_with_explicit_outcome_split_gap"
                       if observations is None else "supported_saved_data_sensitivity_completed_with_primary_observation_export"),
            "frameworks": list(COMMON_FRAMEWORKS), "conditions": list(CONDITIONS), "rules": RULE_LABELS.copy(),
            "current_run_rule_rows": len(rows), "current_method_condition_rule_summaries": len(summaries),
            "common_plus_draw_available_summaries": sum(r["oracle"] == "common_plus_draw" and r["available_runs"] == 10 for r in summaries),
            "loss_only_unavailable_run_rows": len(unavailable),
            "loss_only_unavailable_method_condition_summaries": sum(r["oracle"] == "loss_only" and r["available_runs"] != 10 for r in summaries),
            "current_totals": current_totals, **checks,
            "retrospective": True, "primary_oracle_changed": False,
            "old_STARLA_pooled_with_v2": False, "new_experiments": False,
            "native_alarm_accuracy_measured": False, "elapsed_TTF_recovered": False,
            "clean_sham_tactical_symptom_labels_recovered": False,
            "recovery_flags_scope": "Oracle sensitivity module only, not whole-release recovery status. First-failure clocks and tactical symptom labels are handled separately in publication_data.starla_observation_recovery.",
            "clean_sham_outcome_flags_recovered": observations is not None,
            "draws_reported_separately_from_failing_game_symptom_counts": True,
        },
        "provenance": {"base": base_provenance, "STARLA_archive": archive_provenance,
                       "STARLA_archive_expected_sha256": ARCHIVE_PINS["starla"],
                       "producer_source_files": SOURCE_HASHES.copy(),
                       "producer_source_hashes_match_saved_manifest": True,
                       "producer_code_execution": False,
                       "score_mapping": {"-1": "loss OR illegal action", "0": "draw for verified complete full game", "1": "win"},
                       "fault_verdict_mapping": "Ordered saved fault_verified records; native event index is counterfactual event index + 2, and explicit flags reconcile with score.",
                       "source_rule_mapping": BASE_RULE_MAP.copy(),
                       "limitations": [
                           "Native fitness is an outcome proxy, not a framework-native binary fault alarm.",
                           "Saved verdict/score reconciliation is not independent raw-trajectory replay.",
                           ("Clean/sham score -1 cannot distinguish loss from illegal; loss-only remains unavailable there."
                            if observations is None else
                            "Clean/sham loss-only outcomes use explicit saved primary verdicts reconciled with the ordered native score sequence; no score-only loss/illegal split was assumed."),
                           "Matched clean counterparts are not the primary clean/sham population.",
                           "Including draws is retrospective sensitivity, not a changed primary failure definition.",
                           "No timestamps, nested cost details, or average durations are used as elapsed TTF.",
                           "Observed draws are all-game outcomes and are not failing-game symptom counts.",
                       ]},
    }
    if observations is not None:
        # The oracle calculation deliberately does not use recovered elapsed
        # clocks or tactical labels; those are separate reporting endpoints.
        result["provenance"]["primary_observation_export"] = {
            "source": "starla_v2_missing_observations.json#/primary_clean_sham_rows",
            "verification_status": observations["verification_summary"]["status"],
            "primary_clean_sham_verdicts_checked": checks["primary_clean_sham_verdicts_checked"],
            "raw_journals_replayed_here": False,
            "elapsed_clock_or_tactical_symptom_endpoint_updated_here": False,
        }
    json.dumps(result, allow_nan=False)
    return result
