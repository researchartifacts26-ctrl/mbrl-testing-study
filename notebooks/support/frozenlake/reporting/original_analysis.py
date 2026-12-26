"""Read-only, evidence-only FrozenLake publication analysis.

This module consumes the normalized export, never the experiment runner.  It does
not import the experiment package, train a policy, evaluate an episode, repair a
framework, or write to the source campaign.  Statistical definitions follow the
frozen tasks/dynaq_frozenlake/statistical_plan.md (v2): independent tester runs
across frameworks, not pairing by repetition number.  All missing values remain
null.  Costs are nested measurements, not numbers that can all be added.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
import platform
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

VERSION = "frozenlake-evidence-publication-1.0"
REPORTING_ID = "dunaQ_frozenlake"
FRAMEWORKS = ("AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA",
              "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT",
              "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL")
CONDITIONS = ("clean", "sham", "model_successor_01", "model_reward_01",
              "model_termination_01", "planner_backup_01")
COMMON_SEARCH_FAMILY = ("QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT")
TERMINAL = {"complete", "inconclusive", "budget_exhausted", "precondition_not_met", "point_budget_exhausted"}
KEYS = ("framework", "condition", "run", "unit_id")


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def digest(value):
    # Same canonical serialization as the supplied source serialization.py.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows, columns=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns or dict.fromkeys(k for row in rows for k in row))
    if not columns:
        columns = ["availability", "reason"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(clean_json(v), ensure_ascii=False, sort_keys=True)
                             if isinstance(v, (dict, list, tuple)) else clean_json(v)
                             for k, v in row.items()})


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def iter_records(path):
    path = Path(path)
    if not path.exists():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number}: expected an object")
            yield row


def ident(row):
    return {k: row.get(k) for k in KEYS}


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def endpoint_eligible(row, excluded_roles=()):
    # Deliberately require the original explicit flag.  A missing flag is not
    # silently interpreted as primary-policy endpoint evidence.
    return (not row.get("_analysis_endpoint_exclusion")
            and row.get("record_type") == "episode" and row.get("policy_origin") == "primary_subject"
            and row.get("common_endpoint_eligible") is True and row.get("input_valid") is True
            and row.get("episode_complete") is True and row.get("valid_trace") is True
            and isinstance(row.get("failure"), bool) and row.get("role") not in excluded_roles)


def verify_recorded_labels(row):
    """Reclassify a saved trace by direct map arithmetic, never env.step/reset.

    This checks recorded transition support and goal/hole/horizon labels. It is
    not a new rollout, a re-evaluation of a trained policy, or a native oracle.
    Keyed random-number reproduction and policy optimality are not claimed.
    """
    env = row.get("environment_spec")
    trace = row.get("trajectory")
    if not isinstance(env, dict) or not isinstance(trace, list):
        return "not_checked_missing_environment_or_trace", None
    desc = env.get("desc")
    if not isinstance(desc, list) or not desc or not all(isinstance(x, str) for x in desc):
        return "not_checked_missing_map", None
    width, height = len(desc[0]), len(desc)
    if not width or any(len(line) != width for line in desc):
        return "not_checked_invalid_map_shape", None
    cells = "".join(desc)
    allowed = env.get("allowed_reset_states")
    wrapper, evaluation = env.get("wrapper_horizon"), env.get("evaluation_horizon")
    if not isinstance(wrapper, int) or not isinstance(evaluation, int) or not isinstance(env.get("is_slippery"), bool):
        return "not_checked_missing_horizon_or_dynamics", None
    state = row.get("start_state")
    errors = []
    if type(state) is not int or not 0 <= state < len(cells) or cells[state] not in "SF" or (isinstance(allowed, list) and state not in allowed):
        errors.append("invalid_initial_state")
    terminated = truncated = False
    if not errors:
        for index, step in enumerate(trace):
            s, action, nxt = (step.get(k) for k in ("state", "action", "next_state"))
            if any(type(x) is not int for x in (s, action, nxt)) or not 0 <= action < 4 or not 0 <= nxt < len(cells) or s != state or cells[s] not in "SF":
                errors.append("invalid_transition_fields_or_continuity"); break
            choices = ((action+3) % 4, action, (action+1) % 4) if env["is_slippery"] else (action,)
            possibilities = set()
            for choice in choices:
                r, c = divmod(s, width)
                if choice == 0: c = max(0, c-1)
                elif choice == 1: r = min(height-1, r+1)
                elif choice == 2: c = min(width-1, c+1)
                else: r = max(0, r-1)
                possibilities.add(r*width+c)
            term, trunc = step.get("terminated"), step.get("truncated")
            if (nxt not in possibilities or step.get("reward") != float(cells[nxt] == "G")
                    or type(term) is not bool or type(trunc) is not bool or term != (cells[nxt] in "HG")
                    or trunc != (index+1 >= wrapper) or (term or trunc) and index+1 != len(trace)):
                errors.append("unsupported_transition_reward_or_end_flags"); break
            state, terminated, truncated = nxt, term, trunc
    if len(trace) > evaluation:
        errors.append("trace_exceeds_evaluator_horizon")
    valid = not errors
    cutoff = bool(trace and not terminated and not truncated and len(trace) == evaluation)
    complete = bool(trace and (terminated or truncated or cutoff))
    hole = bool(valid and terminated and cells[state] == "H")
    horizon = bool(valid and not terminated and (truncated or cutoff))
    failure = bool(hole or horizon) if valid and complete else None
    expected = {"valid_trace": valid, "episode_complete": complete, "task_failure": failure,
                "failure": failure, "hole_entry": hole if valid and complete else None,
                "horizon_failure": horizon if valid and complete else None}
    disagreements = {key: {"recorded": row[key], "recomputed": value} for key, value in expected.items()
                     if key in row and row[key] != value}
    if "failure_types" in row and env["is_slippery"]:
        labels = (["hole_entry"] if hole else []) + (["horizon_exhaustion"] if horizon else [])
        if row["failure_types"] != labels:
            disagreements["failure_types"] = {"recorded": row["failure_types"], "recomputed": labels}
    if disagreements:
        return "label_mismatch", {"disagreements": disagreements, "trace_errors": errors}
    return "saved_trace_labels_reproduced", None


class EpisodeAccumulator:
    """One-pass reduction; full trajectories never stay in memory."""
    def __init__(self, spec=None, excluded_roles=(), max_charged=None):
        self.spec, self.excluded, self.maximum = spec or {}, set(excluded_roles), max_charged
        self.physical = self.eligible = self.failed = self.missing_flag = 0
        self.roles, self.types, self.signatures = Counter(), Counter(), Counter()
        self.starts, self.visited, self.failing_starts, self.failing_trajectories = set(), set(), set(), set()
        self.first = None
        self.wall_sum = 0.0
        self.wall_complete = True
        self.legacy_comparable = self.legacy_disagree = 0
        self.events = defaultdict(lambda: [0, 0, 0, 0.0, 0])
        self.last_seq = None
        self.order_valid = True
        self.first_subject = None
        self.failed_without_type = 0
        self.episode_ids = set()
        self.duplicate_episode_ids = 0
        self.failed_without_trajectory = 0
        self.missing_start_states = 0

    def add(self, row):
        if row.get("record_type") != "episode":
            return
        charged = row.get("charged_index")
        if self.maximum is not None and (not isinstance(charged, int) or charged > self.maximum):
            return
        self.physical += 1
        episode_id = row.get("episode_id")
        if episode_id is not None:
            self.duplicate_episode_ids += episode_id in self.episode_ids
            self.episode_ids.add(episode_id)
        self.roles[str(row.get("role"))] += 1
        if "common_endpoint_eligible" not in row:
            self.missing_flag += 1
        seq = row.get("_record_seq")
        if finite_number(seq):
            self.order_valid &= self.last_seq is None or seq > self.last_seq
            self.last_seq = seq
        start = row.get("start_state")
        if isinstance(start, int):
            self.starts.add(start)
        else:
            self.missing_start_states += 1
        wall = row.get("wall_seconds")
        if finite_number(wall) and wall >= 0:
            self.wall_sum += float(wall)
        else:
            self.wall_complete = False
        if self.first_subject is None and row.get("subject_identity") is not None:
            self.first_subject = row["subject_identity"]
        ok = endpoint_eligible(row, self.excluded)
        if isinstance(charged, int) and 0 < charged <= 100000:
            entry = self.events[charged]
            entry[0] += 1
            entry[1] += int(ok)
            entry[2] += int(ok and row["failure"])
            entry[3] += float(wall) if finite_number(wall) and wall >= 0 else 0.0
            entry[4] += int(not finite_number(wall) or wall < 0)
        if not ok:
            return
        self.eligible += 1
        trajectory = row.get("trajectory")
        if isinstance(trajectory, list):
            for transition in trajectory:
                for key in ("state", "next_state"):
                    if isinstance(transition.get(key), int):
                        self.visited.add(transition[key])
        if isinstance(row.get("legacy_oracle_failure"), bool):
            self.legacy_comparable += 1
            self.legacy_disagree += row["legacy_oracle_failure"] != row["failure"]
        if row["failure"]:
            self.failed += 1
            if isinstance(start, int):
                self.failing_starts.add(start)
            if isinstance(trajectory, list):
                self.failing_trajectories.add(digest(trajectory))
            else:
                self.failed_without_trajectory += 1
            types = row.get("failure_types")
            if isinstance(types, list) and types and all(isinstance(x, str) for x in types):
                self.types.update(set(types))
            else:
                self.failed_without_type += 1
            if row.get("failure_signature") is not None:
                self.signatures[str(row["failure_signature"])] += 1
            if self.first is None:
                self.first = {k: row.get(k) for k in ("charged_index", "episode_id", "session_id", "elapsed_invocation_seconds", "_record_seq")}
                self.first["live_seconds"] = self.wall_sum if self.wall_complete else None

    def metrics(self):
        sets = self.spec.get("state_sets", {})
        allowed = set(sets["allowed_reset"]) if isinstance(sets.get("allowed_reset"), list) else None
        reachable = set(sets["reachable_nonterminal"]) if isinstance(sets.get("reachable_nonterminal"), list) else None
        return {
            "known_physical_executions": self.physical,
            "eligible_complete_primary_episodes": self.eligible,
            "task_failed_episodes": self.failed if self.eligible else None,
            "task_failure_rate": ratio(self.failed, self.eligible),
            "task_failure_rate_reason": None if self.eligible else "no explicit eligible complete valid primary-policy episodes",
            "unique_failing_start_states": len(self.failing_starts) if self.eligible and not self.missing_start_states else None,
            "unique_failing_trajectories": len(self.failing_trajectories) if self.eligible and not self.failed_without_trajectory else None,
            "failure_type_counts": dict(self.types), "failure_signature_counts": dict(self.signatures),
            "failure_type_prevalence": {k: ratio(v, self.failed) for k, v in self.types.items()},
            "failed_episodes_without_type_labels": self.failed_without_type,
            "unique_start_states": len(self.starts),
            "allowed_reset_denominator": len(allowed) if allowed is not None else None,
            "reset_state_coverage": ratio(len(self.starts & allowed), len(allowed)) if allowed is not None and self.physical else None,
            "visited_reachable_nonterminal": len(self.visited & reachable) if reachable is not None else None,
            "reachable_nonterminal_denominator": len(reachable) if reachable is not None else None,
            "reachable_state_coverage": ratio(len(self.visited & reachable), len(reachable)) if reachable is not None and self.eligible else None,
            "duplicate_executed_input_rate": 1 - len(self.starts) / self.physical if self.physical and not self.missing_start_states else None,
            "executions_by_role": dict(self.roles), "recorded_live_execution_seconds": self.wall_sum if self.physical else None,
            "live_execution_timing_complete": self.wall_complete if self.physical else False,
            "execution_seconds_per_failure": ratio(self.wall_sum, self.failed) if self.wall_complete else None,
            "ttf_charged_execution": self.first.get("charged_index") if self.first else None,
            "ttf_episode_id": self.first.get("episode_id") if self.first else None,
            "known_live_execution_seconds_to_first_failure": self.first.get("live_seconds") if self.first else None,
            "live_ttf_scope": "recorded live execution roles through first eligible task failure; excludes fitting, generation and persistence",
            "ttf_status": "observed" if self.first else "right_censored" if self.eligible else "not_evaluable",
            "ttf_censored": not bool(self.first) if self.eligible else None,
            "missing_common_endpoint_flags": self.missing_flag,
            "duplicate_episode_ids": self.duplicate_episode_ids,
            "missing_start_state_records": self.missing_start_states,
            "failed_records_missing_trajectory": self.failed_without_trajectory,
            "record_order_valid": self.order_valid,
            "legacy_label_comparable_traces": self.legacy_comparable,
            "legacy_revised_disagreement_count": self.legacy_disagree,
            "apfd": None, "apfdc": None,
            "apfd_reason": "no prespecified validated distinct-fault denominator and detection matrix",
            "distinct_internal_faults": None,
            "distinct_internal_faults_reason": "failed episodes and failure types are not distinct causal defects",
        }


@lru_cache(maxsize=1)
def _allocations_20_10():
    return np.asarray(list(itertools.combinations(range(20), 10)), dtype=np.int16)


def exact_unpaired_test(first, second):
    first, second = np.asarray(first, float), np.asarray(second, float)
    if len(first) != 10 or len(second) != 10 or not np.isfinite(np.r_[first, second]).all():
        raise ValueError("The confirmatory test requires two finite ten-run samples")
    values = np.r_[first, second]
    sums = values[_allocations_20_10()].sum(axis=1)
    differences = sums / 10 - (values.sum() - sums) / 10
    observed = abs(first.mean() - second.mean())
    return float(np.mean(np.abs(differences) >= observed - 1e-12))


def holm(rows, field="p_value", family_size=None):
    rows = [dict(row) for row in rows]
    indexed = sorted([(float(r[field]), i) for i, r in enumerate(rows) if r.get(field) is not None])
    total, previous = family_size or len(rows), 0.0
    for position, (p, index) in enumerate(indexed):
        previous = max(previous, min(1.0, (total - position) * p))
        rows[index]["p_holm"] = previous
    return rows


def unpaired_statistics(run_rows, bootstrap_draws=10000, conditions=CONDITIONS):
    results = []
    for condition in conditions:
        family = []
        for left, right in itertools.combinations(COMMON_SEARCH_FAMILY, 2):
            groups = [[r for r in run_rows if r.get("framework") == method and r.get("condition") == condition
                       and r.get("comparison_eligible") is True and finite_number(r.get("task_failure_rate"))]
                      for method in (left, right)]
            row = {"condition": condition, "left": left, "right": right,
                   "endpoint": "task_failure_rate_at_500_charged_executions",
                   "independent_left_blocks": len(groups[0]), "independent_right_blocks": len(groups[1]),
                   "required_blocks_per_method": 10, "pairing_basis": False,
                   "pairing_reason": "framework-specific RNG and adaptive queries; numeric run IDs do not establish matching",
                   "p_value": None, "p_holm": None, "effect_mean_difference": None,
                   "probability_superiority_A12": None, "rank_biserial_effect": None,
                   "ci_low": None, "ci_high": None, "holm_declared_family_size": 10,
                   "permutation_method": "exact enumeration of all 20-choose-10 allocations",
                   "permutation_allocations_evaluated": None, "bootstrap_draws": None,
                   "analysis_rng": "numpy.PCG64", "analysis_rng_seed": None,
                   "status": "insufficient_complete_eligible_independent_blocks"}
            if any(len({r["run"] for r in group}) != len(group) for group in groups):
                row["status"] = "duplicate_tester_run_identifiers"
            elif all(len(group) == 10 for group in groups):
                identities = {r.get("condition_subject_identity") for group in groups for r in group}
                if len(identities) != 1 or None in identities:
                    row["status"] = "missing_or_incompatible_subject_identities"
                else:
                    a, b = [np.asarray([r["task_failure_rate"] for r in group], float) for group in groups]
                    seed = int(digest(["unpaired-v2", condition, left, right])[:8], 16)
                    rng = np.random.default_rng(seed)
                    draws = a[rng.integers(10, size=(bootstrap_draws, 10))].mean(axis=1) - b[rng.integers(10, size=(bootstrap_draws, 10))].mean(axis=1)
                    a12 = float(np.mean((a[:, None] > b[None, :]) + .5 * (a[:, None] == b[None, :])))
                    row.update(status="complete_conditional_fixed_subject_independent_tester_inference",
                               effect_mean_difference=float(a.mean() - b.mean()), probability_superiority_A12=a12,
                               rank_biserial_effect=2 * a12 - 1, p_value=exact_unpaired_test(a, b),
                               ci_low=float(np.quantile(draws, .025)), ci_high=float(np.quantile(draws, .975)),
                               permutation_allocations_evaluated=184756, bootstrap_draws=bootstrap_draws,
                               analysis_rng_seed=seed, ci_degenerate=bool(np.all(draws == draws[0])),
                               ci_method="independent tester-block percentile bootstrap; n=10 small-sample approximation",
                               null_assumption="exchangeability of independent run outcomes under the null",
                               episodes_used_as_independent_replicates=False)
            family.append(row)
        results.extend(holm(family, family_size=10))
    return results


def native_category(row):
    if row.get("decision_status") == "measured" or row.get("native_result_kind") == "quantitative_response":
        return "quantitative_measured"
    if isinstance(row.get("native_alarm", row.get("native_verdict")), bool):
        return "binary_decided"
    if (row.get("decision_status") in {"pending", "pending_population"}
            or row.get("native_result_kind") == "pending_native_case"
            or row.get("native_case_complete") is False or row.get("pending_phase") is not None):
        return "pending_native_case"
    return "inconclusive_native_claim"


def native_confusion(records):
    keys = ("framework", "condition", "run", "claim", "native_unit", "operator")
    groups = {}
    for row in records:
        if row.get("record_type") != "native_decision":
            continue
        key = tuple(json.dumps(row.get(k), sort_keys=True, ensure_ascii=False) for k in keys)
        group = groups.setdefault(key, {**{k: row.get(k) for k in keys}, **dict.fromkeys(
            ("decisions", "validated", "tp", "fp", "tn", "fn", "pending_truth_validation", "quantitative_measured",
             "inconclusive_native_claims", "pending_native_cases", "binary_decisions"), 0)})
        group["decisions"] += 1
        category = native_category(row)
        if category == "quantitative_measured":
            group[category] += 1
        elif category != "binary_decided":
            group["pending_native_cases" if category == "pending_native_case" else "inconclusive_native_claims"] += 1
        else:
            group["binary_decisions"] += 1
            alarm, truth = row.get("native_alarm"), row.get("independent_truth")
            if not isinstance(alarm, bool) or not isinstance(truth, bool) or row.get("truth_claim") != row.get("claim") or row.get("claim") is None:
                group["pending_truth_validation"] += 1
            else:
                group["validated"] += 1
                group[("tp" if truth else "fp") if alarm else ("fn" if truth else "tn")] += 1
    for group in groups.values():
        group["false_positive_rate"] = ratio(group["fp"], group["fp"] + group["tn"])
        group["recall"] = ratio(group["tp"], group["tp"] + group["fn"])
        group["truth_scope"] = "independent truth for exactly the same native claim and unit only"
    return list(groups.values())


def kaplan_meier(observations):
    """Descriptive product-limit curve; tied events precede censoring."""
    observations = [(float(t), bool(event)) for t, event in observations if finite_number(t) and t >= 0]
    if not observations:
        return []
    at_risk, survival, rows = len(observations), 1.0, []
    for t in sorted({t for t, _ in observations}):
        events = sum(x == t and e for x, e in observations)
        censored = sum(x == t and not e for x, e in observations)
        survival *= 1 - events / at_risk
        rows.append({"time": t, "at_risk": at_risk, "events": events, "censored": censored,
                     "survival_without_observed_failure": survival, "cumulative_failure_discovery": 1-survival})
        at_risk -= events + censored
    return rows


def _unwrap(row):
    # Exported metadata wrappers, when present, are retained as provenance.
    for key in ("payload", "data", "receipt"):
        if isinstance(row.get(key), dict):
            return {**row[key], **{k: v for k, v in row.items() if k != key and k not in row[key]}}
    return row


def reduce_costs(records):
    """Merge exact receipt pairs; retain scopes to avoid nested double-counting."""
    groups, passthrough, training_seen = {}, [], {}
    for raw in records:
        row = _unwrap(raw)
        session = row.get("session_id") or row.get("invocation_id")
        source = row.get("_source_evidence", {})
        source_path = source.get("path", "") if isinstance(source, dict) else ""
        if session is None and source_path.endswith((".started.json", ".finished.json")):
            session = Path(source_path).name.rsplit(".", 2)[0]
        if session is None:
            passthrough.append({**row, "analysis_cost_status": "unidentified_receipt_not_additive"})
            continue
        scope = row.get("accounting_scope", row.get("scope", "native_unit"))
        if scope == "native_training":
            evidence = row.get("_source_evidence", [])
            refs = evidence if isinstance(evidence, list) else [evidence]
            identity_paths = sorted(r.get("path", "") for r in refs if isinstance(r, dict))
            training_key = (tuple(identity_paths), str(session))
            if identity_paths and training_key in training_seen:
                training_seen[training_key]["consumer_units"].append(row.get("unit_id"))
                continue
            row["consumer_units"] = [row.get("unit_id")]
            if identity_paths:
                training_seen[training_key] = row
        key = (row.get("unit_id"), str(scope), str(session))
        group = groups.setdefault(key, {"_parts": [], "session_id": session, "accounting_scope": scope})
        group["_parts"].append(row)
    invocations, phases = [], []
    for group in groups.values():
        parts = group.pop("_parts")
        # Started data precedes finished data regardless of stream order.
        parts.sort(key=lambda r: (finite_number(r.get("wall_seconds")), str(r.get("finished_at", ""))))
        merged = {}
        for row in parts:
            merged.update(row)
        merged.update(group)
        wall = merged.get("wall_seconds")
        partition = merged.get("exclusive_seconds")
        complete = finite_number(wall) and wall >= 0
        if isinstance(partition, dict) and partition:
            valid_phases = all(finite_number(x) and x >= 0 for x in partition.values())
            valid_partition = complete and valid_phases and abs(sum(partition.values()) - wall) <= max(1e-6, wall * 1e-6)
        else:
            valid_partition = False
        merged["timing_partition_validated"] = bool(valid_partition and merged.get("timing_partition_valid", True))
        merged["wall_measurement_available"] = complete
        merged["analysis_cost_status"] = "measured_complete_partition" if merged["timing_partition_validated"] else "wall_only_or_incomplete_partition" if complete else "missing_elapsed_measurement"
        merged["add_episode_wall_to_invocation_wall"] = False
        invocations.append(merged)
        if isinstance(partition, dict):
            phases.extend({**ident(merged), "session_id": merged["session_id"], "accounting_scope": merged["accounting_scope"],
                           "phase": phase, "seconds": seconds if finite_number(seconds) else None,
                           "partition_validated": merged["timing_partition_validated"], "add_to_parent_wall": False}
                          for phase, seconds in partition.items())
    return invocations, phases, passthrough


def _cost_for_unit(unit, invocations, first, unknown):
    rows = [r for r in invocations if r.get("unit_id") == unit["unit_id"]
            and r.get("accounting_scope") in {"native_unit", "unit", "native_procedure", "evaluation"}]
    rows.sort(key=lambda r: (str(r.get("started_at", "")), str(r.get("session_id", ""))))
    measured = [r for r in rows if r["wall_measurement_available"]]
    total = sum(r["wall_seconds"] for r in measured) if measured else None
    complete = bool(rows) and len(measured) == len(rows) and all(r["timing_partition_validated"] for r in rows)
    active = [r for r in rows if r.get("completed_new_executions", r.get("new_validation_executions", 0)) > 0
              or r.get("completed_new_auxiliary_executions", 0) > 0 or r.get("completed_new_property_batches", 0) > 0
              or (r.get("exclusive_seconds") or {}).get("native_training", 0) > 0]
    isolated = complete and len(active) == 1 and active[0].get("status") in TERMINAL and (active[0].get("concurrency") or {}).get("workers_per_host") == 1
    ttf, reason = None, "no observed eligible task failure"
    if first:
        reason = "unknown work, incomplete timing, absent session or elapsed marker"
        matching = next((r for r in rows if r["session_id"] == first.get("session_id")), None)
        elapsed = first.get("elapsed_invocation_seconds")
        if unknown == 0 and complete and matching and finite_number(elapsed) and 0 <= elapsed <= matching["wall_seconds"] + 1e-6:
            index = rows.index(matching)
            ttf = sum(r["wall_seconds"] for r in rows[:index]) + elapsed
            reason = None
    return {"measured_wall_seconds": total, "timing_complete": complete, "intrinsic_timing_comparable": isolated,
            "hardware_ids": sorted({str(r.get("hardware_id") or (r.get("hardware") or {}).get("hardware_id", "unknown")) for r in rows}),
            "measured_invocations": len(measured), "active_invocations": len(active),
            "timing_reason": None if isolated else "incomplete, resumed, concurrent, or unmeasured scope; retain cost but do not rank intrinsic speed",
            "ttf_measured_invocation_seconds": ttf, "ttf_measured_invocation_seconds_reason": reason,
            "ttf_measured_invocation_censoring_seconds": total if not first and complete and unknown == 0 else None}


def _mean_ci(values, seed, draws):
    values = np.asarray(values, float)
    if not len(values):
        return dict.fromkeys(("mean", "sd", "median", "minimum", "maximum", "ci_low", "ci_high", "coefficient_of_variation"))
    mean = float(values.mean())
    out = {"mean": mean, "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
           "median": float(np.median(values)), "minimum": float(values.min()), "maximum": float(values.max()),
           "ci_low": None, "ci_high": None, "coefficient_of_variation": float(values.std(ddof=1)/mean) if len(values) > 1 and mean != 0 else None}
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
        out.update(ci_low=float(np.quantile(means, .025)), ci_high=float(np.quantile(means, .975)))
    return out


def _compact(row):
    return {k: v for k, v in row.items() if k not in {"trajectory", "clean_episode", "history", "weights", "q", "arrays"}}


def analyze(extraction_root, output_root, *, style_path=None, bootstrap_draws=10000):
    """Produce tables from a verified normalized export without experiment calls."""
    began = time.perf_counter()
    source, output = Path(extraction_root).resolve(), Path(output_root).resolve()
    if source == output or output.is_relative_to(source):
        raise ValueError("Analysis output must be outside the extracted evidence tree")
    if not isinstance(bootstrap_draws, int) or bootstrap_draws < 100:
        raise ValueError("At least 100 bootstrap draws are required; the frozen plan uses 10000")
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(source / "campaign_manifest.json", {})
    extraction = read_json(source / "extraction_manifest.json", {})
    definition = manifest.get("definition", {})
    config = definition.get("config", manifest.get("config", {}))
    spec = definition.get("subject", {})
    expected = read_json(source / "expected_units.json", [])
    if isinstance(expected, dict):
        expected = expected.get("units", expected.get("expected_units", []))
    raw_units = list(iter_records(source / "normalized" / "units.jsonl"))
    if not raw_units and not expected:
        raise ValueError("No expected-unit inventory or normalized units; no publication coverage can be established")
    by_id = {}
    for row in raw_units:
        if row.get("unit_id") in by_id:
            raise ValueError("Duplicate normalized unit identity")
        by_id[row.get("unit_id")] = row
    for item in expected:
        uid = item.get("unit_id")
        if uid not in by_id:
            by_id[uid] = {**item, "expected_unit": item, "status": "not_available", "extraction_status": "missing",
                          "reason": "expected unit absent from normalized extraction"}
    units = list(by_id.values())
    conditions = tuple(dict.fromkeys([*CONDITIONS, *(u.get("condition") for u in units if u.get("condition"))]))
    acc, prefixes = {}, {}
    gaps = []
    for unit in units:
        uid = unit["unit_id"]
        unit_spec = (unit.get("scientific_definition") or {}).get("subject", spec)
        if "state_sets" not in unit_spec:
            unit_spec = spec
        excluded = unit.get("analysis_excluded_primary_roles", (unit.get("expected_unit") or {}).get("analysis_excluded_primary_roles", []))
        acc[uid] = EpisodeAccumulator(unit_spec, excluded)
        prefixes[uid] = {n: EpisodeAccumulator(unit_spec, excluded, n) for n in (300, 500)}
    role_groups, label_checks = {}, []
    label_counts = Counter()
    ignored_records = 0
    episode_count = 0
    for row in iter_records(source / "normalized" / "episodes.jsonl.gz"):
        uid = row.get("unit_id")
        if uid not in acc or by_id[uid].get("extraction_status") not in {"verified", "complete", "verified_with_documented_omissions"}:
            ignored_records += 1
            continue
        episode_count += 1
        label_status, label_detail = verify_recorded_labels(row)
        label_counts[label_status] += 1
        if label_status == "label_mismatch":
            row = {**row, "_analysis_endpoint_exclusion": "recorded labels disagree with direct saved-trace validation"}
            label_checks.append({**ident(row), "episode_id": row.get("episode_id"), "status": label_status,
                                 "detail": label_detail, "source": row.get("_source_evidence")})
        acc[uid].add(row)
        for value in prefixes[uid].values():
            value.add(row)
        key = (uid, row.get("native_budget"), row.get("role"), row.get("policy_origin"), row.get("common_endpoint_eligible"))
        group = role_groups.setdefault(key, {**ident(by_id[uid]), "native_budget": key[1], "role": key[2],
            "policy_origin": key[3], "recorded_common_endpoint_eligible": key[4], "physical_executions": 0,
            "complete_valid_task_outcomes": 0, "task_failed_episodes": 0})
        group["physical_executions"] += 1
        failure = row.get("task_failure", row.get("failure"))
        valid = not row.get("_analysis_endpoint_exclusion") and row.get("valid_trace") is True and row.get("episode_complete") is True and isinstance(failure, bool)
        group["complete_valid_task_outcomes"] += valid
        group["task_failed_episodes"] += int(valid and failure)
    for group in role_groups.values():
        group["task_failure_rate"] = ratio(group["task_failed_episodes"], group["complete_valid_task_outcomes"])
        if not group["complete_valid_task_outcomes"]:
            group["task_failed_episodes"] = None
        group["native_alarms_inferred"] = False
    native = [_compact(r) for r in iter_records(source / "normalized" / "native_records.jsonl.gz")]
    guidance, native_counts = defaultdict(list), defaultdict(Counter)
    for row in native:
        if row.get("record_type") == "guidance_mechanism_validation":
            guidance[row.get("unit_id")].append(row)
        if row.get("record_type") == "native_decision":
            native_counts[row.get("unit_id")][native_category(row)] += 1
    costs, cost_phases, unclassified_costs = reduce_costs(iter_records(source / "normalized" / "costs.jsonl.gz"))
    coverage, run_rows, prefix_rows, budget_rows, type_rows, discovery = [], [], [], [], [], []
    for unit in units:
        uid, state = unit["unit_id"], unit.get("latest_state") or {}
        status = state.get("status", unit.get("status", "not_available"))
        verified = unit.get("extraction_status") in {"verified", "complete", "verified_with_documented_omissions"}
        row = {**ident(unit), "owner": unit.get("owner"), "status": status,
               "status_reason": state.get("stop_reason", unit.get("reason", unit.get("status_reason"))),
               "extraction_status": unit.get("extraction_status"), "head": unit.get("head"),
               "complete": verified and status == "complete", "procedure_terminal": verified and status in TERMINAL}
        coverage.append(row)
        metric = acc[uid].metrics()
        duplicate_identity = metric["duplicate_episode_ids"] > 0
        if duplicate_identity:
            metric["recorded_episode_rows_before_quarantine"] = metric["known_physical_executions"]
            for key in ("known_physical_executions", "eligible_complete_primary_episodes", "task_failed_episodes",
                        "task_failure_rate", "unique_failing_start_states", "unique_failing_trajectories",
                        "failure_type_counts", "failure_signature_counts", "failure_type_prevalence",
                        "unique_start_states", "reset_state_coverage", "visited_reachable_nonterminal",
                        "reachable_state_coverage", "duplicate_executed_input_rate", "execution_seconds_per_failure",
                        "ttf_charged_execution", "ttf_episode_id", "known_live_execution_seconds_to_first_failure",
                        "legacy_label_comparable_traces", "legacy_revised_disagreement_count"):
                metric[key] = None
            metric.update(task_failure_rate_reason="duplicate episode identities: unit common metrics quarantined",
                          ttf_status="not_evaluable", ttf_censored=None)
            gaps.append({**ident(unit), "metric": "common_task_endpoint", "availability": "invalid",
                         "reason": "duplicate episode identities; no common-task FR, diversity, prefix or TTF is reported for this unit"})
        unknown = (state.get("uncertain_counts") or {}).get("evaluation", state.get("uncertain_executions_upper_bound"))
        charged = state.get("charged_executions")
        demonstrated = unit.get("framework") != "GMBT" or any(r.get("guidance_sample_effect_demonstrated") is True for r in guidance[uid])
        reasons = []
        if not verified:
            reasons.append("unit evidence not integrity-verified")
        if not (status == "complete" and charged == 500 and unknown == 0):
            reasons.append("requires complete observed 500 charged slots with no uncertain executions")
        if metric["eligible_complete_primary_episodes"] != 500:
            reasons.append("requires exactly 500 explicit complete valid primary-policy endpoints")
        if metric["duplicate_episode_ids"] or not metric["record_order_valid"]:
            reasons.append("duplicate episode identities or invalid chronological record order")
        if not demonstrated:
            reasons.append("GMBT diagnostics do not demonstrate a legal decoded-start guidance effect")
        if unit.get("framework") not in COMMON_SEARCH_FAMILY:
            reasons.append("outside the prespecified five-framework common-search inferential family")
        expected_unit = unit.get("expected_unit") or {}
        if unit.get("scientific_comparisons_prohibited") or expected_unit.get("scientific_comparisons_prohibited"):
            reasons.append("software verification evidence; scientific comparisons prohibited")
        subject_id = acc[uid].first_subject
        if isinstance(subject_id, dict):
            subject_id = subject_id.get("identity_sha256")
        subject_id = subject_id or (unit.get("scientific_definition") or {}).get("subject", {}).get("identity_sha256") or spec.get("identity_sha256")
        row = {**row, **metric, "condition_subject_identity": subject_id,
               "charged_executions": charged, "uncertain_physical_executions_upper": unknown,
               "declared_evaluation_cap": (unit.get("scientific_definition") or {}).get("config", {}).get("evaluation_cap", config.get("evaluation_cap")),
               "comparison_eligible": not reasons, "comparison_ineligibility_reasons": reasons,
               "comparison_native_adequacy_eligible": demonstrated,
               "guidance_checks": len(guidance[uid]),
               "pairing_basis": False, "native_decision_categories": dict(native_counts[uid]),
               **_cost_for_unit(unit, costs, acc[uid].first, unknown)}
        if duplicate_identity:
            row.update(ttf_measured_invocation_seconds=None,
                       ttf_measured_invocation_seconds_reason="duplicate episode identities: first common failure not evaluable",
                       ttf_measured_invocation_censoring_seconds=None)
        method = state.get("method", state.get("adapter", {})) or {}
        generated = method.get("generated_draws", state.get("generation_attempts"))
        invalid = method.get("invalid_draws")
        row.update(generation_attempts=generated, invalid_generation_attempts=invalid,
                   invalid_generation_rate=ratio(invalid, generated))
        if unknown != 0 or not metric["record_order_valid"] or metric["duplicate_episode_ids"]:
            row.update(ttf_status="uncertain_first_event_order" if metric["eligible_complete_primary_episodes"] else "not_evaluable",
                       ttf_censored=None, ttf_reason="unknown charged work or unverifiable record order; not an exact first failure")
        row["ttf_censoring_at_charged_execution"] = charged if row["ttf_status"] == "right_censored" else None
        run_rows.append(row)
        if not verified or not metric["eligible_complete_primary_episodes"]:
            gaps.append({**ident(unit), "metric": "common_task_endpoint", "availability": "unavailable",
                         "reason": row["status_reason"] or row["task_failure_rate_reason"] or "integrity not verified"})
        if metric["missing_common_endpoint_flags"]:
            gaps.append({**ident(unit), "metric": "endpoint_eligibility", "availability": "incomplete_metadata",
                         "reason": "some source episodes lack an explicit common_endpoint_eligible flag; they were not inferred eligible",
                         "affected_records": metric["missing_common_endpoint_flags"]})
        if not demonstrated:
            gaps.append({**ident(unit), "metric": "paper_faithful_GMBT_contrast", "availability": "inconclusive",
                         "reason": "discrete guidance effect not demonstrated; descriptive episodes retained, inferential rank excluded"})
        for budget in sorted(set((state.get("counts") or {})) | set((state.get("known_counts") or {})) | set((state.get("uncertain_counts") or {}))):
            budget_rows.append({**ident(unit), "native_budget": budget, "charged": (state.get("counts") or {}).get(budget),
                "known": (state.get("known_counts") or {}).get(budget), "uncertain_upper": (state.get("uncertain_counts") or {}).get(budget),
                "denominator_scope": "native budget; do not combine with primary-policy episode denominator"})
        for n, accumulator in prefixes[uid].items():
            reached = isinstance(charged, int) and charged >= n
            prefix_rows.append({**ident(unit), "prefix": n,
                "prefix_status": "invalid_duplicate_episode_ids" if duplicate_identity else "not_reached" if not reached else "observed" if unknown == 0 and verified else "uncertain_or_unverified",
                "configured_total_cap": row["declared_evaluation_cap"], "prefix_equivalent_to_separate_budget_run": False,
                **(accumulator.metrics() if reached and verified and not duplicate_identity else {})})
        for typ in sorted({"hole_entry", "horizon_exhaustion"} | set(acc[uid].types)):
            type_rows.append({**ident(unit), "failure_type": typ,
                "failed_episodes_of_type": acc[uid].types.get(typ, 0) if metric["eligible_complete_primary_episodes"] and not metric["failed_episodes_without_type_labels"] else None,
                "eligible_episodes": metric["eligible_complete_primary_episodes"], "failed_episodes": metric["task_failed_episodes"],
                "prevalence_among_failures": ratio(acc[uid].types.get(typ, 0), metric["task_failed_episodes"]) if not metric["failed_episodes_without_type_labels"] else None,
                "missing_failure_type_labels": metric["failed_episodes_without_type_labels"],
                "observable_failure_not_underlying_defect": True})
        if verified and unknown == 0 and not duplicate_identity:
            cumulative = np.zeros(5, dtype=float)
            events = sorted(acc[uid].events.items())
            position = 0
            for n in range(10, 501, 10):
                while position < len(events) and events[position][0] <= n:
                    cumulative += events[position][1]
                    position += 1
                if isinstance(charged, int) and charged >= n:
                    discovery.append({**ident(unit), "charged_index": n, "known_episodes": int(cumulative[0]),
                        "eligible_episodes": int(cumulative[1]), "task_failures": int(cumulative[2]),
                        "failure_rate_so_far": ratio(cumulative[2], cumulative[1]),
                        "recorded_live_seconds": float(cumulative[3]) if cumulative[4] == 0 else None,
                        "scope": "observed prefix of this method; not a matched sequence across frameworks"})
    condition_summary, framework_coverage, cost_summary, km_rows = [], [], [], []
    for framework, condition in itertools.product(FRAMEWORKS, conditions):
        group = [r for r in run_rows if r["framework"] == framework and r["condition"] == condition]
        available = [r for r in group if finite_number(r.get("task_failure_rate"))]
        seed = int(digest([VERSION, framework, condition, "run_mean_FR"])[:8], 16)
        stats = _mean_ci([r["task_failure_rate"] for r in available], seed, bootstrap_draws)
        condition_summary.append({"framework": framework, "condition": condition, "expected_units": len(group),
            "runs_with_common_endpoint": len(available), "eligible_confirmatory_runs": sum(r["comparison_eligible"] for r in group),
            "task_failure_rate_mean": stats.pop("mean"), **{"run_FR_" + k: v for k, v in stats.items()},
            "independent_unit": "tester repetition conditional on one fixed subject and fault panel",
            "bootstrap_draws": bootstrap_draws if len(available) > 1 else None, "analysis_rng_seed": seed,
            "availability": "descriptive_available" if available else "no_common_endpoint_evidence",
            "ten_runs_with_observed_endpoint": len(available) == 10,
            "complete_ten_run_endpoint_set": len(available) == 10 and all(r["complete"] for r in available),
            "summary_scope": "unweighted mean of run proportions; do not treat adaptive episodes as independent trials"})
        counts = Counter(r["status"] for r in group)
        framework_coverage.append({"framework": framework, "condition": condition, "expected_units": len(group),
            "verified_units": sum(r["extraction_status"] in {"verified", "complete", "verified_with_documented_omissions"} for r in group),
            "complete_procedures": sum(r["complete"] for r in group), "terminal_procedures": sum(r["procedure_terminal"] for r in group),
            "status_counts": dict(counts), "common_endpoint_runs": len(available),
            "native_validity_not_implied_by_execution_completion": True})
        for clock in ("charged_executions", "measured_invocation_seconds"):
            observations = []
            for r in group:
                if r["ttf_status"] not in {"observed", "right_censored"}:
                    continue
                event = r["ttf_status"] == "observed"
                t = r["ttf_charged_execution"] if clock == "charged_executions" and event else r["ttf_censoring_at_charged_execution"] if clock == "charged_executions" else r["ttf_measured_invocation_seconds"] if event else r["ttf_measured_invocation_censoring_seconds"]
                if finite_number(t):
                    observations.append((t, event))
            curve = kaplan_meier(observations)
            km_rows.extend({"framework": framework, "condition": condition, "clock": clock, "included_runs": len(observations),
                "excluded_runs": len(group)-len(observations), "interpretation": "descriptive within-method censor-aware time to first observable task failure", **r} for r in curve)
        measured = [r["measured_wall_seconds"] for r in group if finite_number(r["measured_wall_seconds"])]
        cost_summary.append({"framework": framework, "condition": condition, "expected_units": len(group), "runs_with_recorded_cost": len(measured),
            "measured_native_unit_seconds_sum": sum(measured) if measured else None,
            "measured_native_unit_seconds_mean": float(np.mean(measured)) if measured else None,
            "complete_timing_runs": sum(r["timing_complete"] for r in group),
            "isolated_intrinsic_timing_runs": sum(r["intrinsic_timing_comparable"] for r in group),
            "cost_scope": "summed measured unit invocation walls, not campaign makespan; validation/shared preparation separate"})
    validation_records = [_compact(_unwrap(r)) for r in iter_records(source / "normalized" / "validation_records.jsonl.gz")]
    matched = [r for r in validation_records if r.get("record_type") == "matched_clean_validation"]
    validation_summary = []
    for unit in units:
        group = [r for r in matched if r.get("unit_id") == unit["unit_id"]]
        valid = [r for r in group if r.get("counterfactual_valid") is True]
        validation_summary.append({**ident(unit), "matched_records": len(group), "valid_counterfactuals": len(valid),
            "induced_task_failures": sum(r.get("induced_task_failure") is True for r in valid) if valid else None,
            "inherited_task_failures": sum(r.get("inherited_task_failure") is True for r in valid) if valid else None,
            "prevented_task_failures": sum(r.get("prevented_task_failure") is True for r in valid) if valid else None,
            "induced_task_failure_rate": ratio(sum(r.get("induced_task_failure") is True for r in valid), len(valid)),
            "availability": "matched_existing_evidence" if valid else "no_valid_matched_counterfactual_evidence",
            "matching_scope": "same legitimate start and keyed time/state/action noise; not across adaptive framework runs",
            "native_discoveries_added": 0, "native_claim_truth_inferred": False})
    fault_records = [_compact(_unwrap(r)) for r in iter_records(source / "normalized" / "faults.jsonl.gz")]
    fault_audit = []
    fault_panels = {}
    for row in fault_records:
        if isinstance(row.get("exposure"), dict):
            row = {**row, **row["exposure"], "frozen_exposure_record": True}
        if "activation_count" in row or "changed_components" in row or "fault_activated" in row:
            active = row.get("activation_count")
            effect = row.get("local_numerical_effect_count")
            fault_audit.append({**row, "activation_evidence_available": finite_number(active) or isinstance(row.get("fault_activated"), bool),
                "component_effect_evidence_available": finite_number(effect),
                "absence_of_alarm_is_false_negative": None,
                "interpretation_limit": "activation/component or Q change alone is not independent native-claim truth or external behavioral consequence"})
            exposure = row.get("exposure")
            if isinstance(exposure, dict):
                panel_key = digest({"condition": row.get("condition"), "exposure": exposure})
                panel = fault_panels.setdefault(panel_key, {"condition": row.get("condition"), **exposure,
                    "exposure_sha256": panel_key, "referencing_units": [],
                    "scope": "one frozen exposure panel; repeated unit references are not independent fault replications"})
                panel["referencing_units"].append(row.get("unit_id"))
    populations = [_compact(_unwrap(r)) for r in iter_records(source / "normalized" / "populations.jsonl.gz")]
    population_summary, population_details = [], []
    for row in populations:
        result = (row.get("verdict") or {}).get("result", {})
        selection = (row.get("selection") or {}).get("selection", {})
        population_summary.append({"framework": row.get("framework"), "condition": row.get("condition"),
            "evidence_status": row.get("status"), "selection_status": selection.get("status"),
            "population_verdict_count": row.get("population_verdict_count"),
            **{k: v for k, v in result.items() if k != "rows"},
            "scope": "one population verdict from the source-declared independent trained blocks; not ten verdicts",
            "reason": row.get("reason")})
        population_details.extend({"framework": row.get("framework"), "condition": row.get("condition"),
            "population_scope": "one population verdict; do not average native p-values", **item} for item in result.get("rows", []) if isinstance(item, dict))
    training = {}
    for unit in units:
        for dep in unit.get("native_training_dependencies", []):
            training_id = dep.get("training_id")
            if training_id is None:
                continue
            state = dep.get("latest_state") or {}
            entry = dep.get("recorded_entry") or {}
            row = training.setdefault(training_id, {"training_id": training_id, "consumer_units": [],
                "extraction_status": dep.get("extraction_status"), "producer_unit": entry.get("producer_unit"),
                "known_total_training_episodes": state.get("completed", entry.get("completed_episodes")),
                "uncertain_training_episodes_upper": state.get("uncertain_training_episodes_upper"),
                "head": dep.get("head"), "reason": dep.get("reason"),
                "accounting_scope": "shared training artifact counted once; reuse is not fresh training"})
            row["consumer_units"].append(unit["unit_id"])
    gaps.extend([
        {"metric": "APFD_APFDc_distinct_fault_count", "availability": "undefined", "reason": "no validated distinct-fault denominator and detection matrix; the four injections are not automatically four externally observable positives"},
        {"metric": "cross_framework_Friedman_or_paired_run_test", "availability": "not_applicable", "reason": "frozen v2 plan specifies independent framework-specific tester runs; equal repetition IDs do not establish matching"},
        {"metric": "cross_configuration_RQ3", "availability": "deferred", "reason": "this package contributes FrozenLake only; combine seven verified agent-task contributions later"},
        {"metric": "cross_configuration_causal_algorithm_comparison", "availability": "not_supported", "reason": "algorithm and task differences are confounded"},
        {"metric": "reviewer_comments_and_manuscript_alignment", "availability": "not_checked_here", "reason": "analysis code does not infer contents of unprovided manuscript/reviewer files"},
        {"metric": "new_training_or_repair", "availability": "not_requested_not_run", "reason": "existing-evidence analysis only; no GMBT repair, MDPMorph additions, policy training, or model-free baseline"},
    ])
    for name in ("native_records", "costs", "faults", "validation_records", "populations"):
        if not (source / "normalized" / (name + ".jsonl.gz")).is_file():
            gaps.append({"metric": name, "availability": "missing_input", "reason": "normalized evidence stream absent; no values invented"})
    tables = {"framework_run_coverage": coverage, "framework_by_condition_coverage": framework_coverage,
        "run_metrics": run_rows, "framework_by_task": condition_summary,
        "task_by_framework": [{"reporting_id": REPORTING_ID, **r} for r in condition_summary],
        "stability_across_repetitions": condition_summary, "budget_prefixes": prefix_rows,
        "discovery_curves_by_run": discovery, "time_to_first_failure_survival": km_rows,
        "failure_types_by_run": type_rows, "execution_role_outcomes": list(role_groups.values()),
        "native_budget_accounting": budget_rows, "native_alarm_validation": native_confusion(native),
        "native_decisions": [r for r in native if r.get("record_type") == "native_decision"],
        "native_adequacy": [r for r in native if r.get("record_type") != "native_decision"],
        "native_population_evidence": populations, "native_population_status": population_summary,
        "native_population_verdicts": population_details, "native_training_artifacts": list(training.values()),
        "fault_activation_and_component_effects": fault_audit,
        "fault_panel_summary": list(fault_panels.values()),
        "fault_artifact_inventory": fault_records, "matched_validation_summary": validation_summary,
        "matched_validation_cases": matched, "cost_invocations": costs, "cost_components": cost_phases,
        "unclassified_cost_receipts": unclassified_costs, "computational_cost_by_framework": cost_summary,
        "pairwise_statistics": unpaired_statistics(run_rows, bootstrap_draws, conditions),
        "old_new_same_trace_labels": [{**ident(r), "legacy_label_comparable_traces": r["legacy_label_comparable_traces"],
            "legacy_revised_disagreement_count": r["legacy_revised_disagreement_count"],
            "scope": "same recorded traces, not a comparison with the original generator campaign"} for r in run_rows],
        "saved_trace_label_mismatches": label_checks,
        "saved_trace_label_verification": [{"status": k, "episode_records": v,
            "scope": "direct support/goal/hole/horizon arithmetic on saved traces; no policy or environment execution"} for k, v in sorted(label_counts.items())],
        "availability_and_gaps": gaps}
    rq_rows = [
        ("RQ1", "Failure exposure", "run_metrics; framework_by_task; native_alarm_validation", "Common-task outcomes and native claims use different denominators."),
        ("RQ2", "Failure-discovery efficiency", "budget_prefixes; discovery_curves_by_run; time_to_first_failure_survival", "Preserve censoring and unknown work. Wall-time comparison requires measured comparable timing."),
        ("RQ3", "Variation across configurations", "task_by_framework", "FrozenLake contribution only. Combined seven-configuration interpretation is deferred."),
        ("RQ4", "Computational cost", "cost_invocations; cost_components; computational_cost_by_framework", "Exclusive phases partition parent walls; nested episode, unit and command scopes are not additive."),
        ("RQ5", "Stability", "stability_across_repetitions; pairwise_statistics", "Independent tester blocks are replicates, not adaptive episodes or copies of a native population verdict."),
        ("RQ6", "Failure diversity", "failure_types_by_run; execution_role_outcomes", "Hole entry and horizon exhaustion are observable outcomes, not counts of causal defects."),
        ("RQ7", "MBRL-specific faults", "fault_activation_and_component_effects; matched_validation_summary", "Check activation, numerical/component effect and independently matched consequences before interpreting absence of alarms.")]
    tables["rq_evidence_map"] = [dict(zip(("rq", "title", "tables", "boundary"), row)) for row in rq_rows]
    for name, rows in tables.items():
        save_csv(output / "tables" / (name + ".csv"), rows)
    save_json(output / "analysis_tables.json", tables)
    campaign_id = config.get("campaign_id", manifest.get("campaign_id", extraction.get("campaign_id")))
    result = {"schema": VERSION, "reporting_id": REPORTING_ID, "campaign_id": campaign_id,
        "evidence_root": str(source), "output_root": str(output), "source_extraction_manifest": extraction,
        "scientific_definition": definition, "frameworks": list(FRAMEWORKS), "conditions": list(conditions),
        "expected_units": len(expected), "normalized_units": len(units), "episode_records_reduced": episode_count,
        "records_ignored_due_to_missing_or_unverified_unit": ignored_records,
        "tables": {name: len(rows) for name, rows in tables.items()},
        "analytical_code_only": True, "new_experiments_executed": False,
        "original_training_or_runner_modules_imported": False,
        "analysis_runtime_seconds": time.perf_counter()-began,
        "analysis_runtime_not_original_experiment_cost": True,
        "bootstrap_draws": bootstrap_draws, "bootstrap_plan_deviation": bootstrap_draws != 10000,
        "python": platform.python_version(), "numpy": np.__version__,
        "statistical_plan": "unpaired_tester_runs_and_native_paired_populations_v2",
        "status": "derived_from_available_verified_evidence; consult coverage and gaps before publication"}
    save_json(output / "analysis_manifest.json", result)
    return result
