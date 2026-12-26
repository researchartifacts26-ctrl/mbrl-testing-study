"""Reconcile explicit saved counterfactual pairs, not repetition-number matches.

This does not rerun policies or claim to reauthenticate raw trajectory bytes.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
import zipfile

from Connect4_S85_Audit import (BASE, FRAMEWORKS, FAULTS, canonical, digest,
                               save_json, write_csv, stream_hash, rows_csv)


def stage(source, evidence):
    target = evidence / "recorded_counterfactuals.jsonl.gz"
    if target.exists():
        raise FileExistsError(target)
    contract = json.loads((evidence / "source_export_contract.json").read_text())
    expected = {r["path"]: r["sha256"] for r in contract["files"]}
    with gzip.open(target, "wt", compresslevel=6) as out:
        with zipfile.ZipFile(source / "MuZero_Connect4_Diagnostics_all_repetitions.zip") as z:
            n = "matched_counterfactuals_all_repetitions.csv"
            assert stream_hash(z, n) == expected[n]
            for r in rows_csv(z, n):
                if r["framework"] not in BASE:
                    continue
                # The source CSV stores nested original verdict dictionaries as JSON strings.
                out.write(canonical({"source_member": n, "source_format": "csv_row", "record": r}) + "\n")
        with zipfile.ZipFile(source / "Connect4_RQ_Reporting_Package.zip") as pkg:
            data = pkg.read("inputs/amendments/connect4_starla_selector_v2_report.zip")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in sorted(z.namelist()):
                if n.startswith("starla_diagnostics/") and n.endswith(".json"):
                    for r in json.loads(z.read(n))["counterfactuals"]:
                        out.write(canonical({"source_member": n, "source_format": "json_record",
                                             "job_id": Path(n).stem, "record": r}) + "\n")
    save_json(evidence / "matched_source_checks.json", {
        "base_member": "matched_counterfactuals_all_repetitions.csv",
        "base_member_sha256": expected["matched_counterfactuals_all_repetitions.csv"],
        "starla_nested_archive_sha256": hashlib.sha256(data).hexdigest(),
        "policy_executions": 0, "raw_trajectories_replayed": 0,
    })


def parse_bool(v):
    if v is True or v == "True": return True
    if v is False or v == "False": return False
    raise ValueError("Not a Boolean observation")


TRANSITIONS = ("nonfailure_to_failure", "failure_to_nonfailure", "failure_to_failure", "nonfailure_to_nonfailure")


def analyze(evidence, output):
    jobs = {j["job_id"]: j for j in json.loads((evidence / "expected_jobs.json").read_text())}
    primary, clean_sets = {}, defaultdict(set)
    with gzip.open(evidence / "selected_inputs.jsonl.gz", "rt") as src:
        for line in src:
            r = json.loads(line)
            if r["condition"] == "clean": clean_sets[r["framework"], r["tester_rep"]].add(r["case_id"])
            if r["condition"] in FAULTS:
                assert r["event_id"] not in primary
                primary[r["event_id"]] = r
    oracle_sha = hashlib.sha256((evidence / "producer_source/muzero_study/validation.py").read_bytes()).hexdigest()
    pairs, seen = [], set()
    with gzip.open(evidence / "recorded_counterfactuals.jsonl.gz", "rt") as src:
        for line in src:
            item = json.loads(line); r = item["record"]
            ev = r["fault_event_id"]
            assert ev not in seen and ev in primary
            seen.add(ev); p = primary[ev]; job = jobs[p["job_id"]]; d = job["definition"]
            assert r["case_id"] == p["case_id"] and r["framework"] == p["framework"]
            assert int(float(r["tester_rep"])) == p["tester_rep"]
            assert r["condition"] == p["condition"] == d["condition"]
            assert r["config_id"] == d["config"] and r["framework_source_id"] == d["source"]
            assert r["subject_id"] == d["subject"]["subject_id"]
            assert r["controller_id"] == d["subject"]["controller_id"]
            linked_job = r["job_id"] if item["source_format"] == "csv_row" else item["job_id"]
            assert linked_job == p["job_id"]
            c, f = r["clean_verified"], r["fault_verified"]
            if isinstance(c, str): c = json.loads(c)
            if isinstance(f, str): f = json.loads(f)
            for v in (c, f):
                assert v["trace_valid"] and v["complete_game"] and not v["errors"]
                assert v["verified_failure"] == (v["task_loss"] or v["illegal_action"])
            assert f["verified_failure"] == p["failure"]
            assert f["task_loss"] == p["task_loss"] and f["illegal_action"] == p["illegal_action"]
            actual_seed = p["seed"]
            seed = actual_seed if actual_seed is not None else job["seed"]
            definition = dict(kind="matched_clean_counterpart", subject_id=r["subject_id"],
                              controller_id=r["controller_id"], case_id=r["case_id"], seed=seed,
                              opponent="tactical", endpoint="full_game", oracle="connect4_independent_trace_v3",
                              oracle_source_sha256=oracle_sha, source_id=r["framework_source_id"])
            assert digest(definition) == r["clean_asset_id"]
            cf, ff = c["verified_failure"], f["verified_failure"]
            assert parse_bool(r["induced_failure"]) == (ff and not cf)
            assert parse_bool(r["inherited_failure"]) == (ff and cf)
            assert r["unit"] == "paired_execution" and not parse_bool(r["counted_in_common_500"])
            membership = "shared" if p["case_id"] in clean_sets[p["framework"], p["tester_rep"]] else "compared_only"
            transition = ("failure" if cf else "nonfailure") + "_to_" + ("failure" if ff else "nonfailure")
            pairs.append(dict(framework=p["framework"], condition=p["condition"], tester_rep=p["tester_rep"],
                              job_id=p["job_id"], charged_index=p["charged_index"], fault_event_id=ev,
                              counterfactual_event_id=r["event_id"], clean_asset_id=r["clean_asset_id"],
                              case_id=p["case_id"], input_membership=membership,
                              clean_failure=cf, fault_failure=ff, transition=transition,
                              seed=seed, seed_evidence="primary_saved_record" if actual_seed is not None else "expected_job_contract",
                              component_reads=int(r["component_reads"]), internal_changes=int(r["internal_changes"]),
                              tested_action_sequence_changed=parse_bool(r["tested_action_sequence_changed"]),
                              source_member=item["source_member"],
                              evidence_scope="explicit_saved_pair_and_verdict_reconciliation_not_raw_trajectory_replay"))
    assert seen == set(primary) and len(pairs) == 89970
    by_run, by_membership = defaultdict(list), defaultdict(list)
    for p in pairs:
        key = (p["framework"], p["condition"], p["tester_rep"])
        by_run[key].append(p)
        by_membership[key + (p["input_membership"],)].append(p)

    def counts(rows):
        ct = Counter(r["transition"] for r in rows); n = len(rows)
        nf = ct["nonfailure_to_failure"]; resolved = ct["failure_to_nonfailure"]
        return dict(pairs=n, distinct_inputs=len({r["case_id"] for r in rows}),
                    new_failures=nf, resolved_failures=resolved,
                    retained_failures=ct["failure_to_failure"], retained_nonfailures=ct["nonfailure_to_nonfailure"],
                    new_failure_pct=100 * nf / n if n else None,
                    resolved_failure_pct=100 * resolved / n if n else None,
                    paired_failure_rate_difference_pp=100 * (nf - resolved) / n if n else None,
                    component_read_pairs=sum(r["component_reads"] > 0 for r in rows),
                    internal_change_pairs=sum(r["internal_changes"] > 0 for r in rows),
                    action_sequence_changed_pairs=sum(r["tested_action_sequence_changed"] for r in rows))
    run_rows, membership_rows = [], []
    for fw in FRAMEWORKS:
        for condition in FAULTS:
            for rep in range(1, 11):
                key = (fw, condition, rep)
                rows = by_run[key]
                assert len(rows) == (499 if fw == "MDPFuzz" else 500)
                run_rows.append(dict(framework=fw, condition=condition, tester_rep=rep, **counts(rows)))
                for mem in ("shared", "compared_only"):
                    rr = by_membership[key + (mem,)]
                    membership_rows.append(dict(framework=fw, condition=condition, tester_rep=rep,
                                                input_membership=mem, denominator_status="observed" if rr else "empty_group_not_zero_rate",
                                                **counts(rr)))
    def summaries(rows, grouping):
        groups = defaultdict(list)
        for r in rows: groups[tuple(r[k] for k in grouping)].append(r)
        out = []
        metrics = ("pairs", "distinct_inputs", "new_failures", "resolved_failures", "new_failure_pct", "resolved_failure_pct", "paired_failure_rate_difference_pp")
        for key, rr in groups.items():
            r = dict(zip(grouping, key)); r["repetitions"] = len(rr)
            r["nonempty_repetitions"] = sum(v["pairs"] > 0 for v in rr)
            for metric in metrics:
                vs = [v[metric] for v in rr if v[metric] is not None]
                r[metric + "_mean"] = statistics.mean(vs) if vs else None
                r[metric + "_min"] = min(vs) if vs else None
                r[metric + "_max"] = max(vs) if vs else None
            for metric in ("pairs", "new_failures", "resolved_failures", "retained_failures", "retained_nonfailures"):
                r[metric + "_total"] = sum(v[metric] for v in rr)
            out.append(r)
        return out
    write_csv(output / "matched_outcomes_per_repetition.csv", run_rows)
    write_csv(output / "matched_outcomes_by_input_membership.csv", membership_rows)
    write_csv(output / "matched_summary_mean_range.csv", summaries(run_rows, ("framework", "condition")))
    write_csv(output / "matched_membership_summary_mean_range.csv", summaries(membership_rows, ("framework", "condition", "input_membership")))
    with gzip.open(output / "matched_event_links.csv.gz", "wt", newline="", compresslevel=6) as out:
        w = csv.DictWriter(out, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    checks = dict(counts(pairs), linked_primary_events=len(seen), raw_trajectory_pairs_replayed=0, policy_executions=0,
                  raw_clean_trajectory_payloads_available=False,
                  starla_seed_scope="Expected job seed + matching asset definition; raw seed not retained in supplied STARLA input index",
                  interpretation="Replayed fault-selected inputs, not primary clean selector executions. Membership is descriptive, not selection benefit.")
    save_json(output / "matched_audit_checks.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-from", type=Path)
    ap.add_argument("--evidence", type=Path, default=Path("evidence"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.stage_from: stage(args.stage_from, args.evidence)
    analyze(args.evidence, args.output)
