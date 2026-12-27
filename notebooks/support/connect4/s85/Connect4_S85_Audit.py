"""Connect4 S8.5: saved-record-only input-identity and selection audit.

No policy, experiment, training, or campaign module is imported or executed.
stage() reads immutable saved exports; analyze() can be reproduced from the
compact evidence directory distributed with this audit.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

FRAMEWORKS = ("QD-Testing", "STARLA", "Indago", "MDPFuzz", "GMBT", "CureFuzz")
BASE = set(FRAMEWORKS) - {"STARLA"}
CONDITIONS = ("clean", "sham", "dynamics_action_shift", "reward_sign", "backup_player_sign")
FAULTS = CONDITIONS[2:]
EXPECTED_ROWS = {f: (499 if f == "MDPFuzz" else 500) for f in FRAMEWORKS}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def as_bool(x):
    if x is True or x == "True":
        return True
    if x is False or x == "False":
        return False
    raise ValueError(f"Not an observed Boolean: {x!r}")


@lru_cache(maxsize=100000)
def reconstruct(prefix):
    """Pure game-state decoding of SAVED setup actions, not a policy replay.

    Top-origin row-major board is the producer's case-identity coordinate
    system. It is not the bottom-origin neural observation tensor convention.
    History is excluded from input identity once it reaches the same state.
    """
    board = [0] * 42
    player = 1
    for col in prefix:
        if type(col) is not int or not 0 <= col < 7:
            raise ValueError("Invalid saved setup column")
        row = next((r for r in range(5, -1, -1) if board[r * 7 + col] == 0), None)
        if row is None:
            raise ValueError("Saved setup attempts a full column")
        board[row * 7 + col] = player
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            length = 1
            for direction in (-1, 1):
                rr, cc = row + direction * dr, col + direction * dc
                while 0 <= rr < 6 and 0 <= cc < 7 and board[rr * 7 + cc] == player:
                    length += 1
                    rr += direction * dr
                    cc += direction * dc
            if length >= 4:
                raise ValueError("Terminal saved setup prefix is not an eligible input")
        player *= -1
    if len(prefix) >= 42:
        raise ValueError("Full board is not an eligible nonterminal start")
    payload = {"board": board, "to_play": player}
    return "case_" + digest(payload), tuple(board), player


def stream_hash(z, member):
    h = hashlib.sha256()
    with z.open(member) as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def rows_csv(z, member):
    with z.open(member) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""))


def stage(source, evidence):
    """Extract required SAVED fields without modifying any source artifact."""
    evidence.mkdir(parents=True, exist_ok=False)
    recs = []
    excluded = Counter()
    source_checks = []
    with zipfile.ZipFile(source / "core_0000.zip") as c0:
        manifest = json.loads(c0.read("extracted/raw_metadata/results/manifest.json"))
        base_jobs = json.loads(c0.read("extracted/raw_metadata/results/expected_jobs.json"))
        eligibility = json.loads(c0.read("extracted/raw_metadata/results/eligibility.json"))
    save_json(evidence / "original_eligibility.json", eligibility)
    with zipfile.ZipFile(source / "core_0001.zip") as c1:
        prefix = "source_snapshot/MuZero_Connect4_Complete_Package/"
        for name, expected in manifest["source"]["files"].items():
            data = c1.read(prefix + name)
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise ValueError("Source-byte mismatch: " + name)
            out = evidence / "producer_source" / name
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            source_checks.append({"path": name, "sha256": actual, "bytes": len(data)})
    with zipfile.ZipFile(source / "Connect4_RQ_Reporting_Package.zip") as pkg:
        contract = json.loads(pkg.read("inputs/base_publication/protocol/export_contract.json"))
        expected_hashes = {i["path"]: i["sha256"] for i in contract["files"]}
        starla_bytes = pkg.read("inputs/amendments/connect4_starla_selector_v2_report.zip")
        obs_bytes = pkg.read("inputs/amendments/starla_v2_missing_observations.zip")
    with zipfile.ZipFile(source / "MuZero_Connect4_Diagnostics_all_repetitions.zip") as z:
        ep = "episode_index_all_repetitions.csv"
        actual = stream_hash(z, ep)
        if actual != expected_hashes[ep]:
            raise ValueError("Saved episode export hash mismatch")
        source_checks.append({"path": ep, "sha256": actual, "bytes": z.getinfo(ep).file_size})
        for row in rows_csv(z, ep):
            f = row["framework"]
            if f not in BASE:
                excluded[(f, "outside_five_base_common_methods_or_superseded_STARLA")] += 1
                continue
            if row["common_endpoint_eligible"] != "True":
                excluded[(f, "not_common_endpoint_eligible")] += 1
                continue
            val = json.loads(row["independent_validation"])
            if not (val["trace_valid"] and val["complete_game"]):
                raise ValueError("Invalid trace in eligible base cohort")
            if row["policy_origin"] != "primary_subject" or row["record_type"] != "execution":
                raise ValueError("Wrong execution population")
            history = json.loads(row["setup_prefix"])
            cid, board, side = reconstruct(tuple(history))
            if cid != row["case_id"]:
                raise ValueError("Input hash does not match saved setup")
            failure = as_bool(val["task_loss"]) or as_bool(val["illegal_action"])
            if failure != val["verified_failure"]:
                raise ValueError("Common-failure inconsistency")
            recs.append({
                "framework": f, "condition": row["condition"],
                "tester_rep": int(float(row["tester_rep"])), "job_id": row["job_id"],
                "charged_index": int(row["charged_index"]), "event_id": row["event_id"],
                "event_index": int(row["event_index"]), "case_id": cid,
                "setup_prefix": history, "board": list(board), "to_play": side,
                "execution_identity": row["execution_identity"], "seed": int(row["seed"]),
                "subject_id": row["subject_id"], "controller_id": row["controller_id"],
                "config_id": row["config_id"], "framework_config_id": row["framework_config_id"],
                "framework_source_id": row["framework_source_id"], "study_id": row["study_id"],
                "effective_condition": row["effective_condition"], "endpoint": row["endpoint"],
                "split_partition": row["split_partition"], "dataset_split_id": row["dataset_split_id"],
                "common_endpoint_eligible": True, "primary_subject": True,
                "task_loss": as_bool(val["task_loss"]), "illegal_action": as_bool(val["illegal_action"]),
                "failure": failure, "trace_valid": True, "complete_game": True,
                "identity_evidence": "saved_setup_reconstructed_and_case_hash_verified",
                "source_member": ep,
            })
        analysis_manifest = json.loads(z.read("analysis_manifest_all_repetitions.json"))
        assert analysis_manifest["source_campaign_id"] == manifest["campaign_id"]
    with zipfile.ZipFile(io.BytesIO(starla_bytes)) as sz:
        starla_jobs = json.loads(sz.read("STARLA_EXPECTED_JOBS.json"))
        starla_manifest = json.loads(sz.read("STARLA_MANIFEST.json"))
        starla_summaries = {Path(n).stem: json.loads(sz.read(n)) for n in sz.namelist()
                            if n.startswith("starla_job_summaries/") and n.endswith(".json")}
        counterfactuals = []
        for n in sz.namelist():
            if n.startswith("starla_diagnostics/") and n.endswith(".json"):
                d = json.loads(sz.read(n))
                counterfactuals.extend(dict(x, job_id=Path(n).stem) for x in d["counterfactuals"])
    with zipfile.ZipFile(io.BytesIO(obs_bytes)) as oz:
        obs = json.loads(oz.read("starla_v2_missing_observations.json"))
    jobs = {j["job_id"]: j for j in base_jobs if j["framework"] in BASE}
    jobs.update({j["job_id"]: j for j in starla_jobs})
    assert len(jobs) == 300
    for j in jobs.values():
        assert j["job_id"] == digest(j["definition"])
        assert j["definition"]["subject"] == manifest["subject"]
    for row in obs["primary_clean_sham_rows"]:
        job = jobs[row["job_id"]]
        assert job["framework"] == "STARLA" and job["condition"] == row["condition"]
        assert job["tester_rep"] == row["tester_rep"]
        recs.append({
            "framework": "STARLA", "condition": row["condition"], "tester_rep": row["tester_rep"],
            "job_id": row["job_id"], "charged_index": row["charged_index"],
            "event_id": row["event_id"], "case_id": row["case_id"],
            "execution_identity": row["execution_identity"], "seed": None,
            "setup_prefix": None, "board": None, "to_play": None,
            "task_loss": row["task_loss"], "illegal_action": row["illegal_action"],
            "failure": row["verified_failure"],
            "identity_evidence": "producer_case_identifier_only_payload_not_exported",
            "source_member": "starla_v2_missing_observations.json/primary_clean_sham_rows",
        })
    cf_by_event = {r["fault_event_id"]: r for r in counterfactuals}
    assert len(cf_by_event) == 15000
    with zipfile.ZipFile(source / "Connect-4-20261220T114040Z-1-001.zip") as dz:
        blob = gzip.decompress(dz.read("Connect-4/test_inputs.csv.gz"))
        for row in csv.DictReader(io.StringIO(blob.decode())):
            assert row["framework"] == "STARLA" and row["condition"] in FAULTS
            cf = cf_by_event[row["episode_id"]]
            job = jobs[row["run_id"]]
            rep = int(float(row["tester_rep"]))
            assert cf["case_id"] == row["input_id"]
            assert cf["job_id"] == row["run_id"] and cf["tester_rep"] == rep
            assert cf["condition"] == row["condition"] == job["condition"]
            v = cf["fault_verified"]
            assert v["trace_valid"] and v["complete_game"]
            failure = v["task_loss"] or v["illegal_action"]
            assert failure == as_bool(row["failure"])
            recs.append({
                "framework": "STARLA", "condition": row["condition"], "tester_rep": rep,
                "job_id": row["run_id"], "charged_index": int(row["index"]),
                "event_id": row["episode_id"], "case_id": row["input_id"],
                "execution_identity": None, "seed": None,
                "setup_prefix": None, "board": None, "to_play": None,
                "task_loss": v["task_loss"], "illegal_action": v["illegal_action"],
                "failure": failure,
                "identity_evidence": "producer_case_identifier_only_payload_not_exported",
                "source_member": "Connect-4/test_inputs.csv.gz (joined by fault_event_id to saved verdict)",
            })
    for r in recs:
        j = jobs[r["job_id"]]
        assert all(r[k] == j[k] for k in ("framework", "condition", "tester_rep"))
        if r["seed"] is not None:
            assert r["seed"] == j["seed"]
            assert r["config_id"] == j["definition"]["config"]
            assert r["framework_source_id"] == j["definition"]["source"]
            assert r["subject_id"] == j["definition"]["subject"]["subject_id"]
            assert r["controller_id"] == j["definition"]["subject"]["controller_id"]
    recs.sort(key=lambda r: (FRAMEWORKS.index(r["framework"]), CONDITIONS.index(r["condition"]),
                             r["tester_rep"], r["charged_index"]))
    with gzip.open(evidence / "selected_inputs.jsonl.gz", "wt", encoding="utf-8") as out:
        for r in recs:
            out.write(canonical(r) + "\n")
    save_json(evidence / "expected_jobs.json", list(jobs.values()))
    save_json(evidence / "base_campaign_manifest.json", manifest)
    save_json(evidence / "starla_campaign_manifest.json", starla_manifest)
    save_json(evidence / "starla_job_summaries.json", starla_summaries)
    save_json(evidence / "source_byte_checks.json", source_checks)
    save_json(evidence / "source_export_contract.json", contract)
    save_json(evidence / "analysis_manifest.json", analysis_manifest)
    write_csv(evidence / "excluded_source_rows.csv", [dict(framework=f, reason=q, rows=n)
                                                        for (f, q), n in sorted(excluded.items())])
    print("Saved-record extraction complete:", len(recs), "selection occurrences")


def analyze(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    jobs = {j["job_id"]: j for j in json.loads((evidence / "expected_jobs.json").read_text())}
    runs = defaultdict(list)
    cases = {}
    histories = defaultdict(set)
    event_ids = set()
    with gzip.open(evidence / "selected_inputs.jsonl.gz", "rt", encoding="utf-8") as src:
        for line in src:
            r = json.loads(line)
            assert r["event_id"] not in event_ids
            event_ids.add(r["event_id"])
            j = jobs[r["job_id"]]
            assert digest(j["definition"]) == j["job_id"]
            assert all(j[k] == r[k] for k in ("framework", "condition", "tester_rep"))
            if r["setup_prefix"] is not None:
                cid, board, player = reconstruct(tuple(r["setup_prefix"]))
                assert (cid, list(board), player) == (r["case_id"], r["board"], r["to_play"])
                assert r["seed"] == j["seed"]
                cases[cid] = {"case_id": cid, "board": list(board), "to_play": player}
                histories[cid].add(tuple(r["setup_prefix"]))
            runs[(r["framework"], r["condition"], r["tester_rep"])].append(r)
    assert len(runs) == 300
    job_stats = []
    for (f, c, rep), rows in runs.items():
        rows.sort(key=lambda r: r["charged_index"])
        assert len(rows) == EXPECTED_ROWS[f]
        assert len({r["charged_index"] for r in rows}) == len(rows)
        assert len({r["job_id"] for r in rows}) == 1
        counts = Counter(r["case_id"] for r in rows)
        job_stats.append({"framework": f, "condition": c, "tester_rep": rep,
                          "job_id": rows[0]["job_id"], "executions": len(rows),
                          "distinct_inputs": len(counts), "duplicate_occurrences": len(rows) - len(counts),
                          "max_multiplicity": max(counts.values()),
                          "failures": sum(r["failure"] for r in rows),
                          "failure_rate_pct": 100 * sum(r["failure"] for r in rows) / len(rows),
                          "input_payload_verified": f != "STARLA",
                          "order_evidence": "export_index_raw_charged_order_pending" if f == "STARLA" and c in FAULTS else "saved_charged_index",
                          "job_seed": jobs[rows[0]["job_id"]]["seed"]})
    per_rep = []
    memberships = []
    for f in FRAMEWORKS:
        for c in CONDITIONS[1:]:
            for rep in range(1, 11):
                clean, other = runs[f, "clean", rep], runs[f, c, rep]
                cj, oj = jobs[clean[0]["job_id"]], jobs[other[0]["job_id"]]
                # Verify protocol identity BEYOND a matching repetition label.
                cd = {k: v for k, v in cj["definition"].items() if k != "condition"}
                od = {k: v for k, v in oj["definition"].items() if k != "condition"}
                assert cd == od and cj["seed"] != oj["seed"]
                a, b = [r["case_id"] for r in clean], [r["case_id"] for r in other]
                sa, sb, ca, cb = set(a), set(b), Counter(a), Counter(b)
                intersection, union = sa & sb, sa | sb
                row = {
                    "framework": f, "compared_condition": c, "tester_rep": rep,
                    "clean_job_id": cj["job_id"], "compared_job_id": oj["job_id"],
                    "clean_selector_seed": cj["seed"], "compared_selector_seed": oj["seed"],
                    "design_contract_equal_except_condition": True,
                    "matched_selection_randomness": False,
                    "clean_executions": len(a), "compared_executions": len(b),
                    "clean_distinct": len(sa), "compared_distinct": len(sb),
                    "shared": len(intersection), "clean_only": len(sa - sb), "compared_only": len(sb - sa),
                    "union": len(union), "jaccard_pct": 100 * len(intersection) / len(union),
                    "identical_sets": sa == sb, "identical_sequences": a == b, "identical_frequencies": ca == cb,
                    "exact_zero": not intersection, "exact_hundred": sa == sb,
                    "positional_input_matches": None if f == "STARLA" and c in FAULTS else sum(x == y for x, y in zip(a, b)),
                    "sequence_order_evidence": "unequal_sets_prove_unequal_sequences_but_raw_fault_order_pending" if f == "STARLA" and c in FAULTS else "saved_charged_order",
                    "clean_failure_rate_pct": 100 * sum(r["failure"] for r in clean) / len(a),
                    "compared_failure_rate_pct": 100 * sum(r["failure"] for r in other) / len(b),
                    "input_payload_status": "verified_from_saved_prefix" if f != "STARLA" else "stored_ID_only_payload_pending",
                }
                row["primary_failure_rate_difference_pp"] = row["compared_failure_rate_pct"] - row["clean_failure_rate_pct"]
                assert row["clean_distinct"] == row["shared"] + row["clean_only"]
                assert row["compared_distinct"] == row["shared"] + row["compared_only"]
                assert row["union"] == row["shared"] + row["clean_only"] + row["compared_only"]
                per_rep.append(row)
                for case in sorted(union):
                    memberships.append({"framework": f, "compared_condition": c, "tester_rep": rep,
                                        "case_id": case, "clean_frequency": ca[case], "compared_frequency": cb[case],
                                        "membership": "shared" if case in intersection else "clean_only" if case in sa else "compared_only"})
    grouped = defaultdict(list)
    for r in per_rep:
        grouped[r["framework"], r["compared_condition"]].append(r)
    summary = []
    metrics = ("clean_distinct", "compared_distinct", "shared", "clean_only", "compared_only", "union", "jaccard_pct",
               "clean_failure_rate_pct", "compared_failure_rate_pct", "primary_failure_rate_difference_pp")
    for (f, c), rows in grouped.items():
        s = {"framework": f, "compared_condition": c, "repetitions": len(rows),
             "input_payload_status": rows[0]["input_payload_status"]}
        for metric in metrics:
            vs = [r[metric] for r in rows]
            s.update({metric + "_mean": statistics.mean(vs), metric + "_min": min(vs), metric + "_max": max(vs)})
        for flag in ("exact_zero", "exact_hundred", "identical_sets", "identical_sequences", "identical_frequencies"):
            s[flag + "_repetitions"] = sum(r[flag] for r in rows)
        summary.append(s)
    write_csv(output / "per_repetition.csv", per_rep)
    write_csv(output / "summary_mean_range.csv", summary)
    write_csv(output / "job_input_and_outcome_counts.csv", job_stats)
    write_csv(output / "exact_extremes.csv", [r for r in per_rep if r["exact_zero"] or r["exact_hundred"]])
    with gzip.open(output / "input_membership_and_frequencies.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(memberships[0])); w.writeheader(); w.writerows(memberships)
    with gzip.open(output / "decoded_base_inputs.jsonl.gz", "wt", encoding="utf-8") as f:
        for cid in sorted(cases):
            f.write(canonical(dict(cases[cid], saved_setup_histories=[list(x) for x in sorted(histories[cid])])) + "\n")
    checks = {"experiments_executed": 0, "policy_executions": 0, "rows": len(event_ids), "jobs": len(runs),
              "comparisons": len(per_rep), "base_payload_occurrences_verified": sum(len(v) for k, v in runs.items() if k[0] != "STARLA"),
              "starla_ID_only_occurrences": sum(len(v) for k, v in runs.items() if k[0] == "STARLA"),
              "distinct_verified_base_inputs": len(cases), "distinct_saved_setup_histories": sum(len(x) for x in histories.values()),
              "base_inputs_with_multiple_histories": sum(len(x) > 1 for x in histories.values()),
              "exact_zero_comparisons": sum(r["exact_zero"] for r in per_rep),
              "exact_hundred_comparisons": sum(r["exact_hundred"] for r in per_rep),
              "identical_sequences": sum(r["identical_sequences"] for r in per_rep),
              "identical_frequencies": sum(r["identical_frequencies"] for r in per_rep),
              "paired_causal_selection_claim": False,
              "interpretation": "Same-design descriptive comparisons; condition-specific selection/execution random streams differ. STARLA payload validation pending."}
    save_json(output / "audit_checks.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-from", type=Path)
    ap.add_argument("--evidence", type=Path, default=Path("evidence"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.stage_from:
        stage(args.stage_from, args.evidence)
    analyze(args.evidence, args.output)
