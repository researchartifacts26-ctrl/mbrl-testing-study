"""Recover the saved independent validation panel; no controller execution.

This is a catalogue/measurement-design audit, not APFD reconstructed from failures.
The A/B catalogue copies are identical and count once, not twice.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

CATALOGUE_SHA = "72c24f7ca1751c95f7bdf500698f55b44da284bdf2742d84a3fecf8cb032c91e"
MANIFEST_SHA = "95595a5c5f4031685557c9f92890594273ea86c2c3856c898a48b365510621d4"
SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
SCIENTIFIC_ID = "ed0625b39bc06c051cd9356ecdcf23105eaa34aeaa38657b8719c5cdb8d2c82b"
CONDITIONS = ("clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def validate_catalogue(catalogue, manifest):
    if manifest.get("scientific_config_id") != SCIENTIFIC_ID or manifest.get("source_id") != SOURCE_ID:
        raise ValueError("Catalogue source/scientific identity mismatch")
    if manifest.get("sha256") != CATALOGUE_SHA or set(catalogue) != set(CONDITIONS):
        raise ValueError("Unexpected catalogue binding/conditions")
    baseline = catalogue["clean"]["cases"]
    ids = [r["input_id"] for r in baseline]
    if len(ids) != 12 or len(set(ids)) != len(ids):
        raise ValueError("Expected twelve distinct fixed validation starts")
    cases, summary = [], []
    for condition in CONDITIONS:
        entry = catalogue[condition]
        if sha(canonical(entry["recipe"])) != entry["fault_instance_id"]:
            raise ValueError("Recipe digest mismatch")
        rows = entry["cases"]
        if [r["input_id"] for r in rows] != ids:
            raise ValueError("Ordered validation starts differ")
        for index, (base, row) in enumerate(zip(baseline, rows)):
            if any(row.get(k) != base.get(k) for k in ("clean_episode_id", "clean_failure", "clean_return")):
                raise ValueError("Saved baseline identity/outcome differs")
            for k in ("clean_failure", "fault_failure", "behaviour_changed", "internal_changed", "draw_consumption_verified_matched"):
                if type(row.get(k)) is not bool:
                    raise ValueError("Invalid panel Boolean: " + k)
            if row["clean_failure"] != (row["clean_return"] <= -300) or row["fault_failure"] != (row["fault_return"] <= -300):
                raise ValueError("Fixed panel oracle disagreement")
            if row.get("same_integer_seeds_alone_used_as_truth") is not False:
                raise ValueError("Unexpected seed-only truth claim")
            if row["draw_consumption_verified_matched"]:
                if row["induced_failure"] is not (row["fault_failure"] and not row["clean_failure"]):
                    raise ValueError("New failure cross-tab disagrees")
                if row["inherited_failure"] is not (row["fault_failure"] and row["clean_failure"]):
                    raise ValueError("Inherited failure cross-tab disagrees")
            elif row["induced_failure"] is not None or row["inherited_failure"] is not None:
                raise ValueError("Unmatched causal label")
            if condition in {"clean", "sham"}:
                if row["behaviour_changed"] or row["internal_changed"] or row["clean_return"] != row["fault_return"]:
                    raise ValueError("Control panel did not reproduce baseline")
            cases.append({"condition": condition, "fixed_case_index": index,
                          "fault_instance_id": entry["fault_instance_id"], **row})
        counts = {
            "condition": condition,
            "fixed_cases": len(rows),
            "recorded_draw_match": sum(r["draw_consumption_verified_matched"] for r in rows),
            "internal_changed": sum(r["internal_changed"] for r in rows),
            "action_sequence_changed": sum(r["behaviour_changed"] for r in rows),
            "fault_failures": sum(r["fault_failure"] for r in rows),
            "clean_failures": sum(r["clean_failure"] for r in rows),
            "new_failures": sum(r["induced_failure"] is True for r in rows),
            "inherited_failures": sum(r["inherited_failure"] is True for r in rows),
            "fault_pass_clean_fail": sum((not r["fault_failure"]) and r["clean_failure"] for r in rows),
            "both_pass": sum((not r["fault_failure"]) and (not r["clean_failure"]) for r in rows),
            "recipe": entry["recipe"],
        }
        if counts["action_sequence_changed"] != entry["behavioural_cases"] or counts["new_failures"] != entry["induced_failures"] or counts["inherited_failures"] != entry["inherited_failures"]:
            raise ValueError("Stored panel aggregate disagrees with individual cases")
        summary.append(counts)
    return {"version": "pets_independent_fixed_panel_closure_v1", "summary_rows": summary,
            "case_rows": cases, "unique_starts": len(ids), "condition_comparisons": len(cases),
            "scope": "Fixed panel selected before framework outcomes; identical A/B copies counted once. No framework-specific detection comparison.",
            "matching_evidence": "Saved catalogue predicates plus source audit. Fixed-panel code checks equal post-episode planner/environment RNG states; this is not the stricter per-framework counterfactual request/layout audit and is not fresh raw-trace verification.",
            "full_trace_assets_reverified": False,
            "APFD": None, "APFD_time": None,
            "apfd_closure": {"status": "CLOSED_NOT_ESTIMABLE_BY_DESIGN",
                "catalogue_available": True, "catalogue_is_common_framework_detection_matrix": False,
                "reason": "The catalogue verifies three injected intervention recipes and identity controls on twelve fixed starts. It is not a common ordered test-by-distinct-fault detection matrix for each framework. The generated suites differ between conditions and frameworks; failing episodes/starts cannot be substituted for independent defects.",
                "reporting_action": "Report APFD/APFD-time as not estimable for this design. Use FR, committed-test first-failure counts, fixed-budget prefixes, distinct start coverage, and scoped recorded costs. Do not rerun experiments or fabricate missing historical costs."},
            "provenance": {"catalogue_member": "evidence/" + CATALOGUE_SHA + ".json",
                           "catalogue_sha256": CATALOGUE_SHA,
                           "catalogue_manifest_member": "evidence/" + MANIFEST_SHA + ".json",
                           "catalogue_manifest_sha256": MANIFEST_SHA,
                           "source_id": SOURCE_ID, "scientific_config_id": SCIENTIFIC_ID},
            "new_experiments_started": False, "source_files_modified": False}


def recover(archive):
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate archive member")
        values = []
        for digest in (CATALOGUE_SHA, MANIFEST_SHA):
            name = "evidence/" + digest + ".json"
            if z.getinfo(name).file_size > 100000:
                raise ValueError("Oversized panel member")
            raw = z.read(name)
            if sha(raw) != digest:
                raise ValueError("Pinned catalogue checksum mismatch")
            values.append(json.loads(raw))
    return validate_catalogue(*values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = recover(a.archive)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "independent_fixed_panel.json").write_bytes(canonical(result) + b"\n")
    for name in ("summary_rows", "case_rows"):
        rows = result[name]
        fields = sorted({k for r in rows for k in r})
        with (a.output / (name + ".csv")).open("x", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v for k,v in r.items()})
    print(json.dumps({"status": "FIXED_PANEL_RECOVERED_APFD_DESIGN_CLOSED", "cases": len(result["case_rows"]), "output": str(a.output.resolve())}))


if __name__ == "__main__":
    main()
