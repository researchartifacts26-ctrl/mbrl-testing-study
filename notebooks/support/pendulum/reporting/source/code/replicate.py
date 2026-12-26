"""Recompute the frozen PETS-Pendulum publication analyses, CPU only.

No training, Gym environment, testing-framework, Drive collector or original
execution code is imported. All writes go to a new reporting output directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import unittest

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(raw):
    def pairs(items):
        obj = {}
        for k, v in items:
            require(k not in obj, "Duplicate JSON key: " + str(k))
            obj[k] = v
        return obj
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON literal: " + value)))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_inputs(root):
    root = Path(root).resolve(strict=True)
    manifest = strict_json((root / "INPUT_MANIFEST.json").read_bytes())
    values = {}
    names = set()
    total = 0
    for item in manifest["files"]:
        name = item["path"]
        rel = PurePosixPath(name)
        require(name not in names and not rel.is_absolute() and ".." not in rel.parts
                and "\\" not in name and ":" not in name, "Unsafe/duplicate input member")
        names.add(name)
        path = root.joinpath(*rel.parts)
        require(not path.is_symlink() and root in path.resolve(strict=True).parents,
                "Input must be a regular pinned descendant")
        require(path.is_file() and type(item["bytes"]) is int and 0 <= item["bytes"] <= 128 << 20,
                "Invalid input file/size")
        raw = path.read_bytes()
        total += len(raw)
        require(total <= 512 << 20, "Input expansion cap exceeded")
        require(len(raw) == item["bytes"] and sha(raw) == item["sha256"], "Frozen input changed: " + name)
        if name.endswith(".json"):
            values[name] = strict_json(raw)
    needed = {"ORIGINAL_ANALYSIS.json", "ORIGINAL_EXPLORATORY_COMPARISON.json", "PREFIX_EVIDENCE.json",
              "SOURCE_DEFINITION_SETTINGS.json", "REFERENCE_REPORTING_CONTRACT.json", "SOURCE_PROVENANCE.json",
              "EVIDENCE_CLOSURE.json", "NATIVE_CLOSURE.json", "GUIDANCE_MORPH_CLOSURE.json",
              "FROZEN_STATISTICAL_INPUTS.json", "EXPECTED_HARDWARE_STATISTICS.json", "INDEPENDENT_FIXED_PANEL.json",
              "FROZEN_NATIVE_SCORE_VECTORS.json"}
    require(needed <= values.keys(), "Required frozen inputs missing")
    return values, manifest


def semantic_checks(inputs):
    analysis = inputs["ORIGINAL_ANALYSIS.json"]
    require(analysis["summary"]["records_summarized"] == 576277, "Snapshot record count changed")
    require(analysis["summary"]["stores_summarized"] == 995, "Snapshot store count changed")
    runs = [r for r in analysis["tables"]["run_metrics"] if r["comparison_candidate"]]
    require(len(runs) == len({r["store_id"] for r in runs}) == 350, "Common candidate cohort changed")
    require(sum(r["primary_eligible_episodes"] for r in runs) == 174962, "Common denominator changed")
    require(sum(r["failures"] for r in runs) == 100719, "Common failures changed")
    frozen_rows = inputs["FROZEN_STATISTICAL_INPUTS.json"]["candidate_runs"]
    frozen = {r["store_id"]: r for r in frozen_rows}
    require(len(frozen_rows) == len(frozen) == 350, "Duplicate frozen statistical run identity")
    require(set(frozen) == {r["store_id"] for r in runs}, "Statistic inputs are not same common cohort")
    for r in runs:
        require(all(r[k] == frozen[r["store_id"]][k] for k in ("framework", "condition", "tester_rep", "source", "failures", "primary_eligible_episodes")),
                "Statistical count/identity differs from verified original")
    prefix = inputs["PREFIX_EVIDENCE.json"]
    pp = {r["store_id"]: r for r in prefix["first_failure_physical_rows"]}
    require(set(pp) == set(frozen), "Prefix evidence store mismatch")
    for r in runs:
        q = pp[r["store_id"]]
        require(q["failures"] == r["failures"] and q["eligible_episodes"] == r["primary_eligible_episodes"], "Prefix outcome mismatch")
        require(1 <= q["first_failure_charged_evaluation_count"] <= r["primary_eligible_episodes"], "Invalid first-failure execution count")
    require(Counter(r["primary_eligible_episodes"] for r in runs) == {500: 312, 499: 38}, "499/500 coverage changed")
    return dict(common_runs=350, common_episodes=174962, failures=100719,
                common_sources_same_as_statistical_inputs=True, prefix_denominators_reconciled=True)


def self_test():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for name in ("test_statistics", "test_runtime_overlap", "test_closure_replication", "test_native_score_refit"):
        suite.addTests(loader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful(), "Bundled analysis tests failed")
    print(json.dumps({"self_test": "PASS", "tests": result.testsRun, "experimental_execution": False}), flush=True)


def validate_native_refits(result):
    summary = result["summary"]
    require(summary["first_order_tests_refit"] == 80
            and summary["tests_matching_saved"] == 80
            and summary["tests_with_mismatch"] == 0
            and summary["native_kill_matches"] == 80,
            "Native score-vector refits disagree with saved evidence; publication generation stopped")
    require(summary["first_order_refits_held"] == 10
            and summary["boundary_search_refits_held"] == 28
            and summary["boundary_search_tests_refit"] == 0,
            "Native score-vector refit scope changed")
    return True


def reproduce(input_root, output):
    from close_runtime_overlap import run as run_statistics
    from recompute_native_tables import recompute as native_recompute, _write_result
    from harmonized_reports import dump
    from closure_reporting import build_report
    from refit_native_scores import run as refit_native

    source = Path(input_root).resolve(strict=True)
    output = Path(output).resolve()
    require(not output.exists(), "Output must be a new directory; no overwrite")
    require(source != output and source not in output.parents and output not in source.parents,
            "Output may not contain or be inside the frozen input directory")
    require(str(output) not in ("/", "/content", str(Path.home())), "Unsafe reporting output root")
    print("1/6 Verifying all pinned input bytes and cross-table cohort identities", flush=True)
    inputs, manifest = load_inputs(source)
    cohort_proof = semantic_checks(inputs)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "INPUT_VERIFICATION.json", {"manifest": manifest, "checks": cohort_proof,
                                             "scope": "Frozen normalized input verification; not a new audit of the original raw archives"})
    print("2/6 Recomputing exact conditional overlap tests and separate source-only sensitivity", flush=True)
    run_statistics(source / "FROZEN_STATISTICAL_INPUTS.json", output / "statistics")
    current = strict_json((output / "statistics/HARDWARE_OVERLAP_STATISTICS.json").read_bytes())
    expected = inputs["EXPECTED_HARDWARE_STATISTICS.json"]
    require(current["tables"] == expected["tables"], "Recomputed exact scientific statistics disagree with frozen validated result")
    require(current["eligibility_plan_sha256"] == expected["eligibility_plan_sha256"], "Outcome-independent eligibility plan changed")
    print("3/6 Recomputing native outcomes and normalized GMBT/MDPMorph decision records", flush=True)
    native = native_recompute(inputs["NATIVE_CLOSURE.json"], inputs["GUIDANCE_MORPH_CLOSURE.json"],
                              verify_source_tables=True, check_power=False)
    _write_result(output / "native_recomputation", native)
    print("Refitting 80 recoverable native GLM comparisons from 21,600 saved episode returns", flush=True)
    native_refits = refit_native(source / "FROZEN_NATIVE_SCORE_VECTORS.json", output / "native_score_refits")
    validate_native_refits(native_refits)
    print("4/6 Regenerating counterfactual, fixed-panel, cost, prefix and publication tables", flush=True)
    status = build_report(inputs, output, current, native, emit=lambda message: print(message, flush=True))
    # Preserve the exact uploaded source-analysis bytes, not only equivalent
    # canonical JSON values; these new archive destinations belong to this run.
    shutil.copyfile(source / "ORIGINAL_ANALYSIS.json", output / "archive/ORIGINAL_ANALYSIS.json")
    shutil.copyfile(source / "ORIGINAL_EXPLORATORY_COMPARISON.json", output / "archive/SUPERSEDED_PAIRED_COMPARISON.json")
    print("5/6 Copying source/validation contracts and creating provenance manifest", flush=True)
    source_docs = HERE.parent / "docs"
    if source_docs.is_dir():
        shutil.copytree(source_docs, output / "docs")
    dump(output / "REPRODUCTION_VALIDATION.json", dict(exact_statistical_tables_match=True,
         exact_eligibility_plan_matches=True, frozen_input_files_verified=len(manifest["files"]),
         native_recomputation_checks_passed=native["all_checks_passed"], source_evidence_read_only=True,
         native_score_vector_refits_performed=80, original_origin_and_boundary_refits_held=38,
         experiments_started=False, locks_released=0, source_data_modified=False,
         original_archive_audit_reperformed=False, physical_traces_replayed=False,
         normalization_scope="Counts, saved native decisions, normalized event metrics and source-recorded verdicts; see manuscript notes"))
    members = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            raw = path.read_bytes()
            members.append({"path": path.relative_to(output).as_posix(), "bytes": len(raw), "sha256": sha(raw)})
    dump(output / "MANIFEST.json", {"version": "pets_publication_closure_v2", "files": members,
                                   "scope": "All output files except this manifest and an enclosing ZIP created outside the output directory"})
    for item in members:
        raw = (output / item["path"]).read_bytes()
        require(len(raw) == item["bytes"] and sha(raw) == item["sha256"], "New output failed hash verification")
    print("6/6 COMPLETE: saved-data publication analyses reproduced; original evidence and locks untouched", flush=True)
    print(json.dumps({"output": str(output), "files": len(members), "saved_data_analysis_complete": True,
                      "optional_mdpmorph_heldout_details_recovered": False, "new_experiments_started": False}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=HERE.parent / "inputs")
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.output is not None, "--output NEW_DIRECTORY is required")
        reproduce(args.inputs, args.output)


if __name__ == "__main__":
    main()
