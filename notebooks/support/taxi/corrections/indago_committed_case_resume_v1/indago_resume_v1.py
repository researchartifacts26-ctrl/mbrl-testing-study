"""Resume Taxi Indago from committed requests without regenerating their metadata.

This applies only to the fixed-surrogate, failure-seeded HC variant in the
verified Taxi release. Its outcomes update a counter, not the search model.
"""

from copy import deepcopy
from contextlib import contextmanager
import gzip
import json
import re
from time import perf_counter

import numpy as np
import torch

import indago_taxi as base
from search_support import Measured, budget, native_failure, save_checkpoint
from study_io import digest, freeze_manifest, stable_seed, utc_now, write_json


CORRECTION_ID = "indago_committed_case_resume_v1"
CASE = re.compile(r"episode/indago/test_(\d{5})\Z")


@contextmanager
def recovery_work(ctx):
    started = perf_counter()
    recovered, persisted = ctx.recovery_seconds, ctx.persistence_seconds
    try:
        yield
    finally:
        already_charged = (ctx.recovery_seconds - recovered) + (ctx.persistence_seconds - persisted)
        ctx.recovery_seconds += max(0.0, perf_counter() - started - already_charged)


def committed_cases(ctx, limit):
    cases = {}
    for record in ctx.records:
        if record["record_type"] != "episode":
            continue
        match = CASE.fullmatch(record["key"])
        if match is None:
            raise ValueError("Unexpected episode key in the Indago journal")
        index = int(match.group(1))
        if index in cases:
            raise ValueError("Duplicate Indago case index")
        if (record.get("framework") != "Indago" or record.get("run") != ctx.run
                or record.get("condition") != ctx.condition):
            raise ValueError("An Indago episode belongs to another unit")
        if record.get("outcome", {}).get("failure") not in (True, False):
            raise ValueError("A committed Indago case has no definite task outcome")
        if record.get("start_state") not in ctx.valid_states:
            raise ValueError("A committed Indago start is outside the reset domain")
        cases[index] = record
    if sorted(cases) != list(range(len(cases))) or len(cases) > limit:
        raise ValueError("Indago committed cases are noncontiguous or exceed the budget")
    ordered = [cases[i] for i in range(len(cases))]
    if any(a["execution_index"] >= b["execution_index"]
           for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Indago case order differs from committed evidence order")
    return ordered


def validate_search_state(ctx, cases, checkpoint, failure_seeds):
    """Prove that the saved cursor and every recorded seed share one RNG stream."""
    completed, failures = 0, 0
    if checkpoint is not None:
        completed, failures = checkpoint["completed"], checkpoint["failures"]
        if (type(completed) is not int or type(failures) is not int
                or not 0 <= completed <= len(cases) or failures < 0):
            raise ValueError("Invalid Indago search checkpoint cursor or failure count")
    rng = np.random.default_rng(stable_seed(ctx.seed, "indago", "search"))
    expected_checkpoint_rng = deepcopy(rng.bit_generator.state) if completed == 0 else None
    prefix_failures = 0
    for index, record in enumerate(cases):
        initial = int(rng.choice(failure_seeds))
        metadata = record.get("metadata", {})
        if (metadata.get("variant") != base.VARIANT
                or metadata.get("search_seed_state") != initial
                or metadata.get("surrogate_probability_is_alarm") is not False):
            raise ValueError(f"Indago recorded seed or variant mismatch at case {index}")
        if index < completed:
            prefix_failures += int(record["outcome"]["failure"])
        if index + 1 == completed:
            expected_checkpoint_rng = deepcopy(rng.bit_generator.state)
    if checkpoint is not None:
        if digest(checkpoint["rng"]) != digest(expected_checkpoint_rng):
            raise ValueError("Indago checkpoint RNG differs from the recorded seed sequence")
        if failures != prefix_failures:
            raise ValueError("Indago checkpoint failure count differs from committed outcomes")
    return completed, failures


def run_indago(ctx):
    settings = {**base.default_settings(), **ctx.settings}
    if settings["variant"] != base.VARIANT:
        raise ValueError("Unsupported Indago variant for this recovery correction")
    if not 0 <= settings["filter_fraction"] < 1:
        raise ValueError("Invalid Indago training-history filter")
    limit = budget(ctx)
    cases = committed_cases(ctx, limit)
    checkpoint = ctx.load("indago/search_checkpoint")
    predictor = ctx.load("indago/predictor_checkpoint")
    if cases:
        if (predictor is None or predictor.get("epoch") != settings["epochs"]
                or predictor.get("best") is None):
            raise ValueError("Recorded Indago cases require the complete saved predictor; do not refit it")
        if ctx.load("indago/data_split") is None:
            raise ValueError("Recorded Indago cases have no saved training-data split")
        path = ctx.directory / "algorithm/indago/predictor_checkpoint.json.gz"
        envelope = json.loads(gzip.decompress(path.read_bytes()))
        if envelope["payload"]["evidence_count"] > cases[0]["execution_index"]:
            raise ValueError("Indago predictor snapshot does not precede the recorded test cases")

    # The original split check rejects changed training histories. A completed
    # predictor is restored here; it is not trained again.
    data = base.prepare_data(ctx, settings)
    model = base.fit_predictor(ctx, settings, data)
    failure_seeds = sorted({int(r["start_state"]) for r in data[0]
                            if r["outcome"]["failure"]})
    if not failure_seeds:
        raise ValueError("Failure-seeded Indago needs observed training failures")
    completed, failures = validate_search_state(ctx, cases, checkpoint, failure_seeds)
    rng = np.random.default_rng(stable_seed(ctx.seed, "indago", "search"))
    if checkpoint is not None:
        rng.bit_generator.state = deepcopy(checkpoint["rng"])

    # Verify prefix requests and verdicts as well as the replayed tail. The
    # original Context guard still checks policy, inputs, metadata and settings.
    with recovery_work(ctx):
        for index, record in enumerate(cases[:completed]):
            restored = ctx.evaluate(f"indago/test_{index:05d}", record["start_state"],
                                    metadata=deepcopy(record["metadata"]))
            native_failure(ctx, f"indago/verdict_{index:05d}", restored)

    predictor = ctx.load("indago/predictor_checkpoint")
    folder = ctx.directory / "errata" / CORRECTION_ID
    binding = freeze_manifest(folder / "binding.json", {
        "identity": ctx.identity, "settings": settings,
        "data_split_sha256": digest(ctx.load("indago/data_split")),
        "saved_predictor_best_sha256": digest(predictor["best"]),
        "failure_seeds_sha256": digest(failure_seeds),
        "scope": "Binds currently verified saved assets; old episodes did not embed a predictor hash."})
    receipt = {"correction_id": CORRECTION_ID, "identity": ctx.identity,
               "session_id": ctx.session_id, "binding_fingerprint": binding["fingerprint"],
               "started_at": utc_now(), "cursor_before": completed,
               "committed_cases_before": len(cases), "budget": limit,
               "reused_committed_cases": 0, "new_physical_executions": 0,
               "torch_version": str(torch.__version__),
               "torch_threads": torch.get_num_threads(),
               "torch_interop_threads": torch.get_num_interop_threads(),
               "journal_prefix_hash": ctx.journal.previous_hash,
               "recovery_policy": "Use committed requests; reconstruct seed RNG; preserve Context guards."}
    receipt_path = folder / "invocations" / (ctx.session_id + ".json")
    write_json(receipt_path, {**receipt, "status": "running"})
    print(f"Indago recovery verified: {len(cases)}/{limit} cases recorded; "
          f"search cursor {completed}; tail {len(cases) - completed}; "
          f"torch threads {torch.get_num_threads()}.", flush=True)

    try:
        while completed < limit:
            saved = ctx.lookup.get(f"episode/indago/test_{completed:05d}")
            if saved is not None:
                with recovery_work(ctx):
                    initial = int(rng.choice(failure_seeds))
                    if saved["metadata"]["search_seed_state"] != initial:
                        raise ValueError("Indago tail seed changed during recovery")
                    record = ctx.evaluate(f"indago/test_{completed:05d}", saved["start_state"],
                                          metadata=deepcopy(saved["metadata"]))
                receipt["reused_committed_cases"] += 1
            else:
                with Measured(ctx, f"indago/search_{completed:05d}", "test_generation"):
                    initial = int(rng.choice(failure_seeds))
                    state, predicted, queries, moves = base.hill_climb(
                        model, initial, ctx.valid_states, settings)
                record = ctx.evaluate(f"indago/test_{completed:05d}", state, metadata={
                    "variant": base.VARIANT, "search_seed_state": initial,
                    "surrogate_failure_probability": predicted, "surrogate_queries": queries,
                    "search_path": moves, "surrogate_probability_is_alarm": False})
                receipt["new_physical_executions"] += 1
            native_failure(ctx, f"indago/verdict_{completed:05d}", record)
            failures += int(bool(record["outcome"].get("failure")))
            completed += 1
            if completed % settings["checkpoint_every"] == 0 or completed == limit:
                save_checkpoint(ctx, "indago/search_checkpoint", {
                    "completed": completed, "failures": failures,
                    "rng": deepcopy(rng.bit_generator.state)})
                write_json(receipt_path, {**receipt, "status": "running", "completed": completed,
                                         "last_durable_commit": ctx.journal.previous_hash})
                print(f"Indago: {completed}/{limit}; saved progress.", flush=True)
        write_json(receipt_path, {**receipt, "status": "complete", "completed": completed,
                                 "finished_at": utc_now()})
    except BaseException as error:
        write_json(receipt_path, {**receipt, "status": "interrupted", "completed": completed,
                                 "error": str(error), "finished_at": utc_now()})
        raise
    return {"status": "complete", "variant": base.VARIANT, "physical_executions": completed,
            "observed_task_failures": failures, "native_unit": "executed_selected_configuration",
            "learning_data": getattr(ctx, "training_provenance", "recorded_DynaQ_learning_history")}
