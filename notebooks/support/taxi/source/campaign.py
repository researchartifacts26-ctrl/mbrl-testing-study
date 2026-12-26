"""End-to-end, versioned Dyna-Q / Taxi experiment campaign.

Run `python campaign.py all --project PATH --config FILE`. Completed units are
verified and skipped. The full profile has ten repetitions and precisely the
eighteen manuscript frameworks; verification data have a separate study ID.
"""

import argparse
import gzip
import importlib
import io
import json
import shutil
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from experiment_core import (FRAMEWORKS, REACHABLE_STATES, RESET_STATES, TERMINAL_STATES,
                             Context, array_hash, slug)
from fault_conditions import (OPERATORS, PlanningExposure, apply_fault, component_hashes,
                              eligible_pairs, validate_observed_model, _run_planning)
from learning_support import train
from study_io import (BatchJournal, digest, file_hash, freeze_manifest, json_bytes,
                      prepare_project, runtime_information, stable_seed, utc_now, write_json)
from taxi_reference import reference_step
from taxi_task import load_q
from train_dynaq import write_verified_file


LEARNING_METHODS = {"F-Oracle", "FS", "AlphaTest", "RLMutation", "μPRL"}
MODULES = {
    "AdaStop": ("adastop_taxi", "run_adastop"),
    "F-Oracle": ("learning_frameworks", "run_foracle"),
    "CUSUM-RL": ("cusum_taxi", "run_cusum"),
    "DLBT": ("dlbt_taxi", "run_dlbt"),
    "QD-Testing": ("native_search", "run"),
    "STARLA": ("starla_taxi", "run_starla"),
    "Indago": ("indago_taxi", "run_indago"),
    "AlphaTest": ("learning_frameworks", "run_alphatest"),
    "NR-RL": ("robustness", "run_nrrl"),
    "SBF": ("sbf_taxi", "run_sbf"),
    "MDPFuzz": ("native_search", "run"),
    "pi-Fuzz": ("native_search", "run"),
    "GMBT": ("gmbt_taxi", "run_gmbt"),
    "CureFuzz": ("native_search", "run"),
    "RLMutation": ("learning_frameworks", "run_rlmutation"),
    "FS": ("learning_frameworks", "run_fs"),
    "MDPMorph": ("native_search", "run"),
    "μPRL": ("learning_frameworks", "run_muprl"),
}


def framework_settings(name):
    module = importlib.import_module(MODULES[name][0])
    return module.default_settings(name) if MODULES[name][0] in {"learning_frameworks", "native_search"} else module.default_settings()


def default_config(profile="full"):
    config = {"study_id": "taxi_complete_v1" if profile == "full" else "taxi_software_verification_v1",
              "profile": profile, "master_seed": 20261106, "task": "taxi", "agent": "dynaq",
              "repetitions": 10 if profile == "full" else 1, "frameworks": list(FRAMEWORKS),
              "budget": 1500 if profile == "full" else 30,
              "training_episodes": 8000 if profile == "full" else 1000,
              "training_epsilon_decay_episodes": 4000 if profile == "full" else 500,
              "training_snapshot_every": 400 if profile == "full" else 100,
              "checkpoint_every": 25, "planning_sweeps": 20,
              "conditions": ["clean", "sham", *OPERATORS],
              "published_baseline": True, "native_learning_baseline": True,
              "execution_order": "baseline_stage_then_shuffled_framework_condition_units_within_training_block",
              "methods": {name: framework_settings(name) for name in FRAMEWORKS},
              "statistics": {"alpha": .05, "bootstrap_samples": 10000,
                             "paired_test": "exact_sign_permutation_on_ten_training_blocks",
                             "frozen_test": "independent_run_label_permutation",
                             "multiplicity": "Holm within condition and prespecified endpoint family",
                             "primary_endpoints": ["failure_rate", "distinct_failing_starts", "failure_type_count"],
                             "efficiency_endpoints": ["wall_seconds", "framework_overhead_seconds"],
                             "fixed_horizon": 200,
                             "no_failure_interpretation": "not evidence of equivalence or general absence of bugs"}}
    if profile == "verification":
        for name in ("QD-Testing", "MDPFuzz", "CureFuzz", "pi-Fuzz", "MDPMorph"):
            config["methods"][name]["budget"] = 30
        for name in ("QD-Testing", "MDPFuzz", "CureFuzz"):
            config["methods"][name]["init_budget"] = 10
        config["methods"]["pi-Fuzz"].update(pool_walks=10, oracle_budget=5)
        config["methods"]["AdaStop"].update(score_budget=40, scores_per_arm_per_look=5, permutations=100)
        config["methods"]["CUSUM-RL"].update(auxiliary_episodes_per_control=20, bootstrap_samples=50)
        config["methods"]["DLBT"].update(physical_budget=50, learning_episodes=20, setup_limit=20, test_length=10)
        config["methods"]["Indago"].update(epochs=3, search_iterations=3, neighborhood_size=3)
        config["methods"]["STARLA"].update(initial_population=10, history_samples=200, forest_trees=10,
                                             generations=2, tournament_size=3, crossover_attempts=5)
        config["methods"]["GMBT"].update(fit_updates=2, normal_interval=5, generated_batch=5, diffusion_steps=5)
        config["methods"]["SBF"].update(fuzz_generations=2, fuzz_population=5, max_mutation_operations=10)
        config["methods"]["NR-RL"].update(strengths=[.25, 1.], cases_per_attack=2)
        config["methods"]["F-Oracle"].update(intended_policies=2, training_episodes=30,
                                              epsilon_decay_episodes=15, evaluation_starts=5)
        config["methods"]["FS"].update(update_cases=30, policy_cases=2, policy_samples=500,
                                        trained_policy_starts=5)
        config["methods"]["AlphaTest"].update(adaptation_episodes=20, adaptation_restarts=1,
                                               evaluation_starts=5, multiplier_evaluation_starts=5,
                                               max_search_points=4, max_binary_iterations=3, grid_size=10)
        config["methods"]["RLMutation"].update(training_episodes=50, environment_mutation_probabilities=[1.0],
                                               evaluation_starts=5, boundary_calibration_starts=3,
                                               boundary_precision=.5, boundary_refinement_depth=0)
        config["methods"]["μPRL"].update(training_episodes=50, configurations_per_operator=2,
                                        candidate_configurations=10, test_suite_size=5,
                                        predictor_epochs=3, predictor_batch_size=16)
        config["statistics"]["bootstrap_samples"] = 100
    elif profile != "full":
        raise ValueError("Use full or verification profile")
    return config


def root_for(project, config):
    return Path(project) / "results/taxi/dynaq" / config["study_id"]


def validate_config(config):
    if config["frameworks"] != list(FRAMEWORKS):
        raise ValueError("This campaign requires exactly the eighteen manuscript frameworks, in registry order")
    if config["profile"] == "full" and config["repetitions"] != 10:
        raise ValueError("The full manuscript campaign requires ten repetitions")
    if config["profile"] not in {"full", "verification"}:
        raise ValueError("Unrecognized experiment profile")
    if set(config["conditions"]) != {"clean", "sham", *OPERATORS}:
        raise ValueError("Keep the matched clean, sham and five MBRL fault conditions")
    if not config["study_id"].replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe study identifier")


def prepare(project, config):
    validate_config(config)
    project = Path(project)
    qpath = project / "agents/dynaq/taxi/original/dynaq_q.npy"
    q = load_q(qpath)
    runtime = runtime_information()
    import importlib.metadata
    for name in ("scikit-learn", "aalpy", "pydot", "pyparsing"):
        runtime["packages"][name] = importlib.metadata.version(name)
    source = Path(__file__).parent
    hashes = {p.name: file_hash(p) for p in sorted(source.glob("*.py"))}
    specification = {"environment": "Taxi-v3", "gymnasium": "0.29.1", "horizon": 200,
                     "encoded_observation_states": 500, "reset_states": RESET_STATES,
                     "reachable_nonterminal_states": REACHABLE_STATES, "terminal_states": TERMINAL_STATES,
                     "coverage_denominators": {"initial_configurations": 300, "nonterminal_states": 400,
                                               "reachable_states_including_terminal": 404, "encoded_states": 500},
                     "primary_requirement": "delivery within 200 policy steps without illegal pickup/dropoff",
                     "policy": "unmasked greedy Q, first-index tie breaking"}
    configuration = deepcopy(config)
    configuration["source_fingerprint"] = digest(hashes)
    definition = {"schema_version": 3, "config": configuration, "sources": hashes,
                  "python": runtime["python"], "packages": runtime["packages"],
                  "published_q_file_sha256": file_hash(qpath), "published_policy_sha256": array_hash(q),
                  "specification": specification,
                  "design": "ten tester repetitions on published Q; ten independently trained matched fault blocks",
                  "scope": "eighteen native framework assays with documented Taxi adaptations/operator exclusions",
                  "framework_count": 18, "random_testing_benchmark": False}
    root = root_for(project, configuration)
    manifest = freeze_manifest(root / "manifest.json", definition)
    snapshot = project / "artifacts/source" / manifest["fingerprint"]
    snapshot.mkdir(parents=True, exist_ok=True)
    for filename, expected in hashes.items():
        path = snapshot / filename
        if not path.exists():
            shutil.copy2(source / filename, path)
        if file_hash(path) != expected:
            raise ValueError("Execution snapshot hash changed")
    write_json(project / "configs" / (configuration["study_id"] + ".json"), configuration)
    write_json(project / "tasks/taxi" / (configuration["study_id"] + ".json"), specification)
    write_json(root / "expected_units.json", expected_units(configuration))
    return root, manifest, configuration, runtime, q


def expected_units(config):
    units = []
    for run in range(1, config["repetitions"] + 1):
        for name in FRAMEWORKS:
            if name in LEARNING_METHODS and config["native_learning_baseline"]:
                units.append({"framework": name, "run": run, "condition": "native_clean"})
            elif name not in LEARNING_METHODS and config["published_baseline"]:
                units.append({"framework": name, "run": run, "condition": "published"})
            for condition in config["conditions"]:
                units.append({"framework": name, "run": run, "condition": condition})
    return units


def identity(manifest, name, run, condition):
    return {"fingerprint": manifest["fingerprint"], "framework": name,
            "run": int(run), "condition": condition}


def context(project, root, manifest, config, runtime, q, reference_q, name, run, condition,
            state=None, history=None):
    directory = root / "runs" / condition / slug(name) / f"run_{run:02d}"
    return Context(project, directory, identity(manifest, name, run, condition), config,
                   runtime, q, reference_q, state, history, config["methods"].get(name, {}))


def run_training(project, root, manifest, config, runtime, q):
    indexes = []
    for run in range(1, config["repetitions"] + 1):
        directory = root / "preparation/training" / f"run_{run:02d}"
        ctx = Context(project, directory, identity(manifest, "Training", run, "clean_training"),
                      config, runtime, q, q)
        seed = 42 if run == 1 else stable_seed(42, "dynaq_training", run)
        try:
            state = train(ctx, "baseline", seed=seed)
            row = {"run": run, "seed": seed, "training_id": state["_training_id"],
                   "directory": state["_directory"], "state_sha256": digest({k: v for k, v in state.items() if not k.startswith("_")}),
                   "q_sha256": array_hash(np.asarray(state["q"], dtype=np.float32))}
            indexes.append(row)
            ctx.finish({"training_id": state["_training_id"], "episodes": state["completed_episodes"]})
        except BaseException as error:
            ctx.finish({"error": str(error), "type": type(error).__name__}, status="interrupted")
            raise
    write_json(root / "training_index.json", indexes)
    return indexes


def load_training(entry, with_records=True):
    directory = Path(entry["directory"])
    envelope = json.loads(gzip.decompress((directory / "checkpoint.json.gz").read_bytes()))
    if envelope["sha256"] != digest(envelope["state"]):
        raise ValueError("Training export checksum mismatch")
    state = envelope["state"]
    definition = json.loads((directory / "definition.json").read_text())
    if digest(definition) != entry["training_id"] or definition["seed"] != entry["seed"]:
        raise ValueError("Training index does not identify this training definition")
    if digest(state) != entry["state_sha256"]:
        raise ValueError("Training export does not match the indexed state hash")
    q = np.asarray(state["q"], dtype=np.float32)
    if array_hash(q) != entry["q_sha256"]:
        raise ValueError("Training export does not match the indexed Q-table hash")
    if array_hash(np.load(directory / "q.npy", allow_pickle=False)) != entry["q_sha256"]:
        raise ValueError("Training Q-table export does not match its index")
    journal = BatchJournal(directory / "journal", {"training_id": entry["training_id"],
                           "seed": entry["seed"], "definition": definition})
    if not journal.complete:
        raise ValueError("Testing cannot use an unfinished training checkpoint")
    if digest(journal.last_state) != entry["state_sha256"]:
        raise ValueError("Training export does not match its completed journal")
    records = journal.events() if with_records else []
    state.update(_training_id=entry["training_id"], _directory=str(directory))
    return state, records


def save_state(path, state):
    payload = {"state": state, "sha256": digest(state)}
    write_verified_file(path, gzip.compress(json_bytes(payload), mtime=0))


def read_state(path):
    envelope = json.loads(gzip.decompress(Path(path).read_bytes()))
    if envelope["sha256"] != digest(envelope["state"]):
        raise ValueError("Condition state checksum mismatch")
    return envelope["state"]


def census(project, root, manifest, config, runtime, q, label, run):
    directory = root / "reference" / array_hash(q)
    ident = {"fingerprint": manifest["fingerprint"], "framework": "ReferenceCensus",
             "run": 0, "condition": array_hash(q)}
    if (directory / "census.json").exists():
        saved = json.loads((directory / "census.json").read_text())
        payload = saved["payload"]
        if saved["sha256"] != digest(payload) or payload["q_sha256"] != array_hash(q):
            raise ValueError("Reference census is corrupted or belongs to another policy")
        journal = BatchJournal(directory / "records", ident)
        if not journal.complete or payload["evidence_hash"] != journal.previous_hash:
            raise ValueError("Reference census does not match its completed evidence chain")
        return payload["states"]
    ctx = Context(project, directory, ident, config, runtime, q, q)
    rows = {}
    try:
        for start in REACHABLE_STATES:
            record = ctx.evaluate(f"state/{start}", start, role="reference_census")
            # Truth is recomputed using the separately coded map/transport
            # reference, not copied from the framework-facing outcome label.
            facts = [reference_step(t["state"], t["action"]) for t in record["trajectory"]]
            delivered = any(t["delivered"] for t in facts)
            pickup = sum(t["illegal_pickup"] for t in facts)
            dropoff = sum(t["illegal_dropoff"] for t in facts)
            failure = not delivered or bool(pickup + dropoff)
            if failure != record["outcome"]["failure"]:
                raise RuntimeError("Task oracle and independent reference disagree")
            rows[str(start)] = {"state": start, "default_start": start in RESET_STATES,
                                "return": record["return"], "steps": record["steps"],
                                "failure": failure, "delivered": delivered, "illegal_pickup": pickup,
                                "illegal_dropoff": dropoff, "failure_types": record["outcome"]["failure_types"],
                                "episode_id": record["episode_id"]}
        ctx.finish({"states": 400, "default_reset_failures": sum(rows[str(s)]["failure"] for s in RESET_STATES)})
        payload = {"q_sha256": array_hash(q), "states": rows, "source_label": label, "source_run": run,
                   "domain": "400 reachable nonterminal states", "evidence_hash": ctx.journal.previous_hash}
        write_json(directory / "census.json", {"sha256": digest(payload), "payload": payload})
    except BaseException as error:
        ctx.finish({"error": str(error)}, status="interrupted")
        raise
    return rows


def prepare_faults(project, root, manifest, config, runtime, training_index):
    catalogue = []
    for entry in training_index:
        run = entry["run"]
        state, _ = load_training(entry, with_records=False)
        source = {k: v for k, v in state.items() if not k.startswith("_")}
        base = root / "conditions" / f"block_{run:02d}"
        base.mkdir(parents=True, exist_ok=True)
        model_check = validate_observed_model(source)
        write_json(base / "observed_model_validation.json", model_check)
        if not model_check["consistent"]:
            raise ValueError("The clean observed model failed independent transition validation")
        source_census = census(project, root, manifest, config, runtime,
                               np.asarray(source["q"], np.float32), "unexposed_source", run)
        rng = np.random.default_rng(stable_seed(config["master_seed"], run, "planning_schedule"))
        schedule = rng.choice(source["observed_pairs"], size=config["planning_sweeps"] * len(source["observed_pairs"])).tolist()
        write_json(base / "planning_schedule.json", schedule)
        clean_state = clean_events = clean_census = None
        for condition in config["conditions"]:
            directory = base / condition
            candidate_sites = eligible_pairs(source, condition) if condition in OPERATORS else []
            if condition in OPERATORS and not candidate_sites:
                raise ValueError(f"Training block {run} has no observed support for {condition}; preserve this incomplete block")
            site_rng = np.random.default_rng(stable_seed(config["master_seed"], run, condition, "fault_site"))
            site = (None if condition == "planner_successor_min" or not candidate_sites else
                    int(site_rng.choice(candidate_sites)))
            changed, injection = apply_fault(source, condition, site)
            exposure, journal = _run_planning(directory, manifest, source, changed, condition, site, schedule,
                {"planning_checkpoint_every": 1000, "planning_checkpoint_seconds": 30}, runtime, clean_events)
            final = exposure.full_state()
            save_state(directory / "state.json.gz", final)
            q = np.asarray(final["q"], dtype=np.float32)
            current_census = census(project, root, manifest, config, runtime, q, condition, run)
            if condition == "clean":
                clean_state, clean_events, clean_census = final, journal.events(), current_census
            elif clean_state is None:
                raise ValueError("Clean planning must precede matched interventions")
            difference = np.asarray(final["q"]) - np.asarray(clean_state["q"])
            induced = [s for s in RESET_STATES if current_census[str(s)]["failure"] and not clean_census[str(s)]["failure"]]
            inherited = [s for s in RESET_STATES if current_census[str(s)]["failure"] and clean_census[str(s)]["failure"]]
            row = {"run": run, "condition": condition, "fault_instance_id": f"block_{run:02d}/{condition}",
                   "training_id": entry["training_id"], "state_path": str(directory / "state.json.gz"),
                   "reference_state_path": str(base / "clean/state.json.gz"),
                   "source_component_hashes": component_hashes(source),
                   "changed_component_hashes": component_hashes(changed),
                   "final_component_hashes": component_hashes(final), "injection": injection,
                   "planning_updates": len(schedule), "activation": exposure.counts,
                   "q_changed_from_clean": bool(np.any(difference)),
                   "max_abs_q_difference": float(np.max(np.abs(difference))),
                   "changed_greedy_states": int(np.count_nonzero(np.argmax(final["q"], axis=1) != np.argmax(clean_state["q"], axis=1))),
                   "induced_failing_reset_states": induced, "inherited_failing_reset_states": inherited,
                   "observable_task_fault": bool(induced), "subject_census": current_census,
                   "reference_census": clean_census,
                   "inactive_control": {"model_reads_by_frozen_policy": 0,
                       "q_before_planning_unchanged": changed["q"] == source["q"],
                       "unchanged_policy_census_hash": digest(source_census),
                       "interpretation": "A model-only corruption cannot affect this model-free inference path until planning is exercised"},
                   "intervention_scope": "single_observed_entry_or_planner_branch_followed_by_matched_planning"}
            if condition == "sham" and np.any(difference):
                raise RuntimeError("The matched sham condition changed Q")
            write_json(directory / "evidence.json", row)
            catalogue.append(row)
            print(f"Condition block {run:02d} {condition}: activated={exposure.counts['activated_updates']}, induced failing starts={len(induced)}", flush=True)
    write_json(root / "fault_catalogue.json", catalogue)
    return catalogue


def run_unit(ctx, function):
    if ctx.journal.complete:
        # Context creation records the recovery invocation, but it performs no
        # policy execution. Keep a measured, zero-work skip record.
        path = ctx.directory / "summary.json"
        if path.exists():
            summary = json.loads(path.read_text())
        else:
            summary = (ctx.journal.last_state or {}).get("native_summary")
            if summary is None:
                raise ValueError("Completed evidence has no committed native summary")
            write_json(path, summary)
        committed = (ctx.journal.last_state or {}).get("native_summary")
        if committed is not None and summary != committed:
            raise ValueError("Native summary differs from the completed evidence journal")
        ctx.finish({"already_complete": True, "native_summary": summary}, status="skipped")
        return
    print(f"Running {ctx.condition} / {ctx.framework} / repetition {ctx.run:02d}", flush=True)
    try:
        summary = function(ctx)
        ctx.finish(summary or {})
    except BaseException as error:
        ctx.finish({"error": str(error), "type": type(error).__name__}, status="interrupted")
        raise


def validate_counterfactuals(ctx, root):
    """Run matched clean policies after testing, without feeding truth to search.

This also handles observation/action interventions: their failures cannot be
attributed to an internal fault by comparison with an unperturbed census.
Every counterfactual is a fresh trained-policy execution in a separate cost
ledger. Derivative trained policies use their native matched assay instead.
"""
    if ctx.condition not in OPERATORS or array_hash(ctx.q) == array_hash(ctx.reference_q):
        return
    directory = root / "counterfactual_validation" / ctx.condition / slug(ctx.framework) / f"run_{ctx.run:02d}"
    validation = Context(ctx.project, directory,
        {**ctx.identity, "framework": "CounterfactualValidation_" + ctx.framework},
        ctx.config, ctx.runtime, ctx.reference_q, ctx.reference_q)
    if validation.journal.complete:
        validation.finish({"already_complete": True}, status="skipped")
        return
    pairs = []
    try:
        for record in ctx.records:
            if (record["record_type"] != "episode" or record["q_sha256"] != array_hash(ctx.q) or
                    record.get("policy_origin") != "primary_subject" or
                    record["outcome"]["failure"] is None):
                continue
            clean = validation.evaluate(record["key"], record["start_state"],
                role="counterfactual_validation", metadata={"fault_evidence_episode_id": record["episode_id"]},
                prefix_actions=record["requested_prefix_actions"], attack=record["attack"],
                environment=record["environment"], max_steps=record["requested_max_steps"],
                environment_seed=record["environment_seed"])
            row = {"claim": "new_task_failure_under_matched_internal_fault_intervention",
                   "native_alarm": None, "unit": "matched_counterfactual_episode_pair",
                   "framework_under_validation": ctx.framework,
                   "fault_evidence_episode_id": record["episode_id"],
                   "reference_evidence_episode_id": clean["episode_id"],
                   "fault_failure": bool(record["outcome"]["failure"]),
                   "reference_failure": bool(clean["outcome"]["failure"]),
                   "induced_failure": bool(record["outcome"]["failure"] and not clean["outcome"]["failure"]),
                   "inherited_failure": bool(record["outcome"]["failure"] and clean["outcome"]["failure"]),
                   "fault_failure_types": record["outcome"]["failure_types"],
                   "reference_failure_types": clean["outcome"]["failure_types"],
                   "attack": record["attack"], "same_environment_seed": True,
                   "truth": None, "cost_scope": "independent_validation_outside_framework_budget"}
            validation.decision(record["episode_id"], row)
            pairs.append(row)
        validation.finish({"validated_pairs": len(pairs), "induced_failures": sum(p["induced_failure"] for p in pairs)})
    except BaseException as error:
        validation.finish({"error": str(error)}, status="interrupted")
        raise


def run_frameworks(project, root, manifest, config, runtime, published_q, training_index, catalogue,
                   selected_condition=None, selected_framework=None):
    population = []
    for entry in training_index:
        state, _ = load_training(entry, with_records=False)
        population.append({"q": state["q"], "seed": entry["seed"], "_training_id": entry["training_id"]})
    published_census = census(project, root, manifest, config, runtime, published_q, "published", 0)
    for entry in training_index:
        run = entry["run"]
        training_state, records = load_training(entry)
        clean_q = np.asarray(training_state["q"], dtype=np.float32)
        block_units = [u for u in expected_units(config) if u["run"] == run]
        ordered_units = []
        for stage, baseline_stage in (("baseline", True), ("matched_conditions", False)):
            chosen = [u for u in block_units if (u["condition"] in {"published", "native_clean"}) == baseline_stage]
            order_rng = np.random.default_rng(stable_seed(config["master_seed"], run, stage, "execution_order"))
            order_rng.shuffle(chosen)
            ordered_units.extend(chosen)
        freeze_manifest(root / "execution_order" / f"block_{run:02d}.json",
                        {"study_fingerprint": manifest["fingerprint"], "units": ordered_units,
                         "selection_uses_results": False})
        for unit in ordered_units:
            name, condition = unit["framework"], unit["condition"]
            if selected_condition and condition != selected_condition:
                continue
            if selected_framework and name != selected_framework:
                continue
            if condition in {"published", "native_clean"}:
                q = published_q if condition == "published" else clean_q
                state, reference_state = training_state, training_state
                truth = published_census if condition == "published" else census(project, root, manifest, config, runtime, q, "native_clean", run)
                reference_truth, fault_entry = truth, None
            else:
                fault_entry = next(row for row in catalogue if row["run"] == run and row["condition"] == condition)
                state = read_state(fault_entry["state_path"])
                reference_state = read_state(fault_entry["reference_state_path"])
                q = np.asarray(state["q"], dtype=np.float32)
                truth, reference_truth = fault_entry["subject_census"], fault_entry["reference_census"]
            # These metadata bind prepared copies to their actual source
            # training artifact. They are excluded from learner state hashes.
            state["_training_id"] = reference_state["_training_id"] = entry["training_id"]
            reference_q = q if condition in {"published", "native_clean"} else np.asarray(reference_state["q"], np.float32)
            ctx = context(project, root, manifest, config, runtime, q, reference_q, name, run, condition, state, records)
            ctx.reference_training_state = reference_state
            ctx.reference_population = population
            ctx.fault_evidence = fault_entry
            ctx.training_provenance = {"training_id": entry["training_id"], "training_run": run,
                                       "relationship": "transfer_history_new_retrained_subject" if condition == "published" else "corresponding_clean_training_history",
                                       "fault_test_outcomes_used": False}
            ctx.reference_truth = {"subject_census": truth, "reference_census": reference_truth,
                                   "return_distribution_equal": sorted(truth[str(s)]["return"] for s in RESET_STATES) ==
                                                                sorted(reference_truth[str(s)]["return"] for s in RESET_STATES)}
            module_name, function_name = MODULES[name]
            run_unit(ctx, getattr(importlib.import_module(module_name), function_name))
            validate_counterfactuals(ctx, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-config", "prepare", "train", "conditions", "run", "analyze", "all"))
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=("full", "verification"), default="full")
    parser.add_argument("--source-agent", type=Path)
    parser.add_argument("--condition")
    parser.add_argument("--framework", choices=FRAMEWORKS)
    args = parser.parse_args()
    if args.command == "write-config":
        config = default_config(args.profile)
        path = args.config or args.project / "configs" / (config["study_id"] + ".json")
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError("Configuration already differs; retain it and use its explicit path")
        write_json(path, config)
        print(path)
        return
    if args.source_agent:
        prepare_project(args.project, args.source_agent)
    config = json.loads(args.config.read_text()) if args.config else default_config(args.profile)
    root, manifest, config, runtime, q = prepare(args.project, config)
    if args.command == "prepare":
        print(json.dumps({"study": config["study_id"], "frameworks": len(FRAMEWORKS),
                          "planned_native_units": len(expected_units(config)), "fingerprint": manifest["fingerprint"]}, indent=2))
        return
    if args.command in {"train", "all"}:
        index = run_training(args.project, root, manifest, config, runtime, q)
    else:
        index = json.loads((root / "training_index.json").read_text())
    if args.command == "train":
        return
    if args.command in {"conditions", "all"}:
        catalogue = prepare_faults(args.project, root, manifest, config, runtime, index)
    else:
        catalogue = json.loads((root / "fault_catalogue.json").read_text())
    if args.command == "conditions":
        return
    if args.command in {"run", "all"}:
        run_frameworks(args.project, root, manifest, config, runtime, q, index, catalogue,
                       args.condition, args.framework)
    if args.command in {"analyze", "all"}:
        from analysis import analyze
        analyze(args.project, config["study_id"])


if __name__ == "__main__":
    main()
