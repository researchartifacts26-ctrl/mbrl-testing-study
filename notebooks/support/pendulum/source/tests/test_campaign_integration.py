"""Real five-mode campaign acceptance with a saved, tiny development subject.

No user checkpoint is present or loaded. The sole executed framework is QD,
with cap4, initialization1 and reps1/2. Profiling executes its actual two full
episodes and eight DDPM updates. Ten total full episodes retain 200 steps;
preflight additionally executes its declared one-step convention check.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from pets_revision import campaign
from pets_revision.config import FRAMEWORKS, StudyConfig
from pets_revision.persistence import CommitStore
from pets_revision.planning import build_workload_plan, source_identity
from pets_revision.subject import EnsembleDynamics, PETSConfig
from pets_revision.training import TrainingManager
from pets_revision.util import atomic_json, hash_file, read_json


DEVELOPMENT_ID = "campaign_five_mode_saved_fixture_development_only_v1"


def _tree_hashes(root):
    root = Path(root)
    return {str(p.relative_to(root)): hash_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _saved_development_config(tmp_path):
    torch.set_num_threads(1)
    cfg = PETSConfig(ensemble_size=2, hidden_dim=16, horizon=3, pop_size=24,
                     num_iters=2, elite_frac=.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(270013)
        model = EnsembleDynamics(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    agents = Path(tmp_path) / "development_input_agents"
    source = agents / "pets/pendulum/pets_pendulum_base"
    (source / "checkpoint").mkdir(parents=True)
    checkpoint = source / "checkpoint/ensemble.pt"
    torch.save({"in_dim": 4, "out_dim": 3, "ensemble_size": 2, "hidden_dim": 16,
                "state_dicts": [member.state_dict() for member in model.models],
                "cfg": asdict(cfg),
                "metadata": {"development_only": True, "historical_checkpoint": False}}, checkpoint)
    atomic_json(source / "config.json", {
        "name": DEVELOPMENT_ID, "env_id": "Pendulum-v1", "obs_dim": 3, "act_dim": 1,
        "action_low": -2., "action_high": 2., "pets_cfg": asdict(cfg),
        "training": {"warmup_episodes": 5, "episode_len": 200,
                     "total_episodes": 20, "train_batches_per_ep": 50}})
    atomic_json(source / "env_spec.json", {
        "env_id": "Pendulum-v1", "obs_type": "vector", "obs_space": [3],
        "action_space": {"type": "continuous", "shape": [1], "low": -2., "high": 2.}})
    return StudyConfig(
        study_id=DEVELOPMENT_ID, original_agents_root=str(agents),
        project_root=str(Path(tmp_path) / "development_project"),
        local_work_root=str(Path(tmp_path) / "development_local"),
        mode="preflight", frameworks=("QD-Testing",), conditions=("clean",),
        tester_repetitions=(1, 2), evaluation_cap=4, validation_starts=2,
        counterfactual_per_unit=2, stages=("testing", "review"),
        method_settings={"QD-Testing": {"initialization": 1, "bins": [4, 4]}},
        expected_checkpoint_sha256=hash_file(checkpoint),
        expected_repository_commit="EXPLICIT_DEVELOPMENT_FIXTURE_NO_HISTORICAL_COMMIT",
        development=True, device="cpu", torch_threads=1, heartbeat_seconds=30.,
        learning_enabled=False,
    ).validate()


def _check_review(report, expected_units):
    assert report["manifest"]["inspected_units"] == expected_units
    assert report["manifest"]["read_only_raw_evidence"] is True
    assert report["manifest"]["learning_launched"] is False
    assert report["manifest"]["final_aggregation_ready"] is False
    assert Path(report["report"]).is_file()
    assert zipfile.is_zipfile(report["diagnostic_zip"])
    with zipfile.ZipFile(report["diagnostic_zip"]) as bundle:
        names = bundle.namelist()
        assert any(name.startswith("analysis_manifest_") for name in names)
        assert any(name.startswith("endpoints_") for name in names)
        assert any(name.startswith("representative_traces/") and name.endswith(".npz") for name in names)
        for name in names:
            if name.startswith("representative_traces/") and name.endswith(".npz"):
                with np.load(bundle.open(name), allow_pickle=False) as trace:
                    assert trace["actions"].shape == (200, 1)
                    assert trace["observations"].shape == (201, 3)


def test_real_preflight_profile_first_continue_and_read_only_analysis(tmp_path, monkeypatch):
    config = _saved_development_config(tmp_path)
    input_before = _tree_hashes(config.source_dir)
    code_before, code_files = source_identity()
    imports = []
    original_load = campaign.load_subject

    def record_actual_load(*args, **kwargs):
        subject, manifest = original_load(*args, **kwargs)
        imports.append(bool(manifest["import_reused"]))
        return subject, manifest

    def forbid_native_preparation(*args, **kwargs):
        raise AssertionError("The selected QD campaign has no native learning prerequisite")

    monkeypatch.setattr(campaign, "load_subject", record_actual_load)
    monkeypatch.setattr(TrainingManager, "prepare", forbid_native_preparation)
    preflight = campaign.run(config)
    assert preflight["status"] == "ready_for_profile"
    assert preflight["subject"]["effective_architecture"]["ensemble_size"] == 2
    assert preflight["subject"]["effective_architecture"]["hidden_dim"] == 16
    assert preflight["subject"]["episode_horizon"] == 200
    assert preflight["subject"]["checkpoint_cfg_audit"]["status"] == "consistent"
    assert preflight["subject"]["checkpoint_cfg_audit"]["layout"] == "flat_pets_cfg"
    assert preflight["subject"]["checkpoint_cfg_audit"]["authority"] == "config.json:pets_cfg"
    assert preflight["controller_verification"]["action_equal"] is True
    plan = read_json(campaign.audit_root(config) / "preflight/workload_plan.json")
    assert len(plan["budget_table"]) == len(FRAMEWORKS) == 18
    assert [row["framework"] for row in plan["budget_table"] if row["selected"]] == ["QD-Testing"]
    assert plan["summary"]["unique_static_asset_ids"] == 0
    assert plan["summary"]["first_validation_static_assets"] == 0
    assert plan["summary"]["common_testing_physical_execution_upper_bound"] == 8
    assert plan["summary"]["independent_panel_validation_executions"] == 0
    assert all(row["selected"] is False and row["scheduled_stages"] == []
               for row in plan["native_dependency_bounds"])

    config.mode = "profile"
    profile = campaign.run(config)
    assert profile["status"] == "complete"
    assert profile["declared_budget"] == {"full_episodes": 2, "steps_per_episode": 200,
                                          "dynamics_updates_per_member": 2, "DDPM_updates": 8}
    assert profile["measurements"]["dynamics_updates_measured"] == 4
    assert profile["production_observations"] == 0 and profile["baseline_unchanged"]
    assert profile["measurements"]["clean_episode_seconds"] > 0
    assert profile["measurements"]["DDPM_update_seconds"] > 0
    # Force first campaign import to be fresh, then continuation to be reused.
    # Only this disposable test-owned cache is removed; saved input is immutable.
    shutil.rmtree(Path(config.local_work_root) / "staged_subject")
    config.mode = "validate_first"
    first = campaign.run(config)
    _check_review(first, 1)
    manifest_before = (config.result_root / "manifest.json").read_bytes()
    manifest = read_json(config.result_root / "manifest.json")
    assert "import_reused" not in manifest["historical_subject"]
    assert set(manifest["fixed_frameworks"]) == set(FRAMEWORKS)
    progress = read_json(config.result_root / "progress.json")
    assert len(progress["jobs"]) == 1
    rep1 = next(iter(progress["jobs"].values()))
    assert rep1["job"]["tester_rep"] == 1 and rep1["status"] == "complete"
    rep1_store_before = _tree_hashes(rep1["path"])
    assert imports[:3] == [False, True, False]

    # A read-only scheduling pass adds a second requested goal without executing
    # that method. Later framework selection must not erase this earlier goal.
    add_goal = copy.deepcopy(config)
    add_goal.frameworks = ("NR-RL",)
    add_goal.stages = ("review",)
    campaign.run(add_goal)
    inventory = read_json(config.result_root / "expected_units.json")
    assert len(inventory) == 20
    assert {job["framework"] for job in inventory} == {"QD-Testing", "NR-RL"}

    config.mode = "continue_campaign"
    continued = campaign.run(config)
    _check_review(continued, 2)
    assert imports[-1] is True
    assert (config.result_root / "manifest.json").read_bytes() == manifest_before
    assert _tree_hashes(rep1["path"]) == rep1_store_before
    inventory_after = read_json(config.result_root / "expected_units.json")
    assert {json.dumps(row, sort_keys=True) for row in inventory_after} == {json.dumps(row, sort_keys=True) for row in inventory}
    progress = read_json(config.result_root / "progress.json")
    assert len(progress["jobs"]) == 2
    assert {row["job"]["tester_rep"] for row in progress["jobs"].values()} == {1, 2}
    episodes = []
    for entry in progress["jobs"].values():
        directory = Path(entry["path"])
        metadata = read_json(directory / "commit_manifest.json")
        store = CommitStore(directory, metadata["identity"], read_only=True)
        rows = [row for row in store.records() if row.get("record_type") == "episode"]
        assert len(rows) == 4 and all(row["steps"] == 200 for row in rows)
        assert all(row["process_error"] is None and row["primary_endpoint_eligible"] for row in rows)
        assert len(list((directory / "sessions").glob("*.json"))) == 1
        episodes.extend(rows)
    assert len({row["episode_id"] for row in episodes}) == 8
    assert set(continued["endpoints"].charged_evaluation_executions) == {4}
    assert continued["manifest"]["status_counts"] == {"complete": 2, "not_started": 2}
    sensitivity = pd.read_csv(Path(continued["output_directory"]) / "threshold_sensitivity_rep_01_02.csv")
    assert set(sensitivity.eligible_trace_count) == {4}
    assert not (Path(config.project_root) / "agents/pets/pendulum/native_learning/training_index.json").exists()
    assert not (config.result_root / "independent_validation").exists()

    # analyze_only must work with an unavailable source and forbidden execution
    # entry points; guards observe prohibited calls without replacing analysis.
    def forbid_execution(*args, **kwargs):
        raise AssertionError("Read-only review attempted an execution/import/learning path")

    monkeypatch.setattr(campaign, "load_subject", forbid_execution)
    monkeypatch.setattr(campaign, "registry", forbid_execution)
    monkeypatch.setattr(TrainingManager, "__init__", forbid_execution)
    raw_before = _tree_hashes(config.result_root)
    review_config = copy.deepcopy(config)
    review_config.mode = "analyze_only"
    review_config.original_agents_root = str(tmp_path / "UNAVAILABLE_SOURCE")
    review_config.learning_enabled = True  # analysis remains inert regardless
    reviewed = campaign.run(review_config)
    _check_review(reviewed, 2)
    assert _tree_hashes(config.result_root) == raw_before

    # Independent-process analysis proves its module does not even import the
    # campaign, subject, environment runner, context or training implementation.
    separate_report = tmp_path / "standalone_analysis_result.json"
    script = r'''
import importlib.abc,json,pathlib,sys
denied={'pets_revision.training','pets_revision.campaign','pets_revision.subject','pets_revision.context','pets_revision.task'}
class DenyExecutionImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname in denied:raise AssertionError('Execution module imported by read-only analysis: '+fullname)
        return None
sys.meta_path.insert(0,DenyExecutionImports())
from pets_revision.analysis import analyze
result=analyze(sys.argv[1],sys.argv[2],repetitions=(1,2),bootstrap_resamples=20,permutation_resamples=20)
pathlib.Path(sys.argv[3]).write_text(json.dumps({'manifest':result['manifest'],'diagnostic_zip':result['diagnostic_zip'],'report':result['report'],'execution_modules_loaded':sorted(denied.intersection(sys.modules))}))
'''
    process = subprocess.run([sys.executable, "-c", script, str(config.result_root),
                              str(tmp_path / "standalone_reports"), str(separate_report)],
                             text=True, capture_output=True, timeout=60, check=False)
    assert process.returncode == 0, process.stdout + process.stderr
    standalone = read_json(separate_report)
    assert standalone["execution_modules_loaded"] == []
    assert standalone["manifest"]["learning_launched"] is False
    assert zipfile.is_zipfile(standalone["diagnostic_zip"])
    assert _tree_hashes(config.result_root) == raw_before
    assert _tree_hashes(config.source_dir) == input_before
    assert source_identity()[0] == code_before, "Source changed during frozen campaign acceptance"

    target = os.environ.get("PETS_CAMPAIGN_INTEGRATION_REPORT")
    if target:
        atomic_json(target, {
            "status": "passed", "scope": DEVELOPMENT_ID, "historical_checkpoint_loaded": False,
            "production_campaign_executed": False, "actual_saved_fixture_loaded": True,
            "embedded_checkpoint_cfg_audited": True, "external_configuration_retained": True,
            "fixture_architecture": {"ensemble_size": 2, "hidden_dim": 16},
            "fixture_planner": {"horizon": 3, "population": 24, "iterations": 2, "elite_fraction": .25},
            "full_episode_horizon": 200, "unique_physical_episodes": 10,
            "full_episode_environment_steps": 2000, "preflight_one_step_convention_checks": 1,
            "disposable_profile_episodes": 2, "profile_dynamics_updates": 4, "profile_DDPM_updates": 8,
            "executed_frameworks": ["QD-Testing"], "tester_repetitions": [1, 2], "per_rep_actual_episodes": 4,
            "all_five_modes_exercised": True, "native_learning_launched": False,
            "original_source_files_unchanged": True, "raw_evidence_analysis_unchanged": True,
            "frozen_manifest_stable_across_import_reuse": True, "actual_import_reuse_sequence": imports,
            "previous_goal_inventory_preserved_across_subset_selection": True,
            "completed_rep_not_reexecuted": True, "standalone_analysis_execution_module_imports": [],
            "diagnostic_zip_full_trace_verified": True, "final_aggregation_ready": False,
            "source_id": code_before, "source_files": code_files,
            "test_file_sha256": hash_file(Path(__file__)),
            "dependency_versions": {name: importlib.metadata.version(name)
                                    for name in ("torch", "gymnasium", "numpy", "pandas", "pytest")},
        })
