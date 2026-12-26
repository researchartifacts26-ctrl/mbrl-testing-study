"""Campaign/evidence integration with explicit MuZero development fixtures.

These checks execute the real vendored model and CartPole-v1 horizon of 500.
Small tester caps and fit updates keep development inexpensive. They are not
observations from the user's trained checkpoint or production repetitions.
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch

from cartpole_revision.analysis import review
from cartpole_revision.campaign import _engine_summary, build_plan, run, run_job
from cartpole_revision.config import Config, FRAMEWORKS
from cartpole_revision.environment import NativeAdapter
from cartpole_revision.frameworks.structural import make_engine
from cartpole_revision.native_learning import LearningSpec, NativeJobRunner
from cartpole_revision.storage import CommitStore, Heartbeat
from cartpole_revision.subject import restore_subject
from cartpole_revision.util import read_json, sha256, write_json
from test_structural_integration import fixture_network


def fixture_config(tmp_path, **kwargs):
    model, _ = fixture_network()
    source = tmp_path / "fixture_agents" / "muzero" / "cartpole"
    source.mkdir(parents=True)
    checkpoint = source / "model.checkpoint.zip"
    torch.save({"weights": model.state_dict(), "development_fixture": True}, checkpoint)
    return Config(
        original_agents_root=str(source.parent.parent),
        checkpoint_path=str(checkpoint),
        expected_checkpoint_sha256=sha256(checkpoint),
        project_root=str(tmp_path / "output"),
        local_work_root=str(tmp_path / "local"),
        study_id="development_fixture_not_production",
        **kwargs,
    )


def table(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def evidence_heads(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.glob("jobs/*/HEAD.json")}


def test_default_eighteen_framework_preflight_has_actual_native_workload_metadata(tmp_path):
    config = fixture_config(tmp_path)
    result = run(config)
    plan = result["plan"]
    assert result["status"] == "preflight_complete"
    assert {r["framework"] for r in plan["budget_table"]} == set(FRAMEWORKS)
    assert len(plan["native_plan"]) == 5
    assert plan["unique_training_jobs_count"] > 0
    assert plan["subject_metadata"]["strict_load"] is True
    assert plan["subject_metadata"]["historical_mcts_used"] is False
    assert plan["subject_metadata"]["import"]["sha256"] == config.expected_checkpoint_sha256
    assert len(result["report"]["component_checks"]) == 12
    assert all(r["not_production"] for r in result["report"]["component_checks"])
    assert not list(config.root.glob("jobs/*/HEAD.json"))
    assert not list(config.root.glob("assets/native/**/*.pt"))


def test_six_structural_jobs_commit_analysis_resume_without_reexecution(tmp_path):
    config = fixture_config(
        tmp_path,
        frameworks=("FS", "MDPMorph", "CureFuzz", "GMBT", "DLBT", "SBF"),
        controllers=("historical_head",), conditions=("clean",),
        repetitions=(1,), budget=8, prefix=4, stages=("testing",),
        commit_every_episodes=2,
        framework_settings={
            "CureFuzz": {"initial_cases": 2, "hidden_size": 8, "output_size": 8},
            "GMBT": {"initial_cases": 2, "normal_interval": 1, "generated_batch": 2,
                     "diffusion_steps": 4, "initial_fit_updates": 2, "fit_updates": 1,
                     "surrogate_updates": 2, "batch_size": 2},
            "DLBT": {"learning_episodes": 2, "setup_limit": 20, "goals": ["cart_left"]},
            "SBF": {"population": 2, "performance_prefix_step": 250},
        },
    )
    subject, metadata = restore_subject(config)
    plan = build_plan(config, subject, metadata)
    write_json(config.root / "workload_plan.json", plan)
    results = []
    with Heartbeat(config.root / "status/sessions/development.json", 60) as heartbeat:
        for job in plan["jobs"]:
            results.append(run_job(config, subject, job, heartbeat, time.monotonic() + 120))
    assert len(results) == 6
    heads = evidence_heads(config.root)
    stores = []
    for job in plan["jobs"]:
        folder = config.root / "jobs" / job["job_id"]
        store = CommitStore(folder, read_json(folder / "identity.json"), readonly=True)
        stores.append(store)
        rows = list(store.rows())
        assert len(rows) <= config.budget
        assert store.restore()["completed"]
        assert all(r["source_code_id"] == job["source_code_id"] for r in rows)
        assert all(r["scientific_id"] == config.scientific_id for r in rows)
        assert all(len(r["trace"]["states"]) == r["steps"] + 1 for r in rows)
        if job["framework"] == "FS":
            assert any(r["steps"] == 500 for r in rows)
        if job["framework"] in {"SBF", "DLBT", "FS", "MDPMorph"}:
            assert all(not r["common_endpoint_eligible"] for r in rows)
    exported = review(config.root, repetition=1, output_dir=config.root / "reviews/fixture", final=True)
    assert exported["integrity_issues"] == 0
    assert exported["committed_jobs"] == 6
    assert len(table(Path(exported["output_dir"]) / "summary.csv")) == 18
    metrics = {r["framework"]: r for r in table(Path(exported["output_dir"]) / "per_run_metrics.csv")}
    for name in ["FS", "MDPMorph", "SBF", "DLBT"]:
        assert metrics[name]["valid_common_episodes"] == "0"
        assert metrics[name]["task_failure_rate"] == ""
    assert int(metrics["CureFuzz"]["valid_common_episodes"]) > 0
    assert int(metrics["GMBT"]["valid_common_episodes"]) > 0
    assert metrics["DLBT"]["status"] == stores[[j["framework"] for j in plan["jobs"]].index("DLBT")].restore()["native_summary"]["status"]
    assert read_json(exported["manifest"])["source_state_mutated"] is False
    assert heads == evidence_heads(config.root)
    with Heartbeat(config.root / "status/sessions/development_resume.json", 60) as heartbeat:
        for job in plan["jobs"]:
            run_job(config, subject, job, heartbeat, time.monotonic() + 120)
        assert heartbeat.data["completed_episodes"] == 0
    assert heads == evidence_heads(config.root)


def test_session_pause_keeps_initial_native_state_and_continues(tmp_path):
    config = fixture_config(tmp_path, frameworks=("MDPMorph",), controllers=("historical_head",),
                            conditions=("clean",), repetitions=(1,), budget=4, prefix=2)
    subject, metadata = restore_subject(config)
    job = build_plan(config, subject, metadata)["jobs"][0]
    heartbeat = Heartbeat(config.root / "status/sessions/development_pause.json")
    result = run_job(config, subject, job, heartbeat, time.monotonic() - 1)
    assert result["status"] == "session_budget_reached"
    folder = config.root / "jobs" / job["job_id"]
    store = CommitStore(folder, read_json(folder / "identity.json"), readonly=True)
    assert len(list(store.rows())) == 0
    saved = store.restore()
    assert saved["closed_segment"] and not saved["completed"]
    result = run_job(config, subject, job, heartbeat, time.monotonic() + 120)
    resumed = CommitStore(folder, store.identity, readonly=True)
    assert result["executions"] == 4
    assert resumed.restore()["totals"]["timing_gap"] is False
    assert len({r["episode_id"] for r in resumed.rows()}) == 4


def test_native_status_distinguishes_unsupported_goal_from_decided_goal():
    engine = make_engine("DLBT", {"budget": 10, "goals": ["angle_right"]}, np.random.default_rng(4))
    engine.stop_reason = "all_goals_decided_or_unsupported"
    engine.goal_decisions = {"angle_right": {"status": "inconclusive", "reason": "no_learned_target_support"}}
    assert engine.summary()["status"] == "inconclusive"
    assert _engine_summary(engine)["status"] == "inconclusive"
    engine.goal_decisions = {"angle_right": {"status": "different", "decision": {"native_alarm": True}}}
    assert engine.summary()["status"] == "complete"
    assert _engine_summary(engine)["status"] == "complete"
    assert engine.summary()["non_rejection_is_equivalence"] is False
    sbf = make_engine("SBF", {"budget": 10}, np.random.default_rng(4))
    sbf.stop_reason = "reference_not_found_within_declared_DFS_budget"
    assert sbf.summary()["status"] == "inconclusive"
    assert sbf.summary()["reference_found"] is False


def test_actual_native_adapter_selfplay_updates_clone_with_real_mcts_targets(tmp_path):
    config = fixture_config(tmp_path)
    subject, _ = restore_subject(config)
    base_weights = {name: value.detach().clone() for name, value in subject.model.state_dict().items()}
    adapter = NativeAdapter(subject, config)
    spec = LearningSpec(
        checkpoint_sha256=subject.checkpoint_sha, controller_id=adapter.controller_id,
        source_hash=adapter.source_hash, seed=731, episodes=2, updates_per_episode=1,
        batch_size=2, unroll_steps=2, td_steps=2, min_replay_episodes=1,
        support_size=subject.support_size,
    )
    runner = NativeJobRunner(adapter, tmp_path / "actual_native_fixture")
    result = runner.run(spec)
    assert result["completed_episodes"] == 2 and result["completed_updates"] == 2
    assert result["environment_steps"] > 0
    traces = list(runner.traces(spec.training_id))
    assert len(traces) == 2
    for record in traces:
        episode = record["true"]
        assert 1 <= len(episode["actions"]) <= 500
        assert len(episode["states"]) == len(episode["actions"]) + 1
        assert episode["terminated"][-1] or episode["truncated"][-1]
        policies = np.asarray(episode["policies"])
        assert np.allclose(policies.sum(1), 1)
        assert np.allclose(policies * 25, np.rint(policies * 25))
        assert np.array_equal(episode["environment_rewards"], episode["rewards"])
    assert any(not torch.equal(base_weights[name], value)
               for name, value in result["model"].state_dict().items())
    assert all(torch.equal(base_weights[name], value)
               for name, value in subject.model.state_dict().items())
