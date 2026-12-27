"""Analysis integrity and scientific-unit tests, using development evidence."""
import json
import copy
import gzip
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from cartpole_revision.analysis import (review,apfd_metrics,paired_exact_sign_flip,holm_adjust,
                                        aggregate_statistics,_distance_groups,native_truth_summary)
from cartpole_revision.storage import CommitStore
from cartpole_revision.util import write_json,sha256,digest,canonical


def row(i,failure=False,start=None):
    start=start or [0.,0.,0.,0.]
    end=[0.,0.,.3 if failure else .01,0.]
    return {"episode_id":f"episode_{i}","request":{"request_id":f"request_{i}","start":start,"seed":i,"role":"search","elapsed_steps":0},
            "return":2. if failure else 500.,"failure":failure,"physical_failure":failure,"success":not failure,
            "failure_labels":["pole_fall_right"] if failure else ["survival_success","time_limit_truncation"],
            "independent_truth":{"failure":failure},"oracle_agrees_with_independent_truth":True,
            "common_endpoint_eligible":True,"charged_physical_executions":1,
            "initial_snapshot":{"physical_state":start},"trace":{"states":[start,end],"actions":[1],"rewards":[1]},
            "activation":{"component_calls":{"initial":1,"recurrent":0},"internal_changes":{}},
            "cost":{"execution_wall_seconds":2.,"agent_inference_seconds":1.2,"environment_seconds":.3,
                    "setup_generation_seconds":0.,"other_execution_seconds":.5}}


def ident(name="QD-Testing",rep=1):
    return {"framework":name,"tester_rep":rep,"controller":"historical_head","condition":"clean",
            "subject_id":"fixture_subject","scientific_id":"fixture_protocol","comparison_group":"standard_reset_full_episode",
            "independent_tester_trials":True}


def snapshot_tree(root):
    return {str(p.relative_to(root)):(sha256(p),p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_review_is_read_only_and_does_not_turn_pending_into_zero(tmp_path):
    root=tmp_path/"study";output=tmp_path/"review"
    store=CommitStore(root/"jobs"/"job_1",ident())
    store.commit([row(1),row(2,True)],{"status":"complete","engine":{"native_decisions":[]}},
                 timings={"segment_wall_seconds":4.5,"timing_complete":True},status="complete")
    write_json(root/"workload_plan.json",{"jobs":[{"job_id":"job_1","identity":ident()},
                      {"job_id":"job_2","identity":ident("Indago"),"status":"blocked_missing_artifact","reason":"matching learning history absent"}]})
    before=snapshot_tree(root)
    result=review(root,repetition=1,output_dir=output)
    assert before==snapshot_tree(root)
    assert result["committed_jobs"]==1 and result["unique_physical_executions"]==2
    metrics=pd.read_csv(output/"per_run_metrics.csv")
    assert metrics.iloc[0].task_failure_rate==.5
    assert metrics.iloc[0].tests_to_first_verified_failure==2
    assert pd.isna(metrics.iloc[0].APFD) and pd.isna(metrics.iloc[0].APFDc)
    summary=pd.read_csv(output/"summary.csv");assert len(summary)==18
    assert pd.isna(summary.loc[summary.framework=="Indago","mean_failure_rate"].iloc[0])
    assert Path(result["diagnostic_zip"]).is_file() and (output/"report.html").is_file()
    manifest=json.loads((output/"manifest.json").read_text())
    assert manifest["selected_tester_repetition"]==1 and not manifest["source_state_mutated"]


def test_no_failure_is_censored_and_incomplete_episode_excluded(tmp_path):
    root=tmp_path/"study";store=CommitStore(root/"jobs"/"a",ident())
    incomplete=row(2);incomplete["success"]=False
    store.commit([row(1),incomplete],{"status":"running"})
    review(root,output_dir=tmp_path/"review")
    m=pd.read_csv(tmp_path/"review/per_run_metrics.csv").iloc[0]
    assert m.valid_common_episodes==1 and m.task_failure_rate==0
    assert m.ttf_censored and pd.isna(m.tests_to_first_verified_failure)
    assert not m.job_active_timing_complete


def test_exact_failing_configs_are_not_failing_episode_count(tmp_path):
    root=tmp_path/"study";s=CommitStore(root/"jobs/a",ident())
    s.commit([row(1,True),row(2,True)],{"status":"complete"})
    review(root,output_dir=tmp_path/"r")
    m=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert m.common_physical_failures==2 and m.exact_distinct_failing_configurations==1
    assert m.semantic_final_state_groups==1


def test_corrupted_historical_chunk_cannot_produce_valid_metrics(tmp_path):
    root=tmp_path/"study";s=CommitStore(root/"jobs/a",ident())
    s.commit([row(1)],{"status":"running"})
    first=next((root/"jobs/a/chunks").glob("*"))
    s.commit([row(2)],{"status":"complete"})
    first.write_bytes(b"0"*first.stat().st_size)
    result=review(root,output_dir=tmp_path/"r")
    assert result["integrity_issues"]==1 and result["committed_jobs"]==0


def test_exact_duplicate_execution_deduplicated_and_conflict_rejected(tmp_path):
    root=tmp_path/"study";s=CommitStore(root/"jobs/a",ident())
    r=row(1);s.commit([r],{"status":"running"});s.commit([r],{"status":"complete"})
    review(root,output_dir=tmp_path/"r")
    m=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert m.committed_rows==1 and m.duplicate_rows_removed==1
    altered=dict(r,return_value=888);s.commit([altered],{"status":"complete"})
    result=review(root,output_dir=tmp_path/"r2");assert result["committed_jobs"]==0


def test_analysis_does_not_include_unrelated_export_directory_files(tmp_path):
    root=tmp_path/"study";root.mkdir();out=tmp_path/"r";out.mkdir();(out/"unrelated_secret.txt").write_text("do not package")
    review(root,output_dir=out)
    manifest=json.loads((out/"manifest.json").read_text())
    assert "unrelated_secret.txt" not in [x["filename"] for x in manifest["exports"]]


def test_apfd_requires_valid_catalogue_and_uses_cost_formula():
    v={"independent_fault_truth":True,"ordered_tests_match":True,"detections_are_fault_specific":True}
    m=[[True,False],[False,True],[False,False]]
    assert apfd_metrics(m,["f1","f2"],["t1","t2","t3"])["APFD"] is None
    x=apfd_metrics(m,["f1","f2"],["t1","t2","t3"],[1,3,2],v)
    assert x["APFD"]==pytest.approx(2/3) and x["APFDc"]==pytest.approx(.75)
    y=apfd_metrics([[True,False]],["f1","f2"],["t1"],[1],v)
    assert y["APFD"] is None and y["fault_coverage"]==.5
    with pytest.raises(ValueError):apfd_metrics([[1,0]],["f1","f2"],["t1"],[1],v)


def test_sign_flip_and_holm_are_exact():
    x=paired_exact_sign_flip([1]*10,[0]*10)
    assert x["p_value"]==pytest.approx(2/1024)
    assert paired_exact_sign_flip([1,1],[1,1])["p_value"]==1
    assert holm_adjust([.01,.04,.03])==pytest.approx([.03,.06,.06])


def stat_rows(paired=False):
    rows=[]
    for f,offset in [("QD-Testing",0),("MDPFuzz",.2),("Indago",.4)]:
        for rep in range(1,11):
            rows.append({**ident(f,rep),"task_failure_rate":offset+rep*.01,"scientifically_complete":True,
                         "paired_block_id":f"block{rep}" if paired else None,"pairing_verified":paired})
    return rows


def test_same_rep_labels_do_not_imply_pairing_and_all_methods_tested():
    result=aggregate_statistics(stat_rows(),final=True)
    assert any(r["test"]=="Kruskal-Wallis" for r in result)
    pairs=[r for r in result if r["test"]=="Mann-Whitney-U"]
    assert len(pairs)==3 and all(r["family_size"]==3 for r in pairs)
    assert not any(r["test"] in {"Friedman","paired_exact_sign_flip"} for r in result)


def test_friedman_only_with_verified_complete_paired_blocks():
    result=aggregate_statistics(stat_rows(True),final=True)
    assert any(r["test"]=="Friedman" for r in result)
    assert len([r for r in result if r["test"]=="paired_exact_sign_flip"])==3
    result=aggregate_statistics(stat_rows(),final=False)
    assert not any(r.get("p_value") is not None for r in result)


def test_missing_expected_framework_blocks_selective_final_tests():
    result=aggregate_statistics(stat_rows(),final=True,
                                 expected_frameworks={"standard_reset_full_episode":["QD-Testing","MDPFuzz","Indago","STARLA"]})
    assert not any(r.get("p_value") is not None for r in result)
    assert any(r.get("inference_status")=="pending_all_comparable_frameworks" for r in result)


def test_distance_grouping_order_independent():
    x=[[0,0,0,0],[.1,0,0,0],[.2,0,0,0],[2,0,0,0]]
    assert _distance_groups(x)==_distance_groups(list(reversed(x)))==2


def test_clean_task_success_does_not_make_unrelated_statistical_alarm_false_positive():
    records=[{"framework":"AdaStop","unit":"distribution_comparison","claim":"return_laws_differ",
              "native_alarm":True,"independent_truth":False,"truth_unit":"task_episode","truth_claim":"episode_failed"},
             {"framework":"pi-Fuzz","unit":"relaxation_case","claim":"avoidable_failure","native_alarm":True,
              "independent_truth":True,"truth_unit":"relaxation_case","truth_claim":"avoidable_failure"}]
    summary=native_truth_summary(records)
    ada=next(r for r in summary if r["framework"]=="AdaStop")
    assert ada["false_positive_denominator"]==0 and ada["false_positive_rate"] is None
    pi=next(r for r in summary if r["framework"]=="pi-Fuzz")
    assert pi["tp"]==1 and pi["false_positive_denominator"]==0


def test_formal_property_executions_never_become_generic_fr(tmp_path):
    root=tmp_path/"study";identity={**ident("FS"),"native_unit":"formal_property_cases"}
    s=CommitStore(root/"jobs/a",identity);s.commit([row(1,True)],{"status":"complete"})
    review(root,output_dir=tmp_path/"r")
    m=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert pd.isna(m.task_failure_rate) and m.native_physical_failure_yield==1
    assert m.exact_distinct_failing_configurations==0 and m.native_exact_distinct_failing_configurations==1


def test_duplicate_export_not_an_extra_tester_repetition(tmp_path):
    root=tmp_path/"study"
    a=CommitStore(root/"jobs/a",ident());a.commit([row(1)],{"status":"complete"})
    b=CommitStore(root/"jobs/b",ident());b.commit([row(2)],{"status":"complete"})
    result=review(root,output_dir=tmp_path/"r")
    assert result["committed_jobs"]==1 and result["integrity_issues"]==1


def test_native_scientific_summary_overrides_scheduler_budget_complete(tmp_path):
    root=tmp_path/"study";s=CommitStore(root/"jobs/a",ident("SBF"))
    s.commit([row(1)],{"completed":True,"engine":{"status":"complete"},
                      "native_summary":{"status":"inconclusive","reason":"no DFS reference"}},status="complete")
    review(root,output_dir=tmp_path/"r")
    m=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert m.status=="inconclusive" and not m.scientifically_complete


def confirmation_asset(root,faulty,inherited=False):
    """Development-only immutable evidence in the production receipt schema."""
    faulty.update(condition="reward_sign",subject_id="fixture_subject",controller_id="fixture_controller",
                  oracle_id="fixture_oracle",source_code_id="fixture_source",fault_instance_id="seeded_reward_sign")
    faulty["activation"]["internal_changes"]={"reward":{"changed":True}}
    request={k:v for k,v in faulty["request"].items() if k not in {"request_id","role","dataset_split_id","parent_index","source_request_id"}}
    identity={"subject_id":faulty["subject_id"],"controller_id":faulty["controller_id"],"oracle":faulty["oracle_id"],
              "source_code_id":faulty["source_code_id"],"clean_request":request}
    aid=digest(identity);directory=root/"assets/counterfactual_controls";directory.mkdir(parents=True,exist_ok=True)
    clean=row(1000+request["seed"],inherited,start=request["start"])
    clean.update(condition="clean",subject_id=faulty["subject_id"],controller_id=faulty["controller_id"],oracle_id=faulty["oracle_id"],
                 request={**request,"request_id":aid,"role":"independent_confirmation","dataset_split_id":"generated_failure_confirmation"})
    evidence=directory/(aid+".json.gz");evidence.write_bytes(gzip.compress(canonical(clean),mtime=0))
    manifest=directory/(aid+".json")
    write_json(manifest,{"artifact_id":aid,"identity":identity,"sha256":sha256(evidence),"bytes":evidence.stat().st_size,
                         "physical_executions":1,"cost":clean["cost"],"producer_framework":"QD-Testing","producer_job_id":"a"})
    confirmation={"status":"inherited_failure" if inherited else "verified_induced_failure", "induced_failure":not inherited,
                  "inherited_failure":inherited,"independent_truth":not inherited,"internal_changed":True,
                  "matched_initial_state":True,"validation_excluded_from_search_feedback":True,
                  "fault_instance_id":faulty["fault_instance_id"],"fault_type":"reward","mbrl_specific":True,
                  "clean_episode_id":clean["episode_id"],"clean_artifact_id":aid,
                  "evidence_path":str(evidence.relative_to(root)),"manifest_path":str(manifest.relative_to(root))}
    faulty["counterfactual_confirmation"]=confirmation
    return confirmation,evidence,manifest


def test_seeded_fault_discovery_separates_repeated_induced_inherited_and_unresolved(tmp_path):
    root=tmp_path/"study";identity={**ident(),"condition":"reward_sign"}
    first=row(1,True);confirmation_asset(root,first)
    repeated=copy.deepcopy(first);repeated["episode_id"]="another_failure";repeated["request"]["request_id"]="another_request"
    inherited=row(3,True);confirmation_asset(root,inherited,True)
    unresolved=row(4,True);unresolved.update(condition="reward_sign",fault_instance_id="seeded_reward_sign")
    store=CommitStore(root/"jobs/a",identity);store.commit([first,repeated,inherited,unresolved],{"status":"complete"})
    result=review(root,output_dir=tmp_path/"r")
    data=pd.read_csv(tmp_path/"r/fault_discovery.csv").iloc[0]
    assert data.distinct_seeded_faults_discovered==1 and data.distinct_seeded_fault_ids_observed==1
    assert data.verified_induced_failure_confirmations==2 and data.inherited_failure_confirmations==1
    assert data.unresolved_failure_confirmations==1 and data.fault_condition_failure_executions==4
    assert data.fault_type=="reward" and data.mbrl_specific
    assert result["integrity_issues"]==0
    representatives=json.loads(gzip.decompress((tmp_path/"r/representative_traces.json.gz").read_bytes()))
    pairs=[r for r in representatives if r["kind"]=="generated_failure_confirmation_pair"]
    assert {r["confirmation"]["status"] for r in pairs}=={"verified_induced_failure","inherited_failure"}
    assert all(r["clean"]["initial_snapshot"]==r["faulty"]["initial_snapshot"] for r in pairs)


def test_counterfactual_shared_cost_and_manifest_read_are_not_multiplied_by_consumers(tmp_path,monkeypatch):
    import cartpole_revision.analysis as analysis
    root=tmp_path/"study";first=row(1,True);_,_,manifest=confirmation_asset(root,first)
    second=copy.deepcopy(first);second["episode_id"]="consumer_b";second["request"]["request_id"]="consumer_b"
    for job,framework,evidence in [("a","QD-Testing",first),("b","MDPFuzz",second)]:
        store=CommitStore(root/"jobs"/job,{**ident(framework),"condition":"reward_sign"})
        store.commit([evidence],{"status":"complete"})
    reads=[];original=analysis.read_json
    def counted(path):
        if Path(path)==manifest:reads.append(path)
        return original(path)
    monkeypatch.setattr(analysis,"read_json",counted)
    before=snapshot_tree(root);review(root,output_dir=tmp_path/"r")
    assert before==snapshot_tree(root) and len(reads)==1
    costs=pd.read_csv(tmp_path/"r/costs.csv");controls=costs[costs.scope=="unique_generated_failure_confirmation"]
    assert len(controls)==1 and controls.seconds.iloc[0]==2 and controls.physical_executions.iloc[0]==1
    discovery=pd.read_csv(tmp_path/"r/fault_discovery.csv")
    assert discovery.distinct_seeded_faults_discovered.tolist()==[1,1]


def test_corrupted_counterfactual_or_inherited_trace_cannot_establish_discovery(tmp_path):
    root=tmp_path/"study";failed=row(1,True);confirmation,evidence,_=confirmation_asset(root,failed,True)
    # A claimed induced result does not override independent clean failure truth.
    confirmation.update(status="verified_induced_failure",induced_failure=True,independent_truth=True,inherited_failure=False)
    store=CommitStore(root/"jobs/a",{**ident(),"condition":"reward_sign"});store.commit([failed],{"status":"complete"})
    review(root,output_dir=tmp_path/"r")
    d=pd.read_csv(tmp_path/"r/fault_discovery.csv").iloc[0]
    assert d.distinct_seeded_faults_discovered==0 and d.unresolved_failure_confirmations==1
    payload=evidence.read_bytes();evidence.write_bytes(b"!"+payload[1:])
    result=review(root,output_dir=tmp_path/"r2")
    d=pd.read_csv(tmp_path/"r2/fault_discovery.csv").iloc[0]
    assert d.distinct_seeded_faults_discovered==0 and d.unresolved_failure_confirmations==1
    assert result["integrity_issues"]==1


def test_native_exact_identity_preserves_distinct_setup_inputs_and_compact_costs(tmp_path,monkeypatch):
    import cartpole_revision.analysis as analysis
    root=tmp_path/"study";a=row(1,True);b=row(2,True)
    a["request"]["setup_policy"]={"target":"left"};b["request"]["setup_policy"]={"target":"right"}
    store=CommitStore(root/"jobs/a",{**ident("SBF"),"native_unit":"controlled_setup_sequence"})
    store.commit([a,b],{"status":"complete"})
    directory=root/"assets/native/assays/example/cusum";directory.mkdir(parents=True)
    raw=directory/"episode_0000.json";raw.write_text("full arrays intentionally not loaded for cost export")
    write_json(directory/"episode_0000.cost.json",{"artifact_id":"cusum_control","physical_executions":1,"exclusive_wall_seconds":3.25})
    original=analysis.read_json
    def cost_only(path):
        assert Path(path)!=raw,"A compact receipt must prevent full-trace parsing during cost-only review"
        return original(path)
    monkeypatch.setattr(analysis,"read_json",cost_only)
    review(root,output_dir=tmp_path/"r")
    metric=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert metric.native_exact_distinct_failing_configurations==2 and metric.exact_distinct_failing_configurations==0
    costs=pd.read_csv(tmp_path/"r/costs.csv");receipts=costs[costs.scope=="unique_native_dataset_collection"]
    assert len(receipts)==1 and receipts.seconds.iloc[0]==3.25


def test_audited_recovery_preserves_unknown_time_after_closed_complete_commit(tmp_path):
    root=tmp_path/"study";directory=root/"jobs/a";store=CommitStore(directory,ident())
    store.commit([row(1)],{"status":"complete","closed_segment":True,"completed":True},
                 timings={"segment_id":"saved_segment","segment_wall_seconds":3.5,"timing_complete":True})
    write_json(directory/"recovery/restore.json",{"reason":"rejected later commit; restored verified previous pointer",
        "recovered_sequence":1,"timing_gap":True,"unknown_lost_active_seconds":None,
        "repeated_work":"requests after restored committed engine/RNG boundary"})
    before=snapshot_tree(root);review(root,output_dir=tmp_path/"r")
    assert before==snapshot_tree(root)
    metric=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
    assert metric.scientifically_complete and metric.recovery_timing_gap
    assert not metric.job_active_timing_complete and metric.observed_job_active_seconds_lower_bound==3.5
    costs=pd.read_csv(tmp_path/"r/costs.csv")
    unknown=costs[costs.scope=="job_recovery_unknown_time"].iloc[0]
    assert pd.isna(unknown.seconds) and not unknown.timing_complete
    notes=pd.read_csv(tmp_path/"r/integrity.csv")
    assert "audited_recovery_timing_gap" in notes.severity.tolist()


def test_partial_native_costs_are_superseded_once_and_timing_gaps_remain(tmp_path):
    root=tmp_path/"study";native=root/"assets/native"
    identity={"model_id":"fixture_native_model","cases":[1,2]};aid=digest(identity)
    directory=native/"evaluations/in_progress"/aid;directory.mkdir(parents=True)
    case=directory/"case_00000.json";write_json(case,row(1))
    progress={"identity":identity,"artifact_id":aid,"cases":[{"index":0,"sha256":sha256(case)}],
              "status":"paused_session_budget","completed_cases":1,"planned_cases":2,
              "observed_wall_seconds_lower_bound":2.3,"timing_gap":True}
    write_json(directory/"progress.json",progress)
    training=native/"training/training_fixture"
    first={"training_id":"training_fixture","cost_segment_id":"segment_one","complete":False,
           "missing_active_time_possible":True,"observed_wall_seconds_lower_bound":10.,
           "persistence_seconds_observed":.2,"load_prepare_seconds_observed":.3,
           "learning_seconds_observed":{"self_play":7.,"optimization":1.}}
    write_json(training/"cost_segments/segment_one.json",first)
    write_json(training/"latest_invocation.json",first)
    before=snapshot_tree(root);review(root,output_dir=tmp_path/"partial")
    assert before==snapshot_tree(root)
    costs=pd.read_csv(tmp_path/"partial/costs.csv")
    partial=costs[costs.scope=="unique_native_evaluation_in_progress"].iloc[0]
    assert partial.physical_executions==1 and partial.seconds==2.3 and not partial.timing_complete
    assert len(costs[costs.scope=="native_evaluation_case_child"])==1
    train=costs[costs.scope=="unique_native_training_invocation"]
    assert len(train)==1 and train.seconds.iloc[0]==10 and not train.timing_complete.iloc[0]
    # Publishing the canonical receipt supersedes still-present progress/cases.
    # A saved timing gap must survive that publication rather than becoming a
    # fully timed suite simply because the aggregate wall value is finite.
    raw=native/"evaluations"/(aid+".json");write_json(raw,{"identity":identity,"rows":[row(1),row(2)]})
    write_json(native/"evaluations"/(aid+".cost.json"),{"identity":identity,"artifact_id":aid,
        "physical_executions":2,"exclusive_wall_seconds":5.,"cost":{"timing_gap":True,"wall_is_lower_bound":True},
        "evidence_sha256":sha256(raw),"evidence_bytes":raw.stat().st_size})
    second={**first,"cost_segment_id":"segment_two","complete":True,"missing_active_time_possible":False,
            "observed_wall_seconds_lower_bound":8.,"learning_seconds_observed":{"self_play":5.,"optimization":1.}}
    write_json(training/"cost_segments/segment_two.json",second);write_json(training/"latest_invocation.json",second)
    write_json(training/"completed.json",{"training_id":"training_fixture","exclusive_cost":{"self_play":12.,"optimization":2.},
                                          "invocation_cost":second})
    write_json(training/"recovery/interrupted.json",{"training_id":"training_fixture","timing_gap":True,
        "reason":"interrupted invocation resumed at committed state","missing_active_seconds":None})
    review(root,output_dir=tmp_path/"complete")
    costs=pd.read_csv(tmp_path/"complete/costs.csv")
    final=costs[costs.scope=="unique_native_evaluation"]
    assert len(final)==1 and final.physical_executions.iloc[0]==2 and not final.timing_complete.iloc[0]
    assert not (costs.scope=="unique_native_evaluation_in_progress").any()
    assert not (costs.scope=="native_evaluation_case_child").any()
    train=costs[costs.scope=="unique_native_training_invocation"]
    assert len(train)==2 and train.seconds.sum()==18
    cumulative=costs[costs.scope=="native_training_cumulative_reconciliation"]
    assert len(cumulative)==2 and not cumulative.physical_execution_cost.any()
    unknown=costs[costs.scope=="native_training_recovery_unknown_time"].iloc[0]
    assert pd.isna(unknown.seconds) and not unknown.timing_complete


@pytest.mark.parametrize("framework",["GMBT","CureFuzz"])
def test_real_tensor_tester_projection_reviews_without_pickle_restore_or_torch_import(tmp_path,monkeypatch,framework):
    """Actual tester tensors/optimizers; physical trace inputs are explicit fixtures."""
    import subprocess
    import sys
    import torch
    import cartpole_revision.analysis as analysis
    import cartpole_revision.storage as storage
    from cartpole_revision.frameworks.structural import make_engine
    settings={"budget":3,"initial_cases":2,"normal_interval":1,"generated_batch":1,
              "diffusion_steps":2,"initial_fit_updates":1,"fit_updates":1,"surrogate_updates":1,"batch_size":2}
    if framework=="CureFuzz":settings={"budget":2,"initial_cases":1,"hidden_size":8,"output_size":8}
    previous_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        engine=make_engine(framework,settings,np.random.default_rng(31));executions=[]
        while not engine.done:
            request=engine.ask()[0];evidence=row(len(executions)+1,len(executions)==0,request["start"])
            evidence["request"]=request;engine.tell([evidence]);executions.append(evidence)
        full={"engine":engine.state_dict(),"native_summary":engine.summary(),"native_results":engine.native_results,
              "completed":True,"closed_segment":True,"global_rng":{"torch":torch.get_rng_state()},
              "model":engine.optimizer.state_dict(),"totals":{"charged_physical_executions":len(executions)}}
        def has_tensor(value):
            if torch.is_tensor(value):return True
            if isinstance(value,dict):return any(has_tensor(v) for v in value.values())
            if isinstance(value,(list,tuple)):return any(has_tensor(v) for v in value)
            return False
        assert has_tensor(full["engine"]["objects"]) and engine.optimizer.state_dict()["state"]
        root=tmp_path/"study";identity=ident(framework);store=CommitStore(root/"jobs/a",identity)
        store.commit(executions,full,status="complete",timings={"segment_wall_seconds":3.,"timing_complete":True})
        assert has_tensor(store.restore()["engine"]["objects"])  # exact resume is unchanged
        projection=store.analysis_state()
        assert "objects" not in projection["engine"] and "rng_state" not in projection["engine"]
        assert "global_rng" not in projection and "model" not in projection
        assert analysis._native_decisions(projection)==analysis._native_decisions(full)
        expected=analysis._job_metrics(executions,identity,"a",full,store.manifests())[0]
        def forbidden(*args,**kwargs):raise AssertionError("Read-only review must not deserialize Python/Torch resume state")
        monkeypatch.setattr(CommitStore,"restore",forbidden);monkeypatch.setattr(storage.pickle,"loads",forbidden)
        before=snapshot_tree(root);result=review(root,output_dir=tmp_path/"r")
        assert before==snapshot_tree(root) and result["integrity_issues"]==0
        actual=pd.read_csv(tmp_path/"r/per_run_metrics.csv").iloc[0]
        for field in ("status","valid_common_episodes","native_physical_failure_executions",
                      "native_exact_distinct_failing_configurations","invalid_generation_attempts"):
            assert actual[field]==expected[field]
        if framework=="GMBT":
            # A fresh process has no Torch already cached. Reject any attempted
            # Torch import as well as both pickle and CommitStore restore calls.
            script='''import builtins,sys,pickle
original_import=builtins.__import__
def guarded(name,*args,**kwargs):
    if name=="torch" or name.startswith("torch."):raise AssertionError("Torch import attempted during lightweight review")
    return original_import(name,*args,**kwargs)
builtins.__import__=guarded
sys.path.insert(0,sys.argv[3])
from cartpole_revision.storage import CommitStore
def forbidden(*args,**kwargs):raise AssertionError("Resume deserialization attempted")
pickle.loads=forbidden
CommitStore.restore=forbidden
from cartpole_revision.analysis import review
r=review(sys.argv[1],output_dir=sys.argv[2])
assert r["committed_jobs"]==1 and r["integrity_issues"]==0
assert "torch" not in sys.modules
'''
            completed=subprocess.run([sys.executable,"-c",script,str(root),str(tmp_path/"fresh_process_review"),
                                      str(Path(analysis.__file__).resolve().parents[1])],capture_output=True,text=True,timeout=30)
            assert completed.returncode==0,completed.stderr
    finally:torch.set_num_threads(previous_threads)


def test_projection_is_hash_bound_and_legacy_review_never_unpickles(tmp_path,monkeypatch):
    import cartpole_revision.storage as storage
    root=tmp_path/"study";directory=root/"jobs/a";store=CommitStore(directory,ident())
    store.commit([row(1)],{"status":"complete","engine":{"status":"complete","invalid_generated":4},"global_rng":{"omitted":True}})
    projected_path=directory/store.head["manifest"]["analysis_state_path"]
    payload=projected_path.read_bytes();projected_path.write_bytes(payload+b" ")
    with pytest.raises(storage.ConflictError):store.analysis_state()
    projected_path.write_bytes(payload)
    manifest=copy.deepcopy(store.head["manifest"]);manifest["schema_version"]=1
    projection_path=manifest.pop("analysis_state_path")
    manifest["files"]=[f for f in manifest["files"] if f["path"]!=projection_path]
    commit_path=directory/"commits"/store.head["commit_file"];write_json(commit_path,manifest)
    write_json(directory/"HEAD.json",{"commit_file":store.head["commit_file"],"sha256":sha256(commit_path)})
    def forbidden(*args,**kwargs):raise AssertionError("Legacy review must not invoke pickle fallback")
    monkeypatch.setattr(CommitStore,"restore",forbidden);monkeypatch.setattr(storage.pickle,"loads",forbidden)
    legacy=CommitStore(directory,ident(),readonly=True)
    with pytest.raises(storage.AnalysisStateUnavailable):legacy.analysis_state()
    result=review(root,output_dir=tmp_path/"r")
    assert result["committed_jobs"]==0
    statuses=pd.read_csv(tmp_path/"r/completeness.csv")
    assert statuses.status.tolist()==["unsupported_analysis_state_schema"]
