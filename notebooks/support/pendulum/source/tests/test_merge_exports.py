"""Synthetic durable evidence tests: no environment or learner execution."""
from __future__ import annotations
import copy
import io
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from pets_revision import persistence as p
from pets_revision.config import FRAMEWORKS, StudyConfig
from pets_revision.util import EvidenceError, atomic_bytes, atomic_json, digest, hash_file, read_json


STUDY="synthetic_export_protocol_only"


def _manifest():
    scientific={"development":True,"thresholds":[-400.,-350.,-300.,-250.]}
    files={"synthetic_only.py":"never_an_actual_source_or_subject"}
    return {"schema":"pets_study_v3","study_id":STUDY,"source_files":files,
            "source_id":digest(files),"scientific_config":scientific,
            "scientific_config_id":digest(scientific),"worker_count":1,
            "training_worker_id":0,"fixed_frameworks":FRAMEWORKS,"subject_id":"development_only"}


def _job(rep=1,framework="QD-Testing",stage="testing"):
    return {"framework":framework,"condition":"clean","tester_rep":rep if stage=="testing" else None,
            "training_block":rep if stage=="native_block" else None,"stage":stage}


def _store(directory,identity,*,status="complete",return_value=-10.,notes=(),final=True):
    store=p.CommitStore(directory,identity,owner="worker_0")
    # Explicitly synthetic evidence for serialization/integrity tests only.
    trace={"actions":np.zeros((200,1),np.float32),"observations":np.tile([1.,0.,0.],(201,1)),
           "rewards":np.full(200,return_value/200),"base_rewards":np.full(200,return_value/200)}
    eid=digest([identity,return_value])
    pointer=store.save_trace(trace,eid)
    row={"record_type":"episode","episode_id":eid,"trace_id":eid,"request_id":eid,
         "scope_index":0,"budget_scope":"evaluation","steps":200,"return":return_value,
         "task_return":return_value,"failure":return_value<=-300,"primary_endpoint_eligible":False,
         "trace":pointer,"wall_seconds":1.,"subject_id":"development_only","input_id":"synthetic",
         "semantic_group":"synthetic","role":"synthetic_serialization_fixture",
         "taxonomy_labels":[],"process_error":None}
    store.append(row)
    for note in notes:store.append({"record_type":"note",**note})
    if final:
        store.append({"record_type":"method_summary","status":status,"summary":{"status":status,
                     "synthetic_protocol_test":True}},complete=status=="complete")
    return store


def _export(root,*,job=None,nested=False,status="complete",final=True,notes=(),return_value=-10.):
    root=Path(root);manifest=_manifest();job=job or _job()
    atomic_json(root/"manifest.json",manifest)
    atomic_json(root/"expected_units.json",[job])
    identity={"study_id":STUDY,"source_id":manifest["source_id"],
              "scientific_config_id":manifest["scientific_config_id"],"subject_id":"development_only",**job}
    directory=root/"units"/digest(job)
    store=_store(directory,identity,status=status,final=final,notes=notes,return_value=return_value)
    if nested:
        child={"kind":"framework_counterfactual_validation","source_id":manifest["source_id"],
               "parent_unit":store.identity_hash,"dataset_split_id":"synthetic_validation"}
        _store(directory/"counterfactual_validation",child)
    return root,store


def _tree(root):
    return {str(f.relative_to(root)):hash_file(f) for f in Path(root).rglob("*") if f.is_file()}


def test_analysis_merge_preserves_nested_validation_and_canonical_ids(tmp_path):
    source,store=_export(tmp_path/"source",nested=True)
    # Arbitrary native trees beneath an export are never recursively imported.
    atomic_json(source/"agents/native/commit_manifest.json",{"not":"campaign evidence"})
    destination=tmp_path/"analysis_archive"
    before=_tree(source)
    report=p.merge_exports([source],destination)
    jid=digest(_job())
    assert report["mode"]=="analysis_only" and not report["continuation_allowed"]
    assert report["status"]=="complete"
    assert {f.name for f in (destination/"units").iterdir()}=={jid}
    assert (destination/"units"/jid/"counterfactual_validation/commit_manifest.json").is_file()
    assert not (destination/"agents").exists()
    progress=read_json(destination/"progress.json")
    assert list(progress["jobs"])==[jid]
    assert progress["jobs"][jid]["status"]=="complete"
    assert progress["jobs"][jid]["last_commit"]==store.index["last_hash"]
    assert _tree(source)==before
    again=p.merge_exports([source,source],destination)
    assert again["units"][0]["status"]=="identical_duplicate_skipped"
    assert len(again["duplicate_source_exports"])==1


def test_disjoint_completed_exports_union_expected_jobs_and_progress(tmp_path):
    left,_=_export(tmp_path/"left",job=_job(1))
    right,_=_export(tmp_path/"right",job=_job(2))
    destination=tmp_path/"archive"
    p.merge_exports([left],destination)
    p.merge_exports([right],destination)
    assert len(read_json(destination/"expected_units.json"))==2
    assert len(read_json(destination/"progress.json")["jobs"])==2


def test_conflicting_duplicate_fails_before_destination_changes(tmp_path):
    left,_=_export(tmp_path/"left",return_value=-10.)
    right,_=_export(tmp_path/"right",return_value=-20.)
    destination=tmp_path/"archive"
    with pytest.raises(EvidenceError,match="Conflicting immutable exports"):
        p.merge_exports([left,right],destination)
    assert not destination.exists()


@pytest.mark.parametrize("status,final,stage",[("running",False,"testing"),("process_error",True,"testing"),
    ("pending_frontier",True,"native_block"),("pending_population",True,"native_population")])
def test_live_and_unfinished_units_are_not_imported(tmp_path,status,final,stage):
    source,_=_export(tmp_path/"source",job=_job(1,stage=stage),status=status,final=final)
    with pytest.raises(EvidenceError,match="terminal|Incomplete"):
        p.merge_exports([source],tmp_path/"destination")
    assert not (tmp_path/"destination").exists()


def test_resolved_inconclusive_and_finished_native_blocks_can_be_archived(tmp_path):
    left,_=_export(tmp_path/"left",job=_job(1,"STARLA"),status="inconclusive_tester_fit")
    right,_=_export(tmp_path/"right",job=_job(1,"RLMutation","native_block"),status="pending_population")
    destination=tmp_path/"archive"
    report=p.merge_exports([left,right],destination)
    assert {row["method_status"] for row in report["units"]}=={"inconclusive_tester_fit","pending_population"}


def test_corrupt_trace_and_nested_live_history_are_rejected(tmp_path):
    source,store=_export(tmp_path/"corrupt")
    trace=store.root/store.records()[0]["trace"]["path"]
    trace.write_bytes(b"corrupt synthetic trace")
    with pytest.raises(EvidenceError,match="trace hash"):
        p.merge_exports([source],tmp_path/"out1")
    source,store=_export(tmp_path/"nested",nested=True)
    nested=store.root/"counterfactual_validation"
    identity=read_json(nested/"commit_manifest.json")["identity"]
    child=p.CommitStore(nested,identity)
    child.append({"record_type":"note","unfinished":True},complete=False)
    with pytest.raises(EvidenceError,match="terminal"):
        p.merge_exports([source],tmp_path/"out2")


def test_resume_merge_rebuilds_skip_compatible_campaign_progress(tmp_path):
    source,_=_export(tmp_path/"source")
    project=tmp_path/"project"
    destination=project/"results/pets/pendulum"/STUDY
    report=p.merge_exports([source],destination,mode="resume",project_root=project)
    assert report["continuation_allowed"] and report["status"]=="complete"
    from pets_revision.campaign import expected_jobs,job_id
    config=StudyConfig(study_id=STUDY,project_root=str(project),mode="continue_campaign",
                       frameworks=("QD-Testing",),conditions=("clean",),tester_repetitions=(1,))
    jobs=expected_jobs(config);progress=read_json(destination/"progress.json")
    assert len(jobs)==1
    assert progress["jobs"][job_id(jobs[0])]["status"]=="complete"
    assert progress["jobs"][job_id(jobs[0])]["path"]==str(destination/"units"/job_id(jobs[0]))


def test_missing_shared_fit_blocks_resume_but_allows_analysis_archive(tmp_path):
    note={"mechanism":"tester_fit_asset","fit_id":"f"*64,"scientific_identity":{"test":True}}
    source,_=_export(tmp_path/"source",notes=[note])
    project=tmp_path/"project";destination=project/"results/pets/pendulum"/STUDY
    with pytest.raises(EvidenceError,match="independently installed compatible tester fit"):
        p.merge_exports([source],destination,mode="resume",project_root=project)
    assert not destination.exists()
    assert p.merge_exports([source],tmp_path/"archive")["status"]=="complete"


def test_installed_fit_is_verified_without_unpickling(tmp_path,monkeypatch):
    project=tmp_path/"project"
    cache=p.FitCache(project/"artifacts/pets_pendulum/tester_fits")
    _,_,fit=cache.get_or_fit("synthetic_protocol",{"development":True},lambda:{"not":"a scientific fit"})
    note={"mechanism":"tester_fit_asset","fit_id":fit["fit_id"],"scientific_identity":fit["identity"]}
    source,_=_export(tmp_path/"source",notes=[note])
    def forbidden(*args,**kwargs):raise AssertionError("merge must not deserialize pickle")
    monkeypatch.setattr(p.pickle,"loads",forbidden)
    destination=project/"results/pets/pendulum"/STUDY
    report=p.merge_exports([source],destination,mode="resume",project_root=project)
    assert report["prepared_assets"]["tester_fit_ids"]==[fit["fit_id"]]
    assert report["prepared_assets"]["asset_import_performed"] is False


def test_interrupted_publication_is_gated_and_idempotently_recoverable(tmp_path,monkeypatch):
    source,_=_export(tmp_path/"source")
    project=tmp_path/"project";destination=project/"results/pets/pendulum"/STUDY
    original=p.atomic_json
    def interrupt_progress(path,value):
        if Path(path).name=="progress.json":raise InterruptedError("synthetic publication interruption")
        return original(path,value)
    monkeypatch.setattr(p,"atomic_json",interrupt_progress)
    with pytest.raises(InterruptedError):
        p.merge_exports([source],destination,mode="resume",project_root=project)
    marker=read_json(destination/"merge_manifest.json")
    assert marker["status"]=="in_progress" and marker["continuation_allowed"] is False
    monkeypatch.setattr(p,"atomic_json",original)
    report=p.merge_exports([source],destination,mode="resume",project_root=project)
    assert report["continuation_allowed"] and report["status"]=="complete"
    assert report["units"][0]["status"]=="identical_duplicate_skipped"
    assert len(read_json(destination/"progress.json")["jobs"])==1


def test_analysis_archive_and_in_progress_merges_block_campaign_before_load(tmp_path,monkeypatch):
    from pets_revision import campaign
    source,_=_export(tmp_path/"source")
    project=tmp_path/"project";destination=project/"results/pets/pendulum"/STUDY
    p.merge_exports([source],destination)
    def no_load(*args,**kwargs):raise AssertionError("campaign loaded a subject before rejecting unsafe merge")
    monkeypatch.setattr(campaign,"load_subject",no_load)
    config=StudyConfig(study_id=STUDY,project_root=str(project),local_work_root=str(tmp_path/"local"),
                       mode="continue_campaign",frameworks=("QD-Testing",),conditions=("clean",),
                       tester_repetitions=(1,),development=True)
    with pytest.raises(EvidenceError,match="merge|analysis|continu"):
        campaign.run(config)
    marker=read_json(destination/"merge_manifest.json")
    marker.update(mode="resume",status="in_progress",continuation_allowed=False)
    atomic_json(destination/"merge_manifest.json",marker)
    with pytest.raises(EvidenceError,match="merge|analysis|continu"):
        campaign.run(config)


def test_complete_independent_validation_panel_remains_outside_method_units(tmp_path):
    source,_=_export(tmp_path/"source")
    manifest=_manifest();panel=source/"independent_validation"
    identity={"kind":"independent_fault_validation","condition":"clean",
              "source_id":manifest["source_id"],"scientific_config_id":manifest["scientific_config_id"]}
    _store(panel/"clean",identity)
    atomic_json(panel/"fault_catalogue.json",{"clean":{"cases":[]}})
    atomic_json(panel/"catalogue_manifest.json",{"source_id":manifest["source_id"],
                "scientific_config_id":manifest["scientific_config_id"],"sha256":hash_file(panel/"fault_catalogue.json")})
    destination=tmp_path/"archive"
    result=p.merge_exports([source],destination)
    assert result["independent_validation_imported"]
    assert len(list((destination/"units").iterdir()))==1
    assert _tree(destination/"independent_validation")==_tree(panel)


def _installed_native_graph(project,manifest):
    """Protocol-only safe-array/prefix graph; no scientific model claim."""
    root=Path(project)/"agents/pets/pendulum/native_learning"
    effective={"source_id":manifest["source_id"],"episodes":2,"warmup_episodes":0,"operators":[]}
    tid=digest(effective);directory=root/tid
    atomic_bytes(directory/"checkpoints/opaque.pkl",b"synthetic bytes: never deserialize")
    sha=hash_file(directory/"checkpoints/opaque.pkl")
    header={"format":"native_inference_arrays_v1","created_by":"pets_revision_3.0.0",
            "training_instance_id":tid,"source_id":manifest["source_id"],"source_checkpoint_sha256":sha}
    stream=io.BytesIO();np.savez_compressed(stream,__metadata__=np.asarray(json.dumps(header)),
                                          synthetic_parameter=np.asarray([1.],np.float32))
    atomic_bytes(directory/"inference/weights.npz",stream.getvalue())
    weights={"path":"inference/weights.npz","sha256":hash_file(directory/"inference/weights.npz"),
             "storage_training_instance_id":tid,"source_checkpoint_sha256":sha,"format":"native_inference_arrays_v1"}
    checkpoint={"path":"checkpoints/opaque.pkl","sha256":sha,"storage_training_instance_id":tid,
                "completed_episodes":1,"inference_weights":weights}
    native_identity={"kind":"native_training","training_instance_id":tid,"source_id":manifest["source_id"]}
    store=p.CommitStore(directory/"evidence",native_identity)
    starts=[{"theta":.2,"omega":.1},{"theta":.3,"omega":-.1}]
    for start in starts:store.append({"record_type":"training_episode","start":start})
    prefix_id=digest({"protocol_only_prefix":True})
    final_checkpoint={**checkpoint,"completed_episodes":2}
    entry={"status":"complete","training_instance_id":tid,"source_id":manifest["source_id"],
           "effective_request":effective,"final_checkpoint":final_checkpoint,"checkpoints":{"1":checkpoint,"2":final_checkpoint},
           "prefix_identity":prefix_id,"training_starts":starts}
    atomic_json(directory/"manifest.json",entry)
    alias_effective={**effective,"episodes":1,"operators":[{"operator":"NEI"}]}
    alias=digest(alias_effective)
    borrowed=copy.deepcopy(checkpoint)
    borrowed["path"]="../"+tid+"/checkpoints/opaque.pkl"
    borrowed["inference_weights"]["path"]="../"+tid+"/inference/weights.npz"
    alias_entry={**entry,"training_instance_id":alias,"effective_request":alias_effective,
        "final_checkpoint":borrowed,"checkpoints":{"1":borrowed},
        "prefix_reuse":{"source_training_instance_id":tid,"source_checkpoint":checkpoint,
                        "resolved_checkpoint_owner":tid,"verified_prefix_identity":prefix_id},
        "trace_source":{"training_instance_id":tid,"episode_count":1},"training_starts":starts[:1]}
    atomic_json(root/alias/"manifest.json",alias_entry)
    atomic_json(root/"training_index.json",{"assets":{tid:entry,alias:alias_entry}})
    return tid,alias


def test_native_prefix_dependency_owners_are_verified_without_pickle(tmp_path,monkeypatch):
    project=tmp_path/"project";manifest=_manifest()
    donor,alias=_installed_native_graph(project,manifest)
    source,_=_export(tmp_path/"source",notes=[{"record_type_detail":"training_asset_consumer",
                                             "training_instance_id":alias}])
    def forbidden(*args,**kwargs):raise AssertionError("native merge must not deserialize training snapshots")
    monkeypatch.setattr(p.pickle,"loads",forbidden)
    destination=project/"results/pets/pendulum"/STUDY
    result=p.merge_exports([source],destination,mode="resume",project_root=project)
    assert result["prepared_assets"]["native_training_asset_ids"]==[alias]
    shutil.rmtree(project/"agents/pets/pendulum/native_learning"/donor)
    before=_tree(destination)
    with pytest.raises(EvidenceError,match="manifest|missing|native"):
        p.merge_exports([source],destination,mode="resume",project_root=project)
    assert _tree(destination)==before
