"""Immutable evidence chunks, compact commit indexes and trusted local snapshots.

The index becomes visible only after all referenced bytes have been committed.
No Drive lock is treated as cross-account coordination. Each job has one declared
worker owner; imports/merges compare IDs and hashes instead of editing histories.
"""
from __future__ import annotations
import copy
import gzip
import io
import json
from pathlib import Path
import pickle
import threading
import time
import uuid
from contextlib import contextmanager
import numpy as np
from .util import (atomic_bytes,atomic_json,canonical,digest,hash_file,read_json,now,
                   EvidenceError,plain,synchronize)

TRACE_ARRAYS = ("observations","observed_observations","physical_states","actions",
                "proposed_actions","rewards","base_rewards")


class Heartbeat:
    def __init__(self,path,identity,interval=30.,durable_path=None):
        self.path=Path(path);self.durable_path=Path(durable_path) if durable_path else None
        self.identity=dict(identity);self.interval=min(60.,float(interval));self.start=time.perf_counter()
        self.state={"phase":"starting","last_durable_commit":None,"reused":False}
        self.last_progress=now();self.stop_event=threading.Event();self.lock=threading.RLock()
        self.thread=None

    def update(self,**counters):
        with self.lock:
            if any(self.state.get(k)!=v for k,v in counters.items()):self.last_progress=now()
            self.state.update(plain(counters))

    def write(self,print_line=True):
        with self.lock:
            status={**self.identity,**self.state,"heartbeat_at":now(),"last_progress_at":self.last_progress,
                    "invocation_elapsed_seconds":time.perf_counter()-self.start,
                    "liveness_is_not_progress":True}
        atomic_json(self.path,status)
        if self.durable_path is not None:atomic_json(self.durable_path,status)
        if print_line:
            counters=" ".join(f"{k}={status[k]}" for k in ["phase","framework","condition","tester_rep",
                "training_block","episode","step","update","used","reused","last_durable_commit"] if k in status)
            print(f"[{status['heartbeat_at']}] pets_pendulum {counters} elapsed={status['invocation_elapsed_seconds']:.1f}s "
                  f"last_progress={status['last_progress_at']}",flush=True)
        return status

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            try:self.write()
            except Exception as e:print(f"Heartbeat persistence error: {type(e).__name__}: {e}",flush=True)

    def __enter__(self):
        self.write();self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start();return self

    def __exit__(self,*args):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=1.)
        self.write()


class CostLedger:
    def __init__(self,device=None):self.device=device;self.stack=[];self.rows=[]

    @contextmanager
    def scope(self,name,**metadata):
        synchronize(self.device)
        frame={"name":name,"start":time.perf_counter(),"children":0.,"metadata":metadata}
        self.stack.append(frame)
        try:yield
        finally:
            synchronize(self.device);elapsed=time.perf_counter()-frame["start"]
            assert self.stack[-1] is frame
            self.stack.pop()
            if self.stack:self.stack[-1]["children"]+=elapsed
            self.rows.append({"scope":name,"parent":self.stack[-1]["name"] if self.stack else None,
                              "wall_seconds":elapsed,"exclusive_seconds":max(0.,elapsed-frame["children"]),
                              **metadata,"complete":True})


class CommitStore:
    def __init__(self,root,identity,*,read_only=False,owner=None):
        self.root=Path(root);self.identity=plain(identity);self.identity_hash=digest(identity)
        self.read_only=read_only;self.owner=owner
        self.index_path=self.root/"commit_manifest.json"
        self.index={"schema":"pets_evidence_v3","identity":self.identity,"identity_hash":self.identity_hash,
                    "chunks":[],"last_hash":None,"event_count":0,"complete":False,"owner":owner}
        if self.index_path.exists():
            self.index=read_json(self.index_path)
            if self.index.get("identity_hash")!=self.identity_hash:raise EvidenceError("Incompatible resume identity; prior evidence retained")
            if owner is not None and self.index.get("owner") not in [None,owner]:raise EvidenceError("Job belongs to a different declared worker")
        elif not read_only:
            self.root.mkdir(parents=True,exist_ok=True);atomic_json(self.index_path,self.index)
        self._records=None;self._verified=False

    def verify(self):
        prior=None;count=0
        for item in self.index["chunks"]:
            path=self.root/item["path"]
            if hash_file(path)!=item["sha256"]:raise EvidenceError(f"Corrupt immutable chunk {path}")
            payload=json.loads(gzip.decompress(path.read_bytes()))
            if payload["identity_hash"]!=self.identity_hash or payload["previous_hash"]!=prior or payload["start_index"]!=count:
                raise EvidenceError("Conflicting or discontinuous commit history")
            count+=len(payload["events"]);prior=item["sha256"]
        if count!=self.index["event_count"] or prior!=self.index["last_hash"]:raise EvidenceError("Commit index disagrees with chain")
        self._verified=True;return True

    def records(self):
        if self._records is None:
            if not self._verified:self.verify()
            self._records=[]
            for item in self.index["chunks"]:
                payload=json.loads(gzip.decompress((self.root/item["path"]).read_bytes()))
                self._records.extend(payload["events"])
        return self._records

    def append(self,events,*,complete=None):
        if self.read_only:raise EvidenceError("Read-only evidence store cannot commit")
        if isinstance(events,dict):events=[events]
        events=plain(events)
        current=read_json(self.index_path)
        if current["last_hash"]!=self.index["last_hash"] or current["event_count"]!=self.index["event_count"]:
            raise EvidenceError("Concurrent/conflicting writer detected; histories are not overwritten")
        payload={"identity_hash":self.identity_hash,"previous_hash":self.index["last_hash"],
                 "start_index":self.index["event_count"],"events":events,"committed_at":now()}
        data=gzip.compress(canonical(payload),mtime=0);sha=__import__("hashlib").sha256(data).hexdigest()
        rel=f"records/batch_{len(self.index['chunks']):06d}_{sha[:16]}.json.gz"
        atomic_bytes(self.root/rel,data)
        updated=copy.deepcopy(self.index)
        updated["chunks"].append({"path":rel,"sha256":sha,"event_count":len(events)})
        updated.update(last_hash=sha,event_count=updated["event_count"]+len(events),last_commit_at=now())
        if complete is not None:updated["complete"]=bool(complete)
        atomic_json(self.root/"commit_manifest.previous.json",self.index)
        atomic_json(self.index_path,updated)
        self.index=updated
        if self._records is not None:self._records.extend(events)
        return sha

    def save_trace(self,record,trace_id):
        arrays={key:np.asarray(record[key]) for key in TRACE_ARRAYS if key in record}
        stream=io.BytesIO();np.savez_compressed(stream,**arrays);data=stream.getvalue()
        sha=__import__("hashlib").sha256(data).hexdigest();rel=f"traces/{trace_id}_{sha[:12]}.npz"
        path=self.root/rel
        if not path.exists():atomic_bytes(path,data)
        return {"path":rel,"sha256":sha,"keys":list(arrays),"bytes":len(data)}

    def read_trace(self,record):
        pointer=record["trace"]
        path=self.root/pointer["path"]
        if hash_file(path)!=pointer["sha256"]:raise EvidenceError("Trace integrity check failed")
        with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

    def save_snapshot(self,state,*,cursor,scopes,rng_state):
        # Only locally created, content-verified internal snapshots are unpickled.
        # External uploads and original rollout archives never enter this loader.
        payload={"identity_hash":self.identity_hash,"created_by":"pets_revision_3.0.0",
                 "cursor":cursor,"scopes":scopes,"rng_state":rng_state,"state":state,
                 "evidence_count":self.index["event_count"],"evidence_hash":self.index["last_hash"]}
        data=pickle.dumps(payload,protocol=5);sha=__import__("hashlib").sha256(data).hexdigest()
        rel=f"algorithm/state_{sha}.pkl";atomic_bytes(self.root/rel,data)
        pointer={"path":rel,"sha256":sha,"identity_hash":self.identity_hash,"cursor":cursor,
                 "evidence_count":payload["evidence_count"],"evidence_hash":payload["evidence_hash"]}
        path=self.root/"algorithm/latest.json"
        if path.exists():atomic_json(path.with_name("previous.json"),read_json(path))
        atomic_json(path,pointer)

    def load_snapshot(self):
        path=self.root/"algorithm/latest.json"
        if not path.exists():return None
        pointer=read_json(path)
        if pointer["identity_hash"]!=self.identity_hash:raise EvidenceError("Foreign algorithm state")
        if pointer["evidence_count"]>self.index["event_count"]:raise EvidenceError("Snapshot ahead of committed evidence")
        hashes={x["sha256"] for x in self.index["chunks"]}|{None}
        if pointer["evidence_hash"] not in hashes:raise EvidenceError("Snapshot prefix is not part of committed history")
        target=self.root/pointer["path"]
        if hash_file(target)!=pointer["sha256"]:raise EvidenceError("Corrupt algorithm state")
        value=pickle.loads(target.read_bytes())
        if value.get("created_by")!="pets_revision_3.0.0" or value["identity_hash"]!=self.identity_hash:
            raise EvidenceError("Unrecognized trusted snapshot producer")
        return value


class FitCache:
    def __init__(self,root):self.root=Path(root)

    def get_or_fit(self,kind,key,fit_fn):
        identity={"kind":kind,"scientific_key":plain(key),"implementation":"pets_revision_3.0.0"}
        fid=digest(identity);directory=self.root/fid;manifest=directory/"manifest.json"
        if manifest.exists():
            m=read_json(manifest);path=directory/"fitted.pkl"
            if m["identity"]!=identity or hash_file(path)!=m["sha256"]:raise EvidenceError("Incompatible/corrupt tester fit")
            return pickle.loads(path.read_bytes()),True,m
        t0=time.perf_counter();obj=fit_fn();elapsed=time.perf_counter()-t0
        data=pickle.dumps(obj,protocol=5);directory.mkdir(parents=True,exist_ok=True)
        atomic_bytes(directory/"fitted.pkl",data)
        m={"fit_id":fid,"identity":identity,"sha256":hash_file(directory/"fitted.pkl"),
           "new_fit_wall_seconds":elapsed,"created_at":now(),"created_by":"pets_revision_3.0.0"}
        atomic_json(manifest,m);return obj,False,m


_JOB_FIELDS=("framework","condition","tester_rep","training_block","stage")


def _export_path(root,relative):
    """Resolve export references without permitting absolute/escaped paths."""
    root=Path(root).resolve();relative=Path(relative)
    if relative.is_absolute():raise EvidenceError("Export references must be relative")
    path=(root/relative).resolve()
    if path!=root and root not in path.parents:raise EvidenceError("Export reference escapes its evidence directory")
    if not path.is_file():raise EvidenceError(f"Referenced export file is missing: {relative}")
    return path


def _export_tree_hashes(root):
    root=Path(root)
    result={}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():raise EvidenceError("Export trees must contain regular files, not symbolic links")
        if path.is_file():result[str(path.relative_to(root))]=hash_file(path)
    return result


def _terminal_export_status(status,stage):
    return status in {"complete","scientific_precondition_ineligible","methodologically_ineligible",
        "operator_ineligible","ineligible","no_eligible_nontrivial_killable_mutants"} or status.startswith("inconclusive") or (
        status=="pending_population" and stage=="native_block")


def _verify_export_store(directory,*,stage=None):
    """Verify JSON/NPZ/pointer bytes; never unpickle imported artifacts."""
    directory=Path(directory)
    index=read_json(directory/"commit_manifest.json")
    identity=index.get("identity",{})
    if digest(identity)!=index.get("identity_hash"):raise EvidenceError("Export identity hash mismatch")
    for chunk in index.get("chunks",[]):_export_path(directory,chunk["path"])
    store=CommitStore(directory,identity,read_only=True)
    records=store.records()
    if not records or records[-1].get("record_type")!="method_summary":
        raise EvidenceError("Only terminal completed method/validation units can be imported; live or interrupted history found")
    final=records[-1];status=str(final.get("status",""))
    if not _terminal_export_status(status,stage):
        raise EvidenceError(f"Incomplete export status {status!r}; resume it at its original owner before exporting")
    if status=="complete" and not index.get("complete"):
        raise EvidenceError("Completed summary disagrees with the export completion flag")
    for record in records:
        pointer=record.get("trace")
        if pointer:
            path=_export_path(directory,pointer["path"])
            if hash_file(path)!=pointer["sha256"]:raise EvidenceError("Export trace hash mismatch")
            # Actual trace arrays are read only for validation, never as code.
            with np.load(path,allow_pickle=False) as data:
                for key in data.files:
                    if data[key].dtype.hasobject:raise EvidenceError("Object-valued export trace is prohibited")
    chain_hashes={None,*[chunk["sha256"] for chunk in index["chunks"]]}
    for name in ("latest.json","previous.json"):
        path=directory/"algorithm"/name
        if not path.exists():continue
        pointer=read_json(path)
        if pointer.get("identity_hash")!=store.identity_hash or pointer.get("evidence_count",0)>index["event_count"] or pointer.get("evidence_hash") not in chain_hashes:
            raise EvidenceError("Export algorithm pointer is foreign or ahead of durable evidence")
        if hash_file(_export_path(directory,pointer["path"]))!=pointer["sha256"]:
            raise EvidenceError("Export algorithm snapshot hash mismatch")
    for folder,prefix in (("objects",""),("algorithm","state_")):
        for path in (directory/folder).glob("*.pkl"):
            expected=path.stem[len(prefix):] if path.stem.startswith(prefix) else ""
            if len(expected)!=64 or hash_file(path)!=expected:
                raise EvidenceError("Export content-addressed private object hash mismatch")
    # finish() closes the session after its summary. A copied intermediate
    # boundary is not a sealed export even when its latest event is a summary.
    session_id=final.get("session_id")
    if session_id:
        path=directory/"sessions"/(session_id+".json")
        if not path.is_file():raise EvidenceError("Export final session metadata is missing")
        session=read_json(path)
        if session.get("status")!=status or session.get("unobserved_tail_possible",True):
            raise EvidenceError("Export final session is still live or incomplete")
    return {"identity":identity,"identity_hash":store.identity_hash,"index":index,
            "records":records,"final":final,"status":status}


def _verify_export_unit(directory,manifest):
    from .config import FRAMEWORKS
    data=_verify_export_store(directory,stage=read_json(Path(directory)/"commit_manifest.json").get("identity",{}).get("stage"))
    identity=data["identity"]
    if any(key not in identity for key in _JOB_FIELDS):raise EvidenceError("Export is not a canonical campaign method unit")
    job={key:identity[key] for key in _JOB_FIELDS};jid=digest(job)
    if job["framework"] not in FRAMEWORKS or job["stage"] not in {"testing","native_block","native_population"}:
        raise EvidenceError("Unrecognized method/stage in campaign export")
    if Path(directory).name!=jid:raise EvidenceError("Export unit directory must retain its canonical job_id")
    for key in ("study_id","source_id","scientific_config_id"):
        if identity.get(key)!=manifest.get(key):raise EvidenceError(f"Export unit {key} disagrees with its study manifest")
    for nested in Path(directory).rglob("commit_manifest.json"):
        if nested.parent==Path(directory):continue
        if nested.parent!=Path(directory)/"counterfactual_validation":
            raise EvidenceError("Unexpected nested evidence store in method export")
        child=_verify_export_store(nested.parent)
        if child["identity"].get("kind")!="framework_counterfactual_validation" or child["identity"].get("parent_unit")!=data["identity_hash"] or child["identity"].get("source_id")!=manifest["source_id"]:
            raise EvidenceError("Nested validation is not bound to its exported parent unit")
    data.update(job=job,job_id=jid,tree_hashes=_export_tree_hashes(directory),source=Path(directory))
    return data


def _verify_installed_merge_assets(units,project,manifest):
    """Gate continuation on already installed native/fit assets, not auto-import."""
    project=Path(project)
    training={};fits={}
    for unit in units:
        for row in unit["records"]:
            if row.get("record_type_detail")=="training_asset_consumer":training[row["training_instance_id"]]=row
            if row.get("mechanism")=="tester_fit_asset":fits[row["fit_id"]]=row
    root=project/"agents/pets/pendulum/native_learning"
    index=read_json(root/"training_index.json").get("assets",{}) if (root/"training_index.json").is_file() else {}
    checked=set();visiting=set();verified_files={}
    def verify_file(path,sha):
        path=Path(path).resolve()
        if path not in verified_files:verified_files[path]=hash_file(path)
        if verified_files[path]!=sha:raise EvidenceError("Installed native artifact hash mismatch")
    def artifact_path(tid,entry,pointer):
        owner=pointer.get("storage_training_instance_id",tid)
        allowed={tid,entry.get("prefix_reuse",{}).get("resolved_checkpoint_owner")}
        if owner not in allowed or not isinstance(owner,str) or len(owner)!=64 or Path(owner).name!=owner:
            raise EvidenceError("Installed native pointer has an unverified dependency owner")
        if owner!=tid:verify_training(owner)
        base=(root/owner).resolve();path=(root/tid/pointer["path"]).resolve()
        if base not in path.parents or not path.is_file():raise EvidenceError("Installed native pointer escapes/misses its verified owner")
        verify_file(path,pointer["sha256"])
        return path,owner
    def verify_training(tid):
        if tid in checked:return
        if tid in visiting:raise EvidenceError("Cyclic native export dependency")
        visiting.add(tid)
        entry=index.get(tid)
        if not entry or entry.get("status")!="complete" or entry.get("source_id")!=manifest["source_id"]:
            raise EvidenceError(f"Resumable merge needs independently installed compatible native asset {tid}; use mode='analysis_only' otherwise")
        if digest(entry.get("effective_request"))!=tid:raise EvidenceError("Installed native asset effective-request identity mismatch")
        directory=root/tid
        saved=read_json(directory/"manifest.json") if (directory/"manifest.json").is_file() else None
        if saved!=entry:raise EvidenceError("Installed native asset manifest/index disagree")
        pointers=[entry["final_checkpoint"],*entry.get("checkpoints",{}).values()]
        for pointer in pointers:
            _,owner=artifact_path(tid,entry,pointer)
            weights=pointer.get("inference_weights")
            if not weights or weights.get("source_checkpoint_sha256")!=pointer["sha256"]:
                raise EvidenceError("Installed native asset lacks a checkpoint-bound safe inference export")
            weights_path,weights_owner=artifact_path(tid,entry,weights)
            if weights_owner!=owner:raise EvidenceError("Installed native checkpoint and inference owners differ")
            with np.load(weights_path,allow_pickle=False) as arrays:
                metadata=json.loads(str(arrays["__metadata__"].item()))
                required={"format":"native_inference_arrays_v1","created_by":"pets_revision_3.0.0",
                          "training_instance_id":owner,"source_id":manifest["source_id"],
                          "source_checkpoint_sha256":pointer["sha256"]}
                if metadata!=required:raise EvidenceError("Installed native inference metadata identity mismatch")
                for name in arrays.files:
                    if name!="__metadata__" and (arrays[name].dtype.hasobject or not np.isfinite(arrays[name]).all()):
                        raise EvidenceError("Installed native inference export has invalid arrays")
        lineage=entry.get("prefix_reuse")
        if lineage:
            parent=lineage["source_training_instance_id"];verify_training(parent)
            if index[parent].get("prefix_identity")!=entry.get("prefix_identity") or lineage.get("verified_prefix_identity")!=entry.get("prefix_identity"):
                raise EvidenceError("Installed native prefix lineage is incompatible")
            donor_hashes={p["sha256"] for p in [index[parent]["final_checkpoint"],*index[parent].get("checkpoints",{}).values()]}
            if lineage["source_checkpoint"]["sha256"] not in donor_hashes or lineage["source_checkpoint"]["sha256"]!=entry["final_checkpoint"]["sha256"]:
                raise EvidenceError("Installed native prefix does not reference an actual donor checkpoint")
        trace_owner=entry.get("trace_source",{}).get("training_instance_id",tid)
        if trace_owner!=tid:verify_training(trace_owner)
        evidence=root/trace_owner/"evidence"
        native_index=read_json(evidence/"commit_manifest.json")
        required_identity={"kind":"native_training","training_instance_id":trace_owner,"source_id":manifest["source_id"]}
        if native_index.get("identity")!=required_identity:raise EvidenceError("Installed native trace owner identity mismatch")
        for chunk in native_index.get("chunks",[]):_export_path(evidence,chunk["path"])
        store=CommitStore(evidence,native_index["identity"],read_only=True)
        if store.identity_hash!=native_index.get("identity_hash"):raise EvidenceError("Native evidence identity mismatch")
        training_rows=[r for r in store.records() if r.get("record_type")=="training_episode"]
        count=int(entry.get("trace_source",{}).get("episode_count",entry["final_checkpoint"].get("completed_episodes",-1)))
        requested=int(entry["effective_request"].get("warmup_episodes",0))+int(entry["effective_request"].get("episodes",0))
        if count!=requested or len(training_rows)<count or len(entry.get("training_starts",[]))!=count:
            raise EvidenceError("Installed native training exposure/starts are incomplete")
        for start,row in zip(entry["training_starts"],training_rows[:count]):
            if start!=row.get("start"):raise EvidenceError("Installed native prefix starts disagree with original trace")
        for row in training_rows[:count]:
            if row.get("trace"):
                pointer=row["trace"]
                verify_file(_export_path(evidence,pointer["path"]),pointer["sha256"])
        visiting.remove(tid);checked.add(tid)
    for tid in training:verify_training(tid)
    for fid,row in fits.items():
        directory=project/"artifacts/pets_pendulum/tester_fits"/fid
        path=directory/"manifest.json"
        if not path.is_file():raise EvidenceError(f"Resumable merge needs independently installed compatible tester fit {fid}; use mode='analysis_only' otherwise")
        fitted=read_json(path)
        if fitted.get("fit_id")!=fid or digest(fitted.get("identity"))!=fid or fitted.get("identity")!=row.get("scientific_identity") or fitted.get("created_by")!="pets_revision_3.0.0":
            raise EvidenceError("Installed tester-fit identity mismatch")
        if hash_file(_export_path(directory,"fitted.pkl"))!=fitted["sha256"]:
            raise EvidenceError("Installed tester-fit hash mismatch")
    return {"native_training_asset_ids":sorted(training),"tester_fit_ids":sorted(fits),
            "asset_import_performed":False}


def merge_exports(sources,destination,*,mode="analysis_only",project_root=None):
    """Merge sealed campaign exports, preserving canonical jobs and validation.

    Each source is a stopped export root containing manifest.json,
    expected_units.json and units/<job_id>/... with terminal units only. Pass
    campaign roots, never an agents/native-learning tree or a diagnostic ZIP.
    Nested counterfactual stores remain beneath their method; no recursive
    promotion into independent campaign units occurs. All inputs and conflicts
    are checked before destination publication. Do not merge into an active
    writer's directory.

    The default mode creates an analysis-only archive. For mode='resume', supply
    project_root and the canonical project/results/pets/pendulum/<study_id>
    destination. Referenced native learning and shared fit assets must already
    be independently installed and compatible there; this function never copies
    them or unpickles data. Completed progress entries are rebuilt so campaign
    continuation skips imported jobs. Pending native-population *blocks* may be
    imported; unfinished frontiers/populations and live units are rejected.
    """
    import shutil
    if mode not in {"analysis_only","resume"}:raise ValueError("Merge mode must be analysis_only or resume")
    sources=[Path(source).resolve() for source in sources]
    destination=Path(destination).resolve()
    if not sources:raise ValueError("At least one sealed campaign export is required")
    for source in sources:
        if source==destination or source in destination.parents or destination in source.parents:
            raise EvidenceError("Merge sources and destination must be separate non-nested directories")
    manifest=None;expected={};units={};duplicates=[];validation=None
    for source in sources:
        if not (source/"manifest.json").is_file() or not (source/"expected_units.json").is_file():
            raise EvidenceError("A campaign export requires manifest.json and expected_units.json; arbitrary unit/native trees are not importable")
        incoming=read_json(source/"manifest.json")
        if incoming.get("schema")!="pets_study_v3" or digest(incoming.get("scientific_config"))!=incoming.get("scientific_config_id") or digest(incoming.get("source_files"))!=incoming.get("source_id"):
            raise EvidenceError("Campaign export scientific/source manifest identity is invalid")
        if manifest is None:manifest=incoming
        elif digest(manifest)!=digest(incoming):raise EvidenceError("Incompatible exported study manifests")
        planned=read_json(source/"expected_units.json")
        local_expected={}
        for job in planned:
            if set(job)!=set(_JOB_FIELDS):raise EvidenceError("Malformed exported expected job")
            local_expected[digest(job)]=job
        expected.update(local_expected)
        paths=sorted((source/"units").glob("*/commit_manifest.json"))
        if not paths:raise EvidenceError("Campaign export has no completed method units")
        for path in paths:
            data=_verify_export_unit(path.parent,manifest);jid=data["job_id"]
            if jid not in local_expected or local_expected[jid]!=data["job"]:raise EvidenceError("Exported unit is absent from its expected inventory")
            if jid in units:
                if units[jid]["tree_hashes"]!=data["tree_hashes"]:raise EvidenceError("Conflicting immutable exports for the same canonical job")
                duplicates.append({"job_id":jid,"status":"identical_duplicate_skipped"})
            else:units[jid]=data
        panel=source/"independent_validation"
        if panel.exists():
            catalogue=panel/"fault_catalogue.json";metadata=panel/"catalogue_manifest.json"
            if not catalogue.is_file() or not metadata.is_file():raise EvidenceError("Independent validation export is incomplete")
            check=read_json(metadata)
            if check.get("source_id")!=manifest["source_id"] or check.get("scientific_config_id")!=manifest["scientific_config_id"] or check.get("sha256")!=hash_file(catalogue):
                raise EvidenceError("Independent validation catalogue identity/hash conflict")
            for path in panel.glob("*/commit_manifest.json"):
                checked=_verify_export_store(path.parent)
                if checked["identity"].get("kind")!="independent_fault_validation" or checked["identity"].get("source_id")!=manifest["source_id"] or checked["identity"].get("scientific_config_id")!=manifest["scientific_config_id"]:
                    raise EvidenceError("Independent validation unit identity mismatch")
            panel_hashes=_export_tree_hashes(panel)
            if validation and validation[1]!=panel_hashes:raise EvidenceError("Conflicting independent validation exports")
            validation=(panel,panel_hashes)
    if destination.exists():
        old_manifest=destination/"manifest.json"
        if old_manifest.exists() and digest(read_json(old_manifest))!=digest(manifest):raise EvidenceError("Destination study manifest conflicts with export")
        marker=destination/"merge_manifest.json"
        if marker.exists():
            old=read_json(marker)
            if not isinstance(old,dict) or old.get("schema")!="pets_completed_export_merge_v1":raise EvidenceError("Destination has a legacy/unknown merge; inspect it before reuse")
            if old.get("mode")!=mode:raise EvidenceError("A merge destination cannot change between analysis_only and resume")
        elif mode=="analysis_only" and any(destination.iterdir()):
            raise EvidenceError("Create analysis-only archives in a new directory; do not relabel a campaign")
        if (destination/"expected_units.json").is_file():
            for job in read_json(destination/"expected_units.json"):expected[digest(job)]=job
        for path in (destination/"units").glob("*/commit_manifest.json"):
            _verify_export_unit(path.parent,manifest)
        for path in [destination/"progress.json",*destination.glob("progress_worker_*.json")]:
            if path.is_file():
                progress=read_json(path)
                if progress.get("study_id")!=manifest["study_id"] or progress.get("source_id")!=manifest["source_id"]:
                    raise EvidenceError("Destination progress belongs to a different study/source")
    project=Path(project_root).resolve() if project_root is not None else None
    if mode=="resume":
        if project is None or destination!=project/"results/pets/pendulum"/manifest["study_id"]:
            raise EvidenceError("Resumable merge requires project_root and its canonical study results destination")
        assets=_verify_installed_merge_assets(list(units.values()),project,manifest)
    else:assets={"asset_import_performed":False,"native_assets_required_for_analysis":False}
    for jid,data in units.items():
        target=destination/"units"/jid
        if target.exists():
            current=_verify_export_unit(target,manifest)
            if current["tree_hashes"]!=data["tree_hashes"]:raise EvidenceError("Destination unit history conflicts; prior evidence is retained")
            data["already_present"]=True
        else:data["already_present"]=False
    if validation and (destination/"independent_validation").exists() and _export_tree_hashes(destination/"independent_validation")!=validation[1]:
        raise EvidenceError("Destination independent validation conflicts")
    # A publication interruption is explicitly gated by this marker. Re-running
    # the same merge completes it without re-executing any physical episode.
    destination.mkdir(parents=True,exist_ok=True)
    marker={"schema":"pets_completed_export_merge_v1","mode":mode,"status":"in_progress",
            "continuation_allowed":False,"source_id":manifest["source_id"],"study_id":manifest["study_id"],
            "sources":[str(p) for p in sources],"units":[],"prepared_assets":assets,
            "note":"Only completed immutable method evidence; no native or fitted asset trees imported"}
    atomic_json(destination/"merge_manifest.json",marker)
    if not (destination/"manifest.json").exists():atomic_json(destination/"manifest.json",manifest)
    imported=[]
    for jid,data in sorted(units.items()):
        target=destination/"units"/jid
        if not data["already_present"]:
            temporary=destination/("merge_staging_"+uuid.uuid4().hex)
            shutil.copytree(data["source"],temporary)
            if _export_tree_hashes(temporary)!=data["tree_hashes"]:
                raise EvidenceError("Export changed during copy; incomplete merge is gated and staged files retained")
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary.replace(target)
        imported.append({"job_id":jid,"identity_hash":data["identity_hash"],"last_hash":data["index"]["last_hash"],
                         "status":"identical_duplicate_skipped" if data["already_present"] else "imported",
                         "method_status":data["status"],"nested_validation_preserved":(target/"counterfactual_validation").is_dir()})
    if validation and not (destination/"independent_validation").exists():
        temporary=destination/("merge_staging_"+uuid.uuid4().hex)
        shutil.copytree(validation[0],temporary)
        if _export_tree_hashes(temporary)!=validation[1]:raise EvidenceError("Validation export changed during copy")
        temporary.replace(destination/"independent_validation")
    atomic_json(destination/"expected_units.json",[expected[key] for key in sorted(expected)])
    progress_updates={}
    for jid,data in units.items():
        workers=int(manifest.get("worker_count",1))
        owner=int(jid[:16],16)%workers if data["job"]["stage"]=="testing" else int(manifest.get("training_worker_id",0))
        filename="progress.json" if workers==1 else f"progress_worker_{owner}.json"
        if filename not in progress_updates:
            path=destination/filename
            progress_updates[filename]=read_json(path) if path.exists() else {"study_id":manifest["study_id"],"source_id":manifest["source_id"],"jobs":{}}
        progress_updates[filename]["jobs"][jid]={"job":data["job"],"status":data["status"],
            "result":data["final"].get("summary",{}),"path":str(destination/"units"/jid),
            "last_commit":data["index"]["last_hash"],"imported_completed_evidence":True}
    for name,progress in progress_updates.items():
        progress["updated_at"]=now();atomic_json(destination/name,progress)
    marker.update(status="complete",continuation_allowed=mode=="resume",units=imported,
                  duplicate_source_exports=duplicates,independent_validation_imported=validation is not None,
                  completed_at=now())
    atomic_json(destination/"merge_manifest.json",marker)
    return marker
