"""Immutable chunk commits, one owning worker, no cross-account Drive locks.

Episode boundaries are recovery boundaries. An uncommitted request/tell batch
is replayed deterministically from the last persisted engine/RNG state.
"""
from __future__ import annotations
import gzip, hashlib, json, pickle, threading, time, uuid
from pathlib import Path
from .util import atomic_bytes,canonical,digest,read_json,sha256,utcnow,write_json,plain

class ConflictError(RuntimeError): pass

class AnalysisStateUnavailable(RuntimeError):
    """A legacy commit lacks the data-only projection required by review."""


_ANALYSIS_TOP_KEYS=("native_summary","native_results","native_decisions","completed","status","reason",
                    "totals","closed_segment","session_id","execution_profile")
_ANALYSIS_ENGINE_KEYS=("status","stop_reason","invalid_generated","invalid_generation_attempts",
                       "duplicate_generated","duplicate_generation_attempts","blocking_reasons",
                       "native_decisions","native_results")


def _analysis_projection(state):
    """Select result metadata before walking values; never visit resume objects.

    Model/optimizer objects, archives, tensors and RNG live only in the exact
    pickle state. A producer accidentally placing a tensor in a result field
    must fix that field; it cannot implicitly turn review into tensor loading.
    """
    if not isinstance(state,dict):raise TypeError("Committed state must be a dictionary")
    selected={k:state[k] for k in _ANALYSIS_TOP_KEYS if k in state}
    engine=state.get("engine")
    if isinstance(engine,dict):
        projected={k:engine[k] for k in _ANALYSIS_ENGINE_KEYS if k in engine}
        nested=engine.get("state")
        if isinstance(nested,dict):
            projected["state"]={k:nested[k] for k in _ANALYSIS_ENGINE_KEYS if k in nested}
        selected["engine"]=projected
    # `plain` normalizes already selected NumPy/scalar metadata. canonical then
    # rejects objects such as Torch tensors without importing any tensor library.
    return json.loads(canonical(selected))

class CommitStore:
    def __init__(self,root,identity,readonly=False):
        self.root=Path(root);self.identity=plain(identity);self.identity_hash=digest(identity);self.readonly=readonly
        if not readonly:self.root.mkdir(parents=True,exist_ok=True)
        p=self.root/"identity.json"
        if p.exists():
            old=read_json(p)
            if old!=self.identity:raise ConflictError(f"Incompatible resume at {self.root}; preserve it and choose a new study ID")
        elif not readonly:write_json(p,self.identity)
        self.head=self._load_head()

    def _load_head(self):
        p=self.root/"HEAD.json"
        if not p.exists():return None
        head=read_json(p)
        manifest=self.root/"commits"/head["commit_file"]
        if not manifest.exists() or sha256(manifest)!=head["sha256"]:
            # Never silently roll back committed output. The previous valid head
            # is available for an explicit audited recovery, not automatic erasure.
            raise ConflictError(f"Invalid HEAD at {self.root}; inspect PREVIOUS_HEAD.json and recovery report")
        m=read_json(manifest)
        if m["identity_hash"]!=self.identity_hash:raise ConflictError("Identity mismatch")
        for f in m["files"]:
            q=self.root/f["path"]
            if not q.exists() or q.stat().st_size!=f["bytes"] or sha256(q)!=f["sha256"]:raise ConflictError(f"Corrupt committed artifact: {q}")
        return {**head,"manifest":m}

    def restore(self):
        if not self.head:return None
        p=self.root/self.head["manifest"]["state_path"]
        # Only this program's hash-verified state is unpickled.
        return pickle.loads(p.read_bytes())

    def analysis_state(self):
        """Read the hash-committed JSON projection without deserializing resume state.

        Legacy commits remain resumable through restore(), but lightweight
        analysis never falls back to loading their Python/Torch objects.
        """
        if not self.head:return None
        manifest=self.head["manifest"];path=manifest.get("analysis_state_path")
        if not path:
            if manifest.get("schema_version",1)>=2:
                raise ConflictError("Commit schema requires a missing analysis-state projection")
            raise AnalysisStateUnavailable("Legacy commit has no JSON analysis-state projection; lightweight review refuses pickle/Torch deserialization")
        entries=[f for f in manifest.get("files",[]) if f.get("path")==path]
        if len(entries)!=1:raise ConflictError("Analysis-state projection is not uniquely hash-committed")
        raw=(self.root/path).read_bytes();entry=entries[0]
        if len(raw)!=entry["bytes"] or hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
            raise ConflictError("Analysis-state projection hash/size mismatch")
        projection=json.loads(raw)
        if (projection.get("schema_version")!=1 or projection.get("identity_hash")!=self.identity_hash
                or projection.get("sequence")!=manifest["sequence"] or not isinstance(projection.get("state"),dict)):
            raise ConflictError("Analysis-state projection schema or commit identity mismatch")
        return projection["state"]

    def commit(self,rows,state,progress=None,timings=None,status="running"):
        if self.readonly:raise PermissionError("Read-only evidence store")
        current=read_json(self.root/"HEAD.json") if (self.root/"HEAD.json").exists() else None
        expected={k:v for k,v in (self.head or {}).items() if k!="manifest"} or None
        if current!=expected:raise ConflictError("Another writer advanced this job; use disjoint ownership")
        seq=(self.head["manifest"]["sequence"]+1) if self.head else 1
        suffix=uuid.uuid4().hex[:10];stem=f"{seq:07d}_{suffix}"
        row_path=f"chunks/{stem}.json.gz";state_path=f"states/{stem}.pkl";analysis_path=f"analysis_states/{stem}.json"
        projection={"schema_version":1,"identity_hash":self.identity_hash,"sequence":seq,"state":_analysis_projection(state)}
        atomic_bytes(self.root/row_path,gzip.compress(canonical(rows),mtime=0))
        atomic_bytes(self.root/state_path,pickle.dumps(state,protocol=5))
        write_json(self.root/analysis_path,projection)
        files=[{"path":p,"bytes":(self.root/p).stat().st_size,"sha256":sha256(self.root/p)} for p in [row_path,state_path,analysis_path]]
        m={"schema_version":2,"identity_hash":self.identity_hash,"sequence":seq,"parent":expected,"created_at":utcnow(),"row_count":len(rows),"files":files,"state_path":state_path,"analysis_state_path":analysis_path,"progress":progress or {},"timings":timings or {},"status":status}
        commit_file=f"{stem}.json";write_json(self.root/"commits"/commit_file,m)
        head={"commit_file":commit_file,"sha256":sha256(self.root/"commits"/commit_file)}
        if expected:write_json(self.root/"PREVIOUS_HEAD.json",expected)
        write_json(self.root/"HEAD.json",head)
        self.head={**head,"manifest":m}
        return head["sha256"]

    def manifests(self):
        head={k:v for k,v in (self.head or {}).items() if k!="manifest"} or None
        out=[];seen=set()
        while head:
            if head["sha256"] in seen:raise ConflictError("Cyclic commit history")
            seen.add(head["sha256"]);p=self.root/"commits"/head["commit_file"]
            if sha256(p)!=head["sha256"]:raise ConflictError("History hash mismatch")
            m=read_json(p);out.append(m);head=m["parent"]
        return list(reversed(out))

    def rows(self):
        import json
        for m in self.manifests():
            f=next(f for f in m["files"] if f["path"].startswith("chunks/"))
            p=self.root/f["path"]
            if sha256(p)!=f["sha256"]:raise ConflictError("Evidence chunk hash mismatch")
            yield from json.loads(gzip.decompress(p.read_bytes()))

class Heartbeat:
    def __init__(self,path,interval=30,task="muzero_cartpole"):
        self.path=Path(path);self.interval=min(float(interval),60);self.start=time.monotonic();self.lock=threading.Lock();self.stop_event=threading.Event()
        self.data={"task":task,"session_id":uuid.uuid4().hex,"phase":"starting","completed_steps":0,"completed_episodes":0,"completed_updates":0,"last_durable_commit":None,"last_progress_at":utcnow(),"reused":False,"timing_complete":False}
        self.thread=None
    def update(self,advance=False,**fields):
        with self.lock:
            self.data.update(fields)
            if advance:self.data["last_progress_at"]=utcnow()
    def emit(self):
        with self.lock:d={**self.data,"heartbeat_at":utcnow(),"invocation_elapsed_lower_bound_seconds":time.monotonic()-self.start}
        write_json(self.path,d)
        print(f"[{d['heartbeat_at']}] alive task={d['task']} phase={d['phase']} framework={d.get('framework','-')} condition={d.get('condition','-')} rep={d.get('tester_rep','-')} steps={d['completed_steps']} episodes={d['completed_episodes']} updates={d['completed_updates']} elapsed={d['invocation_elapsed_lower_bound_seconds']:.1f}s last_progress={d['last_progress_at']} durable={d['last_durable_commit']} reused={d['reused']}",flush=True)
    def _run(self):
        while not self.stop_event.wait(self.interval):
            try:self.emit()
            except Exception as e:print(f"HEARTBEAT WRITE ERROR: {e}",flush=True)
    def __enter__(self):
        self.emit();self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start();return self
    def __exit__(self,typ,value,tb):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2)
        self.update(phase="completed" if typ is None else "interrupted_or_error",timing_complete=typ is None,error=None if value is None else str(value))
        self.emit()

def recover_previous_commit(job_directory):
    """Explicit repair of an invalid current HEAD; preserve all rejected bytes.

    Ordinary resumption never needs this function. It refuses to roll back a
    valid current commit and records every changed pointer in a recovery receipt.
    """
    root=Path(job_directory);identity=read_json(root/'identity.json')
    head_path=root/'HEAD.json';rejected_bytes=head_path.read_bytes() if head_path.exists() else None
    try:
        current=CommitStore(root,identity,readonly=True)
        if current.head:raise ValueError('Current commit is valid; rollback is refused. Use ordinary resume.')
    except (ConflictError,json.JSONDecodeError,UnicodeDecodeError,KeyError,TypeError) as error:reason=str(error)
    else:reason='HEAD missing; restoring verified previous pointer'
    previous_path=root/'PREVIOUS_HEAD.json'
    if not previous_path.exists():raise ConflictError('No previous commit pointer exists; preserve this job for investigation')
    previous=read_json(previous_path);manifest_path=root/'commits'/previous['commit_file']
    if not manifest_path.exists() or sha256(manifest_path)!=previous['sha256']:raise ConflictError('Previous commit manifest is invalid')
    manifest=read_json(manifest_path)
    if manifest['identity_hash']!=digest(identity):raise ConflictError('Previous identity differs')
    for entry in manifest['files']:
        p=root/entry['path']
        if not p.exists() or p.stat().st_size!=entry['bytes'] or sha256(p)!=entry['sha256']:raise ConflictError('Previous evidence/state is also invalid; no automatic repair is possible')
    # Verify the complete previous evidence chain before changing the pointer.
    candidate=object.__new__(CommitStore)
    candidate.root=root;candidate.identity=identity;candidate.identity_hash=digest(identity);candidate.readonly=True
    candidate.head={**previous,'manifest':manifest}
    for ancestor in candidate.manifests():
        if ancestor.get('identity_hash')!=candidate.identity_hash:raise ConflictError('Previous evidence chain has a different identity')
    for _ in candidate.rows():pass
    if (head_path.read_bytes() if head_path.exists() else None)!=rejected_bytes:
        raise ConflictError('HEAD changed during recovery; stop its worker before repairing')
    try:rejected=json.loads(rejected_bytes) if rejected_bytes is not None else None
    except (json.JSONDecodeError,UnicodeDecodeError):rejected=None
    recovery_id=uuid.uuid4().hex;preserved=None
    if rejected_bytes is not None:
        preserved=f'recovery/{recovery_id}.rejected_head.bin';atomic_bytes(root/preserved,rejected_bytes)
    receipt={'created_at':utcnow(),'reason':reason,'rejected_head':rejected,'rejected_head_bytes_path':preserved,'rejected_head_sha256':hashlib.sha256(rejected_bytes).hexdigest() if rejected_bytes is not None else None,'recovered_head':previous,'recovered_sequence':manifest['sequence'],'timing_gap':True,'unknown_lost_active_seconds':None,'repeated_work':'requests after the restored committed engine/RNG boundary','rejected_artifacts_preserved':True}
    write_json(root/'recovery'/f'{recovery_id}.json',receipt)
    write_json(head_path,previous)
    return receipt


