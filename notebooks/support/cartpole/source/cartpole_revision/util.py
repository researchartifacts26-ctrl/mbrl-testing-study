from __future__ import annotations
import contextlib, dataclasses, datetime, hashlib, json, os, platform, random, tempfile, time
from pathlib import Path
import numpy as np

class PrerequisiteBlocked(RuntimeError):
    """A concrete external prerequisite, never a successful empty result."""

def plain(value):
    if dataclasses.is_dataclass(value): return plain(dataclasses.asdict(value))
    if isinstance(value, Path): return str(value)
    if isinstance(value, np.ndarray): return plain(value.tolist())
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, dict): return {str(k): plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    if isinstance(value, (set,frozenset)): return sorted(plain(v) for v in value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def canonical(value):
    return json.dumps(plain(value),sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def digest(value): return hashlib.sha256(canonical(value)).hexdigest()

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()

def atomic_bytes(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".pending_",dir=str(path.parent))
    try:
        with os.fdopen(fd,"wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_json(path,value): atomic_bytes(path,canonical(value))
def read_json(path): return json.loads(Path(path).read_text())
def utcnow(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def seed_for(*items): return int(digest(items)[:8],16) % (2**31-1)

def synchronize(device=None):
    try:
        import torch
        if device is not None and str(device).startswith("cuda") and torch.cuda.is_available(): torch.cuda.synchronize(device)
    except ImportError: pass

def hardware():
    result={"python":platform.python_version(),"platform":platform.platform(),"cpu_count":os.cpu_count()}
    for name in ["numpy","torch","scipy","sklearn","gymnasium","aalpy"]:
        try:
            import importlib,importlib.metadata
            mod=importlib.import_module(name)
            result[name]=getattr(mod,"__version__",None) or importlib.metadata.version(name)
        except Exception as e: result[name]={"unavailable":type(e).__name__}
    try:
        import torch
        result.update(torch_threads=torch.get_num_threads(),cuda=torch.cuda.is_available(),gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except ImportError: pass
    return result

def capture_rng():
    state={"python":random.getstate(),"numpy_legacy":np.random.get_state()}
    try:
        import torch
        state["torch"]=torch.get_rng_state()
        if torch.cuda.is_available(): state["cuda"]=torch.cuda.get_rng_state_all()
    except ImportError: pass
    return state

def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy_legacy"])
    if "torch" in state:
        import torch
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state["cuda"])

