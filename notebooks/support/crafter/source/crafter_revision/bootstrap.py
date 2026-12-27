"""Version-pinned, idempotent installation for the recovered Dreamer source.

Call before importing JAX/NumPy in a fresh Colab runtime. The function checks the
actual installed versions and source hashes; repeated calls do not reinstall.
A new Colab VM still needs its Python packages installed, but pip's download cache
can reside on the executing account's own Drive. No source agent files are edited.
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LOCK_PATH = Path(__file__).resolve().parents[1] / 'config' / 'backend_lock.json'
_RUNTIME_RESTART_REQUIRED = []


def lock_profile():
    return json.loads(LOCK_PATH.read_text())


def verify_source(source_root):
    root=Path(source_root).resolve(); lock=lock_profile(); actual={}; errors=[]
    for rel,want in lock['source_hashes'].items():
        path=root/rel
        if not path.is_file(): errors.append(f'missing {rel}');continue
        digest=hashlib.sha256(path.read_bytes()).hexdigest();actual[rel]=digest
        if digest!=want:errors.append(f'source mismatch {rel}')
    if errors:
        raise RuntimeError('Unsupported Dreamer source: '+ '; '.join(errors)+
                           '. Use the pinned source installation; never load into an arbitrary current clone.')
    return {'source_commit':lock['source_commit'],'source_root':str(root),'source_hashes':actual}


def verify_runtime(config=None):
    cfg=(config or {}).get('backend',config or {})
    lock=lock_profile(); requirements=dict(lock['packages'])
    if cfg.get('platform','cuda') in ('cuda','gpu'):
        requirements.update(lock.get('cuda_packages',{}))
    requirements['crafter']=str(cfg.get('crafter_version',requirements['crafter']))
    if requirements['crafter'] not in lock['crafter_supported_versions']:
        raise RuntimeError('Crafter version has no source-checked backend.')
    actual={};errors=[]
    for name,want in requirements.items():
        try:got=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:got=None
        actual[name]=got
        if got!=want:errors.append(f'{name}: installed={got}, required={want}')
    if errors:
        raise RuntimeError('Pinned runtime is not active: '+ '; '.join(errors))
    root=Path(cfg.get('source_root','/content/dreamerv3-pinned'))
    return {'packages':actual,**verify_source(root)}


def _run(command, heartbeat=None):
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,bufsize=1)
    # Reader thread prevents a silent download/compiler from blocking heartbeat.
    import queue,threading
    q=queue.Queue()
    def reader():
        for line in process.stdout:q.put(line)
    thread=threading.Thread(target=reader,daemon=True);thread.start()
    started=time.monotonic();last=0
    while process.poll() is None or thread.is_alive() or not q.empty():
        try:line=q.get(timeout=1);print(line.rstrip(),flush=True)
        except queue.Empty:pass
        now=time.monotonic()
        if now-last>=30:
            print(f'[setup heartbeat] elapsed={now-started:.0f}s; process_active={process.poll() is None}',flush=True)
            if heartbeat:heartbeat(phase='dependency_install',elapsed_seconds=now-started)
            last=now
    if process.returncode:raise subprocess.CalledProcessError(process.returncode,command)


def ensure_runtime(config=None, heartbeat=None):
    global _RUNTIME_RESTART_REQUIRED
    config=config or {};cfg=config.get('backend',config)
    lock=lock_profile();packages=dict(lock['packages'])
    if cfg.get('platform','cuda') in ('cuda','gpu'):
        packages.update(lock.get('cuda_packages',{}))
    packages['crafter']=str(cfg.get('crafter_version',packages['crafter']))
    source_root=Path(cfg.get('source_root','/content/dreamerv3-pinned')).resolve()
    if sys.version_info[:2] not in ((3,11),(3,12)):
        raise RuntimeError('This pinned Dreamer/JAX build supports Python3.11/3.12. Use a compatible Colab runtime; no automatic scientific dependency upgrade.')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    os.environ.setdefault('TF_CUDNN_DETERMINISTIC','1')
    cache=cfg.get('pip_cache_dir')
    if cache:
        Path(cache).mkdir(parents=True,exist_ok=True);os.environ['PIP_CACHE_DIR']=str(cache)
    missing=[]
    for name,version in packages.items():
        try:got=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:got=None
        if got!=version:missing.append(name)
    if missing:
        aliases={'ruamel.yaml':'ruamel.yaml','pillow':'PIL','ml-dtypes':'ml_dtypes','jaxlib':'jaxlib',
                 'jax-cuda12-plugin':'jax_plugins.xla_cuda12','jax-cuda12-pjrt':'jax_cuda12_pjrt'}
        imported_changes=[name for name in missing
                          if any(key==aliases.get(name,name) or key.startswith(aliases.get(name,name)+'.') for key in sys.modules)]
        if 'jax' in sys.modules:
            imported_changes.extend(name for name in missing if name in lock.get('cuda_packages',{}))
        _RUNTIME_RESTART_REQUIRED=sorted(set(_RUNTIME_RESTART_REQUIRED)|set(imported_changes))
        specs=[f'{name}=={version}' for name,version in packages.items() if name!='jax']
        specs.append('jax[cuda12]==0.4.33' if cfg.get('platform','cuda') in ('cuda','gpu') else 'jax==0.4.33')
        _run([sys.executable,'-m','pip','install','--disable-pip-version-check',*specs],heartbeat)
    if not source_root.exists():
        _run(['git','clone','--filter=blob:none',lock['source_repository'],str(source_root)],heartbeat)
        _run(['git','-C',str(source_root),'checkout','--detach',lock['source_commit']],heartbeat)
    # Existing mismatching trees are never overwritten or reset.
    source=verify_source(source_root)
    if str(source_root) not in sys.path:sys.path.insert(0,str(source_root))
    receipt={'installed_packages':missing,'source':source,
             'packages':{name:importlib.metadata.version(name) for name in packages},
             'restart_required':bool(_RUNTIME_RESTART_REQUIRED),
             'restart_reason_packages':list(_RUNTIME_RESTART_REQUIRED),'python':sys.version}
    if _RUNTIME_RESTART_REQUIRED:
        print('Installation finished. Restart the Colab session once, then rerun setup: already-loaded packages changed: '+', '.join(_RUNTIME_RESTART_REQUIRED),flush=True)
    else:
        print('Pinned Dreamer runtime ready. Packages reused: '+str(len(packages)-len(missing)),flush=True)
    return receipt
