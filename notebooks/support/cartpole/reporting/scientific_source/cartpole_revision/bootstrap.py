"""Idempotent dependency setup; never reinstall working PyTorch/Colab CUDA."""
from __future__ import annotations
import importlib.metadata,importlib.util,json,subprocess,sys,time
from pathlib import Path

def ensure_dependencies(analysis_only=False):
    requirements={'gymnasium':'gymnasium==0.29.1','aalpy':'aalpy==2.0.0','numpy':'numpy>=1.26,<3','scipy':'scipy>=1.11,<2','scikit-learn':'scikit-learn>=1.3,<2','pandas':'pandas>=2,<4','matplotlib':'matplotlib>=3.7,<4','torch':'torch>=2.5'}
    if analysis_only:requirements={k:v for k,v in requirements.items() if k in {'numpy','scipy','pandas','matplotlib'}}
    need=[];versions={}
    for distribution,spec in requirements.items():
        try:version=importlib.metadata.version(distribution);versions[distribution]=version
        except importlib.metadata.PackageNotFoundError:need.append(spec);continue
        if distribution=='gymnasium' and version!='0.29.1':need.append(spec)
        if distribution=='aalpy' and version!='2.0.0':need.append(spec)
    if need:
        print('Installing only missing/incompatible requirements:',need,flush=True)
        process=subprocess.Popen([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-input',*need],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        import threading
        done=threading.Event()
        def live():
            start=time.monotonic()
            while not done.wait(30):print(f'Setup alive; dependency installation elapsed={time.monotonic()-start:.0f}s (not experiment progress)',flush=True)
        t=threading.Thread(target=live,daemon=True);t.start()
        try:
            for line in process.stdout:print(line.rstrip(),flush=True)
            code=process.wait()
        finally:done.set();t.join(timeout=1)
        if code:raise RuntimeError('Dependency installation failed; production has not started')
    else:print('Required packages already available; installation skipped.',flush=True)
    if analysis_only:
        print('Read-only analysis dependencies ready; no agent/checkpoint/training components loaded.',flush=True)
        return {k:importlib.metadata.version(k) for k in requirements}
    import gymnasium,torch,numpy
    if gymnasium.__version__!='0.29.1':raise RuntimeError('Gymnasium was imported before its pinned version was installed. Restart the runtime once, then rerun setup; saved work is retained.')
    print('Python',sys.version.split()[0],'| torch',torch.__version__,'| gymnasium',gymnasium.__version__,'| numpy',numpy.__version__,flush=True)
    return {k:importlib.metadata.version(k) for k in requirements}

