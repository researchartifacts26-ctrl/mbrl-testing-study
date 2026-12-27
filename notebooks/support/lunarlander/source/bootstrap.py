"""Colab dependency setup, only when missing/incompatible; no trainer/Ray install."""
from __future__ import annotations
import importlib.metadata as md
import importlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ANALYSIS_REQUIREMENTS = ["numpy>=1.26,<3", "scipy>=1.13,<2", "pandas>=2.2,<3", "matplotlib>=3.8,<4"]
EXPERIMENT_REQUIREMENTS = ["scikit-learn>=1.5,<2", "aalpy==2.0.0", "gym==0.23.1", "Box2D==2.3.10"]


def activate_package_source(package_root, required_version="1.0.1"):
    """Use the selected staged release in an idle notebook kernel after an update."""
    source = (Path(package_root) / "src").resolve()
    loaded = sys.modules.get("lunar_revision")
    old_file = getattr(loaded, "__file__", None)
    if old_file and Path(old_file).resolve().parent != source / "lunar_revision":
        for name in list(sys.modules):
            if name == "lunar_revision" or name.startswith("lunar_revision."):
                del sys.modules[name]
    text = str(source)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
    importlib.invalidate_caches()
    module = importlib.import_module("lunar_revision")
    if Path(module.__file__).resolve().parent != source / "lunar_revision":
        raise RuntimeError("The selected package source did not become active; restart the idle runtime before continuing.")
    if module.__version__ != required_version:
        raise RuntimeError(f"Expected source release {required_version}, observed {module.__version__}; select the corrected package.")
    print("Active source release:", module.__version__, flush=True)
    return module.__version__


def install_requirements(analysis_only=False, historical_overrides=None):
    setup_started = time.monotonic()
    from packaging.requirements import Requirement
    requirements = ANALYSIS_REQUIREMENTS + ([] if analysis_only else EXPERIMENT_REQUIREMENTS)
    if historical_overrides:
        replaced = set(historical_overrides)
        requirements = [r for r in requirements if Requirement(r).name not in replaced]
        requirements += [f"{name}=={version}" for name,version in historical_overrides.items()]
    needed=[]
    for text in requirements:
        req=Requirement(text)
        try:version=md.version(req.name)
        except md.PackageNotFoundError:version=None
        if version is None or version not in req.specifier:needed.append(text)
    if needed:
        stop=threading.Event()
        def heartbeat():
            while not stop.wait(30):
                print("alive | phase=dependency_install | reused=False | installing declared missing requirements",flush=True)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        start=time.monotonic()
        try:
            print("Installing once for this runtime:",needed,flush=True)
            subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",*needed],check=True)
        finally:stop.set();thread.join(timeout=1)
        print(f"Dependency installation wall time: {time.monotonic()-start:.1f}s",flush=True)
    else:print("Compatible dependencies already available; installation skipped.",flush=True)
    if not analysis_only:
        try:
            version=md.version("torch")
        except md.PackageNotFoundError:
            raise RuntimeError("PyTorch is absent. Use a standard Colab runtime with PyTorch, or install a device-compatible PyTorch>=2.5 explicitly. This bootstrap does not silently download/reinstall a large CUDA stack.")
        from packaging.version import Version
        if Version(version.split("+")[0]) < Version("2.5"):
            raise RuntimeError("The loader uses PyTorch>=2.5 safe loading; select a compatible Colab runtime.")
    versions={}
    for name in ["numpy","scipy","pandas","matplotlib","scikit-learn","aalpy","gym","Box2D","box2d-py","torch"]:
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:pass
    print(json.dumps(versions,indent=2),flush=True)
    print("Gym0.23.1/Box2D2.3.10 are tested reconstruction dependencies, not proof of historical versions. Preflight checks any historical environment manifest.",flush=True)
    return {"installed":needed,"versions":versions,"python":sys.version,
            "setup_wall_seconds":time.monotonic()-setup_started,"scope":"dependency_check_and_install","includes_notebook_upload_idle_time":False}

