"""Private, exact-software CPU environment for the saved CartPole campaign.

This module only prepares software. It never imports or launches experiment
code, mounts Drive, edits the notebook's installed packages, or writes to Drive.
Every subprocess is owned by this call and is stopped on interruption/deadline.
"""
from __future__ import annotations

import codecs
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid


ENVIRONMENT_SCHEMA = "cartpole_exact_cpu_environment_v1"
PYPI_INDEX = "https://pypi.org/simple"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
PIP_BOOTSTRAP_VERSION = "25.3"
PIP_BOOTSTRAP_METHOD = "without_pip_then_host_pip_python"
EXACT_VERSIONS = {
    "torch": "2.14.1+cu130",
    "numpy": "2.4.6",
    "scipy": "1.16.3",
    "scikit-learn": "1.6.1",
    "aalpy": "2.0.0",
    "gymnasium": "0.29.1",
}
BASELINE_PROFILE = {
    "cpu_capability": "AVX512",
    "deterministic_algorithms": False,
    "device": "cpu",
    "device_type": "cpu",
    "dtype": "torch.float32",
    "machine": "x86_64",
    "numpy": "2.4.6",
    "precision": "float32",
    "processor": "Intel(R) Xeon(R) CPU @ 2.20GHz",
    "tester_libraries": {"aalpy": "2.0.0", "scikit-learn": "1.6.1", "scipy": "1.16.3"},
    "torch_threads": 1,
    "torch_version": "2.14.1+cu130",
}
REQUIRED_DISTRIBUTIONS = tuple(EXACT_VERSIONS) + ("pandas", "matplotlib", "threadpoolctl")


class EnvironmentSetupError(RuntimeError):
    def __init__(self, message, *, stage=None, child_stopped=None, environment_root=None):
        super().__init__(message)
        self.stage = stage
        self.child_stopped = child_stopped
        self.environment_root = environment_root


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def exact_differences(expected, actual, path=""):
    """Typed comparison: unknown/missing fields and bool/int substitutions fail."""
    if type(expected) is not type(actual):
        return [{"field": path or "<root>", "expected": expected, "actual": actual}]
    if isinstance(expected, dict):
        result = []
        for key in sorted(set(expected) | set(actual)):
            location = f"{path}.{key}" if path else key
            if key not in expected or key not in actual:
                result.append({"field": location, "expected_present": key in expected,
                               "actual_present": key in actual})
            else:
                result.extend(exact_differences(expected[key], actual[key], location))
        return result
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [{"field": path, "expected": expected, "actual": actual}]
        return [row for index, (left, right) in enumerate(zip(expected, actual))
                for row in exact_differences(left, right, f"{path}[{index}]")]
    return [] if expected == actual else [{"field": path or "<root>", "expected": expected, "actual": actual}]


def validate_expected_profile(expected_profile):
    differences = exact_differences(BASELINE_PROFILE, expected_profile)
    if differences:
        raise EnvironmentSetupError("Expected profile is not the exact saved CartPole CPU profile: "
                                    + json.dumps(differences, sort_keys=True), stage="expected_profile")
    return json.loads(json.dumps(expected_profile))


def allocated_capacity(logical_cpus, affinity_cpus, quota_cpus=None, quota_source=None):
    for label, value in (("logical_cpus", logical_cpus), ("affinity_cpus", affinity_cpus)):
        if type(value) is not int or value <= 0:
            raise EnvironmentSetupError(f"Invalid {label}; allocation cannot be inferred.", stage="cpu_capacity")
    if quota_cpus is not None and (type(quota_cpus) not in (int, float)
                                    or not math.isfinite(quota_cpus) or quota_cpus <= 0):
        raise EnvironmentSetupError("Invalid cgroup CPU quota.", stage="cpu_capacity")
    effective = min(logical_cpus, affinity_cpus, quota_cpus if quota_cpus is not None else float("inf"))
    concurrency = min(8, max(1, math.floor(effective)))
    return {"logical_cpus": logical_cpus, "affinity_cpus": affinity_cpus,
            "quota_cpus": quota_cpus, "quota_source": quota_source,
            "effective_cpu_capacity": effective, "concurrent_processes": concurrency,
            "logical_shards": 8, "capacity_below_one_cpu": effective < 1}


def _optional_text(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def inspect_host():
    """Exact named local system files only; no package imports or directory scans."""
    logical = os.cpu_count()
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else logical
    quota = None
    source = None
    v2 = _optional_text("/sys/fs/cgroup/cpu.max")
    if v2 is not None:
        parts = v2.split()
        if len(parts) != 2 or not parts[1].isdigit() or int(parts[1]) <= 0:
            raise EnvironmentSetupError("Unrecognized cpu.max allocation.", stage="cpu_capacity")
        if parts[0] != "max":
            if not parts[0].isdigit() or int(parts[0]) <= 0:
                raise EnvironmentSetupError("Unrecognized cpu.max quota.", stage="cpu_capacity")
            quota, source = int(parts[0]) / int(parts[1]), "/sys/fs/cgroup/cpu.max"
    else:
        for directory in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
            limit = _optional_text(directory + "/cpu.cfs_quota_us")
            period = _optional_text(directory + "/cpu.cfs_period_us")
            if limit is None and period is None:
                continue
            if limit is None or period is None:
                raise EnvironmentSetupError("Incomplete cgroup CPU quota record.", stage="cpu_capacity")
            try:
                quota_value, period_value = int(limit.strip()), int(period.strip())
            except ValueError as error:
                raise EnvironmentSetupError("Invalid cgroup CPU quota record.", stage="cpu_capacity") from error
            if period_value <= 0 or quota_value == 0 or quota_value < -1:
                raise EnvironmentSetupError("Invalid cgroup CPU quota values.", stage="cpu_capacity")
            if quota_value > 0:
                quota, source = quota_value / period_value, directory + "/cpu.cfs_quota_us"
            break
    cpu_info = _optional_text("/proc/cpuinfo")
    processors = []
    for line in (cpu_info or "").splitlines():
        label, separator, value = line.partition(":")
        if separator and label.strip() == "model name":
            processors.append(value.strip())
    if not processors or len(set(processors)) != 1:
        raise EnvironmentSetupError("CPU processor identity is missing or heterogeneous.", stage="host_identity")
    return {"python_version": list(sys.version_info[:3]), "machine": platform.machine(),
            "processor": processors[0], "platform": sys.platform,
            "cpu_capacity": allocated_capacity(logical, affinity, quota, source)}


def validate_host(host, expected_profile):
    version = host.get("python_version")
    if not isinstance(version, (list, tuple)) or len(version) != 3 or any(type(x) is not int for x in version):
        raise EnvironmentSetupError("Python version could not be established.", stage="host_identity")
    if tuple(version[:2]) != (3, 13):
        raise EnvironmentSetupError("This continuation requires Python 3.13.x; patch releases are context only. "
                                    "No global Python or packages were changed.", stage="host_identity")
    if host.get("platform") != "linux":
        raise EnvironmentSetupError("The saved continuation requires the Linux Colab runtime.", stage="host_identity")
    for field in ("machine", "processor"):
        if type(host.get(field)) is not str or host[field] != expected_profile[field]:
            raise EnvironmentSetupError(f"Saved {field} is {expected_profile[field]!r}; this allocation reports "
                                        f"{host.get(field)!r}. No installation was started and no profile waiver is applied.",
                                        stage="host_identity")
    capacity = host.get("cpu_capacity", {})
    checked = allocated_capacity(capacity.get("logical_cpus"), capacity.get("affinity_cpus"),
                                 capacity.get("quota_cpus"), capacity.get("quota_source"))
    if exact_differences(checked, capacity):
        raise EnvironmentSetupError("Inconsistent observed CPU allocation.", stage="cpu_capacity")
    return checked


def validate_local_path(value, *, must_exist=False):
    """Do not follow a Drive alias, even when the supplied spelling is /content."""
    if not isinstance(value, (str, os.PathLike)):
        raise EnvironmentSetupError("Local environment path must be a path string.", stage="local_path")
    supplied = Path(value)
    if not supplied.is_absolute() or ".." in supplied.parts:
        raise EnvironmentSetupError("Local environment paths must be absolute without '..'.", stage="local_path")
    normalized = os.path.normpath(str(supplied))
    canonical = os.path.realpath(normalized)
    for path in (normalized, canonical):
        if path == "/content" or not path.startswith("/content/"):
            raise EnvironmentSetupError("Environment setup writes only below a dedicated local /content directory.", stage="local_path")
        if path == "/content/drive" or path.startswith("/content/drive/"):
            raise EnvironmentSetupError("Drive paths are forbidden for environment setup.", stage="local_path")
    if normalized != canonical:
        raise EnvironmentSetupError("Symlinked environment paths are refused; use a direct local /content path.", stage="local_path")
    for ancestor in [Path(canonical), *Path(canonical).parents]:
        if str(ancestor) == "/content":
            break
        if ancestor.exists() and os.path.ismount(ancestor):
            raise EnvironmentSetupError("A mounted directory below /content is not an approved local environment path.", stage="local_path")
    if must_exist and not Path(canonical).is_dir():
        raise EnvironmentSetupError("The explicitly requested owned environment is not present.", stage="local_path")
    return Path(canonical)


def _new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_regular_json(path):
    info = Path(path).lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 262144:
        raise EnvironmentSetupError("Owned environment receipt is not a small regular file.", stage="reuse_receipt")
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EnvironmentSetupError("Owned environment receipt is not an object.", stage="reuse_receipt")
    return value


def child_environment(environment_root, inherited=None):
    """Subprocess-only settings; the notebook's os.environ is never modified."""
    environment = dict(os.environ if inherited is None else inherited)
    for key in list(environment):
        if key.startswith("PIP_") or key.startswith("PYTHON") or key in {"VIRTUAL_ENV", "CONDA_PREFIX"}:
            environment.pop(key, None)
    root = str(environment_root)
    environment.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1", "PIP_CONFIG_FILE": os.devnull,
                        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1",
                        # pip --python dispatches a child without the host's -B.
                        # Keep its imports from writing bytecode into host pip.
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "TMPDIR": root + "/tmp", "TMP": root + "/tmp", "TEMP": root + "/tmp",
                        "XDG_CACHE_HOME": root + "/cache", "MPLCONFIGDIR": root + "/cache/matplotlib",
                        "TORCH_HOME": root + "/cache/torch", "CUDA_CACHE_PATH": root + "/cache/cuda"})
    return environment


HOST_PIP_PROBE_CODE = r'''
import importlib.metadata, json, pathlib, sys
import pip
print("CARTPOLE_HOST_PIP_PROBE=" + json.dumps({
    "status": "HOST_PIP_OBSERVED", "version": str(pip.__version__),
    "metadata_version": importlib.metadata.version("pip"),
    "origin": str(pathlib.Path(pip.__file__).resolve()),
    "executable": sys.executable, "packages_installed": False,
}, sort_keys=True), flush=True)
'''


PRIVATE_BOOTSTRAP_PROBE_CODE = r'''
import importlib.metadata, importlib.util, json, pathlib, re, site, sys, sysconfig
request = json.loads(sys.argv[1])
root = pathlib.Path(request["venv_root"])
expected_executable = root / "bin/python"
def emit(value):
    print("CARTPOLE_PRIVATE_BOOTSTRAP_PROBE=" + json.dumps(value, sort_keys=True), flush=True)
def stop(status):
    emit({"status": status}); raise SystemExit(0)
def inside(path):
    return pathlib.Path(path).resolve().is_relative_to(root)
if root.resolve() != root or pathlib.Path(sys.prefix).resolve() != root or sys.prefix == sys.base_prefix:
    stop("NOT_PRIVATE_VENV")
if pathlib.Path(sys.executable) != expected_executable or expected_executable.is_symlink() or expected_executable.resolve() != expected_executable:
    stop("PRIVATE_EXECUTABLE_MISMATCH")
if site.ENABLE_USER_SITE is not False or not sys.flags.isolated:
    stop("PRIVATE_INTERPRETER_NOT_ISOLATED")
paths = list(dict.fromkeys([sysconfig.get_paths()[key] for key in ("purelib", "platlib")]))
if not all(inside(path) for path in paths):
    stop("PACKAGE_PATH_ESCAPES_PRIVATE_VENV")
normalize = lambda value: re.sub(r"[-_.]+", "-", value).lower()
versions = [distribution.version for distribution in importlib.metadata.distributions(path=paths)
            if normalize(distribution.metadata.get("Name", "")) == "pip"]
spec = importlib.util.find_spec("pip")
value = {"status": "PRIVATE_BOOTSTRAP_OBSERVED", "mode": request["mode"],
         "venv_prefix": str(root), "executable": str(expected_executable),
         "python_version": list(sys.version_info[:3]), "package_paths": paths,
         "isolated": True, "user_site_enabled": False,
         "pip_metadata_versions": versions, "pip_version": None, "pip_origin": None,
         "experiments_launched": False}
if request["mode"] == "fresh":
    if spec is not None or versions:
        stop("FRESH_PRIVATE_VENV_ALREADY_HAS_PIP")
elif request["mode"] == "pinned":
    if spec is None or not spec.origin or not inside(spec.origin) or versions != [request["pip_version"]]:
        stop("PRIVATE_PIP_MISSING_AMBIGUOUS_OR_WRONG_VERSION")
    import pip
    if not inside(pip.__file__) or str(pip.__version__) != request["pip_version"]:
        stop("PRIVATE_PIP_IMPORT_MISMATCH")
    value.update(pip_version=str(pip.__version__), pip_origin=str(pathlib.Path(pip.__file__).resolve()))
else:
    stop("UNKNOWN_BOOTSTRAP_PROBE_MODE")
emit(value)
'''


RUNTIME_PROBE_CODE = r'''
import importlib.metadata, json, os, pathlib, platform, re, sys, sysconfig
request = json.loads(sys.argv[1])
root = pathlib.Path(request["venv_root"]).resolve()
def emit(value):
    print("CARTPOLE_ENVIRONMENT_PROBE=" + json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
def inside(path):
    return pathlib.Path(path).resolve().is_relative_to(root)
if pathlib.Path(sys.prefix).resolve() != root or sys.prefix == sys.base_prefix:
    emit({"status": "NOT_PRIVATE_VENV"}); raise SystemExit(0)
paths = list(dict.fromkeys([sysconfig.get_paths()[key] for key in ("purelib", "platlib")]))
if not all(inside(path) for path in paths):
    emit({"status": "PACKAGE_PATH_ESCAPES_PRIVATE_VENV"}); raise SystemExit(0)
normalize = lambda value: re.sub(r"[-_.]+", "-", value).lower()
found = {name: [] for name in request["required"]}
for distribution in importlib.metadata.distributions(path=paths):
    name = normalize(distribution.metadata.get("Name", ""))
    if name in found:
        found[name].append(distribution.version)
issues = [{"package": name, "metadata_matches": len(values), "versions": values}
          for name, values in found.items() if len(values) != 1]
if issues:
    emit({"status": "PRIVATE_PACKAGES_MISSING_OR_AMBIGUOUS", "issues": issues}); raise SystemExit(0)
versions = {name: values[0] for name, values in found.items()}
wrong = [{"package": name, "expected": expected, "actual": versions.get(name)}
         for name, expected in request["exact_versions"].items() if versions.get(name) != expected]
if wrong:
    emit({"status": "PRIVATE_PACKAGE_VERSION_MISMATCH", "issues": wrong, "versions": versions}); raise SystemExit(0)
import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits
if not inside(np.__file__) or not inside(torch.__file__):
    emit({"status": "IMPORTED_PACKAGE_ESCAPES_PRIVATE_VENV"}); raise SystemExit(0)
if str(np.__version__) != versions["numpy"] or str(torch.__version__) != versions["torch"]:
    emit({"status": "IMPORTED_VERSION_DIFFERS_FROM_METADATA", "versions": versions}); raise SystemExit(0)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(False)
with threadpool_limits(limits=1):
    tensor = torch.empty(0, device="cpu", dtype=torch.float32)
    processors = []
    for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "model name":
            processors.append(value.strip())
    processor = processors[0] if processors and len(set(processors)) == 1 else None
    profile = {
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device": str(tensor.device), "device_type": tensor.device.type,
        "dtype": str(tensor.dtype), "machine": platform.machine(), "numpy": str(np.__version__),
        "precision": "float32" if tensor.dtype == torch.float32 else "unknown",
        "processor": processor, "tester_libraries": {name: versions[name] for name in ("aalpy", "scikit-learn", "scipy")},
        "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__)
    }
    emit({"status": "PRIVATE_RUNTIME_OBSERVED", "execution_profile": profile, "versions": versions,
          "python_version": list(sys.version_info[:3]), "venv_prefix": str(root),
          "numpy_origin": str(pathlib.Path(np.__file__).resolve()), "torch_origin": str(pathlib.Path(torch.__file__).resolve()),
          "torch_interop_threads": torch.get_num_interop_threads(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
          "threadpools": threadpool_info(), "model_restored": False, "experiments_launched": False,
          "scope": "fresh isolated child CPU/float32/one-thread target; notebook kernel untouched"})
'''


def command_plan(environment_root, host_executable):
    """Pure command plan; no install, process, or filesystem access."""
    root = Path(environment_root)
    venv = root / "venv"
    interpreter = str(venv / "bin/python")
    pip = [interpreter, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input"]
    install = ["install", "--no-cache-dir", "--progress-bar", "off", "--only-binary=:all:"]
    # Only the exact Torch wheel is fetched from the official Torch index.
    # A second explicit Torch requirement asks the PyPI resolver to install its
    # dependencies while retaining that already-installed exact local build.
    pins = [f"{name}=={version}" for name, version in EXACT_VERSIONS.items()]
    bootstrap_request = {"venv_root": str(venv), "pip_version": PIP_BOOTSTRAP_VERSION}
    host_pip = [str(host_executable), "-I", "-B", "-m", "pip", "--isolated",
                "--disable-pip-version-check", "--no-input", "--python", interpreter]
    return [
        {"stage": "create_private_venv", "argv": [str(host_executable), "-I", "-B", "-m", "venv", "--copies", "--without-pip", str(venv)]},
        {"stage": "verify_fresh_private_interpreter", "argv": [interpreter, "-I", "-B", "-c", PRIVATE_BOOTSTRAP_PROBE_CODE,
             json.dumps({**bootstrap_request, "mode": "fresh"}, sort_keys=True)]},
        {"stage": "inspect_host_pip_support", "argv": [str(host_executable), "-I", "-B", "-c", HOST_PIP_PROBE_CODE]},
        {"stage": "bootstrap_private_pip", "argv": host_pip + install + ["--no-deps", "--index-url", PYPI_INDEX,
             "pip==" + PIP_BOOTSTRAP_VERSION]},
        {"stage": "verify_bootstrapped_private_pip", "argv": [interpreter, "-I", "-B", "-c", PRIVATE_BOOTSTRAP_PROBE_CODE,
             json.dumps({**bootstrap_request, "mode": "pinned"}, sort_keys=True)]},
        {"stage": "install_exact_torch_wheel", "argv": pip + install + ["--no-deps", "--index-url", TORCH_INDEX, "torch==2.14.1+cu130"]},
        {"stage": "install_exact_dependencies", "argv": pip + install + ["--index-url", PYPI_INDEX] + pins
             + ["pandas>=2,<4", "matplotlib>=3.7,<4", "threadpoolctl"]},
        {"stage": "pip_dependency_check", "argv": pip + ["check"]},
        {"stage": "observe_private_runtime", "argv": [interpreter, "-I", "-B", "-c", RUNTIME_PROBE_CODE,
             json.dumps({"venv_root": str(venv), "required": list(REQUIRED_DISTRIBUTIONS), "exact_versions": EXACT_VERSIONS}, sort_keys=True)]},
    ]


def _group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _stop_process_group(process, seconds=5.0):
    """Only the new session/process group created for this owned command."""
    end = time.monotonic() + seconds
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    soft_end = min(end, time.monotonic() + .5)
    while time.monotonic() < soft_end:
        process.poll()
        if not _group_alive(process.pid):
            break
        time.sleep(min(.05, max(0, soft_end - time.monotonic())))
    if _group_alive(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    while time.monotonic() < end:
        process.poll()
        if process.returncode is not None and not _group_alive(process.pid):
            return True
        time.sleep(min(.05, max(0, end - time.monotonic())))
    process.poll()
    return process.returncode is not None and not _group_alive(process.pid)


def run_owned_command(argv, *, cwd, environment, deadline, stage, emit=print):
    """Stream logs without blocking on readline; deadline includes every stage."""
    if time.monotonic() >= deadline:
        raise EnvironmentSetupError("Environment deadline reached before starting another child.", stage=stage, child_stopped=True)
    emit(f"[environment] {stage}; no experiments started")
    process = None
    selector = None
    output = ""
    line_buffer = ""
    began = time.monotonic()
    next_heartbeat = began + 30.0
    eof = False
    try:
        process = subprocess.Popen(argv, cwd=str(cwd), env=environment, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        while not (eof and process.poll() is not None):
            now = time.monotonic()
            if now >= deadline:
                stopped = _stop_process_group(process)
                raise EnvironmentSetupError("Environment setup reached its total deadline; this child was stopped."
                                            if stopped else "Environment deadline reached; child stop could not be confirmed. Do not launch continuation.",
                                            stage=stage, child_stopped=stopped)
            if now >= next_heartbeat:
                emit(f"[environment] {int(now - began)}s in {stage}; setup alive; no experiments started")
                next_heartbeat = now + 30.0
            for key, _ in selector.select(min(.25, max(0, deadline - now))):
                data = os.read(key.fileobj.fileno(), 65536)
                if not data:
                    selector.unregister(key.fileobj)
                    eof = True
                    text = decoder.decode(b"", final=True)
                else:
                    text = decoder.decode(data)
                output = (output + text)[-262144:]
                line_buffer += text
                while "\n" in line_buffer:
                    line, line_buffer = line_buffer.split("\n", 1)
                    if line and not line.startswith("CARTPOLE_ENVIRONMENT_PROBE="):
                        emit("[environment] " + line[:4000])
                if len(line_buffer) > 8192:
                    emit("[environment] " + line_buffer[:4000])
                    line_buffer = line_buffer[-4000:]
        process.wait()
        if line_buffer and not line_buffer.startswith("CARTPOLE_ENVIRONMENT_PROBE="):
            emit("[environment] " + line_buffer[:4000])
        if _group_alive(process.pid):
            stopped = _stop_process_group(process)
            raise EnvironmentSetupError("A setup command left a child process behind; continuation is stopped.",
                                        stage=stage, child_stopped=stopped)
        if process.returncode:
            raise EnvironmentSetupError(f"{stage} failed (exit {process.returncode}); no fallback version was installed. "
                                        + output[-4000:], stage=stage, child_stopped=True)
        return {"returncode": process.returncode, "output": output, "child_stopped": True,
                "elapsed_seconds": time.monotonic() - began}
    except BaseException as error:
        if process is None:
            raise
        if isinstance(error, EnvironmentSetupError) and error.child_stopped is not None:
            raise
        stopped = _stop_process_group(process)
        if not stopped:
            raise EnvironmentSetupError("Setup interrupted, but owned child stop could not be confirmed. Do not launch continuation.",
                                        stage=stage, child_stopped=False) from error
        if isinstance(error, KeyboardInterrupt):
            error.environment_setup = {"child_stopped": True, "stage": stage, "experiments_launched": False}
        raise
    finally:
        if selector is not None:
            selector.close()
        if process is not None and process.stdout is not None:
            process.stdout.close()


def _one_bootstrap_observation(output, prefix, stage):
    records = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(records) != 1:
        raise EnvironmentSetupError("Bootstrap check did not return one unambiguous observation.",
                                    stage=stage, child_stopped=True)
    try:
        value = json.loads(records[0])
    except (TypeError, ValueError) as error:
        raise EnvironmentSetupError("Bootstrap check returned invalid JSON.", stage=stage, child_stopped=True) from error
    if not isinstance(value, dict):
        raise EnvironmentSetupError("Bootstrap observation is not an object.", stage=stage, child_stopped=True)
    return value


def parse_host_pip_observation(output, host_executable):
    """Only use an existing host pip with its documented --python facility."""
    stage = "inspect_host_pip_support"
    value = _one_bootstrap_observation(output, "CARTPOLE_HOST_PIP_PROBE=", stage)
    version = value.get("version")
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?(?:\.post\d+)?", version) if isinstance(version, str) else None
    if value.get("status") != "HOST_PIP_OBSERVED" or match is None \
            or tuple(int(item) for item in match.groups()) < (22, 3) \
            or value.get("metadata_version") != version or value.get("executable") != str(host_executable) \
            or value.get("packages_installed") is not False \
            or not isinstance(value.get("origin"), str) or not Path(value["origin"]).is_absolute():
        raise EnvironmentSetupError("Existing host pip must be an observed stable version >=22.3 with --python support. "
                                    "No global pip upgrade, ensurepip, or fallback installer will be used: "
                                    + json.dumps(value, sort_keys=True), stage=stage, child_stopped=True)
    return value


def parse_private_bootstrap_observation(output, environment_root, mode):
    stage = "verify_fresh_private_interpreter" if mode == "fresh" else "verify_bootstrapped_private_pip"
    value = _one_bootstrap_observation(output, "CARTPOLE_PRIVATE_BOOTSTRAP_PROBE=", stage)
    root = Path(environment_root) / "venv"
    version = value.get("python_version")
    paths = value.get("package_paths")
    if value.get("status") != "PRIVATE_BOOTSTRAP_OBSERVED" or value.get("mode") != mode \
            or value.get("venv_prefix") != str(root) or value.get("executable") != str(root / "bin/python") \
            or value.get("isolated") is not True or value.get("user_site_enabled") is not False \
            or value.get("experiments_launched") is not False \
            or not isinstance(version, list) or len(version) != 3 \
            or any(type(item) is not int for item in version) or version[:2] != [3, 13] \
            or not isinstance(paths, list) or not paths \
            or any(not isinstance(path, str) or not Path(path).is_absolute()
                   or not Path(path).resolve().is_relative_to(root) for path in paths):
        raise EnvironmentSetupError("Private interpreter isolation did not verify before proceeding: "
                                    + json.dumps(value, sort_keys=True), stage=stage, child_stopped=True)
    if mode == "fresh":
        valid = value.get("pip_metadata_versions") == [] and value.get("pip_version") is None and value.get("pip_origin") is None
    elif mode == "pinned":
        origin = value.get("pip_origin")
        valid = value.get("pip_metadata_versions") == [PIP_BOOTSTRAP_VERSION] \
            and value.get("pip_version") == PIP_BOOTSTRAP_VERSION and isinstance(origin, str) \
            and Path(origin).is_absolute() and Path(origin).resolve().is_relative_to(root)
    else:
        valid = False
    if not valid:
        raise EnvironmentSetupError("Private pip bootstrap state did not verify; no fallback or scientific install: "
                                    + json.dumps(value, sort_keys=True), stage=stage, child_stopped=True)
    return value


def parse_runtime_observation(output, expected_profile, environment_root):
    prefix = "CARTPOLE_ENVIRONMENT_PROBE="
    records = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(records) != 1:
        raise EnvironmentSetupError("Private runtime did not return one unambiguous observation.", stage="observe_private_runtime", child_stopped=True)
    observed = json.loads(records[0])
    if not isinstance(observed, dict) or observed.get("status") != "PRIVATE_RUNTIME_OBSERVED":
        raise EnvironmentSetupError("Private runtime is not ready: " + json.dumps(observed, sort_keys=True),
                                    stage="observe_private_runtime", child_stopped=True)
    differences = exact_differences(expected_profile, observed.get("execution_profile"))
    if differences:
        raise EnvironmentSetupError("Actual private CPU profile does not match saved profile; no waiver: "
                                    + json.dumps(differences, sort_keys=True), stage="observe_private_runtime", child_stopped=True)
    expected_venv = str(Path(environment_root) / "venv")
    if observed.get("venv_prefix") != expected_venv or observed.get("cuda_visible_devices") != "" \
            or type(observed.get("torch_interop_threads")) is not int or observed["torch_interop_threads"] != 1:
        raise EnvironmentSetupError("Private runtime isolation/thread settings did not verify.", stage="observe_private_runtime", child_stopped=True)
    if observed.get("model_restored") is not False or observed.get("experiments_launched") is not False:
        raise EnvironmentSetupError("Environment observation unexpectedly contains experiment execution.", stage="observe_private_runtime", child_stopped=True)
    version = observed.get("python_version")
    if not isinstance(version, list) or len(version) != 3 or any(type(x) is not int for x in version) or version[:2] != [3, 13]:
        raise EnvironmentSetupError("Private interpreter is not Python 3.13.x.", stage="observe_private_runtime", child_stopped=True)
    versions = observed.get("versions", {})
    if not isinstance(versions, dict) or any(versions.get(name) != value for name, value in EXACT_VERSIONS.items()) \
            or any(type(versions.get(name)) is not str for name in REQUIRED_DISTRIBUTIONS):
        raise EnvironmentSetupError("Private package versions did not verify.", stage="observe_private_runtime", child_stopped=True)
    return observed


def _verify_private_layout(root):
    for directory in (root / "venv", root / "venv/bin"):
        if not directory.is_dir() or directory.is_symlink() or os.path.realpath(directory) != str(directory):
            raise EnvironmentSetupError("Private venv directories must be direct owned local directories.", stage="private_layout")
    interpreter = root / "venv/bin/python"
    if not interpreter.is_file() or interpreter.is_symlink() or not os.access(interpreter, os.X_OK):
        raise EnvironmentSetupError("Owned private Python is missing, symlinked, or not executable.", stage="private_layout")
    configuration = root / "venv/pyvenv.cfg"
    if configuration.is_symlink() or not configuration.is_file():
        raise EnvironmentSetupError("Owned private venv configuration is missing or symlinked.", stage="private_layout")
    fields = {}
    for line in configuration.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator:
            key = key.strip().lower()
            if key in fields:
                raise EnvironmentSetupError("Duplicate venv configuration fields.", stage="private_layout")
            fields[key] = value.strip().lower()
    if fields.get("include-system-site-packages") != "false":
        raise EnvironmentSetupError("Private venv must exclude system-site packages.", stage="private_layout")


def _reuse_owned(root, base, expected_profile):
    if root.parent != base or not root.name.startswith("cartpole_cpu_"):
        raise EnvironmentSetupError("Reuse must name one owned environment directly under the chosen local base.", stage="reuse_receipt")
    owner = _read_regular_json(root / "owner.json")
    ready = _read_regular_json(root / "ready.json")
    if owner.get("schema") != ENVIRONMENT_SCHEMA or owner.get("environment_root") != str(root) \
            or owner.get("expected_profile_sha256") != _digest(expected_profile):
        raise EnvironmentSetupError("Owned environment receipt does not bind this path and saved profile.", stage="reuse_receipt")
    if ready.get("status") != "ready" or ready.get("owner_sha256") != _digest(owner) \
            or ready.get("environment_root") != str(root) or ready.get("schema") != ENVIRONMENT_SCHEMA \
            or ready.get("expected_profile_sha256") != _digest(expected_profile) \
            or exact_differences(expected_profile, ready.get("execution_profile")):
        raise EnvironmentSetupError("Existing private environment was not fully verified; it is preserved, not modified.", stage="reuse_receipt")
    _verify_private_layout(root)
    return owner


def prepare_environment(local_base="/content/cartpole_adaptive_runtime", *, expected_profile,
                        timeout_seconds=1200, reuse_environment=None, emit=print):
    """Prepare a new unique venv, or explicitly verify an already-owned one.

    No experiments are run. On a setup failure the new local directory is kept
    for inspection; it is never automatically reused or recursively removed.
    The total setup work deadline is capped at 20 minutes, plus at most 5 seconds
    to confirm the owned child process group stopped.
    """
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 1200:
        raise EnvironmentSetupError("Setup deadline must be between 1 and 1200 seconds.", stage="deadline")
    started = time.monotonic()
    deadline = started + float(timeout_seconds)
    expected = validate_expected_profile(expected_profile)
    host = inspect_host()
    capacity = validate_host(host, expected)
    base = validate_local_path(local_base)
    root = None
    created = False
    emit("[environment] Saved CPU identity accepted. GPU type is not used; "
         f"{capacity['concurrent_processes']} simultaneous CPU process(es), 8 unchanged logical shards.")
    try:
        if reuse_environment is not None:
            root = validate_local_path(reuse_environment, must_exist=True)
            owner = _reuse_owned(root, base, expected)
            emit("[environment] Checking explicitly named owned private environment; no reinstall.")
        else:
            if time.monotonic() >= deadline:
                raise EnvironmentSetupError("Deadline reached before creating environment.", stage="deadline", child_stopped=True)
            base.mkdir(parents=True, exist_ok=True)
            base = validate_local_path(base, must_exist=True)
            root = Path(tempfile.mkdtemp(prefix="cartpole_cpu_", dir=str(base)))
            created = True
            root = validate_local_path(root, must_exist=True)
            owner = {"schema": ENVIRONMENT_SCHEMA, "environment_id": uuid.uuid4().hex,
                     "environment_root": str(root), "expected_profile_sha256": _digest(expected),
                     "created_at": _utcnow(), "host_python_version": host["python_version"],
                     "purpose": "software_only_exact_CPU_CartPole_continuation",
                     "pip_bootstrap_requested": {"method": PIP_BOOTSTRAP_METHOD, "version": PIP_BOOTSTRAP_VERSION},
                     "system_site_packages": False, "drive_writes": False, "experiments_launched": False}
            _new_json(root / "owner.json", owner)
            (root / "tmp").mkdir()
            (root / "cache").mkdir()
            emit("[environment] New private environment: " + str(root))
        plan = command_plan(root, sys.executable)
        environment = child_environment(root)
        commands = plan if created else plan[-2:]
        observation = None
        fresh_private = None
        host_pip = None
        private_pip = None
        for item in commands:
            if item["stage"] == "bootstrap_private_pip":
                if fresh_private is None or host_pip is None:
                    raise EnvironmentSetupError("Private interpreter and host pip must verify before bootstrap.",
                                                stage=item["stage"], child_stopped=True)
                _verify_private_layout(root)
            if created and item["stage"] in {"install_exact_torch_wheel", "install_exact_dependencies"} and private_pip is None:
                raise EnvironmentSetupError("Pinned private pip must verify before scientific dependencies are installed.",
                                            stage=item["stage"], child_stopped=True)
            result = run_owned_command(item["argv"], cwd=root, environment=environment,
                                       deadline=deadline, stage=item["stage"], emit=emit)
            if item["stage"] == "create_private_venv":
                _verify_private_layout(root)
            if item["stage"] == "verify_fresh_private_interpreter":
                fresh_private = parse_private_bootstrap_observation(result["output"], root, "fresh")
            if item["stage"] == "inspect_host_pip_support":
                host_pip = parse_host_pip_observation(result["output"], sys.executable)
            if item["stage"] == "verify_bootstrapped_private_pip":
                private_pip = parse_private_bootstrap_observation(result["output"], root, "pinned")
            if item["stage"] == "observe_private_runtime":
                observation = parse_runtime_observation(result["output"], expected, root)
        if observation is None:
            raise EnvironmentSetupError("No private runtime observation was completed.", stage="observe_private_runtime", child_stopped=True)
        current_host = inspect_host()
        capacity = validate_host(current_host, expected)
        if time.monotonic() >= deadline:
            raise EnvironmentSetupError("Setup deadline reached before the final readiness receipt.", stage="deadline", child_stopped=True)
        receipt = {"schema": ENVIRONMENT_SCHEMA, "status": "ready", "owner_sha256": _digest(owner),
                   "environment_root": str(root), "venv_python": str(root / "venv/bin/python"),
                   "expected_profile_sha256": _digest(expected), "execution_profile": observation["execution_profile"],
                   "observed_runtime": observation, "cpu_capacity": capacity,
                   "concurrent_processes": capacity["concurrent_processes"], "logical_shards": 8,
                   "reused_environment": not created, "verified_at": _utcnow(),
                   "elapsed_seconds": round(time.monotonic() - started, 3),
                   "software_only": True, "global_packages_modified": False,
                   "drive_writes": False, "experiments_launched": False,
                   "production_permission": False, "profile_waiver": False,
                   "child_stopped": True, "all_campaign_resume_gates_still_required": True}
        if created:
            receipt["pip_bootstrap"] = {
                "method": PIP_BOOTSTRAP_METHOD, "version": private_pip["pip_version"],
                "host_pip_version": host_pip["version"], "host_pip_origin": host_pip["origin"],
                "private_pip_origin": private_pip["pip_origin"],
                "target_python": str(root / "venv/bin/python"),
                "ensurepip_used": False, "host_packages_modified": False,
            }
            _new_json(root / "ready.json", receipt)
        receipt["receipt_path"] = str(root / "ready.json")
        emit("[environment] Exact private CPU environment is ready. No experiment has started.")
        return receipt
    except BaseException as error:
        if isinstance(error, EnvironmentSetupError):
            error.environment_root = str(root) if root is not None else None
        if created and root is not None:
            failure = {"schema": ENVIRONMENT_SCHEMA, "status": "setup_failed_preserved", "at": _utcnow(),
                       "error_type": type(error).__name__, "error": str(error),
                       "stage": getattr(error, "stage", None), "child_stopped": getattr(error, "child_stopped", None),
                       "environment_root": str(root), "no_automatic_reuse": True,
                       "drive_writes": False, "experiments_launched": False}
            try:
                _new_json(root / "failure.json", failure)
            except (OSError, ValueError):
                pass
        raise
