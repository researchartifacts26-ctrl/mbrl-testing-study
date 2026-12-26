"""Private, fail-closed runtime setup for the unchanged PETS C continuation.

This module imports only the standard library in the Colab notebook process.
It never starts an experiment, writes to Drive, switches the system interpreter,
installs a driver, or alters any experiment receipt.  The numerical environment
is checked in a separate, explicitly selected CPython process.

Public API:
    bootstrap(root=DEFAULT_RUNTIME_ROOT, *, lock_held=False) -> dict
    verify_environment(root=DEFAULT_RUNTIME_ROOT) -> dict
    verify_current_environment(root=DEFAULT_RUNTIME_ROOT) -> dict
    child_environment(root=DEFAULT_RUNTIME_ROOT) -> dict[str, str]
    runtime_lock(root=DEFAULT_RUNTIME_ROOT) -> context manager yielding a file

Hold runtime_lock around verification AND the experimental child process.  Pass
the yielded handle's descriptor via Popen(pass_fds=(handle.fileno(),)) so the
lock survives an unexpected notebook-parent exit while its child is still live.
Do not nest runtime_lock.  A caller already holding it may call bootstrap with
lock_held=True.  No installation is permitted once runtime_manifest.json exists.
"""

from __future__ import annotations

import contextlib
import csv
import datetime as _datetime
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import selectors
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
import uuid


DEFAULT_RUNTIME_ROOT = Path("/content/pets_c_pinned_runtime_v1")
OWNER_ID = "pets_c_pinned_runtime_v1"
PYTHON_VERSION = "3.13.16"
UV_VERSION = "0.12.22"
STANDALONE_BUILD = "20261001"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
PYPI_INDEX = "https://pypi.org/simple"
PINS = {
    "torch": "2.14.1+cu130",
    "numpy": "2.3.5",
    "gymnasium": "1.2.2",
    "pandas": "2.2.3",
    "scipy": "1.17.0",
    "scikit-learn": "1.8.0",
}
PROFILE = {
    "python": PYTHON_VERSION,
    "implementation": "CPython",
    "free_threaded": False,
    "cuda_build": "13.0",
    "packages": PINS,
    "interpreter_supplier": "Astral python-build-standalone",
    "interpreter_build": STANDALONE_BUILD,
    "uv": UV_VERSION,
}
_OWNER_NAME = ".pets_c_runtime_owner.json"
_MANIFEST_NAME = "runtime_manifest.json"
_LOCK_NAME = ".runtime.lock"
_HELD_LOCKS: dict[str, object] = {}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


PROFILE_ID = hashlib.sha256(_canonical(PROFILE)).hexdigest()
_OWNER = {"schema": 1, "owner": OWNER_ID, "profile_id": PROFILE_ID}


def _utc_now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _root_path(runtime_root) -> Path:
    root = Path(runtime_root)
    if not root.is_absolute() or ".." in root.parts:
        raise RuntimeError("Runtime root must be an absolute, non-traversing private path.")
    if root in {Path("/"), Path("/content"), Path("/workspace"), Path("/tmp"),
                Path("/usr"), Path("/usr/local"), Path("/root")}:
        raise RuntimeError("A broad system directory cannot be the private runtime root.")
    if root == Path("/content/drive") or Path("/content/drive") in root.parents:
        raise RuntimeError("The private runtime must be local; Drive writes are forbidden here.")
    if "MyDrive" in root.parts:
        raise RuntimeError("The private runtime must not be created inside a Drive project.")
    _reject_symlinks(root)
    return root


def _reject_symlinks(path: Path, *, allow_leaf: bool = False) -> None:
    values = path.parents if allow_leaf else (path, *path.parents)
    for value in values:
        if value.is_symlink():
            raise RuntimeError("Unexpected symlink in private runtime path: " + str(value))


def _read_json(path: Path):
    _reject_symlinks(path)
    if not path.is_file():
        raise RuntimeError("Required private runtime receipt is absent: " + str(path))
    if path.stat().st_size > 4 * 1024 * 1024:
        raise RuntimeError("Private runtime receipt is unexpectedly large: " + str(path))
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _ensure_owned_root(runtime_root, *, create: bool) -> Path:
    root = _root_path(runtime_root)
    if not root.exists():
        if not create:
            raise RuntimeError("Private runtime is not installed. Run the setup cell first.")
        root.mkdir(parents=True, exist_ok=False)
        marker = root / _OWNER_NAME
        with marker.open("xb") as handle:
            handle.write(_canonical(_OWNER) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    if not root.is_dir():
        raise RuntimeError("The private runtime root is not a directory.")
    marker = root / _OWNER_NAME
    if not marker.is_file():
        raise RuntimeError("Refusing an existing unowned runtime directory; nothing was replaced: " + str(root))
    if _read_json(marker) != _OWNER:
        raise RuntimeError("Private runtime ownership/profile mismatch; nothing was replaced.")
    return root


def _local_directory(root: Path, name: str) -> Path:
    destination = root / name
    _reject_symlinks(destination)
    if destination.exists() and not destination.is_dir():
        raise RuntimeError("A non-directory occupies a private setup directory: " + str(destination))
    destination.mkdir(exist_ok=True)
    return destination


@contextlib.contextmanager
def runtime_lock(runtime_root=DEFAULT_RUNTIME_ROOT):
    """Take a non-blocking local single-writer lock; yield its real file handle."""
    root = _ensure_owned_root(runtime_root, create=True)
    key = str(root)
    if key in _HELD_LOCKS:
        raise RuntimeError("Nested runtime_lock is not allowed; pass lock_held=True to bootstrap.")
    lock_path = root / _LOCK_NAME
    _reject_symlinks(lock_path)
    descriptor = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(descriptor, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another setup or C child still owns this runtime. Do not start a second writer.") from exc
        _HELD_LOCKS[key] = handle
        yield handle
    finally:
        if _HELD_LOCKS.get(key) is handle:
            del _HELD_LOCKS[key]
            # Do not issue LOCK_UN: inherited child descriptors share this
            # open-file description.  Closing only our reference keeps the
            # lock held if an installer/experiment child is still alive.
        handle.close()


def child_environment(runtime_root=DEFAULT_RUNTIME_ROOT) -> dict[str, str]:
    """Return a sanitized subprocess environment without changing os.environ."""
    root = _root_path(runtime_root)
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(("PIP_", "UV_")) or name in {
            "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONSTARTUP", "PYTHONINSPECT",
            "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
        }:
            env.pop(name, None)
    env.update({
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_NO_INPUT": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "UV_NO_CONFIG": "1",
        "UV_NO_PROGRESS": "1",
        "UV_CACHE_DIR": str(root / "cache"),
        "UV_PYTHON_INSTALL_DIR": str(root / "python"),
        "UV_PYTHON_BIN_DIR": str(root / "bin"),
        "UV_PYTHON_INSTALL_BIN": "0",
        "UV_PYTHON_CPYTHON_BUILD": STANDALONE_BUILD,
        "UV_HTTP_RETRIES": "0",
        "UV_HTTP_TIMEOUT": "120",
    })
    return env


def _append_log(path: Path, message: str) -> None:
    _reject_symlinks(path)
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(message)
        handle.flush()


def _stop_process_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def _run_command(command, *, label: str, root: Path, timeout: int,
                 log_path: Path | None = None, show_output: bool = True) -> str:
    """Run one bounded command, retaining output and emitting periodic heartbeats."""
    if timeout <= 0:
        raise ValueError("A positive command timeout is required.")
    if log_path is not None:
        _append_log(log_path, "\n[" + _utc_now() + "] " + label + "\n")
    started = time.monotonic()
    last_heartbeat = started
    pieces: list[str] = []
    output_size = 0
    lock_handle = _HELD_LOCKS.get(str(root))
    inherited_locks = (lock_handle.fileno(),) if lock_handle is not None else ()
    process = subprocess.Popen(
        [str(value) for value in command], cwd=str(root), env=child_environment(root),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True, pass_fds=inherited_locks,
    )
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while selector.get_map() or process.poll() is None:
            now = time.monotonic()
            if now - started >= timeout:
                raise RuntimeError(label + " exceeded its bounded setup time; no experiment was started.")
            for key, _ in selector.select(timeout=1.0):
                data = os.read(key.fileobj.fileno(), 65536)
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                text = data.decode("utf-8", errors="replace")
                output_size += len(data)
                if output_size > 16 * 1024 * 1024:
                    raise RuntimeError(label + " produced unexpectedly large output and was stopped.")
                pieces.append(text)
                if log_path is not None:
                    _append_log(log_path, text)
                if show_output:
                    print(text, end="", flush=True)
            now = time.monotonic()
            if process.poll() is None and now - last_heartbeat >= 20:
                message = f"[runtime setup] {label} active; elapsed={now-started:.0f}s"
                print(message, flush=True)
                if log_path is not None:
                    _append_log(log_path, message + "\n")
                last_heartbeat = now
        return_code = process.wait(timeout=5)
        output = "".join(pieces)
        if return_code != 0:
            raise RuntimeError(label + f" failed (exit {return_code}); no fallback was attempted.\n" + output[-6000:])
        return output
    except BaseException:
        _stop_process_group(process)
        raise
    finally:
        selector.close()
        if process.stdout is not None:
            process.stdout.close()


def _gpu_family(name: str, memory_mib: float) -> str:
    if "MIG" in name.upper():
        raise RuntimeError("MIG devices are not a supported saved C GPU profile.")
    if re.search(r"\bA100\b", name, re.IGNORECASE):
        if 70000 <= memory_mib <= 90000:
            return "A100_80GB"
        if 35000 <= memory_mib <= 48000:
            return "A100_40GB"
        raise RuntimeError("Unrecognized A100 memory profile; share the runtime report.")
    if re.search(r"\bL4\b", name, re.IGNORECASE):
        return "L4"
    if re.search(r"\bT4\b", name, re.IGNORECASE):
        return "T4"
    raise RuntimeError("Unsupported C GPU: " + name + ". Use a supported A100, L4 or T4 runtime; do not bypass the gate.")


def _gpu_precheck(root: Path, *, log_path: Path | None = None) -> dict:
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("No nvidia-smi is available. Select a GPU Colab runtime before setup; installing GPU Torch cannot allocate hardware.")
    try:
        listing = _run_command([executable, "-L"], label="GPU allocation check",
                               root=root, timeout=15, log_path=log_path, show_output=False)
        output = _run_command(
            [executable, "--query-gpu=index,name,memory.total,driver_version,uuid", "--format=csv,noheader,nounits"],
            label="GPU driver check", root=root, timeout=15, log_path=log_path, show_output=False,
        )
    except RuntimeError as exc:
        raise RuntimeError("The allocated GPU is not usable through nvidia-smi. Share this message; no packages or drivers were changed. " + str(exc)) from exc
    if "MIG " in listing or "MIG-" in listing:
        raise RuntimeError("A MIG allocation was detected; the saved C profiles require a full supported GPU.")
    devices = []
    for row in csv.reader(io.StringIO(output)):
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) != 5:
            raise RuntimeError("Unexpected nvidia-smi output; no packages were installed.")
        index, name, memory, driver, identifier = [value.strip() for value in row]
        family = _gpu_family(name, float(memory))
        match = re.match(r"^(\d+)(?:\.|$)", driver)
        if not match or int(match.group(1)) < 580:
            raise RuntimeError("The allocated NVIDIA driver is not in the CUDA 13.x-compatible >=580 family. Use a compatible Colab GPU runtime; do not change its driver.")
        devices.append({"index": int(index), "name": name, "memory_mib": float(memory),
                        "driver_version": driver, "uuid": identifier, "family": family})
    if not devices:
        raise RuntimeError("No allocated NVIDIA GPU was reported. Select a GPU Colab runtime before setup.")
    return {"devices": devices, "nvidia_smi_listing": listing.strip()}


def _check_interpreter(path, root: Path) -> Path:
    interpreter = Path(path)
    if not interpreter.is_absolute() or ".." in interpreter.parts:
        raise RuntimeError("Interpreter must be an explicit absolute private path.")
    if not interpreter.is_relative_to(root):
        raise RuntimeError("Interpreter is outside the owned private runtime.")
    _reject_symlinks(interpreter, allow_leaf=True)
    try:
        actual = interpreter.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("Private interpreter link is missing or invalid.") from exc
    if not actual.is_relative_to(root) or not actual.is_file() or not os.access(interpreter, os.X_OK):
        raise RuntimeError("Interpreter symlink must resolve to an executable inside the owned runtime.")
    return interpreter


def _verify_venv_config(root: Path) -> None:
    config = root / "env" / "pyvenv.cfg"
    _reject_symlinks(config)
    if not config.is_file():
        raise RuntimeError("The private experiment virtual environment is incomplete.")
    values = {}
    for line in config.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().lower()] = value.strip().lower()
    if values.get("include-system-site-packages") != "false":
        raise RuntimeError("The experiment environment must not use system site-packages.")


def _distribution_inventory() -> dict[str, str]:
    inventory = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            raise RuntimeError("An installed distribution has no Name metadata.")
        canonical_name = re.sub(r"[-_.]+", "-", name).lower()
        if canonical_name in inventory:
            raise RuntimeError("Duplicate installed distribution metadata: " + canonical_name)
        inventory[canonical_name] = distribution.version
    return dict(sorted(inventory.items()))


def _manifest(root: Path) -> dict:
    value = _read_json(root / _MANIFEST_NAME)
    if not isinstance(value, dict):
        raise RuntimeError("Private runtime manifest is not an object.")
    checksum = value.get("manifest_sha256")
    payload = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if not isinstance(checksum, str) or hashlib.sha256(_canonical(payload)).hexdigest() != checksum:
        raise RuntimeError("Private runtime manifest checksum mismatch.")
    if value.get("schema") != 1 or value.get("owner") != OWNER_ID or value.get("profile_id") != PROFILE_ID:
        raise RuntimeError("Private runtime manifest belongs to a different profile.")
    if value.get("profile") != PROFILE or value.get("runtime_root") != str(root):
        raise RuntimeError("Private runtime manifest path/profile mismatch.")
    if value.get("interpreter") != str(root / "env" / "bin" / "python"):
        raise RuntimeError("Unexpected experiment interpreter in the private manifest.")
    return value


def _current_report(root: Path) -> dict:
    """Called only inside the private interpreter; imports numerical modules here."""
    root = _ensure_owned_root(root, create=False)
    _check_interpreter(sys.executable, root)
    _verify_venv_config(root)
    if Path(sys.prefix).resolve() != (root / "env").resolve():
        raise RuntimeError("This process is not running in the private experiment virtual environment.")
    if platform.python_implementation() != "CPython" or platform.python_version() != PYTHON_VERSION:
        raise RuntimeError("The experiment requires real CPython " + PYTHON_VERSION + "; current=" + platform.python_version())
    if bool(sysconfig.get_config_var("Py_GIL_DISABLED")):
        raise RuntimeError("A free-threaded Python build is not the recorded profile.")
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        raise RuntimeError("The recorded Python profile requires the GIL to be enabled.")
    versions = {}
    for name, expected in PINS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "NOT_INSTALLED"
        versions[name] = actual
        if actual != expected:
            raise RuntimeError(f"Private runtime package mismatch: {name}={actual}, required={expected}. No repair is performed by verification.")
    modules = {}
    for module_name, distribution_name in (
        ("torch", "torch"), ("numpy", "numpy"), ("gymnasium", "gymnasium"),
        ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
    ):
        module = __import__(module_name)
        actual = str(getattr(module, "__version__", ""))
        if actual != PINS[distribution_name]:
            raise RuntimeError("Imported module version differs from the pinned distribution: " + module_name)
        location = getattr(module, "__file__", None)
        if not location or not Path(location).resolve().is_relative_to(root / "env"):
            raise RuntimeError("Numerical module was imported from outside the isolated environment: " + module_name)
        modules[module_name] = str(Path(location).resolve())
    torch = sys.modules["torch"]
    if torch.version.cuda != "13.0" or not torch.cuda.is_available():
        raise RuntimeError("The private Torch must report CUDA build 13.0 and an available GPU; CPU fallback is forbidden.")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    properties = torch.cuda.get_device_properties(0)
    gpu_family = _gpu_family(properties.name, properties.total_memory / (1024 ** 2))
    probe = torch.ones((1,), dtype=torch.float32, device="cuda:0") * 2.0
    torch.cuda.synchronize(0)
    if probe.item() != 2.0:
        raise RuntimeError("The disposable CUDA arithmetic check did not return its expected value.")
    del probe
    return {
        "status": "PINNED_RUNTIME_VERIFIED_NO_EXPERIMENT",
        "read_only_experimental_state": True,
        "experiment_started": False,
        "interpreter": str(root / "env" / "bin" / "python"),
        "actual_executable": sys.executable,
        "resolved_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "python_build": sys.version,
        "python_implementation": platform.python_implementation(),
        "free_threaded": False,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "platform": platform.platform(),
        "packages": versions,
        "imported_module_paths": modules,
        "installed_distributions": _distribution_inventory(),
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": True,
        "cuda_allocation_check": "passed_without_random_sampling",
        "gpu": {"name": properties.name, "memory_bytes": int(properties.total_memory),
                "family": gpu_family},
        "precision": {
            "torch_threads": torch.get_num_threads(),
            "default_dtype": str(torch.get_default_dtype()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        },
        "interpreter_supplier": "Astral python-build-standalone",
        "interpreter_build_requested": STANDALONE_BUILD,
        "original_colab_binary_reproduced": False,
        "scope_note": "Recorded version profile restored; this is not a claim of the byte-identical original Colab Python build.",
    }


def _compare_sealed_inventory(manifest: dict, report: dict) -> None:
    previous = manifest.get("verification", {}).get("installed_distributions")
    current = report.get("installed_distributions")
    if not isinstance(previous, dict) or previous != current:
        before = previous if isinstance(previous, dict) else {}
        changes = {name: {"sealed": before.get(name), "current": current.get(name)}
                   for name in sorted(set(before) | set(current))
                   if before.get(name) != current.get(name)}
        raise RuntimeError("The sealed private package inventory changed; verification will not repair it: " + json.dumps(changes, sort_keys=True))


def verify_current_environment(runtime_root=DEFAULT_RUNTIME_ROOT) -> dict:
    """Verify this child process and its sealed receipt; no installs or Drive writes."""
    root = _ensure_owned_root(runtime_root, create=False)
    manifest = _manifest(root)
    report = _current_report(root)
    _compare_sealed_inventory(manifest, report)
    report["manifest_path"] = str(root / _MANIFEST_NAME)
    report["manifest_sha256"] = manifest["manifest_sha256"]
    return report


def _probe_environment(root: Path, *, sealed: bool, log_path: Path | None = None) -> dict:
    interpreter = _check_interpreter(root / "env" / "bin" / "python", root)
    helper = Path(__file__).resolve(strict=True)
    source = (
        "import importlib.util,json,sys\n"
        f"spec=importlib.util.spec_from_file_location('_pets_c_runtime_bootstrap_probe',{str(helper)!r})\n"
        "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
        f"report=module.{'verify_current_environment' if sealed else '_current_report'}(module.Path({str(root)!r}))\n"
        "print('PETS_C_PINNED_RUNTIME_PROBE='+json.dumps(report,sort_keys=True,allow_nan=False),flush=True)\n"
    )
    output = _run_command([interpreter, "-I", "-B", "-u", "-c", source],
                          label="Pinned interpreter and CUDA verification", root=root,
                          timeout=180, log_path=log_path, show_output=False)
    marker = "PETS_C_PINNED_RUNTIME_PROBE="
    records = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
    if len(records) != 1:
        raise RuntimeError("Pinned runtime verification did not return one unambiguous report.")
    report = json.loads(records[0])
    if report.get("status") != "PINNED_RUNTIME_VERIFIED_NO_EXPERIMENT":
        raise RuntimeError("Pinned runtime verification did not pass.")
    return report


def verify_environment(runtime_root=DEFAULT_RUNTIME_ROOT) -> dict:
    """Read-only verification in the private child; requires an already sealed setup."""
    root = _ensure_owned_root(runtime_root, create=False)
    _manifest(root)  # Fail before launching anything if the receipt is absent/corrupt.
    gpu = _gpu_precheck(root)
    report = _probe_environment(root, sealed=True)
    report["gpu_allocation"] = gpu
    return report


def _atomic_manifest(root: Path, payload: dict) -> dict:
    target = root / _MANIFEST_NAME
    _reject_symlinks(target)
    if target.exists():
        raise RuntimeError("A sealed runtime receipt already exists; it will not be overwritten.")
    value = dict(payload)
    value["manifest_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
    temporary = root / (".runtime_manifest." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(_canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    directory_fd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return value


def _verify_basic_python(interpreter: Path, root: Path, *, require_env: bool, log_path: Path) -> None:
    expression = (
        "import json,platform,sys,sysconfig; "
        "print(json.dumps({'version':platform.python_version(),'implementation':platform.python_implementation(),"
        "'free_threaded':bool(sysconfig.get_config_var('Py_GIL_DISABLED')),'prefix':sys.prefix}))"
    )
    output = _run_command([interpreter, "-I", "-B", "-c", expression], label="Exact CPython check",
                          root=root, timeout=30, log_path=log_path, show_output=False)
    value = json.loads(output.strip())
    if value.get("version") != PYTHON_VERSION or value.get("implementation") != "CPython" or value.get("free_threaded"):
        raise RuntimeError("Exact non-free-threaded CPython 3.13.16 was not installed; no alternative version is allowed.")
    if require_env and Path(value.get("prefix", "")).resolve() != (root / "env").resolve():
        raise RuntimeError("The private experiment interpreter does not belong to its expected venv.")


def _bootstrap_locked(root: Path) -> dict:
    log_path = root / "setup.log"
    try:
        if (root / _MANIFEST_NAME).exists():
            report = verify_environment(root)
            report["setup_reused"] = True
            print("Pinned private runtime reverified; no packages installed and no experiment started.", flush=True)
            return report

        gpu = _gpu_precheck(root, log_path=log_path)
        print("Allocated GPU verified independently of the notebook's Torch: " +
              ", ".join(device["name"] for device in gpu["devices"]), flush=True)
        tools = _local_directory(root, "tools")
        _local_directory(root, "cache")
        _local_directory(root, "python")
        uv = tools / "bin" / "uv"
        _reject_symlinks(uv)
        if not uv.exists():
            _run_command(
                [sys.executable, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                 "--no-input", "--target", tools, "--no-deps", "--only-binary=:all:", "--no-compile",
                 "--index-url", PYPI_INDEX, "uv==" + UV_VERSION],
                label="Private pinned installer setup", root=root, timeout=600, log_path=log_path,
            )
        if not uv.is_file() or not os.access(uv, os.X_OK):
            raise RuntimeError("Pinned uv executable was not created at the private target; no alternate/global installer is used.")
        uv_output = _run_command([uv, "--version"], label="Installer version check",
                                 root=root, timeout=30, log_path=log_path, show_output=False).strip()
        if not re.fullmatch(r"uv " + re.escape(UV_VERSION) + r"(?:\s+\([^\r\n]*\))?", uv_output):
            raise RuntimeError("Private uv version mismatch: " + uv_output)

        _run_command(
            [uv, "--no-config", "python", "install", "--no-bin", "--install-dir", root / "python",
             "cpython@" + PYTHON_VERSION],
            label="Private CPython 3.13.16 installation", root=root, timeout=900, log_path=log_path,
        )
        found = _run_command(
            [uv, "--no-config", "python", "find", "--managed-python", "--no-python-downloads", "cpython@" + PYTHON_VERSION],
            label="Pinned interpreter discovery", root=root, timeout=30, log_path=log_path, show_output=False,
        ).strip()
        candidates = [line.strip() for line in found.splitlines() if line.strip().startswith("/")]
        if len(candidates) != 1:
            raise RuntimeError("Could not identify one exact managed interpreter; no system Python fallback is allowed.")
        managed_python = _check_interpreter(candidates[0], root)
        _verify_basic_python(managed_python, root, require_env=False, log_path=log_path)

        env_path = root / "env"
        _reject_symlinks(env_path)
        interpreter = env_path / "bin" / "python"
        if not env_path.exists():
            _run_command(
                [uv, "--no-config", "venv", "--python", managed_python, "--no-python-downloads", env_path],
                label="Private scientific environment creation", root=root, timeout=120, log_path=log_path,
            )
        elif not interpreter.exists():
            raise RuntimeError("An incomplete private venv directory was retained. Share setup.log; it will not be cleared or overwritten.")
        interpreter = _check_interpreter(interpreter, root)
        _verify_venv_config(root)
        _verify_basic_python(interpreter, root, require_env=True, log_path=log_path)

        _run_command(
            [uv, "--no-config", "pip", "install", "--python", interpreter, "--only-binary=:all:",
             "--index-url", TORCH_INDEX, "torch==" + PINS["torch"]],
            label="Exact CUDA PyTorch installation", root=root, timeout=1800, log_path=log_path,
        )
        _run_command(
            [uv, "--no-config", "pip", "install", "--python", interpreter, "--only-binary=:all:",
             "--index-url", PYPI_INDEX] + [name + "==" + version for name, version in PINS.items() if name != "torch"],
            label="Recorded numerical package installation", root=root, timeout=1200, log_path=log_path,
        )
        _run_command([uv, "--no-config", "pip", "check", "--python", interpreter],
                     label="Private package consistency check", root=root, timeout=120, log_path=log_path)
        report = _probe_environment(root, sealed=False, log_path=log_path)
        manifest = _atomic_manifest(root, {
            "schema": 1, "owner": OWNER_ID, "profile_id": PROFILE_ID, "profile": PROFILE,
            "runtime_root": str(root), "interpreter": str(interpreter), "created_at": _utc_now(),
            "gpu_allocation": gpu, "verification": report,
            "installer_version": uv_output,
            "installer_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "no_experiment_started": True, "no_drive_writes": True,
        })
        report.update({"manifest_path": str(root / _MANIFEST_NAME),
                       "manifest_sha256": manifest["manifest_sha256"],
                       "gpu_allocation": gpu, "setup_reused": False})
        print("Pinned private runtime is ready. No experiment has been launched.", flush=True)
        print("Interpreter: " + str(interpreter), flush=True)
        print("This restores the recorded versions, not the original Colab Python binary.", flush=True)
        return report
    except BaseException as exc:
        try:
            _append_log(root / "setup_failures.jsonl", json.dumps({
                "recorded_at": _utc_now(), "type": type(exc).__name__, "message": str(exc),
                "experiment_started": False, "automatic_retry": False,
            }, sort_keys=True) + "\n")
        except Exception:
            pass
        raise


def bootstrap(runtime_root=DEFAULT_RUNTIME_ROOT, *, lock_held: bool = False) -> dict:
    """Restore or verify the isolated runtime; never run training/evaluation."""
    root = _ensure_owned_root(runtime_root, create=True)
    if lock_held:
        if str(root) not in _HELD_LOCKS:
            raise RuntimeError("lock_held=True requires this process to hold runtime_lock(root).")
        return _bootstrap_locked(root)
    with runtime_lock(root):
        return _bootstrap_locked(root)
