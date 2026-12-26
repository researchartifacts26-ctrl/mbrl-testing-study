# @title Load embedded handoff code and original numerical pins; no experiment
import base64, hashlib, importlib, importlib.metadata as metadata, io, json, os
import platform, stat, subprocess, sys, time, zipfile
from pathlib import Path, PurePosixPath

if platform.python_version() != '3.13.16':
    raise RuntimeError('This recovery retains the original Python 3.13.16 profile; current=' + platform.python_version()
                       + '. Share this setup message; do not bypass the version check.')
if metadata.version('torch') != '2.14.1+cu130':
    raise RuntimeError('The original Torch build is required: 2.14.1+cu130. The notebook will not replace Torch.')

_recovery_payload = Path(_bundle_path).read_bytes()
_recovery_payload_sha = '2722ddb37eb2ae2505536451bf66efe05c013925e478811d24f07b608275d52e'
if hashlib.sha256(_recovery_payload).hexdigest() != _recovery_payload_sha:
    raise RuntimeError('Embedded recovery code/evidence checksum mismatch.')
_recovery_stage = Path('/content/pets_c_msu_handoff_v1') / _recovery_payload_sha
if any(p.is_symlink() for p in (_recovery_stage, *_recovery_stage.parents)):
    raise RuntimeError('Recovery staging cannot traverse symlinks.')
# Reject an active/foreign A/B/C kernel BEFORE any dependency installation.
for name, module in list(sys.modules.items()):
    if name == 'pets_revision' or name.startswith('pets_revision.') or name in ('pets_parallel', 'pets_rlmutation_diagnostic', 'PETS_RLMutation_Numerical_Check', 'pets_rl_c', 'pets_rl_c_assets', 'pets_rl_c_controller', 'pets_rl_c_multigpu_v2', 'pets_c_msu_recovery_v1', 'pets_c_handoff_assets_v1', 'pets_c_handoff_population_v1', 'pets_c_handoff_v1'):
        location = getattr(module, '__file__', None)
        if location is None or not Path(location).resolve().is_relative_to(_recovery_stage.resolve()):
            raise RuntimeError('Another C/PETS module is already imported. Use a fresh stopped C runtime, not an active A/B runtime.')
_recovery_stage.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(_recovery_payload)) as archive:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise RuntimeError('Duplicate code-bundle member.')
    inventory = json.loads(archive.read('bundle_inventory.json'))
    if set(names) != set(inventory['files']) | {'bundle_inventory.json'}:
        raise RuntimeError('Bundle member inventory mismatch.')
    for name in names:
        rel = PurePosixPath(name)
        entry = archive.getinfo(name)
        if (rel.is_absolute() or '..' in rel.parts or '\\' in name or str(rel) != name
            or stat.S_ISLNK(entry.external_attr >> 16) or entry.file_size > 8 * 1024 * 1024):
            raise RuntimeError('Unsafe recovery-bundle member: ' + name)
        data = archive.read(name)
        if name in inventory['files'] and hashlib.sha256(data).hexdigest() != inventory['files'][name]:
            raise RuntimeError('Bundle member hash mismatch: ' + name)
        target = _recovery_stage / name
        if any(p.is_symlink() for p in (target, *target.parents)):
            raise RuntimeError('Staged file cannot traverse symlinks.')
        if target.exists():
            if target.read_bytes() != data:
                raise RuntimeError('Different bytes occupy a staged file; nothing was overwritten.')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as handle:
                handle.write(data)
del _recovery_payload

_recovery_pins = {'gymnasium': '1.2.2', 'numpy': '2.3.5', 'pandas': '2.2.3', 'scikit-learn': '1.8.0', 'scipy': '1.17.0'}
_recovery_missing = {}
for distribution, required in _recovery_pins.items():
    try:
        installed = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        installed = None
    if installed != required:
        _recovery_missing[distribution] = required
if _recovery_missing:
    print('Restoring the existing numerical package pins:', _recovery_missing, flush=True)
    started = time.monotonic()
    command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--quiet']
    command += [name + '==' + version for name, version in _recovery_missing.items()]
    installer = subprocess.Popen(command)
    while installer.poll() is None:
        if time.monotonic() - started > 600:
            installer.terminate()
            try:
                installer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                installer.kill()
                installer.wait(timeout=10)
            raise RuntimeError('Dependency setup exceeded 10 minutes and stopped; training never started.')
        try:
            installer.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(f'[setup heartbeat] dependency setup active; elapsed {time.monotonic()-started:.0f}s', flush=True)
    if installer.returncode:
        raise RuntimeError('Pinned dependency installation failed. Training never started.')
for distribution, required in _recovery_pins.items():
    if metadata.version(distribution) != required:
        raise RuntimeError('Pinned dependency still mismatched: ' + distribution)
for module_name, distribution in [('numpy', 'numpy'), ('scipy', 'scipy'), ('pandas', 'pandas'),
                                  ('sklearn', 'scikit-learn'), ('gymnasium', 'gymnasium')]:
    loaded = sys.modules.get(module_name)
    if loaded is not None and str(getattr(loaded, '__version__', '')) != metadata.version(distribution):
        raise RuntimeError('Restart only this stopped C recovery runtime, then rerun from Section 1: stale loaded ' + distribution)

_recovery_frozen = _recovery_stage / 'frozen'
for path in (str(_recovery_frozen), str(_recovery_stage)):
    if path not in sys.path:
        sys.path.insert(0, path)
importlib.invalidate_caches()
import torch
if torch.version.cuda != '13.0':
    raise RuntimeError('The CUDA build differs from the original pinned runtime; no training started.')
# Explicitly restore and subsequently verify the original declared precision.
torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)
torch.set_float32_matmul_precision('highest')
torch.use_deterministic_algorithms(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False
import pets_c_handoff_v1 as handoff
HANDOFF_ARGS = (ORIGINAL_PROJECT_ROOT, OLD_C_PROJECT_ROOT, RECOVERY_PROJECT_ROOT,
                HANDOFF_PROJECT_ROOT, DIAGNOSTIC_ROOT)
print('Setup loaded: frozen source + explicit recovery handoff. No experiment started.', flush=True)
print('A/B, old C and recovered MSU remain read-only. New work has a separate project.', flush=True)
