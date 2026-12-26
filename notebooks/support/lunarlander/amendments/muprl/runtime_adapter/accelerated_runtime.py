"""Measured, reversible execution adapter for the pinned LunarLander subject.

No vendor files, search budgets, weights, fault definitions, or random streams
are changed.  Use ``validate_and_install`` in a parent process on cached real
observations, then compare each child's ``install`` receipt with that proof.
An observed parity proof is deliberately narrower than a universal proof.

Only the pinned fully connected, float32, one-device subject is supported.
There is no cross-tree batching, mixed precision, compilation, or training.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import re
import statistics
import time
import types
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lunar_revision import subject as _subject_module


ADAPTER_VERSION = "1.0.2"
_MARKER = "_lunar_acceleration_token"
_PENDING = "_lunar_pending_integrity"
_PINNED_FILES = {
    "models.py": "649188948d72b9b0a83016cc3048992cfd614482a53f0737619e0bfbaed2d0d4",
    "self_play.py": "7b8779c94cba140ebcbc9101f1ad45ae9249842f0d540e43153c42abd6750c3b",
}
_WRAPPERS = (
    "representation_network", "dynamics_encoded_state_network",
    "dynamics_reward_network", "prediction_policy_network", "prediction_value_network",
)
_CONFIG_FIELDS = (
    "network", "observation_shape", "stacked_observations", "action_space", "players",
    "num_simulations", "discount", "pb_c_base", "pb_c_init", "support_size",
    "encoding_size", "fc_reward_layers", "fc_value_layers", "fc_policy_layers",
    "fc_representation_layers", "fc_dynamics_layers", "root_dirichlet_alpha",
    "root_exploration_fraction",
)
_FEATURES = [
    "direct_single_device_forward_with_original_wrappers_and_hooks",
    "immutable_float32_support_cache",
    "single_policy_vector_host_copy_then_original_cpu_softmax",
    "one_ucb_evaluation_per_child_preserving_tie_choice",
    "bounded_decision_integrity_reductions_with_exception_flush",
]
_FAULT_ORIGINALS = {
    name: getattr(_subject_module.FaultView, name)
    for name in ("_check", "check_integrity", "evidence")
}
_STATES = weakref.WeakKeyDictionary()


class UnsupportedRuntime(RuntimeError):
    """This runtime has not met the adapter's deliberately narrow contract."""


class AccelerationValidationError(RuntimeError):
    """Failed closed; the unmodified runtime has been restored."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def adapter_sha256():
    """The exact companion file hash, independent of its staging location."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _weight_hash(network):
    hasher = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        array = tensor.detach().contiguous().cpu().numpy()
        hasher.update(_json_bytes([name, str(tensor.dtype), list(tensor.shape)]))
        hasher.update(array.tobytes())
    return hasher.hexdigest()


def _device(network):
    tensors = list(network.parameters()) + list(network.buffers())
    devices = {str(x.device) for x in tensors}
    if not tensors or len(devices) != 1:
        raise UnsupportedRuntime("A resident network must have exactly one parameter/buffer device.")
    device = tensors[0].device
    if device.type not in {"cpu", "cuda"}:
        raise UnsupportedRuntime("Only an actual CPU or a single CUDA device is supported.")
    if any(x.is_floating_point() and x.dtype != torch.float32 for x in tensors):
        raise UnsupportedRuntime("The acceleration contract requires float32 parameters and buffers.")
    return device


def _config(subject):
    try:
        out = {name: getattr(subject.config, name) for name in _CONFIG_FIELDS}
    except AttributeError as exc:
        raise UnsupportedRuntime("Missing pinned inference configuration.") from exc
    out = json.loads(_json_bytes(out))
    required = {
        "network": "fullyconnected", "observation_shape": [1, 1, 8],
        "stacked_observations": 0, "action_space": [0, 1, 2, 3], "players": [0],
        "support_size": 10, "encoding_size": 10, "fc_representation_layers": [],
        "fc_dynamics_layers": [64], "fc_reward_layers": [64],
        "fc_value_layers": [64], "fc_policy_layers": [64],
    }
    if any(out[k] != v for k, v in required.items()):
        raise UnsupportedRuntime("Unsupported architecture, observation, action, player, or support shape.")
    simulations = out["num_simulations"]
    if type(simulations) is not int or not 1 <= simulations <= 50:
        raise UnsupportedRuntime("The bounded adapter supports 1..50 unchanged simulations per decision.")
    return out


def _build_configuration_for_identity(device, raw):
    """Keep CPU/build sections byte-for-byte; retain full raw text in receipts."""
    if not isinstance(raw, str) or not raw:
        raise UnsupportedRuntime("PyTorch returned no readable configuration.")
    if device.type == "cuda":
        return raw, "complete_torch_configuration_v1"
    if device.type != "cpu":
        raise UnsupportedRuntime("Unsupported build-fingerprint device.")
    lines = raw.splitlines(keepends=True)
    if lines[0].strip() != "PyTorch built with:":
        raise UnsupportedRuntime("Unrecognized PyTorch configuration header.")
    cpu = [i for i, s in enumerate(lines)
           if re.fullmatch(r"\s*- CPU capability usage: \S[^\r\n]*\s*", s)]
    build = [i for i, s in enumerate(lines)
             if re.fullmatch(r"\s*- Build settings: \S[^\r\n]*\s*", s)]
    if len(cpu) != 1 or len(build) != 1 or cpu[0] >= build[0]:
        raise UnsupportedRuntime("Ambiguous CPU/build configuration boundaries.")
    middle = lines[cpu[0] + 1:build[0]]
    # Version.cpp puts optional accelerator hooks between these two markers.
    # Limit nonempty-section removal to this Colab's reported Torch release.
    if middle and str(torch.__version__).split("+", 1)[0] != "2.14.1":
        raise UnsupportedRuntime("This parser patch targets Torch 2.14.1.")
    kept = "".join(lines[:cpu[0] + 1] + lines[build[0]:])
    return kept, "cpu_build_section_boundaries_v2"


def _runtime(device, *, torch_configuration=None):
    # CPU identities intentionally do not inspect CUDA availability, visible
    # device count, CUDA_VISIBLE_DEVICES, or GPU properties.  A CPU child may
    # hide the GPU without invalidating its parent's CPU proof.
    if torch.get_default_dtype() != torch.float32:
        raise UnsupportedRuntime("The original tensor-construction semantics require default float32.")
    if hasattr(torch, "get_default_device") and torch.get_default_device().type != "cpu":
        raise UnsupportedRuntime("The original policy softmax requires the default tensor device to be CPU.")
    for kind in ("cpu", "cuda"):
        try:
            enabled = torch.is_autocast_enabled(kind)
        except TypeError:
            enabled = torch.is_autocast_cpu_enabled() if kind == "cpu" else torch.is_autocast_enabled()
        if enabled:
            raise UnsupportedRuntime("Autocast is outside the float32 acceleration contract.")
    raw = torch.__config__.show() if torch_configuration is None else torch_configuration
    build_configuration, build_policy = _build_configuration_for_identity(device, raw)
    out = {
        "device": str(device), "device_type": device.type,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "python_version": platform.python_version(), "machine": platform.machine(),
        "torch_git_version": torch.version.git_version,
        "torch_compiled_cuda": torch.version.cuda,
        "torch_build_sha256": hashlib.sha256(build_configuration.encode("utf-8")).hexdigest(),
        "torch_build_fingerprint_policy": build_policy,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
    }
    if device.type == "cpu":
        out.update(cpu_kernel_capability=torch.backends.cpu.get_cpu_capability(),
                   mkldnn_enabled=bool(torch.backends.mkldnn.enabled))
    if device.type == "cuda":
        out.update(cuda_build=torch.version.cuda,
                   cuda_device_name=torch.cuda.get_device_name(device),
                   cuda_device_capability=list(torch.cuda.get_device_capability(device)),
                   cudnn_version=torch.backends.cudnn.version())
    return out


def _describe(subject):
    if not isinstance(subject, _subject_module.MuZeroSubject):
        raise UnsupportedRuntime("Reload the adapter after changing the active lunar_revision package.")
    if getattr(subject, "_episode_active", False):
        raise UnsupportedRuntime("Install, remove, or validate only between episodes.")
    cfg = _config(subject)
    device = _device(subject.network)
    if type(subject.network) is not subject.models.MuZeroFullyConnectedNetwork:
        raise UnsupportedRuntime("Only the pinned fully connected network class is supported.")
    model_file = Path(subject.models.__file__)
    source_files = {name: _file_hash(model_file.parent / name) for name in _PINNED_FILES}
    if source_files != _PINNED_FILES:
        raise UnsupportedRuntime("Pinned model/MCTS source files differ; inspect a new adapter explicitly.")
    for name in _WRAPPERS:
        wrapper = getattr(subject.network, name, None)
        if type(wrapper) is not torch.nn.DataParallel or wrapper.device_ids:
            raise UnsupportedRuntime("Use v1.0.1 single-device placement before installing acceleration.")
    if sum(isinstance(x, torch.nn.DataParallel) for x in subject.network.modules()) != len(_WRAPPERS):
        raise UnsupportedRuntime("Unexpected nested or additional DataParallel wrappers.")
    torch_configuration = torch.__config__.show()
    identity = {
        "schema": "lunar_acceleration_backend_v1", "adapter_version": ADAPTER_VERSION,
        "adapter_sha256": adapter_sha256(), "features": list(_FEATURES),
        "runtime": _runtime(device, torch_configuration=torch_configuration), "config": cfg,
        "weights_sha256": _weight_hash(subject.network),
        "checkpoint_sha256": subject.subject_manifest.get("checkpoint", {}).get("staged_sha256"),
        "subject_id": subject.subject_id,
        "controller_id": subject.subject_manifest.get("controller_id"),
        "vendor_files": source_files,
        "subject_runtime_sha256": _file_hash(_subject_module.__file__),
    }
    return {
        "schema": "lunar_acceleration_install_receipt_v1",
        "adapter_sha256": identity["adapter_sha256"],
        "adapter_version": ADAPTER_VERSION, "backend_identity": _digest(identity),
        "identity": identity, "features": list(_FEATURES),
        "runtime_evidence": {
            "torch_configuration_raw": torch_configuration,
            "torch_configuration_raw_sha256": hashlib.sha256(torch_configuration.encode("utf-8")).hexdigest(),
            "scope": "Unmodified process configuration evidence; conditional unused accelerator runtime details do not define CPU execution identity.",
        },
        "validation_required": "Match this backend_identity to a passed parent parity report before production.",
        "scope": "Engineering execution metadata; original scientific identities, budgets, and vendor source are retained.",
    }


@dataclass
class _Token:
    device: str
    max_queries: int
    active: bool = True
    views: weakref.WeakSet = field(default_factory=weakref.WeakSet)

    def __deepcopy__(self, memo):
        # Native learner/asset clones retain the same contract, but never copy
        # an original network or a live inference buffer through the marker.
        return self


@dataclass
class _State:
    token: _Token
    receipt: dict
    node_class: type
    mcts_class: type
    models: object
    old_expand: object
    old_select: object
    old_support: object
    old_decide: object
    wrappers: list
    support_cache: dict = field(default_factory=dict)
    validation_report: dict | None = None


def _view_token(view):
    token = getattr(view.base, _MARKER, None)
    if token is None:
        return None
    if not isinstance(token, _Token):
        raise UnsupportedRuntime("The network has an incompatible acceleration marker.")
    return token if token.active else None


def _flush_checks(view):
    pending = getattr(view, _PENDING, None)
    if not pending:
        return
    # Identical rowwise predicates; no model output or search state is altered.
    for index in range(3):
        x = torch.cat([outputs[index] for outputs in pending], dim=0)
        view.invalid_output.logical_or_(torch.isnan(x).any() | torch.isposinf(x).any() |
                                        (~torch.isfinite(x).any(dim=-1)).any())
    hidden = torch.cat([outputs[3] for outputs in pending], dim=0)
    view.invalid_output.logical_or_((~torch.isfinite(hidden)).any())
    pending.clear()


def _deferred_check(view, outputs):
    token = _view_token(view)
    if token is None:
        return _FAULT_ORIGINALS["_check"](view, outputs)
    shapes = ((1, 21), (1, 21), (1, 4), (1, 10))
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 4:
        raise UnsupportedRuntime("Unsupported model output tuple.")
    for tensor, shape in zip(outputs, shapes):
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or
                tensor.dtype != torch.float32 or str(tensor.device) != token.device):
            raise UnsupportedRuntime("Unsupported inference output shape, precision, or unvalidated device.")
        if tensor.requires_grad:
            raise UnsupportedRuntime("FaultView search outputs must be evaluated in inference mode.")
    pending = getattr(view, _PENDING, None)
    if pending is None:
        pending = []
        setattr(view, _PENDING, pending)
        token.views.add(view)
    if len(pending) >= token.max_queries:
        _flush_checks(view)
        raise UnsupportedRuntime("A decision exceeded its unchanged configured model-query bound.")
    pending.append(tuple(outputs))
    return outputs


def _integrity(view):
    _flush_checks(view)
    return _FAULT_ORIGINALS["check_integrity"](view)


def _evidence(view):
    _flush_checks(view)
    return _FAULT_ORIGINALS["evidence"](view)


_FAULT_HOOKS = {"_check": _deferred_check, "check_integrity": _integrity, "evidence": _evidence}


def _install_fault_hooks():
    for name, original in _FAULT_ORIGINALS.items():
        current = getattr(_subject_module.FaultView, name)
        if current not in (original, _FAULT_HOOKS[name]):
            raise UnsupportedRuntime("Another FaultView adapter is active; refusing stacked hooks.")
    for name, hook in _FAULT_HOOKS.items():
        setattr(_subject_module.FaultView, name, hook)


def _direct_parallel_forward(wrapper, *inputs, **kwargs):
    if wrapper.device_ids:
        raise UnsupportedRuntime("Multi-device DataParallel execution is outside this adapter.")
    # Module.__call__ still surrounds this forward, preserving outer hooks.
    # Calling the child normally preserves child hooks and autograd as well.
    return wrapper.module(*inputs, **kwargs)


def _decide_with_flush(subject, *args, **kwargs):
    state = _STATES.get(subject)
    if state is None:
        raise UnsupportedRuntime("The subject's acceleration state is missing.")
    view = args[1] if len(args) > 1 else kwargs["view"]
    try:
        return state.old_decide(subject, *args, **kwargs)
    finally:
        # Also handles MCTS exceptions, direct act(), and KeyboardInterrupt,
        # before run_episode can skip its ordinary evidence collection.
        _flush_checks(view)


def install(subject):
    """Install once and return identity for comparison to a parent proof.

    Installation itself is not a validation claim.  The worker launcher must
    require a matching ``backend_identity`` from ``validate_and_install``.
    Deepcopy/native clones retain direct forwards and the guarded marker.
    """
    receipt = _describe(subject)
    if subject in _STATES:
        state = _STATES[subject]
        if state.receipt["backend_identity"] != receipt["backend_identity"]:
            raise UnsupportedRuntime("Installed runtime identity changed; uninstall and validate again.")
        return copy.deepcopy(state.receipt)
    if _MARKER in subject.network.__dict__ or "_decide" in subject.__dict__:
        raise UnsupportedRuntime("Subject already has a runtime adapter or custom decision method.")
    node_class, mcts_class = subject.search_scope["Node"], subject.search_scope["MCTS"]
    source_root = Path(subject.models.__file__).parent.resolve()
    originals = (node_class.expand, mcts_class.select_child, subject.models.support_to_scalar)
    expected_files = ("self_play.py", "self_play.py", "models.py")
    for function, filename in zip(originals, expected_files):
        if Path(function.__code__.co_filename).resolve() != source_root / filename:
            raise UnsupportedRuntime("The inference scope already contains non-source helper replacements.")
    wrappers = [getattr(subject.network, name) for name in _WRAPPERS]
    if any("forward" in x.__dict__ for x in wrappers):
        raise UnsupportedRuntime("Custom DataParallel forward methods require a separate adapter review.")
    _install_fault_hooks()
    token = _Token(receipt["identity"]["runtime"]["device"],
                   1 + receipt["identity"]["config"]["num_simulations"])
    state = _State(token, receipt, node_class, mcts_class, subject.models,
                   *originals, type(subject)._decide, wrappers)

    def support_to_scalar(logits, support_size):
        if (support_size != 10 or logits.ndim != 2 or logits.shape[1] != 21 or
                logits.dtype != torch.float32 or str(logits.device) != token.device):
            raise UnsupportedRuntime("Unsupported support conversion or unvalidated device.")
        probabilities = torch.softmax(logits, dim=1)
        key = (support_size, str(probabilities.device))
        if key not in state.support_cache:
            # A cache first filled in inference_mode must still be usable by
            # native learner autograd later.  Store an ordinary immutable
            # constant, never an inference-only tensor saved for backward.
            with torch.inference_mode(False):
                state.support_cache[key] = torch.tensor(list(range(-support_size, support_size + 1))).float().to(probabilities.device)
        support = state.support_cache[key].expand(probabilities.shape)
        x = torch.sum(support * probabilities, dim=1, keepdim=True)
        return torch.sign(x) * (
            ((torch.sqrt(1 + 4 * 0.001 * (torch.abs(x) + 1 + 0.001)) - 1) / (2 * 0.001)) ** 2 - 1)

    def expand(node, actions, to_play, reward, policy_logits, hidden_state):
        actions = list(actions)
        if (tuple(policy_logits.shape) != (1, 4) or policy_logits.dtype != torch.float32 or
                str(policy_logits.device) != token.device or not actions or
                len(actions) != len(set(actions)) or any(a not in (0, 1, 2, 3) for a in actions)):
            raise UnsupportedRuntime("Unsupported policy shape, legal-action set, or unvalidated device.")
        node.to_play, node.reward, node.hidden_state = to_play, reward, hidden_state
        policy_values = torch.softmax(policy_logits[0].detach().cpu()[actions], dim=0).tolist()
        policy = {a: policy_values[i] for i, a in enumerate(actions)}
        for action, probability in policy.items():
            node.children[action] = node_class(probability)

    search_scope = subject.search_scope

    def select_child(mcts, node, min_max_stats):
        scores = [(action, mcts.ucb_score(node, child, min_max_stats))
                  for action, child in node.children.items()]
        max_ucb = max(score for _, score in scores)
        action = search_scope["numpy"].random.choice(
            [action for action, score in scores if score == max_ucb])
        return action, node.children[action]

    # All checks precede mutations; rollback still covers unexpected failures.
    _STATES[subject] = state
    try:
        setattr(subject.network, _MARKER, token)
        for wrapper in wrappers:
            wrapper.forward = types.MethodType(_direct_parallel_forward, wrapper)
        subject.models.support_to_scalar = support_to_scalar
        node_class.expand = expand
        mcts_class.select_child = select_child
        subject._decide = types.MethodType(_decide_with_flush, subject)
    except BaseException:
        uninstall(subject)
        raise
    return copy.deepcopy(receipt)


def uninstall(subject):
    """Restore the resident reference paths; safe to call more than once."""
    if getattr(subject, "_episode_active", False):
        raise UnsupportedRuntime("Remove acceleration only between episodes.")
    state = _STATES.get(subject)
    if state is None:
        return False
    for view in list(state.token.views):
        _flush_checks(view)
    state.token.active = False
    for wrapper in state.wrappers:
        wrapper.__dict__.pop("forward", None)
    subject.network.__dict__.pop(_MARKER, None)
    subject.__dict__.pop("_decide", None)
    state.node_class.expand = state.old_expand
    state.mcts_class.select_child = state.old_select
    state.models.support_to_scalar = state.old_support
    del _STATES[subject]
    if not _STATES:
        for name, original in _FAULT_ORIGINALS.items():
            setattr(_subject_module.FaultView, name, original)
    return True


def _rng_record(rng):
    name, keys, position, has_gauss, cached = rng.get_state()
    return {"algorithm": name, "keys": keys.tolist(), "position": int(position),
            "has_gauss": int(has_gauss), "cached_gaussian": float(cached)}


def _evaluate(subject, observation, condition, seed, training=False):
    cfg = copy.copy(subject.config)
    if condition == "planner_discount_zero":
        cfg.discount = 0.0
    view = _subject_module.FaultView(subject.network, condition, subject.config, subject.models)
    rng = np.random.RandomState(seed)
    action, details = subject._decide(observation, view, cfg, rng,
        temperature=1.0 if training else 0.0, add_exploration_noise=training)
    return {"action": action, "details": details, "evidence": view.evidence(), "rng": _rng_record(rng)}


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _benchmark(subject, observations, repeats, policy_seed):
    device = _device(subject.network)
    subject.act(observations[0], policy_seed=policy_seed, return_details=True)
    batches = []
    for _ in range(repeats):
        _synchronize(device)
        started = time.perf_counter()
        for index, observation in enumerate(observations):
            subject.act(observation, policy_seed=policy_seed + index, return_details=True)
        _synchronize(device)
        batches.append(time.perf_counter() - started)
    return {"decision_count_per_batch": len(observations), "repeats": repeats,
            "warmup_decisions": 1, "batch_wall_seconds": batches,
            "median_seconds_per_decision": statistics.median(batches) / len(observations),
            "timing_scope": "Warm resident greedy act calls including unchanged planning and integrity; no environment steps."}


def validate_and_install(subject, observations, conditions=None, *, benchmark_repeats=3,
                         policy_seed=733000):
    """Compare reference/adapter on 1..8 cached real observations, then install.

    ``observations`` is a sequence of flat-eight or (1,1,8) arrays.  All seven
    fault conditions are the default, plus two clean noisy training searches.
    A mismatch/exception restores the reference runtime and raises an error
    carrying its JSON-serializable ``report``.  Repeated identical calls reuse
    the already verified in-memory report.  No physical episode is run here.
    """
    receipt = _describe(subject)
    observations = list(observations)
    if not 1 <= len(observations) <= 8:
        raise ValueError("Supply 1..8 cached real observations; the companion should normally use 5..8.")
    normalized = []
    for value in observations:
        array = np.asarray(value, dtype=np.float32)
        if array.shape not in {(8,), (1, 1, 8)} or not np.isfinite(array).all():
            raise ValueError("Each cached observation must be finite and flat-eight or (1,1,8).")
        normalized.append(array.reshape(1, 1, 8).copy())
    conditions = list(_subject_module.FAULT_RECIPES if conditions is None else conditions)
    if (not conditions or len(conditions) != len(set(conditions)) or
            any(c not in _subject_module.FAULT_RECIPES for c in conditions)):
        raise ValueError("Provide distinct known fault conditions.")
    if type(benchmark_repeats) is not int or not 1 <= benchmark_repeats <= 5:
        raise ValueError("benchmark_repeats must be an integer in 1..5.")
    if not 0 <= int(policy_seed) < 2**32 - len(normalized) - 100:
        raise ValueError("policy_seed is outside the private MT19937 seed range.")
    request = {"observations": [x.tolist() for x in normalized], "conditions": conditions,
               "policy_seed": int(policy_seed), "benchmark_repeats": benchmark_repeats,
               "backend_identity": receipt["backend_identity"]}
    request_id = _digest(request)
    existing = _STATES.get(subject)
    if existing is not None:
        previous = existing.validation_report
        if previous is not None and previous["request_identity"] == request_id:
            return copy.deepcopy(previous)
        uninstall(subject)
    previous_numpy = subject.search_scope["numpy"]
    previous_details = subject.last_action_details
    training_flags = [(module, module.training) for module in subject.network.modules()]
    numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
    device = _device(subject.network)
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    report = {
        "schema": "lunar_acceleration_parity_v1", "status": "running", "passed": False,
        "request_identity": request_id, "receipt": receipt,
        "scope": "Exact observed fixed-input signatures on this device/runtime; no universal equivalence or speed guarantee.",
        "production_repetition": False, "physical_environment_steps": 0,
        "observation_count": len(normalized), "observation_sha256": _digest(request["observations"]),
        "conditions": conditions, "policy_seed": int(policy_seed),
        "unchanged_simulations": int(subject.config.num_simulations),
        "comparison_fields": ["action", "details", "evidence", "rng"], "comparisons": [],
        "failures": [],
    }
    jobs = [(condition, index, False, int(policy_seed) + index)
            for condition in conditions for index in range(len(normalized))]
    jobs += [("clean", index, True, int(policy_seed) + 83 + index)
             for index in sorted({0, len(normalized) - 1})]
    started = time.perf_counter()
    try:
        subject.network.eval()
        references = [_evaluate(subject, normalized[index], condition, seed, training)
                      for condition, index, training, seed in jobs]
        report["reference_benchmark"] = _benchmark(subject, normalized, benchmark_repeats, int(policy_seed))
        installed = install(subject)
        if installed["backend_identity"] != receipt["backend_identity"]:
            raise UnsupportedRuntime("Runtime identity changed during reference evaluation.")
        for job, reference in zip(jobs, references):
            condition, index, training, seed = job
            actual = _evaluate(subject, normalized[index], condition, seed, training)
            exact = {field: actual[field] == reference[field] for field in report["comparison_fields"]}
            row = {"condition": condition, "observation_index": index, "policy_seed": seed,
                   "search_mode": "native_training_noise_temperature_one" if training else "greedy_testing",
                   "exact_fields": exact, "matched": all(exact.values()),
                   "reference_sha256": _digest(reference), "optimized_sha256": _digest(actual),
                   "reference_action": reference["action"], "optimized_action": actual["action"]}
            report["comparisons"].append(row)
            if not row["matched"]:
                report["mismatch"] = {"reference": reference, "optimized": actual, "comparison": row}
                raise UnsupportedRuntime("Exact fixed-observation acceleration parity failed.")
        report["optimized_benchmark"] = _benchmark(subject, normalized, benchmark_repeats, int(policy_seed))
        before = report["reference_benchmark"]["median_seconds_per_decision"]
        after = report["optimized_benchmark"]["median_seconds_per_decision"]
        report["measured_speed_ratio"] = before / after
        report["measured_fractional_time_reduction"] = 1.0 - after / before
        report["weights_and_configuration_unchanged"] = _describe(subject)["backend_identity"] == receipt["backend_identity"]
        if not report["weights_and_configuration_unchanged"]:
            raise UnsupportedRuntime("The validation changed weights, configuration, or runtime identity.")
        report.update(status="verified_exact_observed_parity", passed=True,
                      matched_comparisons=len(jobs), total_comparisons=len(jobs))
    except BaseException as exc:
        uninstall(subject)
        report.update(status="rejected_reference_restored", passed=False)
        report["failures"].append({"type": type(exc).__name__, "message": str(exc)})
        report["wall_seconds"] = time.perf_counter() - started
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            exc.acceleration_report = report
            raise
        raise AccelerationValidationError(str(exc), report) from exc
    finally:
        subject.search_scope["numpy"] = previous_numpy
        subject.last_action_details = previous_details
        for module, training in training_flags:
            module.training = training
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    report["wall_seconds"] = time.perf_counter() - started
    _STATES[subject].validation_report = copy.deepcopy(report)
    return report
