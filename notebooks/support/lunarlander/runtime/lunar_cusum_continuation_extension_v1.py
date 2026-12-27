"""Install only the reviewed CUSUM diagnostic encoder in one Python process.

No base source, scientific setting, trajectory, statistic, seed, budget, policy,
training gate or attempt allowance changes. The unmodified statistical function
runs first; only its already-inconclusive condition-number diagnostics can be
encoded as null with explicit receipts by the separately hash-pinned sanitizer.
"""
from __future__ import annotations

from copy import deepcopy
import functools
import hashlib
import importlib.util
import inspect
from pathlib import Path


BASE_SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
ORIGINAL_FQI_SHA256 = "7afff1fb3dc36690a8dcfbb19290a2ca04eeb08e8fca055300c32218de72e36d"
SANITIZER_SHA256 = "baf84895a0f8cb829b1a58f91160f4dd1e982f6ed3a2a7acf8ab32b46d2b3411"
SANITIZER_NAME = "lunar_cusum_diagnostic_encoding_v1.py"
MARKER = "_lunar_cusum_continuation_v1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_for_campaign(campaign, *, expected_helper_sha256, expected_sanitizer_sha256):
    """Verify and install an idempotent, process-local diagnostic wrapper."""
    here = Path(__file__).resolve()
    if _sha(here) != expected_helper_sha256:
        raise RuntimeError("CUSUM continuation helper changed after staging")
    sanitizer_path = here.parent / SANITIZER_NAME
    if expected_sanitizer_sha256 != SANITIZER_SHA256 or _sha(sanitizer_path) != SANITIZER_SHA256:
        raise RuntimeError("CUSUM diagnostic sanitizer changed after review")
    if campaign.source_manifest()["source_id"] != BASE_SOURCE_ID:
        raise RuntimeError("CUSUM continuation requires the unchanged original backend")
    from lunar_revision import native_frameworks, native_statistics
    original = native_statistics.linear_fqi_cusum
    if hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != ORIGINAL_FQI_SHA256:
        raise RuntimeError("Original CUSUM statistical function differs from reviewed source")
    receipt = {
        "schema": "lunar_cusum_continuation_extension_v1",
        "base_source_id": BASE_SOURCE_ID,
        "helper_sha256": expected_helper_sha256,
        "sanitizer_sha256": SANITIZER_SHA256,
        "original_fqi_function_sha256": ORIGINAL_FQI_SHA256,
        "scope": "CUSUM result diagnostic encoding only; original statistical procedure runs first",
        "scientific_configuration_changed": False,
        "statistical_gates_changed": False,
        "physical_execution_allowances_changed": False,
        "worker_count_changed": False,
        "base_source_files_changed": False,
    }
    current = native_frameworks.linear_fqi_cusum
    existing = getattr(current, MARKER, None)
    if existing is not None:
        if existing != receipt or getattr(current, "__wrapped__", None) is not original:
            raise RuntimeError("A different CUSUM continuation wrapper is installed")
        return deepcopy(receipt)
    if current is not original:
        raise RuntimeError("An unreviewed CUSUM function wrapper is already installed")
    spec = importlib.util.spec_from_file_location("_lunar_cusum_diagnostic_encoding_v1", sanitizer_path)
    sanitizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sanitizer)

    @functools.wraps(original)
    def encoded(*args, **kwargs):
        result = sanitizer.sanitize_cusum_diagnostics(original(*args, **kwargs))
        if "diagnostic_encoding_receipt" in result:
            result["diagnostic_encoding_receipt"]["continuation_extension"] = deepcopy(receipt)
        return result

    setattr(encoded, MARKER, deepcopy(receipt))
    native_frameworks.linear_fqi_cusum = encoded
    return deepcopy(receipt)
