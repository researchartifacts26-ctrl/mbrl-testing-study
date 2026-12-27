"""Load and verify the stored model parameters."""
from __future__ import annotations

import argparse

import gc

import hashlib

import importlib.metadata

import inspect

import json

import os

import pickle

import sys

import traceback

from pathlib import Path

from collections import OrderedDict

from collections.abc import Mapping

from dreamer_probe_support import dump_json, digest_file, SOURCE_COMMIT

class ArrayCheckpointReader(pickle.Unpickler):

    def find_class(self, module, name):
        import numpy as np
        from numpy.core import multiarray, numeric
        allowed = {
            ('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
            ('numpy.core.multiarray', '_reconstruct'): multiarray._reconstruct,
            ('numpy._core.multiarray', '_reconstruct'): multiarray._reconstruct,
            ('numpy.core.multiarray', 'scalar'): multiarray.scalar,
            ('numpy._core.multiarray', 'scalar'): multiarray.scalar,
            ('numpy.core.numeric', '_frombuffer'): numeric._frombuffer,
            ('numpy._core.numeric', '_frombuffer'): numeric._frombuffer,
            ('collections', 'OrderedDict'): OrderedDict,
        }
        try:
            import ml_dtypes
            allowed[('ml_dtypes', 'bfloat16')] = ml_dtypes.bfloat16
        except ImportError:
            pass
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported checkpoint global {module}.{name}; no unrestricted fallback.')
        return allowed[module, name]

def parameter_digest(params):
    import numpy as np
    import jax
    sha = hashlib.sha256()
    for key in sorted(params):
        arr = np.ascontiguousarray(np.asarray(jax.device_get(params[key])))
        sha.update(key.encode()); sha.update(str(arr.dtype).encode())
        sha.update(str(arr.shape).encode()); sha.update(memoryview(arr).cast('B'))
    return sha.hexdigest()

def load_exact_parameters(agent, state):
    import numpy as np
    import jax
    if not isinstance(state, dict) or not isinstance(state.get('params'), dict):
        raise TypeError('Checkpoint is not the expected dictionary with params.')
    saved, initialized = state['params'], agent.params
    missing, extra = set(initialized)-set(saved), set(saved)-set(initialized)
    if missing or extra:
        raise ValueError(f'Parameter-key mismatch: missing={sorted(missing)[:20]}, extra={sorted(extra)[:20]}. No partial restore.')
    for key in initialized:
        if tuple(initialized[key].shape) != tuple(saved[key].shape):
            raise ValueError(f'Checkpoint shape mismatch at {key}. No tensor replacement.')
        if str(initialized[key].dtype) != str(saved[key].dtype):
            raise ValueError(f'Checkpoint dtype mismatch at {key}. No casting of trained parameters.')
        if not np.isfinite(np.asarray(saved[key])).all():
            raise ValueError(f'Nonfinite saved tensor: {key}.')
    agent.load(state)
    for key in saved:
        if not np.array_equal(np.asarray(jax.device_get(agent.params[key])), np.asarray(saved[key])):
            raise ValueError(f'Loaded tensor differs from checkpoint: {key}.')
    for key, value in agent.policy_params.items():
        if key not in saved or not np.array_equal(np.asarray(jax.device_get(value)), np.asarray(saved[key])):
            raise ValueError(f'Policy inference tensor differs from checkpoint: {key}.')
    return {'parameter_entries': len(saved), 'policy_parameter_entries': len(agent.policy_params),
            'all_keys_shapes_dtypes_match': True, 'all_loaded_values_match': True,
            'all_policy_values_match': True, 'partial_restore_used': False}
