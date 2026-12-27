"""Small reporting-only I/O utilities. No experiment modules are imported."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd

ORDER = ['QD-Testing', 'MDPFuzz', 'CureFuzz', 'Indago', 'GMBT', 'STARLA',
         'NR-RL', 'pi-Fuzz', 'SBF', 'MDPMorph', 'DLBT', 'AdaStop', 'CUSUM-RL',
         'F-Oracle', 'AlphaTest', 'RLMutation', 'μPRL', 'FS']
CONDITIONS = ['clean', 'sham', 'dynamics_action_shift', 'reward_sign', 'backup_player_sign']

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def safe_relative(name):
    if not isinstance(name, str) or not name or '\\' in name or '\x00' in name:
        raise ValueError('Unsafe relative path')
    p = PurePosixPath(name)
    if p.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')) or ':' in name:
        raise ValueError('Unsafe relative path: ' + name)
    return p

def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean_json(v) for v in value]
    if isinstance(value, np.generic): return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def write_csv(path, rows):
    data = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    for key in data.columns:
        if data[key].map(lambda v: isinstance(v, (dict, list, tuple))).any():
            data[key] = data[key].map(lambda v: json.dumps(clean_json(v), ensure_ascii=False, sort_keys=True)
                                      if isinstance(v, (dict, list, tuple)) else v)
    data.to_csv(path, index=False, float_format='%.17g')
