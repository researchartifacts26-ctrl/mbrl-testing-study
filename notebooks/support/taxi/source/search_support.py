"""Data-only persistence and labelled-history helpers for the Taxi search methods."""

import base64
import zlib
from copy import deepcopy
from time import perf_counter, process_time

import numpy as np

from study_io import digest
from taxi_task import decode, encode


def budget(ctx):
    value = int(ctx.settings.get("budget", ctx.config.get("budget", 1500)))
    if value < 1:
        raise ValueError("The physical-execution budget must be positive")
    return value


def pack_array(value):
    original = np.asarray(value)
    array = np.ascontiguousarray(original)
    if array.dtype.hasobject:
        raise ValueError("Object arrays are not checkpoints")
    return {"dtype": array.dtype.str, "shape": list(original.shape),
            "data": base64.b64encode(zlib.compress(array.tobytes(), 6)).decode("ascii")}


def unpack_array(value):
    dtype = np.dtype(value["dtype"])
    if dtype.hasobject:
        raise ValueError("Object arrays are not checkpoints")
    data = zlib.decompress(base64.b64decode(value["data"], validate=True))
    size = int(np.prod(value["shape"]))
    if len(data) != size * dtype.itemsize:
        raise ValueError("Checkpoint array length is inconsistent")
    return np.frombuffer(data, dtype=dtype).reshape(value["shape"]).copy()


def torch_state(network, optimizer=None):
    """Store tensors without pickle; optimizer keys retain their integer types."""
    import torch

    def convert(value):
        if isinstance(value, torch.Tensor):
            return {"tensor": pack_array(value.detach().cpu().numpy())}
        if isinstance(value, dict):
            return {"mapping": [[key, convert(item)] for key, item in value.items()]}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        return value

    return {"network": convert(network.state_dict()),
            "optimizer": convert(optimizer.state_dict()) if optimizer is not None else None}


def restore_torch(network, state, optimizer=None):
    import torch

    def convert(value):
        if isinstance(value, dict) and set(value) == {"tensor"}:
            return torch.from_numpy(unpack_array(value["tensor"]))
        if isinstance(value, dict) and set(value) == {"mapping"}:
            return {key: convert(item) for key, item in value["mapping"]}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    network.load_state_dict(convert(state["network"]), strict=True)
    if optimizer is not None and state["optimizer"] is not None:
        optimizer.load_state_dict(convert(state["optimizer"]))


def history(ctx):
    records = list(getattr(ctx, "training_records", []))
    if not records:
        raise ValueError("This framework needs real, provenance-linked learning episodes")
    for record in records:
        if (record.get("outcome", {}).get("failure") not in (True, False) or
                "trajectory" not in record or "start_state" not in record):
            raise ValueError("Training records need actual trajectories and semantic failure labels")
    return records


def history_identity(records):
    """Include outcomes and transitions: filenames alone do not identify labels."""
    return digest([{"start": int(r["start_state"]), "return": float(r["return"]),
                    "failure": bool(r["outcome"]["failure"]), "trajectory": r["trajectory"],
                    "episode": r.get("training_episode", r.get("execution_index")),
                    "checkpoint": r.get("source_checkpoint")}
                   for r in records])


def configuration_features(states):
    """Two bounded coordinates and categorical passenger/destination one-hot codes."""
    result = np.zeros((len(states), 10), dtype=np.float32)
    for index, state in enumerate(states):
        row, column, passenger, destination = decode(state)
        if passenger >= 4 or passenger == destination:
            raise ValueError("Indago input is a standard Taxi reset configuration")
        result[index, :2] = row / 4, column / 4
        result[index, 2 + passenger] = 1
        result[index, 6 + destination] = 1
    return result


def configuration_neighbors(state, valid_states):
    """Change one configuration field; coordinate changes move one grid unit."""
    values = decode(state)
    allowed = set(valid_states)
    result = []
    for field, choices in enumerate(((values[0] - 1, values[0] + 1),
                                     (values[1] - 1, values[1] + 1), range(4), range(4))):
        for value in choices:
            if value == values[field] or not 0 <= value < (5 if field < 2 else 4):
                continue
            changed = values.copy()
            changed[field] = value
            candidate = encode(*changed)
            if candidate in allowed:
                result.append(candidate)
    return sorted(set(result))


def diagnostic_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if not len(y):
        return {"n": 0, "precision": None, "recall": None, "brier_score": None}
    predicted = p >= 0.5
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    return {"n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "brier_score": float(np.mean((p - y) ** 2)),
            "interpretation": "surrogate holdout diagnostics, not framework alarm FPR"}


class Measured:
    def __init__(self, ctx, key, category):
        self.ctx, self.key, self.category = ctx, key, category

    def __enter__(self):
        self.wall, self.cpu = perf_counter(), process_time()
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.ctx.note_cost(self.key, self.category, perf_counter() - self.wall,
                               process_time() - self.cpu)


def native_failure(ctx, key, record, claim="semantic_Taxi_requirement"):
    alarm = record["outcome"].get("failure")
    ctx.decision(key, {"claim": claim, "native_alarm": alarm,
                       "unit": "executed_policy_episode",
                       "evidence_episode_ids": [record["episode_id"]],
                       "failure_types": record["outcome"].get("failure_types", []),
                       "verdict": "inconclusive" if alarm is None else
                                  "violation" if alarm else "satisfied"})


def save_checkpoint(ctx, key, state):
    """The algorithm cursor may never run ahead of its committed evidence."""
    ctx.flush()
    ctx.save(key, deepcopy(state))
