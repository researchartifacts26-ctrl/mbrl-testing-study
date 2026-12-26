"""List possible Taxi checkpoints without deserializing Python or pickle files."""

import argparse
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ARTIFACT_SUFFIXES = {".npy", ".npz", ".json", ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib", ".zip"}
MODEL_KEYS = {"model", "model_counts", "model_next", "model_reward", "model_terminated",
              "next_state", "next_states", "rewards", "terminated", "seen", "seen_pairs",
              "transition", "transitions", "transition_counts", "replay", "rng_state"}


def inspect_roots(roots, output, max_files=10000):
    if max_files <= 0:
        raise ValueError("max_files must be positive")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "roots": [],
              "files": [], "errors": [], "search_complete": True,
              "scope": "Only the explicitly listed Taxi folders; filenames and safe metadata are not proof of model lineage.",
              "pickle_or_python_loaded": False}
    visited = set()
    for supplied in roots:
        root = Path(supplied).expanduser()
        row = {"path": str(root), "exists": root.is_dir(), "files_seen": 0, "truncated": False}
        report["roots"].append(row)
        if not row["exists"]:
            continue
        def on_error(error):
            report["errors"].append({"root": str(root), "message": str(error)})
            report["search_complete"] = False
        for directory, names, filenames in os.walk(root, onerror=on_error, followlinks=False):
            names[:] = sorted(name for name in names if name not in {"__pycache__", ".git", ".ipynb_checkpoints"})
            for name in sorted(filenames):
                row["files_seen"] += 1
                if row["files_seen"] > max_files:
                    row["truncated"] = True
                    report["search_complete"] = False
                    break
                path = Path(directory) / name
                if path.suffix.lower() not in ARTIFACT_SUFFIXES or path.is_symlink():
                    continue
                if path in visited:
                    continue
                visited.add(path)
                entry = {"path": str(path), "root": str(root), "suffix": path.suffix.lower()}
                entry["opaque_serialized_state"] = entry["suffix"] in {".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib"}
                try:
                    entry["bytes"] = path.stat().st_size
                    keys = []
                    if entry["suffix"] == ".json" and entry["bytes"] <= 1024 * 1024:
                        data = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            keys = sorted(str(key) for key in data)
                    elif entry["suffix"] in {".npz", ".zip"}:
                        with zipfile.ZipFile(path) as archive:
                            keys = [Path(key).stem for key in archive.namelist()]
                    entry["metadata_keys"] = keys[:100]
                    entry["metadata_keys_truncated"] = len(keys) > 100
                    entry["model_or_restart_hint"] = bool(
                        MODEL_KEYS.intersection(key.lower() for key in keys)
                        or any(term in path.stem.lower() for term in ("model", "checkpoint", "replay", "restart")))
                except (OSError, ValueError, zipfile.BadZipFile) as error:
                    entry["inspection_error"] = str(error)
                    report["errors"].append({"path": str(path), "message": str(error)})
                    report["search_complete"] = False
                report["files"].append(entry)
            if row["truncated"]:
                break
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=10000)
    args = parser.parse_args()
    report = inspect_roots(args.roots, args.output, args.max_files)
    hints = [row for row in report["files"] if row.get("model_or_restart_hint") or row.get("opaque_serialized_state")]
    print(json.dumps({"search_complete": report["search_complete"], "artifact_files": len(report["files"]),
                      "candidate_files": hints, "errors": report["errors"], "report": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
