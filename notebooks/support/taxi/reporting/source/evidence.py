"""Read-only evidence access. No campaign code is imported or executed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def safe_child(parent, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
        raise ValueError(f"Unsafe relative path: {relative}")
    parent = Path(parent).resolve()
    result = parent.joinpath(*relative.parts)
    if not result.resolve().is_relative_to(parent) or result.is_symlink():
        raise ValueError(f"Unsafe evidence path: {relative}")
    return result


def stage_file(config_dir, stage, name):
    root = Path(config_dir) / "inputs" / "validation"
    matches = sorted((root / stage).glob("*/" + name))
    if len(matches) != 1:
        raise ValueError(f"Expected one {stage}/{name}; found {len(matches)}")
    return matches[0]


def csv(path, keys=None):
    frame = pd.read_csv(path, low_memory=False)
    if keys and frame.duplicated(keys).any():
        raise ValueError(f"Duplicate evidence keys in {path}: {keys}")
    return frame


def verify(config_dir):
    """Check receipts and identities, not scientific accuracy or native fidelity."""
    config_dir = Path(config_dir).resolve()
    revised = config_dir / "inputs/revised"
    receipt = load_json(revised / "review_export.json")
    checked = []
    for name, expected in receipt["included_file_sha256"].items():
        path = safe_child(revised, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or changed revised export: {name}")
        checked.append({"file": str(path.relative_to(config_dir)), "sha256": expected})
    context = load_json(config_dir / "inputs/validation/run_context.json")
    for field, rel in [("campaign_sha256", "provenance/campaign_manifest.json"), ("analysis_sha256", "analysis_manifest.json")]:
        if sha256(revised / rel) != context[field]:
            raise ValueError(f"Validation is not bound to this revised campaign: {field}")
    status = load_json(config_dir / "inputs/validation/stage_status.json")
    analysis = load_json(revised / "analysis_manifest.json")
    declared = {}
    for name, value in analysis.get("output_sha256", {}).items():
        checksum = value.get("sha256") if isinstance(value,dict) else value
        declared.setdefault(Path(name).name,set()).add(checksum)
    stage_input_checks = []
    unconsumed_checkpoints = []
    for stage in ("provenance", "statistics", "reporting", "mdpmorph", "gmbt"):
        if status[stage]["status"] != "executed":
            raise ValueError(f"Saved {stage} stage was not executed")
        stage_path = stage_file(config_dir, stage, "stage_complete.json")
        meta = load_json(stage_path)
        bindings = meta.get("inputs",{}).get("sha256",{})
        for original, expected in bindings.items():
            name = Path(original).name
            local = (revised / "provenance/campaign_manifest.json" if name == "manifest.json" else
                     revised / name if name == "analysis_manifest.json" else
                     config_dir / "source/campaign" / name if name.endswith(".py") else revised / "tables" / name)
            if local.is_file():
                if sha256(local) != expected:
                    raise ValueError(f"Saved stage input differs from the selected evidence: {stage}/{name}")
                check_status="local_bytes_match"
            elif declared.get(name)=={expected}:
                check_status="omitted_large_input_digest_matches_analysis_manifest"
            else:
                raise ValueError(f"Unresolved saved stage input binding: {stage}/{name}")
            stage_input_checks.append({"stage":stage,"file":name,"sha256":expected,"status":check_status})
        for name, expected in [("manifest.json",context["campaign_sha256"]),("analysis_manifest.json",context["analysis_sha256"])]:
            matching=[v for k,v in bindings.items() if Path(k).name==name]
            if matching != [expected]:
                raise ValueError(f"Stage {stage} lacks the expected {name} binding")
        for name, expected in meta.get("outputs", {}).items():
            if stage == "mdpmorph" and name.startswith("unit_checkpoints/"):
                unconsumed_checkpoints.append(name)
                continue
            # Stage receipts list output basenames, not original Drive locations.
            local = safe_child(stage_path.parent, name)
            if not local.is_file() or sha256(local) != expected:
                raise ValueError(f"Missing or changed saved audit output: {stage}/{name}")
            checked.append({"file": str(local.relative_to(config_dir)), "sha256": expected})
    source_check = []
    for row in csv(stage_file(config_dir, "provenance", "source_identity.csv")).to_dict("records"):
        path = config_dir / "source/campaign" / row["file"]
        actual = sha256(path) if path.is_file() else None
        source_check.append({"file": row["file"], "expected": row["expected_sha256"], "actual": actual,
                             "matches": actual == row["expected_sha256"]})
    expected_sources=load_json(revised / "provenance/campaign_manifest.json")["definition"]["sources"]
    if {r["file"]:r["expected"] for r in source_check} != expected_sources or not all(r["matches"] for r in source_check):
        raise ValueError("Campaign source copies do not match the complete manifest registry")
    decision = load_json(config_dir / "protocol/gmbt_retention_decision.json")
    if "retention" not in str(decision.get("decision_id", "")):
        raise ValueError("The closed artifact-retention decision is missing")
    return {"status": "saved_inputs_match_receipts", "verified_files": len(checked), "files": checked,
            "campaign_sha256": context["campaign_sha256"], "analysis_sha256": context["analysis_sha256"],
            "source_copy_checks": source_check, "source_copy_matches": sum(r["matches"] for r in source_check),
            "stage_input_checks": stage_input_checks,
            "unconsumed_mdpmorph_checkpoints_not_reverified": len(unconsumed_checkpoints),
            "full_experimental_archive_present": False,
            "scope": "Export and saved audit identities only. This is not an independent rerun of native methods or ground truth."}
