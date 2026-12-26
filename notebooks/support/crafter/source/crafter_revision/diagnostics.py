"""Small preflight/progress exports; no checkpoint weights or raw training data."""
from pathlib import Path
import traceback
import zipfile
from .config import paths
from .util import file_hash, hardware, now, read_json, write_json


def preflight_export(config, error=None):
    pp = paths(config)
    out = pp["reviews"] / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    report = {"created_at": now(), "subject_id": config["subject_id"], "hardware": hardware(),
              "error": None if error is None else {"type": type(error).__name__, "message": str(error),
                                                    "traceback": traceback.format_exc()},
              "production_checkpoint_tested": False,
              "note": "Restore verification, if present, is authoritative; this export is not an experiment result."}
    verification = pp["metadata"] / "restore_verification.json"
    if verification.exists():
        report["production_checkpoint_tested"] = read_json(verification).get("production_gate", False)
    write_json(out / "preflight_diagnostics.json", report)
    names = ("source_inventory.json", "staged_manifest.json", "restore_receipt.json", "restore_verification.json",
             "workload_plan.json", "effective_config.json", "subject_description.json", "profile.json",
             "study_manifest.json", "dependency_setup_receipt.json", "inference_export.json")
    files = [out / "preflight_diagnostics.json"]
    files += [pp["metadata"] / name for name in names if (pp["metadata"] / name).exists()]
    files += sorted(pp["metadata"].glob("progress*.json"))
    archive = out / "DreamerV3_Crafter_Preflight_Diagnostics.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.name)
    print(f"Preflight diagnostic ZIP saved: {archive}", flush=True)
    return str(archive)

