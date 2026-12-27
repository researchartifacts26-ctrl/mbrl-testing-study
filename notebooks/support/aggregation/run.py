"""Run the saved CSV analyses in configuration order."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(profile):
    actual = {"python": platform.python_version(), "packages": {}}
    errors = []
    if actual["python"] != profile["python"]:
        errors.append(f"Python {profile['python']} is required; found {actual['python']}")
    for name, expected in profile["packages"].items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        actual["packages"][name] = version
        if version != expected:
            errors.append(f"{name}=={expected} is required; found {version}")
    if errors:
        raise RuntimeError("\n".join(errors) +
                           "\nUse the analysis environment in requirements.txt.")
    return actual


def check(repo):
    repo = Path(repo).resolve(strict=True)
    pipeline = read_json(HERE / "pipeline.json")
    runtime = environment(pipeline["runtime"])
    missing = []
    for job in pipeline["jobs"]:
        for argument in job["command"]:
            if argument.startswith("{repo}/"):
                path = repo / argument.removeprefix("{repo}/")
                if not path.exists():
                    missing.append(str(path))
    if missing:
        raise FileNotFoundError("Required package paths are missing:\n" +
                                "\n".join(sorted(set(missing))))
    return repo, pipeline, runtime


def new_output(repo, output):
    output = Path(output).resolve()
    for folder in (repo / "results", repo / "notebooks"):
        folder = folder.resolve()
        if output == folder or output.is_relative_to(folder) or folder.is_relative_to(output):
            raise ValueError("Output must be outside the saved data and notebook/support trees")
    if output.exists():
        raise FileExistsError("Use a new output directory: " + str(output))
    return output


def output_index(output, jobs):
    folders = {}
    for job in jobs:
        relative = "combined" if job["configuration"] == "Combined" and job["route"] == "combined" else (
            job["configuration"] + "/" + job["route"])
        folders.setdefault(relative, job)
    rows = []
    for relative, job in folders.items():
        folder = output / relative
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".csv", ".pdf", ".png", ".svg"}:
                continue
            rows.append({"configuration": job["configuration"], "route": job["route"],
                         "path": path.relative_to(output).as_posix(),
                         "format": path.suffix.removeprefix("."), "bytes": path.stat().st_size})
    with (output / "outputs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["configuration", "route", "path", "format", "bytes"])
        writer.writeheader()
        writer.writerows(rows)


def research_question_index(output, reproduction):
    with (HERE / "rq_outputs.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for relative in json.loads(row["paths"]):
            path = (output / relative).resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise FileNotFoundError("Missing indexed analysis output: " + relative)
    (output / "rq_outputs.csv").write_bytes((HERE / "rq_outputs.csv").read_bytes())
    lines = ["# Research-question outputs", "",
             "These routes calculate available results from the saved CSVs. Their receipts retain unavailable outcomes.", "",
             "Scientific reproduction: " + reproduction["status"] + ".", "",
             "A completed analysis process does not establish reproduction of every final publication interval. Figures 3–7 are generated from saved observations; supplementary interval qualifications are recorded in the calculation receipts.", ""]
    for rq in dict.fromkeys(row["rq"] for row in rows):
        selected = [row for row in rows if row["rq"] == rq]
        lines.extend([f"## {rq}: {selected[0]['question']}", "",
                      "| Configuration | Files | Scope |", "| --- | --- | --- |"])
        for row in selected:
            links = "; ".join(f"[{Path(p).name}]({p})" for p in json.loads(row["paths"]))
            scope = row["scope"].replace("|", "\\|")
            lines.append(f"| {row['configuration']} | {links} | {scope} |")
        lines.append("")
    (output / "RQ_OUTPUTS.md").write_text("\n".join(lines), encoding="utf-8")


def verify_receipt(job, receipt):
    rule = job["receipt_check"]
    checked = {}

    def field(name):
        value = receipt
        for part in name.split("."):
            value = value[part]
        return value

    if "accepted_status" in rule:
        status = receipt["status"]
        if status not in rule["accepted_status"]:
            raise ValueError(f"Unexpected {job['name']} receipt status: {status}")
        checked["status"] = status
    for name in rule.get("zero_fields", []):
        value = field(name)
        if type(value) is not int or value != 0:
            raise ValueError(f"Unresolved {job['name']} receipt field: {name}")
        checked[name] = value
    for left, right in rule.get("equal_fields", []):
        a, b = field(left), field(right)
        if type(a) is not int or type(b) is not int or a != b:
            raise ValueError(f"Inconsistent {job['name']} receipt fields: {left}, {right}")
        checked[left], checked[right] = a, b
    if not checked:
        raise ValueError("No receipt verification rule for " + job["name"])
    return checked


def run(repo, output):
    repo, pipeline, runtime = check(repo)
    output = new_output(repo, output)
    output.mkdir(parents=True)
    logs = output / "logs"
    logs.mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(output / ".runtime/matplotlib"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    mapping = {"python": sys.executable, "repo": str(repo), "output": str(output)}
    manifest = {
        "run_status": "running", "started_utc": now(), "runtime": runtime,
        "pipeline_sha256": sha(HERE / "pipeline.json"),
        "rq_index_sha256": sha(HERE / "rq_outputs.csv"),
        "runner_sha256": sha(Path(__file__)),
        "output": str(output), "experiment_execution": False,
        "final_alignment_limits": pipeline["final_alignment_limits"],
        "document_target_scope": pipeline["document_target_scope"],
        "scientific_reproduction": pipeline["scientific_reproduction"],
        "scientific_reproduction_status": pipeline["scientific_reproduction"]["status"], "jobs": [],
    }
    manifest_path = output / "run_manifest.json"
    write_json(manifest_path, manifest)
    started = time.perf_counter()
    current = None
    try:
        for number, job in enumerate(pipeline["jobs"], 1):
            command = [argument.format(**mapping) for argument in job["command"]]
            log = logs / (job["name"] + ".log")
            current = {"name": job["name"], "configuration": job["configuration"],
                       "route": job["route"], "scope": job["scope"], "status": "running",
                       "command": command, "entry_point_sha256": sha(command[1]),
                       "log": log.relative_to(output).as_posix(), "receipt": job["receipt"]}
            manifest["jobs"].append(current)
            write_json(manifest_path, manifest)
            print(f"[{number}/{len(pipeline['jobs'])}] {job['configuration']}: {job['route']}", flush=True)
            step_started = time.perf_counter()
            with log.open("x", encoding="utf-8") as stream:
                process = subprocess.run(command, cwd=repo, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, check=False)
            current["seconds"] = time.perf_counter() - step_started
            current["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"{job['name']} stopped with exit code {process.returncode}; see {log}")
            receipt_path = output / job["receipt"]
            if job.get("stdout_json"):
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(receipt_path, read_json(log))
            receipt = read_json(receipt_path)
            current["receipt_sha256"] = sha(receipt_path)
            current["reported_status"] = receipt.get("status")
            current["receipt_checks"] = verify_receipt(job, receipt)
            current["status"] = "complete"
            write_json(manifest_path, manifest)
        output_index(output, pipeline["jobs"])
        research_question_index(output, pipeline["scientific_reproduction"])
        manifest["run_status"] = "complete"
        manifest["ended_utc"] = now()
        manifest["seconds"] = time.perf_counter() - started
        write_json(manifest_path, manifest)
    except BaseException as error:
        if current is not None and current["status"] == "running":
            current["status"] = "failed"
        manifest["run_status"] = "failed"
        manifest["error"] = str(error)
        manifest["ended_utc"] = now()
        manifest["seconds"] = time.perf_counter() - started
        write_json(manifest_path, manifest)
        raise
    print("Available saved-data calculations completed: " + str(output), flush=True)
    print("Scientific reproduction: " + manifest["scientific_reproduction_status"], flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("check")
    inspect.add_argument("--repo", type=Path, required=True)
    execute = actions.add_parser("run")
    execute.add_argument("--repo", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "check":
        _, pipeline, runtime = check(args.repo)
        print(json.dumps({"status": "environment_and_paths_verified", "runtime": runtime,
                          "analysis_routes": len(pipeline["jobs"]),
                          "scientific_reproduction": pipeline["scientific_reproduction"],
                          "final_alignment_limits": pipeline["final_alignment_limits"]}, indent=2))
    else:
        run(args.repo, args.output)


if __name__ == "__main__":
    main()
