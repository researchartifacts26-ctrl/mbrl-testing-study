"""Stage retained indexes and serialize their selected native manifest values."""
from pathlib import Path, PurePosixPath
from collections import Counter
import argparse
import csv
import hashlib
import io
import json
import zipfile

HERE = Path(__file__).resolve().parent
NATIVE = PurePosixPath("agents/pets/pendulum/native_learning")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def read_pinned(path, pin):
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and digest(raw) == pin["sha256"],
            "Input bytes differ: " + str(path))
    return raw


def selected_inputs(repository, metadata):
    inputs = {}
    for name, pin in metadata["repository_inputs"].items():
        raw = read_pinned(repository / pin["path"], pin)
        inputs[name] = raw if name == "selection" else json.loads(raw)
    rows = list(csv.DictReader(io.StringIO(inputs["selection"].decode("utf-8"))))
    selected = [row for row in rows if row["kind"] == "manifest" and
                row["status"] == "missing_original_file_bytes_semantic_entry_retained"]
    native = inputs["requirements"]["native_selection"]
    require(len(selected) == native["imported_assets"], "Imported manifest count differs")
    require(len({(row["owner_project_root"], row["training_instance_id"]) for row in selected})
            == len(selected), "Duplicate selected manifest")
    return inputs, rows, selected


def prepare(repository, output):
    metadata = json.loads((HERE / "retained_native_indexes.json").read_text(encoding="utf-8"))
    repository = repository.expanduser().resolve(strict=True)
    output = output.expanduser().absolute()
    require(not output.exists() and not output.is_symlink(), "Output directory already exists")
    output = output.resolve()
    require(output.parent.is_dir(), "Create the output parent directory first")
    inputs, rows, selected = selected_inputs(repository, metadata)
    protected = [repository, *[Path(value).resolve() for value in inputs["handoff"]["paths"].values()]]
    require(all(output != path and output not in path.parents and path not in output.parents
                for path in protected), "Use a staging directory outside the repository and original roots")

    archive = metadata["packaged_archive"]
    read_pinned(HERE / archive["name"], archive)
    roles = {"A": "original", "OLD_C": "old_c"}
    require(len(metadata["indexes"]) == len(roles) and
            {item["owner"]: item["handoff_path_key"] for item in metadata["indexes"]} == roles,
            "Retained index owners differ")
    source_id = inputs["execution"]["source_id"]
    counts = Counter()
    outputs = []
    records = []
    with zipfile.ZipFile(HERE / archive["name"]) as saved:
        members = saved.namelist()
        require(len(members) == len(set(members)) and set(members) ==
                {item["member"] for item in metadata["indexes"]}, "Index archive members differ")
        for item in metadata["indexes"]:
            owner = item["owner"]
            root = inputs["handoff"]["paths"][item["handoff_path_key"]]
            original_index = str(PurePosixPath(root) / NATIVE / "training_index.json")
            require(original_index == item["original_path"] and
                    inputs["handoff"]["protected_input_sha256"][original_index] == item["sha256"],
                    "Index does not match the original handoff pin")
            raw = saved.read(item["member"])
            require(len(raw) == item["bytes"] and digest(raw) == item["sha256"],
                    "Retained index bytes differ")
            index = json.loads(raw)
            require(index["schema"] == "native_asset_index_v3", "Unexpected native index schema")
            index_path = PurePosixPath(owner) / NATIVE / "training_index.json"
            outputs.append((index_path, raw))
            for row in selected:
                if row["owner_project_root"] != root:
                    continue
                tid = row["training_instance_id"]
                require(len(tid) == 64 and all(char in "0123456789abcdef" for char in tid),
                        "Invalid selected training identity")
                entry = index["assets"][tid]
                require(entry["training_instance_id"] == tid and entry["status"] == "complete"
                        and entry["source_id"] == source_id
                        and digest(canonical(entry["effective_request"])) == tid
                        and entry["effective_request"]["training_block"] == int(row["block"]),
                        "Selected native identity differs: " + tid)
                original_manifest = str(PurePosixPath(root) / NATIVE / tid / "manifest.json")
                require(row["required_path"] == original_manifest, "Selected manifest path differs")
                pointers = {"checkpoint": entry["final_checkpoint"],
                            "inference_weights": entry["final_checkpoint"]["inference_weights"]}
                for kind, pointer in pointers.items():
                    matches = [value for value in rows if value["owner_project_root"] == root
                               and value["training_instance_id"] == tid and value["kind"] == kind]
                    require(len(matches) == 1, "Selected binary inventory is incomplete")
                    expected = matches[0]
                    original_binary = str(PurePosixPath(root) / NATIVE /
                                          pointer.get("storage_training_instance_id", tid) / pointer["path"])
                    require(expected["required_path"] == original_binary
                            and expected["sha256"] == pointer["sha256"], "Selected binary pin differs")
                    if expected["bytes"]:
                        require(int(expected["bytes"]) == pointer["bytes"], "Selected binary size differs")
                require(pointers["inference_weights"]["source_checkpoint_sha256"] ==
                        pointers["checkpoint"]["sha256"], "Inference/checkpoint binding differs")
                raw_manifest = canonical(entry) + b"\n"
                require(json.loads(raw_manifest) == entry, "Serialized values differ")
                target = PurePosixPath(owner) / NATIVE / tid / "manifest.json"
                outputs.append((target, raw_manifest))
                counts[owner] += 1
                records.append({"owner": owner, "training_instance_id": tid,
                                "original_path": original_manifest, "staged_path": str(target),
                                "source_index_member": item["member"],
                                "source_index_sha256": item["sha256"],
                                "bytes": len(raw_manifest), "serialized_sha256": digest(raw_manifest),
                                "original_manifest_bytes_recovered": False})
    native = inputs["requirements"]["native_selection"]
    require(dict(counts) == {"A": native["A_owned"], "OLD_C": native["OLD_C_owned"]},
            "Selected owner counts differ")
    require(len(records) == len(selected), "A selected manifest has no retained index entry")

    receipt = {"schema": "pendulum_imported_manifest_serialization_v1",
               "scope": "Exact index bytes and lossless serialization of selected index entries",
               "index_bytes_recovered": True, "original_manifest_bytes_recovered": False,
               "recovered_msu_manifest_created": False, "scientific_source_modified": False,
               "seals_or_records_created": False, "exact_historical_resume_ready": False,
               "indexes": metadata["indexes"], "manifests": records,
               "repository_inputs": metadata["repository_inputs"],
               "note": "These manifest files serialize retained values; they are not recovered original file bytes."}
    output.mkdir(exist_ok=False)
    for relative, raw in outputs:
        target = output.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    with (output / "SERIALIZATION_PROVENANCE.json").open("xb") as stream:
        stream.write(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    print(json.dumps({"output": str(output), "original_indexes": len(metadata["indexes"]),
                      "serialized_manifests": len(records), "by_owner": dict(counts),
                      "exact_historical_resume_ready": False}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=HERE.parents[3])
    parser.add_argument("--output", type=Path, required=True, help="New staging directory outside original roots")
    args = parser.parse_args()
    prepare(args.repository, args.output)


if __name__ == "__main__":
    main()
